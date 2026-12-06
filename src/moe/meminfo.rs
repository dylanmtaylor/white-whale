//! `DS4_MEMINFO_CACHE=1` (lever F3, 2026-12-05): answer the expert cache's
//! free-VRAM question (`capacity()`) from the engine's own allocation
//! accounting between real `cudaMemGetInfo` queries.
//!
//! What a real query returns in production (`ds_moe_cache_bytes` with
//! `DS4_ASYNC_TRANSIENTS=0` and the pool-slack correction off) is the driver's
//! free bytes. Between two queries that number changes only through
//!
//! - plain `cudaMalloc`/`cudaFree` (transients, arena chunks, kernel scratch,
//!   descriptors, attention storage, ring slots): every native call site goes
//!   through the `release_trace.cuh` wrappers, which keep a per-device net
//!   byte count while this flag is set;
//! - the slot mempool growing or trimming (`cudaMemPoolAttrReservedMemCurrent`);
//! - allocations the engine does not see (CUDA libraries' internal workspaces,
//!   lazy module loading, other processes).
//!
//! So `estimate = free_at_sync - Δplain_net - Δpool_reserved`. The third class
//! is the model's error; every resync measures it (`max_overestimate_bytes`
//! is the safety argument: the floor is weakened by at most that much, and
//! only within one decode step). Resync (a real query) happens on the first
//! query of each device in each decode step, every `DS4_MEMINFO_CACHE_EVERY`
//! estimates, after more than `DS4_MEMINFO_CACHE_DRIFT_MIB` of tracked change,
//! whenever the estimate falls below half the expert headroom, outside the
//! decode scope, and after any reclaim or pressure pass.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const DEVICES: usize = 16;

unsafe extern "C" {
    fn ds_meminfo_enable(on: i32);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// Estimates served between two real queries at most.
    pub every: u32,
    /// Tracked change (plain + pool) since the last real query that forces one.
    pub drift_bytes: u64,
    /// Diagnostic: always query, but also compute the estimate and record the
    /// discrepancy for every query.
    pub verify: bool,
}

pub(crate) fn parse(
    on: Option<&str>,
    every: Option<&str>,
    drift_mib: Option<&str>,
    verify: Option<&str>,
) -> Result<Option<Config>, String> {
    if on.map(str::trim) != Some("1") {
        return Ok(None);
    }
    let every = match every.map(str::trim) {
        None | Some("") => 8,
        Some(v) => v
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=1024).contains(n))
            .ok_or_else(|| format!("DS4_MEMINFO_CACHE_EVERY must be 1..=1024, got {v:?}"))?,
    };
    let drift_mib = match drift_mib.map(str::trim) {
        None | Some("") => 64,
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|n| (1..=65536).contains(n))
            .ok_or_else(|| format!("DS4_MEMINFO_CACHE_DRIFT_MIB must be 1..=65536, got {v:?}"))?,
    };
    Ok(Some(Config { every, drift_bytes: drift_mib << 20, verify: verify.map(str::trim) == Some("1") }))
}

/// The settings under which a real query equals what the model tracks.
/// Async transients allocate from a stream-ordered pool the wrappers do not
/// count, and the slack correction adds pool bytes the model does not follow.
pub(crate) fn refused(get: impl Fn(&str) -> Option<String>) -> Option<(&'static str, String)> {
    for flag in ["DS4_ASYNC_TRANSIENTS", "DS4_POOL_SLACK_FREE"] {
        // Both are read natively as "on" when the value starts with '1'.
        if let Some(v) = get(flag).filter(|v| v.starts_with('1')) {
            return Some((flag, v));
        }
    }
    None
}

pub(crate) fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok();
        REPORTED.store(env("DS4_MEMINFO_CACHE").is_some(), Relaxed);
        let config = match parse(
            env("DS4_MEMINFO_CACHE").as_deref(),
            env("DS4_MEMINFO_CACHE_EVERY").as_deref(),
            env("DS4_MEMINFO_CACHE_DRIFT_MIB").as_deref(),
            env("DS4_MEMINFO_CACHE_VERIFY").as_deref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("meminfo cache: {e}; every capacity check queries the driver");
                None
            }
        }?;
        if let Some((flag, value)) = refused(env) {
            eprintln!("meminfo cache: DS4_MEMINFO_CACHE=1 refused: {flag}={value} is outside the accounting model");
            return None;
        }
        eprintln!(
            "meminfo cache: up to {} estimates between driver queries, resync after {} MiB of tracked change{}",
            config.every,
            config.drift_bytes >> 20,
            if config.verify { " (verify: every query also hits the driver)" } else { "" }
        );
        ENABLED.store(true, Relaxed);
        // Arm the native per-allocation count only now: a refused or invalid
        // setting never pays for it.
        unsafe { ds_meminfo_enable(1) };
        Some(config)
    })
}

/// What the accounting reads without a device sync.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Sample {
    pub plain_net: i64,
    pub pool_reserved: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    OutOfScope,
    NoSync,
    NewStep,
    Periodic,
    Drift,
    LowWater,
    /// `DS4_MEMINFO_CACHE_VERIFY=1`: a check that would have been estimated.
    Verify,
    /// `ds_meminfo_sample` failed: the driver answers, the anchor is dropped.
    SampleFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    /// Query the driver, then `resync`.
    Real(Reason),
    Estimate(usize),
    /// Verify mode: query the driver and compare it with this estimate, but
    /// keep the anchor, so the comparison sees the same up-to-`every`-check
    /// drift that a served estimate would have had.
    Verify(i64),
}

/// A resync's comparison of the anchor's estimate with the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Comparison {
    /// Estimate − driver value (positive: the unsafe direction).
    pub discrepancy: i64,
    /// The anchor was taken in the same decode step (estimates from it could
    /// have been served). `false`: the first check of a new step, comparing
    /// across the step boundary (prompt chunks and step-level work between).
    pub in_step: bool,
}

#[derive(Clone, Copy, Debug)]
struct Synced {
    free: usize,
    sample: Sample,
    epoch: u64,
}

/// Per-device estimator, free of CUDA (unit-tested against a simulated
/// allocator).
#[derive(Debug, Default)]
pub(crate) struct Model {
    synced: Option<Synced>,
    since: u32,
}

impl Model {
    fn tracked_change(sync: &Synced, s: Sample) -> (i64, u64) {
        let plain = s.plain_net - sync.sample.plain_net;
        let pool = s.pool_reserved as i64 - sync.sample.pool_reserved as i64;
        (plain + pool, plain.unsigned_abs() + pool.unsigned_abs())
    }

    /// The estimate from the last sync, if any (may be negative).
    pub(crate) fn estimate(&self, s: Sample) -> Option<i64> {
        let sync = self.synced.as_ref()?;
        Some(sync.free as i64 - Self::tracked_change(sync, s).0)
    }

    /// `epoch`: the decode step (`None` outside the decode scope).
    pub(crate) fn decide(&mut self, config: &Config, s: Sample, epoch: Option<u64>, low_water: usize) -> Decision {
        let Some(epoch) = epoch else { return Decision::Real(Reason::OutOfScope) };
        let Some(sync) = self.synced.as_ref() else { return Decision::Real(Reason::NoSync) };
        if sync.epoch != epoch {
            return Decision::Real(Reason::NewStep);
        }
        if self.since >= config.every {
            return Decision::Real(Reason::Periodic);
        }
        let (net, moved) = Self::tracked_change(sync, s);
        if moved > config.drift_bytes {
            return Decision::Real(Reason::Drift);
        }
        let estimate = sync.free as i64 - net;
        if estimate < low_water as i64 {
            return Decision::Real(Reason::LowWater);
        }
        self.since += 1;
        if config.verify {
            return Decision::Verify(estimate);
        }
        Decision::Estimate(estimate as usize)
    }

    /// A real query returned `free` with the accounting at `s`, and the
    /// anchor moves there. Compares first when the old anchor was taken in a
    /// decode step and nothing invalidated it since: in the same step (the
    /// safety-relevant case) or across a step boundary.
    pub(crate) fn resync(&mut self, free: usize, s: Sample, epoch: Option<u64>) -> Option<Comparison> {
        let comparison = match (self.synced.as_ref(), epoch) {
            (Some(sync), Some(e)) if sync.epoch != u64::MAX => self
                .estimate(s)
                .map(|est| Comparison { discrepancy: est - free as i64, in_step: sync.epoch == e }),
            _ => None,
        };
        self.since = 0;
        // Outside the decode scope no estimate is ever served; keep the sync
        // tagged so the next step starts with a real query anyway.
        self.synced = Some(Synced { free, sample: s, epoch: epoch.unwrap_or(u64::MAX) });
        comparison
    }

    /// Something the model does not follow happened (reclaim, pressure pass).
    pub(crate) fn invalidate(&mut self) {
        self.synced = None;
    }
}

// Process-wide counters for `/metrics`.
static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static SKIPPED: AtomicU64 = AtomicU64::new(0);
static REAL: AtomicU64 = AtomicU64::new(0);
static REASONS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static RACED: AtomicU64 = AtomicU64::new(0);
static COMPARED: AtomicU64 = AtomicU64::new(0);
static INVALIDATED: AtomicU64 = AtomicU64::new(0);
static MAX_OVER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static MAX_UNDER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static CROSS_COMPARED: AtomicU64 = AtomicU64::new(0);
static CROSS_MAX_OVER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static CROSS_MAX_UNDER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];

fn reason_index(r: Reason) -> usize {
    match r {
        Reason::OutOfScope => 0,
        Reason::NoSync => 1,
        Reason::NewStep => 2,
        Reason::Periodic => 3,
        Reason::Drift => 4,
        Reason::LowWater => 5,
        Reason::Verify => 6,
        Reason::SampleFailed => 7,
    }
}

pub(crate) fn count_estimate() {
    SKIPPED.fetch_add(1, Relaxed);
}
pub(crate) fn count_real(reason: Reason) {
    REAL.fetch_add(1, Relaxed);
    REASONS[reason_index(reason)].fetch_add(1, Relaxed);
}
/// The accounting moved during the driver query (another thread allocated):
/// the anchor is dropped instead of resynced.
pub(crate) fn count_race() {
    RACED.fetch_add(1, Relaxed);
}
pub(crate) fn count_invalidate() {
    INVALIDATED.fetch_add(1, Relaxed);
}

/// Record a resync discrepancy (estimate − real). An overestimate is the
/// unsafe direction; each new maximum past a 16 MiB step is logged.
pub(crate) fn record_discrepancy(device: i32, c: Comparison) {
    let (counter, over, under) = if c.in_step {
        (&COMPARED, &MAX_OVER, &MAX_UNDER)
    } else {
        (&CROSS_COMPARED, &CROSS_MAX_OVER, &CROSS_MAX_UNDER)
    };
    counter.fetch_add(1, Relaxed);
    let Some(d) = usize::try_from(device).ok().filter(|&d| d < DEVICES) else { return };
    let magnitude = c.discrepancy.unsigned_abs() as usize;
    let slot = if c.discrepancy > 0 { &over[d] } else { &under[d] };
    let previous = slot.fetch_max(magnitude, Relaxed);
    if magnitude > previous && (magnitude >> 24) > (previous >> 24) {
        eprintln!(
            "meminfo cache: device={device} new max {}{} {} bytes (estimate {} the driver at a resync)",
            if c.in_step { "" } else { "cross-step " },
            if c.discrepancy > 0 { "overestimate" } else { "underestimate" },
            magnitude,
            if c.discrepancy > 0 { "above" } else { "below" },
        );
    }
}

pub(crate) fn reported() -> bool {
    config();
    REPORTED.load(Relaxed)
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    enabled: bool,
    /// Capacity checks answered from the accounting (no driver query).
    queries_skipped: u64,
    /// Capacity checks that queried the driver.
    queries_real: u64,
    /// Real queries by reason: out_of_scope, no_sync, new_step, periodic,
    /// drift, low_water, verify, sample_failed.
    real_by_reason: [u64; 8],
    /// Comparisons of an in-step anchor with the driver (resyncs and verify
    /// checks).
    compared: u64,
    /// Comparisons at a new step's first check (anchor from the previous step).
    compared_cross_step: u64,
    invalidations: u64,
    /// Resyncs skipped because the accounting moved during the driver query.
    resync_races: u64,
    /// Largest estimate − driver value seen at a resync, per device (bytes).
    max_overestimate_bytes: Vec<usize>,
    /// Largest driver value − estimate seen at a resync, per device (bytes).
    max_underestimate_bytes: Vec<usize>,
    /// The same across a step boundary (no estimate is served from these).
    max_cross_step_overestimate_bytes: Vec<usize>,
    max_cross_step_underestimate_bytes: Vec<usize>,
}

pub(crate) fn stats() -> Stats {
    let per = |a: &[AtomicUsize; DEVICES]| -> Vec<usize> {
        let v: Vec<usize> = a.iter().map(|x| x.load(Relaxed)).collect();
        v[..v.iter().rposition(|&x| x > 0).map_or(0, |i| i + 1)].to_vec()
    };
    Stats {
        enabled: ENABLED.load(Relaxed),
        queries_skipped: SKIPPED.load(Relaxed),
        queries_real: REAL.load(Relaxed),
        real_by_reason: std::array::from_fn(|i| REASONS[i].load(Relaxed)),
        compared: COMPARED.load(Relaxed),
        compared_cross_step: CROSS_COMPARED.load(Relaxed),
        invalidations: INVALIDATED.load(Relaxed),
        resync_races: RACED.load(Relaxed),
        max_overestimate_bytes: per(&MAX_OVER),
        max_underestimate_bytes: per(&MAX_UNDER),
        max_cross_step_overestimate_bytes: per(&CROSS_MAX_OVER),
        max_cross_step_underestimate_bytes: per(&CROSS_MAX_UNDER),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const SLOT: usize = 13_271_040;

    fn cfg() -> Config {
        Config { every: 8, drift_bytes: 64 << 20, verify: false }
    }

    #[test]
    fn parse_defaults_and_refusals() {
        assert_eq!(parse(None, None, None, None), Ok(None));
        assert_eq!(parse(Some("0"), None, None, None), Ok(None));
        assert_eq!(parse(Some("1"), None, None, None), Ok(Some(Config { every: 8, drift_bytes: 64 << 20, verify: false })));
        assert_eq!(
            parse(Some("1"), Some("4"), Some("32"), Some("1")),
            Ok(Some(Config { every: 4, drift_bytes: 32 << 20, verify: true }))
        );
        assert!(parse(Some("1"), Some("0"), None, None).is_err());
        assert!(parse(Some("1"), None, Some("x"), None).is_err());
        assert!(refused(|_| None).is_none());
        assert!(refused(|k| (k == "DS4_ASYNC_TRANSIENTS").then(|| "0".into())).is_none());
        assert!(refused(|k| (k == "DS4_POOL_SLACK_FREE").then(|| "0".into())).is_none());
        assert_eq!(refused(|k| (k == "DS4_ASYNC_TRANSIENTS").then(|| "1".into())).unwrap().0, "DS4_ASYNC_TRANSIENTS");
        assert_eq!(refused(|k| (k == "DS4_POOL_SLACK_FREE").then(|| "1".into())).unwrap().0, "DS4_POOL_SLACK_FREE");
    }

    /// A device as the driver sees it: plain allocations (tracked), a slot
    /// mempool with a release threshold (reserved bytes tracked), and
    /// allocations the engine cannot see.
    struct Sim {
        total: usize,
        plain: i64,
        pool_used: usize,
        pool_reserved: usize,
        release_threshold: usize,
        untracked: usize,
    }
    impl Sim {
        fn new() -> Self {
            Self { total: 96 << 30, plain: 0, pool_used: 0, pool_reserved: 0, release_threshold: 256 * MIB, untracked: 2 << 30 }
        }
        fn real_free(&self) -> usize {
            self.total - self.untracked - self.plain as usize - self.pool_reserved
        }
        fn sample(&self) -> Sample {
            Sample { plain_net: self.plain, pool_reserved: self.pool_reserved as u64 }
        }
        fn malloc(&mut self, b: usize) {
            self.plain += b as i64;
        }
        fn free(&mut self, b: usize) {
            self.plain -= b as i64;
        }
        fn slot_alloc(&mut self) {
            self.pool_used += SLOT;
            self.pool_reserved = self.pool_reserved.max(self.pool_used);
        }
        fn slot_free(&mut self) {
            self.pool_used -= SLOT;
        }
        /// A synchronizing call: the pool trims to its release threshold.
        fn sync(&mut self) {
            self.pool_reserved = self.pool_reserved.min(self.pool_used + self.release_threshold).max(self.pool_used);
        }
    }

    /// The capacity check as `DeviceCache::capacity` runs it.
    fn query(model: &mut Model, sim: &Sim, epoch: Option<u64>, low_water: usize, served: &mut Vec<(usize, usize)>) -> usize {
        match model.decide(&cfg(), sim.sample(), epoch, low_water) {
            Decision::Estimate(e) => {
                served.push((e, sim.real_free()));
                e
            }
            Decision::Real(_) | Decision::Verify(_) => {
                let real = sim.real_free();
                model.resync(real, sim.sample(), epoch);
                real
            }
        }
    }

    #[test]
    fn tracked_churn_is_exact() {
        let mut sim = Sim::new();
        for _ in 0..4000 {
            sim.slot_alloc();
        }
        sim.sync();
        let mut model = Model::default();
        let mut served = Vec::new();
        for step in 0..50u64 {
            // Per layer: a miss evicts and uploads a slot, transients come and
            // go, the route read-back synchronizes.
            for layer in 0..40 {
                if layer % 3 == 0 {
                    sim.slot_free();
                    query(&mut model, &sim, Some(step), 512 * MIB, &mut served);
                    sim.slot_alloc();
                }
                sim.malloc(6 * MIB);
                if layer % 7 == 0 {
                    // An attention storage growth that stays.
                    sim.malloc(256 << 10);
                }
                sim.free(6 * MIB);
                sim.sync();
            }
        }
        assert!(!served.is_empty());
        for (estimate, real) in &served {
            assert_eq!(estimate, real, "every tracked change is followed exactly");
        }
    }

    #[test]
    fn untracked_allocation_is_bounded_by_the_resync_rules_and_measured() {
        let mut sim = Sim::new();
        let mut model = Model::default();
        let mut served = Vec::new();
        query(&mut model, &sim, Some(1), 512 * MIB, &mut served);
        // A library allocates 40 MiB behind the engine's back.
        sim.untracked += 40 * MIB;
        let mut skipped = 0;
        let mut discrepancy = None;
        for _ in 0..20 {
            match model.decide(&cfg(), sim.sample(), Some(1), 512 * MIB) {
                Decision::Estimate(e) => {
                    skipped += 1;
                    assert_eq!(sim.real_free() + 40 * MIB, e);
                }
                Decision::Verify(_) => unreachable!("not in verify mode"),
                Decision::Real(reason) => {
                    assert_eq!(reason, Reason::Periodic);
                    discrepancy = model.resync(sim.real_free(), sim.sample(), Some(1)).map(|c| c.discrepancy);
                    break;
                }
            }
        }
        assert_eq!(skipped, cfg().every);
        assert_eq!(discrepancy, Some(40 * MIB as i64), "the resync reports the overestimate");
        // After the resync the estimate is exact again.
        assert!(matches!(model.decide(&cfg(), sim.sample(), Some(1), 512 * MIB), Decision::Estimate(e) if e == sim.real_free()));
        let _ = served;
    }

    #[test]
    fn resync_triggers() {
        let config = cfg();
        let sim = Sim::new();
        let mut m = Model::default();
        assert_eq!(m.decide(&config, sim.sample(), None, 0), Decision::Real(Reason::OutOfScope));
        assert_eq!(m.decide(&config, sim.sample(), Some(3), 0), Decision::Real(Reason::NoSync));
        assert_eq!(m.resync(sim.real_free(), sim.sample(), Some(3)), None, "first sync has nothing to compare");
        assert!(matches!(m.decide(&config, sim.sample(), Some(3), 0), Decision::Estimate(_)));
        // Next step: the first query is real, compared across the boundary.
        assert_eq!(m.decide(&config, sim.sample(), Some(4), 0), Decision::Real(Reason::NewStep));
        assert_eq!(
            m.resync(sim.real_free(), sim.sample(), Some(4)),
            Some(Comparison { discrepancy: 0, in_step: false }),
            "the previous step's anchor is compared at the new step's first check"
        );
        // Drift: more than 64 MiB of tracked change (either direction).
        let mut big = sim.sample();
        big.plain_net -= 65 << 20;
        assert_eq!(m.decide(&config, big, Some(4), 0), Decision::Real(Reason::Drift));
        // Low water: the estimate would fall below the floor.
        let mut low = sim.sample();
        low.plain_net += 60 << 20;
        let floor = sim.real_free() - (30 << 20);
        assert_eq!(m.decide(&config, low, Some(4), floor), Decision::Real(Reason::LowWater));
        // A sync taken outside the scope never serves the next step, and is
        // not compared (no decode step measured it).
        m.resync(sim.real_free(), sim.sample(), None);
        assert_eq!(m.decide(&config, sim.sample(), Some(4), 0), Decision::Real(Reason::NewStep));
        assert_eq!(m.resync(sim.real_free(), sim.sample(), Some(4)), None);
        // Invalidation.
        m.resync(sim.real_free(), sim.sample(), Some(4));
        m.invalidate();
        assert_eq!(m.decide(&config, sim.sample(), Some(4), 0), Decision::Real(Reason::NoSync));
        // An invalidated anchor is not compared.
        assert_eq!(m.resync(sim.real_free(), sim.sample(), Some(4)), None);
    }

    /// Verify mode keeps the anchor for `every` checks, so it measures the
    /// drift a served estimate would have had, then resyncs periodically.
    #[test]
    fn verify_mode_keeps_the_anchor_and_measures_drift() {
        let verify = Config { verify: true, ..cfg() };
        let mut sim = Sim::new();
        let mut m = Model::default();
        m.resync(sim.real_free(), sim.sample(), Some(7));
        let mut seen = Vec::new();
        for i in 0..verify.every {
            sim.untracked += 2 * MIB; // invisible growth, 2 MiB per check
            match m.decide(&verify, sim.sample(), Some(7), 0) {
                Decision::Verify(est) => seen.push(est - sim.real_free() as i64),
                other => panic!("check {i}: {other:?}"),
            }
        }
        let expected: Vec<i64> = (1..=verify.every as i64).map(|k| k * 2 * MIB as i64).collect();
        assert_eq!(seen, expected, "the anchor is kept: drift accumulates as it would under estimates");
        sim.untracked += 2 * MIB;
        assert_eq!(m.decide(&verify, sim.sample(), Some(7), 0), Decision::Real(Reason::Periodic));
        assert_eq!(
            m.resync(sim.real_free(), sim.sample(), Some(7)),
            Some(Comparison { discrepancy: (verify.every as i64 + 1) * 2 * MIB as i64, in_step: true })
        );
    }

    #[test]
    fn pool_trim_and_growth_are_followed() {
        let mut sim = Sim::new();
        let mut m = Model::default();
        for _ in 0..100 {
            sim.slot_alloc();
        }
        m.resync(sim.real_free(), sim.sample(), Some(1));
        // Evict 30 slots: the pool keeps them reserved until a sync, then
        // trims to the 256 MiB threshold.
        for _ in 0..30 {
            sim.slot_free();
        }
        assert_eq!(m.estimate(sim.sample()), Some(sim.real_free() as i64), "frees into the pool change nothing yet");
        sim.sync();
        assert_eq!(m.estimate(sim.sample()), Some(sim.real_free() as i64), "the trim is followed");
        // Grow past the reserve.
        for _ in 0..60 {
            sim.slot_alloc();
        }
        assert_eq!(m.estimate(sim.sample()), Some(sim.real_free() as i64));
    }
}
