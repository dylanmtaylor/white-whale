//! `WW_MEMINFO_CACHE=1` (lever F3, 2026-12-05): answer the expert cache's
//! free-VRAM question (`capacity()`) from the engine's own allocation
//! accounting between real `cudaMemGetInfo` queries.
//!
//! What a real query returns in production (`ds_moe_cache_bytes` with
//! `WW_ASYNC_TRANSIENTS=0` and the pool-slack correction off) is the driver's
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
//! query of each device in each decode step, every `WW_MEMINFO_CACHE_EVERY`
//! estimates, after more than `WW_MEMINFO_CACHE_DRIFT_MIB` of tracked change,
//! whenever the estimate falls below half the expert headroom, outside the
//! decode scope, and after any reclaim or pressure pass.
//!
//! `WW_MEMINFO_CACHE=2` (C6 host path, 2026-12-06; design and safety
//! argument in `docs/notes/c6-host-path-2026-12-06.md`): an *anchored, never
//! crediting* estimator. F3 failed its gate because it credited frees the
//! moment the engine issued them (a finished session's attention storage,
//! ~450 MiB), while the driver's free count caught up only later, so the
//! estimate ran up to 442 MiB above the driver. Mode 2 never adds anything:
//!
//! `estimate = anchor_free - Δallocated_charged - max(0, Δpool_reserved)`
//!
//! with `allocated` a monotone count of charged plain allocations (2 MiB
//! granules, never decremented by frees), and the pool term counting only
//! growth. Every term the engine tracks can only lower the estimate, so the
//! estimate is at most the driver's value plus the bytes of *untracked*
//! allocations made since the anchor (library workspaces, lazy module loads,
//! other processes), which verify mode measures. With
//! `WW_MEMINFO_CACHE_STRICT=1` (the default) an estimate is served only
//! when nothing tracked moved at all since the anchor (the estimate is then
//! the anchor itself, so every capacity decision equals the one the driver
//! query would have produced, up to the untracked bytes); with `=0` the
//! conservative formula is served after allocations too (frees are credited
//! only at the next real query: more evictions, never fewer). Any failed
//! device allocation since the anchor, a reclaim, a pressure pass or a
//! prompt-buffer release forces a real query. `WW_MEMINFO_CACHE_PREQUERY=1`
//! (the default) takes the anchor in the route-wait window of a layer whose
//! router has not finished yet (the host would block there anyway), so the
//! queries leave the `res_acquire` critical path.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

const DEVICES: usize = 16;

unsafe extern "C" {
    fn ds_meminfo_enable(on: i32);
}

/// `WW_MEMINFO_CACHE=1` (F3, net accounting) or `=2` (anchored, never
/// crediting frees).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Net,
    Anchored,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub mode: Mode,
    /// Mode 2: serve only when nothing tracked moved since the anchor.
    pub strict: bool,
    /// Mode 2: anchor in the route-wait window when the router is not done.
    pub prequery: bool,
    /// Estimates served between two real queries at most.
    pub every: u32,
    /// Tracked change (plain + pool) since the last real query that forces one.
    pub drift_bytes: u64,
    /// Diagnostic: always query, but also compute the estimate and record the
    /// discrepancy for every query.
    pub verify: bool,
}

/// Test shorthand for `parse_with` without the mode 2 switches.
#[cfg(test)]
pub(crate) fn parse(
    on: Option<&str>,
    every: Option<&str>,
    drift_mib: Option<&str>,
    verify: Option<&str>,
) -> Result<Option<Config>, String> {
    parse_with(on, every, drift_mib, verify, None, None)
}

/// `strict` and `prequery` (mode 2 only) default to on; `0` turns them off.
pub(crate) fn parse_with(
    on: Option<&str>,
    every: Option<&str>,
    drift_mib: Option<&str>,
    verify: Option<&str>,
    strict: Option<&str>,
    prequery: Option<&str>,
) -> Result<Option<Config>, String> {
    let mode = match on.map(str::trim) {
        Some("1") => Mode::Net,
        Some("2") => Mode::Anchored,
        None | Some("") | Some("0") => return Ok(None),
        Some(v) => return Err(format!("WW_MEMINFO_CACHE must be 0, 1 or 2, got {v:?}")),
    };
    let switch = |name: &str, v: Option<&str>| match v.map(str::trim) {
        None | Some("") | Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(v) => Err(format!("{name} must be 0 or 1, got {v:?}")),
    };
    let strict = switch("WW_MEMINFO_CACHE_STRICT", strict)?;
    let prequery = switch("WW_MEMINFO_CACHE_PREQUERY", prequery)?;
    let every = match every.map(str::trim) {
        None | Some("") => 8,
        Some(v) => v
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=1024).contains(n))
            .ok_or_else(|| format!("WW_MEMINFO_CACHE_EVERY must be 1..=1024, got {v:?}"))?,
    };
    let drift_mib = match drift_mib.map(str::trim) {
        None | Some("") => 64,
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|n| (1..=65536).contains(n))
            .ok_or_else(|| format!("WW_MEMINFO_CACHE_DRIFT_MIB must be 1..=65536, got {v:?}"))?,
    };
    Ok(Some(Config {
        mode,
        strict: mode == Mode::Anchored && strict,
        prequery: mode == Mode::Anchored && prequery,
        every,
        drift_bytes: drift_mib << 20,
        verify: verify.map(str::trim) == Some("1"),
    }))
}

/// The settings under which a real query equals what the model tracks.
/// Async transients allocate from a stream-ordered pool the wrappers do not
/// count, and the slack correction adds pool bytes the model does not follow.
pub(crate) fn refused(get: impl Fn(&str) -> Option<String>) -> Option<(&'static str, String)> {
    for flag in ["WW_ASYNC_TRANSIENTS", "WW_POOL_SLACK_FREE"] {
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
        let env = |k: &str| crate::env::var(k).ok();
        REPORTED.store(env("WW_MEMINFO_CACHE").is_some(), Relaxed);
        let config = match parse_with(
            env("WW_MEMINFO_CACHE").as_deref(),
            env("WW_MEMINFO_CACHE_EVERY").as_deref(),
            env("WW_MEMINFO_CACHE_DRIFT_MIB").as_deref(),
            env("WW_MEMINFO_CACHE_VERIFY").as_deref(),
            env("WW_MEMINFO_CACHE_STRICT").as_deref(),
            env("WW_MEMINFO_CACHE_PREQUERY").as_deref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("meminfo cache: {e}; every capacity check queries the driver");
                None
            }
        }?;
        if let Some((flag, value)) = refused(env) {
            eprintln!(
                "meminfo cache: WW_MEMINFO_CACHE={} refused: {flag}={value} is outside the accounting model",
                if config.mode == Mode::Net { 1 } else { 2 }
            );
            return None;
        }
        match config.mode {
            Mode::Net => eprintln!(
                "meminfo cache: up to {} estimates between driver queries, resync after {} MiB of tracked change{}",
                config.every,
                config.drift_bytes >> 20,
                if config.verify { " (verify: every query also hits the driver)" } else { "" }
            ),
            Mode::Anchored => eprintln!(
                "meminfo cache: mode 2 (anchored, frees never credited), up to {} estimates per anchor, {}{}{}",
                config.every,
                if config.strict {
                    "served only while nothing tracked moved".to_string()
                } else {
                    format!("conservative after allocations, resync after {} MiB", config.drift_bytes >> 20)
                },
                if config.prequery { ", anchors taken in the route wait" } else { "" },
                if config.verify { " (verify: every query also hits the driver)" } else { "" }
            ),
        }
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
    /// Mode 2: monotone charged bytes of plain allocations / frees, and the
    /// count of failed device allocations (plain or stream-ordered).
    pub allocated: u64,
    pub freed: u64,
    pub failures: u64,
    /// Library objects created since boot that allocate device memory the
    /// wrappers do not see (`note_untracked`: a dense context's
    /// `cublasCreate` at serving time). A change drops the anchor.
    pub untracked: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    OutOfScope,
    NoSync,
    NewStep,
    Periodic,
    Drift,
    LowWater,
    /// `WW_MEMINFO_CACHE_VERIFY=1`: a check that would have been estimated.
    Verify,
    /// `ds_meminfo_sample` failed: the driver answers, the anchor is dropped.
    SampleFailed,
    /// Mode 2, strict: something tracked moved since the anchor.
    Moved,
    /// Mode 2: a device allocation failed since the anchor.
    AllocFailure,
    /// Mode 2: an anchor taken in the route-wait window.
    Prequery,
    /// An untracked library allocation (`note_untracked`) since the anchor:
    /// the anchor is dropped, the driver answers.
    Untracked,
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
    /// The estimator `estimate` and `resync` use (set by `decide*`).
    mode: Mode,
}

impl Model {
    fn tracked_change(sync: &Synced, s: Sample) -> (i64, u64) {
        let plain = s.plain_net - sync.sample.plain_net;
        let pool = s.pool_reserved as i64 - sync.sample.pool_reserved as i64;
        (plain + pool, plain.unsigned_abs() + pool.unsigned_abs())
    }

    /// Mode 2: what the anchor's estimate subtracts (charged allocations and
    /// pool growth since the anchor; frees and pool shrinkage never count).
    fn charged_since(sync: &Synced, s: Sample) -> u64 {
        s.allocated.saturating_sub(sync.sample.allocated)
            + s.pool_reserved.saturating_sub(sync.sample.pool_reserved)
    }

    /// Mode 2: anything tracked changed since the anchor.
    fn moved(sync: &Synced, s: Sample) -> bool {
        s.allocated != sync.sample.allocated
            || s.freed != sync.sample.freed
            || s.pool_reserved != sync.sample.pool_reserved
            || s.plain_net != sync.sample.plain_net
    }

    /// The estimate from the last sync, if any (may be negative).
    pub(crate) fn estimate(&self, s: Sample) -> Option<i64> {
        let sync = self.synced.as_ref()?;
        Some(match self.mode {
            Mode::Net => sync.free as i64 - Self::tracked_change(sync, s).0,
            Mode::Anchored => sync.free as i64 - Self::charged_since(sync, s) as i64,
        })
    }

    /// Mode 2 decision (`WW_MEMINFO_CACHE=2`); `epoch` as in `decide`.
    pub(crate) fn decide_anchored(&mut self, config: &Config, s: Sample, epoch: Option<u64>, low_water: usize) -> Decision {
        self.mode = Mode::Anchored;
        let Some(epoch) = epoch else { return Decision::Real(Reason::OutOfScope) };
        let Some(sync) = self.synced.as_ref() else { return Decision::Real(Reason::NoSync) };
        if s.untracked != sync.sample.untracked {
            self.synced = None;
            return Decision::Real(Reason::Untracked);
        }
        if sync.epoch != epoch {
            return Decision::Real(Reason::NewStep);
        }
        if s.failures != sync.sample.failures {
            // A failed allocation means the engine is at the edge: drop the
            // anchor, the driver answers until the next resync.
            self.synced = None;
            return Decision::Real(Reason::AllocFailure);
        }
        if self.since >= config.every {
            return Decision::Real(Reason::Periodic);
        }
        if config.strict && Self::moved(sync, s) {
            return Decision::Real(Reason::Moved);
        }
        let charged = Self::charged_since(sync, s);
        if !config.strict && charged > config.drift_bytes {
            return Decision::Real(Reason::Drift);
        }
        let estimate = sync.free as i64 - charged as i64;
        if estimate < low_water as i64 {
            return Decision::Real(Reason::LowWater);
        }
        self.since += 1;
        if config.verify {
            return Decision::Verify(estimate);
        }
        Decision::Estimate(estimate as usize)
    }

    /// Mode 2: whether the next check in `epoch` could be served from the
    /// current anchor (no state change). The route-wait pre-query anchors
    /// only when this is false.
    pub(crate) fn servable(&self, config: &Config, s: Sample, epoch: u64, low_water: usize) -> bool {
        let Some(sync) = self.synced.as_ref() else { return false };
        let charged = Self::charged_since(sync, s);
        sync.epoch == epoch
            && s.untracked == sync.sample.untracked
            && s.failures == sync.sample.failures
            && self.since < config.every
            && !(config.strict && Self::moved(sync, s))
            && (config.strict || charged <= config.drift_bytes)
            && sync.free as i64 - charged as i64 >= low_water as i64
    }

    /// `epoch`: the decode step (`None` outside the decode scope).
    pub(crate) fn decide(&mut self, config: &Config, s: Sample, epoch: Option<u64>, low_water: usize) -> Decision {
        if config.mode == Mode::Anchored {
            return self.decide_anchored(config, s, epoch, low_water);
        }
        self.mode = Mode::Net;
        let Some(epoch) = epoch else { return Decision::Real(Reason::OutOfScope) };
        let Some(sync) = self.synced.as_ref() else { return Decision::Real(Reason::NoSync) };
        if s.untracked != sync.sample.untracked {
            self.synced = None;
            return Decision::Real(Reason::Untracked);
        }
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
const REASON_COUNT: usize = 12;
static REASONS: [AtomicU64; REASON_COUNT] = [const { AtomicU64::new(0) }; REASON_COUNT];
static PREQUERY_SKIPPED_READY: AtomicU64 = AtomicU64::new(0);
static PREQUERY_NOT_NEEDED: AtomicU64 = AtomicU64::new(0);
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
        Reason::Moved => 8,
        Reason::AllocFailure => 9,
        Reason::Prequery => 10,
        Reason::Untracked => 11,
    }
}

/// Mode 2 pre-query outcomes that issued no driver query: the router had
/// already finished (a query there would sit on the path), or the anchor
/// was still servable.
pub(crate) fn count_prequery_skipped(router_ready: bool) {
    if router_ready { &PREQUERY_SKIPPED_READY } else { &PREQUERY_NOT_NEEDED }.fetch_add(1, Relaxed);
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

/// Per device: untracked library allocations noted so far (`Sample::untracked`).
static UNTRACKED: [AtomicU64; DEVICES] = [const { AtomicU64::new(0) }; DEVICES];

/// A library object that allocates device memory outside the tracked
/// wrappers was just created on `device` (`cublasCreate` inside
/// `ds_dense_create`; see docs/notes/eager-side-contexts-2026-12-07.md). Called
/// after the creation returns: an anchor taken before it is stale and is
/// dropped at its next check; one taken after it already includes the bytes.
/// Cheap and unconditional (also with the cache off).
pub(crate) fn note_untracked(device: i32) {
    if let Some(slot) = usize::try_from(device).ok().and_then(|d| UNTRACKED.get(d)) {
        slot.fetch_add(1, Relaxed);
    }
}

pub(crate) fn untracked(device: i32) -> u64 {
    usize::try_from(device).ok().and_then(|d| UNTRACKED.get(d)).map_or(0, |c| c.load(Relaxed))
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
    /// `1` or `2` (`0` when off).
    mode: u8,
    /// Real queries by reason: out_of_scope, no_sync, new_step, periodic,
    /// drift, low_water, verify, sample_failed, moved, alloc_failure,
    /// prequery, untracked.
    real_by_reason: [u64; REASON_COUNT],
    /// Mode 2 route-wait pre-queries not issued: router already done / the
    /// anchor was still servable.
    prequery_skipped_router_ready: u64,
    prequery_not_needed: u64,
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
        mode: match config() {
            None => 0,
            Some(c) if c.mode == Mode::Net => 1,
            Some(_) => 2,
        },
        queries_skipped: SKIPPED.load(Relaxed),
        queries_real: REAL.load(Relaxed),
        real_by_reason: std::array::from_fn(|i| REASONS[i].load(Relaxed)),
        prequery_skipped_router_ready: PREQUERY_SKIPPED_READY.load(Relaxed),
        prequery_not_needed: PREQUERY_NOT_NEEDED.load(Relaxed),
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
        Config { mode: Mode::Net, strict: false, prequery: false, every: 8, drift_bytes: 64 << 20, verify: false }
    }

    fn cfg2(strict: bool) -> Config {
        Config { mode: Mode::Anchored, strict, prequery: true, ..cfg() }
    }

    #[test]
    fn parse_defaults_and_refusals() {
        assert_eq!(parse(None, None, None, None), Ok(None));
        assert_eq!(parse(Some("0"), None, None, None), Ok(None));
        assert_eq!(parse(Some("1"), None, None, None), Ok(Some(cfg())));
        assert_eq!(
            parse(Some("1"), Some("4"), Some("32"), Some("1")),
            Ok(Some(Config { every: 4, drift_bytes: 32 << 20, verify: true, ..cfg() }))
        );
        // Mode 2: strict and pre-query default on, each can be turned off;
        // mode 1 never carries them.
        assert_eq!(parse(Some("2"), None, None, None), Ok(Some(cfg2(true))));
        assert_eq!(
            parse_with(Some("2"), None, None, None, Some("0"), Some("0")),
            Ok(Some(Config { strict: false, prequery: false, ..cfg2(true) }))
        );
        assert_eq!(parse_with(Some("1"), None, None, None, Some("1"), Some("1")), Ok(Some(cfg())));
        assert!(parse(Some("3"), None, None, None).is_err());
        assert!(parse_with(Some("2"), None, None, None, Some("x"), None).is_err());
        assert!(parse(Some("1"), Some("0"), None, None).is_err());
        assert!(parse(Some("1"), None, Some("x"), None).is_err());
        assert!(refused(|_| None).is_none());
        assert!(refused(|k| (k == "WW_ASYNC_TRANSIENTS").then(|| "0".into())).is_none());
        assert!(refused(|k| (k == "WW_POOL_SLACK_FREE").then(|| "0".into())).is_none());
        assert_eq!(refused(|k| (k == "WW_ASYNC_TRANSIENTS").then(|| "1".into())).unwrap().0, "WW_ASYNC_TRANSIENTS");
        assert_eq!(refused(|k| (k == "WW_POOL_SLACK_FREE").then(|| "1".into())).unwrap().0, "WW_POOL_SLACK_FREE");
    }

    /// A device as the driver sees it: plain allocations (tracked), a slot
    /// mempool with a release threshold (reserved bytes tracked), and
    /// allocations the engine cannot see.
    ///
    /// Mode 2 additions: the monotone halves of the plain count, failed
    /// allocations, frees the driver shows only later (`free_lagged` +
    /// `settle`: the F3 wave-tail pattern) and allocations the driver
    /// sub-allocates for less than the charged 2 MiB granules (`malloc_sub`).
    struct Sim {
        total: usize,
        plain: i64,
        pool_used: usize,
        pool_reserved: usize,
        release_threshold: usize,
        untracked: usize,
        allocated: u64,
        freed: u64,
        failures: u64,
        /// What the driver has actually consumed for plain allocations.
        driver_plain: i64,
        lagged: Vec<usize>,
    }
    impl Sim {
        fn new() -> Self {
            Self {
                total: 96 << 30,
                plain: 0,
                pool_used: 0,
                pool_reserved: 0,
                release_threshold: 256 * MIB,
                untracked: 2 << 30,
                allocated: 0,
                freed: 0,
                failures: 0,
                driver_plain: 0,
                lagged: Vec::new(),
            }
        }
        /// `driver_plain` goes negative when a free returns more than the
        /// driver consumed (`malloc_sub`) or frees run ahead of allocations;
        /// signed arithmetic keeps debug builds from overflowing (release
        /// wrapped to the same value).
        fn real_free(&self) -> usize {
            (self.total as i64 - self.untracked as i64 - self.driver_plain - self.pool_reserved as i64) as usize
        }
        fn sample(&self) -> Sample {
            Sample {
                plain_net: self.plain,
                pool_reserved: self.pool_reserved as u64,
                allocated: self.allocated,
                freed: self.freed,
                failures: self.failures,
                untracked: 0,
            }
        }
        fn malloc(&mut self, b: usize) {
            self.malloc_sub(b, b);
        }
        /// Charged `b`, the driver consumed `actual <= b`.
        fn malloc_sub(&mut self, b: usize, actual: usize) {
            self.plain += b as i64;
            self.allocated += b as u64;
            self.driver_plain += actual as i64;
        }
        fn free(&mut self, b: usize) {
            self.plain -= b as i64;
            self.freed += b as u64;
            self.driver_plain -= b as i64;
        }
        /// The engine's `cudaFree` returned, the driver's free count rises
        /// only at the next `settle`.
        fn free_lagged(&mut self, b: usize) {
            self.plain -= b as i64;
            self.freed += b as u64;
            self.lagged.push(b);
        }
        fn settle(&mut self) {
            for b in self.lagged.drain(..) {
                self.driver_plain -= b as i64;
            }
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

    // ---- `WW_MEMINFO_CACHE=2` -------------------------------------------

    /// The capacity check in mode 2, as `cache_free_bytes` runs it: served
    /// estimates are recorded with the driver's value at that instant.
    fn query2(
        model: &mut Model,
        config: &Config,
        sim: &Sim,
        epoch: Option<u64>,
        low_water: usize,
        served: &mut Vec<(i64, usize, usize)>,
    ) -> usize {
        match model.decide(config, sim.sample(), epoch, low_water) {
            Decision::Estimate(e) => {
                served.push((e as i64, sim.real_free(), sim.untracked));
                e
            }
            Decision::Verify(e) => {
                served.push((e, sim.real_free(), sim.untracked));
                sim.real_free()
            }
            Decision::Real(_) => {
                let real = sim.real_free();
                model.resync(real, sim.sample(), epoch);
                real
            }
        }
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// The never-overestimate property: under every interleaving of the
    /// tracked events (plain allocations charged in granules the driver may
    /// sub-allocate, plain frees the driver may show late, slot-pool growth,
    /// frees into the pool and trims at syncs) and of step boundaries and
    /// anchors, a served estimate never exceeds the driver's free bytes,
    /// except by allocations the engine cannot see; those are bounded by the
    /// untracked bytes added since the anchor, and the next resync reports
    /// them. In strict mode every served estimate is exactly its anchor.
    #[test]
    fn anchored_estimate_never_exceeds_the_driver() {
        for strict in [true, false] {
            for seed in 1..=40u64 {
                let config = Config { every: 6, ..cfg2(strict) };
                let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed * 0x1234_5678_9abc));
                let mut sim = Sim::new();
                for _ in 0..3000 {
                    sim.slot_alloc();
                }
                sim.sync();
                let mut live: Vec<usize> = Vec::new();
                let mut model = Model::default();
                let mut served = Vec::new();
                let mut foreign = seed % 4 == 0; // a quarter of the runs see foreign allocations
                let mut step = 0u64;
                let mut anchor_untracked = sim.untracked;
                for event in 0..4000 {
                    match rng.below(14) {
                        0 | 1 => {
                            let charged = (1 + rng.below(16) as usize) * 2 * MIB;
                            let actual = if rng.below(3) == 0 { charged - (rng.below(2 * MIB as u64) as usize) } else { charged };
                            sim.malloc_sub(charged, actual);
                            live.push(charged);
                        }
                        2 if !live.is_empty() => {
                            let i = rng.below(live.len() as u64) as usize;
                            let b = live.swap_remove(i);
                            if rng.below(2) == 0 { sim.free_lagged(b) } else { sim.free(b) }
                        }
                        3 => sim.settle(),
                        4 => sim.slot_free(),
                        5 => sim.slot_alloc(),
                        6 => sim.sync(),
                        7 if foreign && rng.below(4) == 0 => sim.untracked += (1 + rng.below(8) as usize) * MIB,
                        8 if rng.below(50) == 0 => step += 1,
                        9 if rng.below(200) == 0 => sim.failures += 1,
                        _ => {
                            let before = served.len();
                            let syncs_before = model.synced.map(|s| (s.free, s.sample));
                            let _ = query2(&mut model, &config, &sim, Some(step), 512 * MIB, &mut served);
                            if served.len() == before && model.synced.map(|s| (s.free, s.sample)) != syncs_before {
                                anchor_untracked = sim.untracked;
                            }
                            if served.len() > before {
                                let (estimate, real, untracked) = served[before];
                                let since_anchor = (untracked - anchor_untracked) as i64;
                                assert!(
                                    estimate <= real as i64 + since_anchor,
                                    "seed {seed} strict {strict} event {event}: estimate {estimate} above driver {real} + untracked {since_anchor}"
                                );
                                if strict {
                                    assert_eq!(Some(estimate as usize), model.synced.map(|s| s.free), "strict serves the anchor itself");
                                }
                            }
                        }
                    }
                    if event == 2000 {
                        foreign = false;
                    }
                }
                assert!(served.len() > 20, "seed {seed} strict {strict}: only {} estimates served", served.len());
            }
        }
    }

    /// The F3 failure (benchmarks/reports/f1-f3-peer-ring-meminfo-20261206.md):
    /// a finished session frees ~450 MiB of attention storage, the driver
    /// shows it later, and the expert cache refills the space from the slot
    /// pool in between. Mode 1 credits the free at once and runs ~450 MiB
    /// above the driver; mode 2 never credits it (estimate at or below).
    #[test]
    fn session_free_with_late_driver_visibility_is_not_credited() {
        let session = 450 * MIB;
        let run = |config: &Config| -> i64 {
            let mut sim = Sim::new();
            sim.malloc(session);
            for _ in 0..3000 {
                sim.slot_alloc();
            }
            sim.sync();
            let mut model = Model::default();
            assert_eq!(model.decide(config, sim.sample(), Some(1), 0), Decision::Real(Reason::NoSync));
            model.resync(sim.real_free(), sim.sample(), Some(1));
            sim.free_lagged(session);
            // Mode 1 sees the free; mode 2 sees a tracked change.
            match model.decide(config, sim.sample(), Some(1), 0) {
                Decision::Estimate(e) => e as i64 - sim.real_free() as i64,
                Decision::Real(_) => {
                    let real = sim.real_free();
                    model.resync(real, sim.sample(), Some(1));
                    // The driver catches up; the refill grows the pool.
                    sim.settle();
                    for _ in 0..30 {
                        sim.slot_alloc();
                    }
                    match model.decide(config, sim.sample(), Some(1), 0) {
                        Decision::Estimate(e) => e as i64 - sim.real_free() as i64,
                        Decision::Real(_) => 0,
                        Decision::Verify(_) => unreachable!(),
                    }
                }
                Decision::Verify(_) => unreachable!(),
            }
        };
        let net = Config { drift_bytes: 1 << 40, ..cfg() };
        assert_eq!(run(&net), session as i64, "mode 1 reproduces the F3 overestimate");
        assert!(run(&cfg2(true)) <= 0);
        assert!(run(&Config { drift_bytes: 1 << 40, ..cfg2(false) }) <= 0);
    }

    #[test]
    fn anchored_resync_rules() {
        let config = cfg2(true);
        let mut sim = Sim::new();
        let mut m = Model::default();
        assert_eq!(m.decide(&config, sim.sample(), None, 0), Decision::Real(Reason::OutOfScope));
        assert_eq!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Real(Reason::NoSync));
        assert!(!m.servable(&config, sim.sample(), 5, 0));
        m.resync(sim.real_free(), sim.sample(), Some(5));
        assert!(m.servable(&config, sim.sample(), 5, 0));
        assert!(!m.servable(&config, sim.sample(), 6, 0), "a new step needs a new anchor");
        assert_eq!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Estimate(sim.real_free()));
        // Strict: any tracked movement, a free included, forces the driver.
        let mut moved = sim.sample();
        moved.freed += 2 * MIB as u64;
        moved.plain_net -= 2 * MIB as i64;
        assert!(!m.servable(&config, moved, 5, 0));
        assert_eq!(m.decide(&config, moved, Some(5), 0), Decision::Real(Reason::Moved));
        // Non-strict: the same free is ignored (estimate unchanged, below
        // the driver), an allocation is charged.
        let loose = cfg2(false);
        assert_eq!(m.decide(&loose, moved, Some(5), 0), Decision::Estimate(sim.real_free()));
        let mut grown = sim.sample();
        grown.allocated += 4 * MIB as u64;
        grown.pool_reserved += SLOT as u64;
        assert_eq!(m.decide(&loose, grown, Some(5), 0), Decision::Estimate(sim.real_free() - 4 * MIB - SLOT));
        let mut shrunk = sim.sample();
        shrunk.pool_reserved = shrunk.pool_reserved.saturating_sub(SLOT as u64);
        assert!(matches!(m.decide(&loose, shrunk, Some(5), 0), Decision::Estimate(e) if e <= sim.real_free()));
        let mut drift = sim.sample();
        drift.allocated += 65 << 20;
        assert_eq!(m.decide(&loose, drift, Some(5), 0), Decision::Real(Reason::Drift));
        // A failed allocation drops the anchor.
        sim.failures += 1;
        assert_eq!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Real(Reason::AllocFailure));
        assert_eq!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Real(Reason::NoSync));
        // Periodic and low water.
        m.resync(sim.real_free(), sim.sample(), Some(5));
        for _ in 0..config.every {
            assert!(matches!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Estimate(_)));
        }
        assert!(!m.servable(&config, sim.sample(), 5, 0));
        assert_eq!(m.decide(&config, sim.sample(), Some(5), 0), Decision::Real(Reason::Periodic));
        m.resync(sim.real_free(), sim.sample(), Some(5));
        assert!(!m.servable(&config, sim.sample(), 5, sim.real_free() + 1));
        assert_eq!(m.decide(&config, sim.sample(), Some(5), sim.real_free() + 1), Decision::Real(Reason::LowWater));
        // Verify keeps the anchor and reports the would-be estimate.
        let verify = Config { verify: true, ..config };
        m.resync(sim.real_free(), sim.sample(), Some(5));
        sim.untracked += 3 * MIB;
        assert_eq!(m.decide(&verify, sim.sample(), Some(5), 0), Decision::Verify(sim.real_free() as i64 + 3 * MIB as i64));
        // The resync compares the anchored estimate (mode 2 formula).
        assert_eq!(
            m.resync(sim.real_free(), sim.sample(), Some(5)),
            Some(Comparison { discrepancy: 3 * MIB as i64, in_step: true })
        );
    }

    /// `servable` is exactly "the next `decide` would serve" (no state change).
    #[test]
    fn servable_matches_decide() {
        let mut rng = Rng(77);
        for strict in [true, false] {
            let config = Config { every: 3, ..cfg2(strict) };
            let mut sim = Sim::new();
            let mut m = Model::default();
            for _ in 0..3000 {
                let epoch = rng.below(3);
                match rng.below(6) {
                    0 => sim.malloc(2 * MIB),
                    1 => sim.free(2 * MIB),
                    2 => sim.failures += u64::from(rng.below(20) == 0),
                    3 => {
                        m.resync(sim.real_free(), sim.sample(), Some(epoch));
                    }
                    _ => {}
                }
                let low = if rng.below(10) == 0 { sim.real_free() + 1 } else { 0 };
                let servable = m.servable(&config, sim.sample(), epoch, low);
                let decision = m.decide(&config, sim.sample(), Some(epoch), low);
                assert_eq!(servable, matches!(decision, Decision::Estimate(_)), "{decision:?}");
                if let Decision::Real(_) = decision {
                    m.resync(sim.real_free(), sim.sample(), Some(epoch));
                }
            }
        }
    }

    /// A dense context created at serving time (`note_untracked`, after
    /// `cublasCreate`) drops the anchor in both modes, in the same step and
    /// across a step boundary, and makes it unservable for the pre-query; no
    /// comparison is recorded against the stale anchor.
    #[test]
    fn untracked_library_allocation_drops_the_anchor() {
        for config in [cfg(), cfg2(true), cfg2(false)] {
            for next_epoch in [5, 6] {
                let mut sim = Sim::new();
                let mut m = Model::default();
                m.resync(sim.real_free(), sim.sample(), Some(5));
                assert!(m.servable(&config, sim.sample(), 5, 0) || config.mode == Mode::Net);
                sim.untracked += 64 * MIB; // the cuBLAS default workspace
                let after = Sample { untracked: 1, ..sim.sample() };
                assert!(!m.servable(&config, after, next_epoch, 0));
                assert_eq!(m.decide(&config, after, Some(next_epoch), 0), Decision::Real(Reason::Untracked));
                assert_eq!(m.resync(sim.real_free(), after, Some(next_epoch)), None, "stale anchor compared");
                // The new anchor includes the bytes: the next checks serve again.
                assert!(matches!(m.decide(&config, after, Some(next_epoch), 0), Decision::Estimate(e) if e == sim.real_free()));
            }
        }
        // The process-wide count per device (out-of-range devices ignored).
        let before = untracked(3);
        note_untracked(3);
        note_untracked(-1);
        note_untracked(DEVICES as i32);
        assert_eq!(untracked(3), before + 1);
        assert_eq!(untracked(-1), 0);
    }
}
