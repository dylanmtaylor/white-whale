//! Decode expert balance: replicated hot experts placed per pass
//! (docs/notes/expert-balance-2026-12-12.md).
//!
//! The pinned hot set is partitioned between the two GPUs by expert parity
//! (`on_primary`): every hot expert lives on exactly one device, so a decode
//! pass's experts split between the devices by the routing of that step, and
//! the slower half binds (session O: the two chains end 49 us apart on
//! average, 1.9 ms per 17 ms step; 79 % of the job-count spread is per step,
//! 21 % per layer).
//!
//! `WW_BALANCE_PLAN=<file>` (boot-only: the replicas are loaded and pinned
//! in VRAM at boot, beside the hot set) names a few hot experts per layer
//! that are kept on **both** devices. With `WW_EXPERT_BALANCE=1` (runtime) a
//! waiting decode pass puts each replicated expert present in its routes on
//! the device with fewer jobs ([`assign`]); every other expert keeps its
//! parity device. Prompts keep the parity rule and never read a replica.
//!
//! Exactness: placement only. Each routed row's output is written to its
//! rank slot (token * K + rank) on the primary, directly or through the peer
//! collect, and the finish adds the K slots in rank order from 0, whichever
//! device computed a slot. A row's own arithmetic (same weights bytes, same
//! staged fp32 input, same kernels and split count) does not depend on the
//! device or on the other jobs of the pass. The decode combine never
//! pre-reduces the peer's rows (`WW_PEER_REDUCE` applies to prompt batches of
//! 128 rows and more), so moving a job cannot regroup a sum.

use anyhow::{bail, ensure, Context, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Backbone MoE layers with routed experts.
pub(crate) const LAYERS: usize = 40;
const E: usize = super::EXPERTS;
/// 32-bit words of a per-layer expert bitmap.
pub(crate) const WORDS: usize = E / 32;

/// A per-layer expert bitmap.
pub(crate) type Bits = [u32; WORDS];

pub(crate) fn bit(bits: &Bits, expert: usize) -> bool {
    expert < E && (bits[expert / 32] >> (expert % 32)) & 1 == 1
}

fn set_bit(bits: &mut Bits, expert: usize, on: bool) {
    if on {
        bits[expert / 32] |= 1 << (expert % 32);
    } else {
        bits[expert / 32] &= !(1 << (expert % 32));
    }
}

/// A balance plan: the replicated experts per backbone layer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Plan {
    replicated: Vec<Bits>,
    total: usize,
}

impl Plan {
    /// `{"replicate": {"<layer>": [expert ids]}, ...}` (other top-level keys,
    /// e.g. `source`, are ignored). Layers 0..40, experts 0..384, no
    /// duplicates, at least one expert.
    pub(crate) fn parse(text: &str) -> Result<Plan> {
        let value: serde_json::Value = serde_json::from_str(text).context("balance plan: not JSON")?;
        let map = value
            .get("replicate")
            .and_then(|v| v.as_object())
            .context("balance plan: missing \"replicate\" object")?;
        let mut replicated = vec![[0u32; WORDS]; LAYERS];
        let mut total = 0usize;
        for (key, ids) in map {
            let layer: usize = key
                .parse()
                .with_context(|| format!("balance plan: layer key {key:?} is not an integer"))?;
            ensure!(layer < LAYERS, "balance plan: layer {layer} out of range 0..{LAYERS}");
            let ids = ids
                .as_array()
                .with_context(|| format!("balance plan: layer {layer}: expert list is not an array"))?;
            for id in ids {
                let Some(e) = id.as_u64() else {
                    bail!("balance plan: layer {layer}: expert {id} is not a non-negative integer");
                };
                let e = e as usize;
                ensure!(e < E, "balance plan: layer {layer}: expert {e} out of range 0..{E}");
                ensure!(!bit(&replicated[layer], e), "balance plan: layer {layer}: expert {e} listed twice");
                set_bit(&mut replicated[layer], e, true);
                total += 1;
            }
        }
        ensure!(total > 0, "balance plan: replicates no expert");
        Ok(Plan { replicated, total })
    }

    pub(crate) fn contains(&self, layer: usize, expert: usize) -> bool {
        layer < LAYERS && bit(&self.replicated[layer], expert)
    }

    pub(crate) fn experts(&self, layer: usize) -> impl Iterator<Item = usize> + '_ {
        (0..E).filter(move |&e| self.contains(layer, e))
    }

    pub(crate) fn len(&self) -> usize {
        self.total
    }
}

static PLAN: std::sync::OnceLock<Option<Plan>> = std::sync::OnceLock::new();

/// The boot plan (`WW_BALANCE_PLAN`), once [`load`] ran; `None` without one.
pub(crate) fn plan() -> Option<&'static Plan> {
    PLAN.get().and_then(Option::as_ref)
}

/// `WW_BALANCE_PLAN`: read and parse the plan at boot (`load_hot_set`). Unset
/// or empty = no plan. A plan that does not parse fails the boot.
pub(crate) fn load() -> Result<Option<&'static Plan>> {
    let path = crate::env::var("WW_BALANCE_PLAN").ok().filter(|p| !p.is_empty());
    let parsed = match path {
        None => None,
        Some(path) => {
            let text = std::fs::read_to_string(&path).with_context(|| format!("reading WW_BALANCE_PLAN {path}"))?;
            Some(Plan::parse(&text).with_context(|| format!("WW_BALANCE_PLAN {path}"))?)
        }
    };
    Ok(PLAN.get_or_init(|| parsed).as_ref())
}

/// `WW_EXPERT_BALANCE` (runtime, default off): place the plan's replicated
/// experts per waiting decode pass. Inert without a plan.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::EXPERT_BALANCE.flag() {
        return on;
    }
    *ON.get_or_init(|| crate::env::var("WW_EXPERT_BALANCE").as_deref() == Ok("1"))
}

/// Default [`bias`]: the peer's chain starts ~11 us (about one job) after
/// the primary's (session O), so the primary may carry one job more.
pub(crate) const BIAS_DEFAULT: i64 = 1;
const BIAS_LIMIT: i64 = 8;

/// `WW_EXPERT_BALANCE_BIAS` value check: an integer in -8..=8.
pub(crate) fn valid_bias(v: &str) -> bool {
    let digits = v.strip_prefix('-').unwrap_or(v);
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && v.parse::<i64>().is_ok_and(|b| (-BIAS_LIMIT..=BIAS_LIMIT).contains(&b))
}

/// The runtime cell code of a bias value (`None` or invalid = the default).
pub(crate) fn encode_bias(v: Option<&str>) -> u64 {
    let b = v
        .filter(|s| valid_bias(s))
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(BIAS_DEFAULT);
    (b + BIAS_LIMIT) as u64
}

fn decode_bias(code: u64) -> i64 {
    code as i64 - BIAS_LIMIT
}

/// `WW_EXPERT_BALANCE_BIAS` (runtime, default 1): jobs the primary may carry
/// above the peer.
pub(crate) fn bias() -> i64 {
    static BIAS: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    if let Some(code) = crate::runtime_flags::EXPERT_BALANCE_BIAS.get() {
        return decode_bias(code);
    }
    *BIAS.get_or_init(|| decode_bias(encode_bias(crate::env::var("WW_EXPERT_BALANCE_BIAS").ok().as_deref())))
}

/// `WW_EXPERT_BALANCE_TIMING` (runtime, default off): CUDA timing events
/// around each device's expert chain and the primary's collect wait
/// (`expert_ms_dev*`, `hop_wait_ms`). Six event records per layer pass.
pub(crate) fn timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::EXPERT_BALANCE_TIMING.flag() {
        return on;
    }
    *ON.get_or_init(|| crate::env::var("WW_EXPERT_BALANCE_TIMING").as_deref() == Ok("1"))
}

/// One distinct expert of a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Item {
    pub(crate) expert: usize,
    /// Jobs the builder emits for it (ceil(routes / 16)).
    pub(crate) jobs: usize,
    /// Its parity device is the primary.
    pub(crate) primary: bool,
    /// Replicated: resident on both devices.
    pub(crate) movable: bool,
}

/// The placement rule. Fixed experts keep their parity device; the movable
/// ones, most jobs first and then in ascending expert order, go one by one to
/// the primary while its jobs minus `bias` do not exceed the peer's, else to
/// the peer. Returns, per item (input order), whether it runs on the primary.
/// Deterministic in the set of items (not their order); for unit jobs (every
/// decode expert with at most 16 rows) the final `primary - peer` is the
/// achievable value closest to `bias`, with two-job experts within one job.
pub(crate) fn assign(items: &[Item], bias: i64) -> Vec<bool> {
    let mut on_primary: Vec<bool> = items.iter().map(|i| i.primary).collect();
    let (mut p, mut q) = (0i64, 0i64);
    for i in items.iter().filter(|i| !i.movable) {
        if i.primary {
            p += i.jobs as i64;
        } else {
            q += i.jobs as i64;
        }
    }
    let mut movable: Vec<usize> = (0..items.len()).filter(|&k| items[k].movable).collect();
    movable.sort_by_key(|&k| (std::cmp::Reverse(items[k].jobs), items[k].expert));
    for k in movable {
        let jobs = items[k].jobs as i64;
        let primary = p - bias <= q;
        on_primary[k] = primary;
        if primary {
            p += jobs;
        } else {
            q += jobs;
        }
    }
    on_primary
}

/// One pass's placement: per expert of `items`, whether it runs on the
/// primary, plus the movable and moved job counts.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Pass {
    pub(crate) primary: Bits,
    pub(crate) movable_jobs: usize,
    pub(crate) moved_jobs: usize,
}

pub(crate) fn place(items: &[Item], bias: i64) -> Pass {
    let on = assign(items, bias);
    let mut pass = Pass::default();
    for (item, &primary) in items.iter().zip(&on) {
        set_bit(&mut pass.primary, item.expert, primary);
        if item.movable {
            pass.movable_jobs += item.jobs;
            if primary != item.primary {
                pass.moved_jobs += item.jobs;
            }
        }
    }
    pass
}

/// The builders' side mask (`ds_moe_side_mask_arm`): bit e set = expert e
/// is built by the parity-0 builder (the side that keeps `on_primary`
/// experts when roles are not swapped). Experts outside the pass keep
/// `side0` (the parity rule); a pass expert is on side 0 when it runs on the
/// primary and roles are not swapped, or runs on the peer and they are.
pub(crate) fn side_mask(pass: &Pass, items: &[Item], swapped: bool, side0: impl Fn(usize) -> bool) -> Bits {
    let mut bits = [0u32; WORDS];
    for e in 0..E {
        set_bit(&mut bits, e, side0(e));
    }
    for item in items {
        set_bit(&mut bits, item.expert, bit(&pass.primary, item.expert) != swapped);
    }
    bits
}

// ---- Counters (`/metrics` `decode_moe`) --------------------------------

static PASSES: AtomicU64 = AtomicU64::new(0);
static MOVABLE_JOBS: AtomicU64 = AtomicU64::new(0);
static MOVED_JOBS: AtomicU64 = AtomicU64::new(0);
static JOBS_DEV: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static EXPERT_NS_DEV: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
static HOP_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static TIMED_SPANS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn record_pass(pass: &Pass) {
    PASSES.fetch_add(1, Relaxed);
    MOVABLE_JOBS.fetch_add(pass.movable_jobs as u64, Relaxed);
    MOVED_JOBS.fetch_add(pass.moved_jobs as u64, Relaxed);
}

/// Jobs one expert-parallel waiting pass ran on device index 0 / 1 (the
/// runtime's device pair order).
pub(crate) fn record_jobs(index: usize, jobs: usize) {
    if index < 2 {
        JOBS_DEV[index].fetch_add(jobs as u64, Relaxed);
    }
}

/// Harvested timing spans: kind 0 = an expert chain on device index 0 / 1,
/// kind 1 = the primary's collect wait.
pub(crate) fn record_span(index: usize, kind: i32, ms: f64) {
    let ns = (ms.max(0.0) * 1e6) as u64;
    TIMED_SPANS.fetch_add(1, Relaxed);
    match kind {
        0 if index < 2 => {
            EXPERT_NS_DEV[index].fetch_add(ns, Relaxed);
        }
        1 => {
            HOP_WAIT_NS.fetch_add(ns, Relaxed);
        }
        _ => {}
    }
}

/// `/metrics` `decode_moe` (flattened): cumulative since boot.
#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// `WW_EXPERT_BALANCE` now.
    pub(crate) expert_balance: bool,
    /// Experts the boot plan replicates (0 = no plan).
    pub(crate) expert_balance_replicated: u64,
    /// Waiting decode passes placed by the rule, the jobs of replicated
    /// experts present in them, and those run off their parity device.
    pub(crate) expert_balance_passes: u64,
    pub(crate) expert_balance_movable_jobs: u64,
    pub(crate) expert_balance_moved_jobs: u64,
    /// Expert jobs per device (pair index) over expert-parallel waiting
    /// passes, counted with `WW_EXPERT_BALANCE=1` or `WW_STEP_TIMING=1`.
    pub(crate) expert_jobs_dev0: u64,
    pub(crate) expert_jobs_dev1: u64,
    /// GPU ms, only with `WW_EXPERT_BALANCE_TIMING=1`: each device's expert
    /// chain, and the primary's wait from its chain's end to the landed
    /// peer collect.
    pub(crate) expert_ms_dev0: f64,
    pub(crate) expert_ms_dev1: f64,
    pub(crate) hop_wait_ms: f64,
    pub(crate) expert_timing_spans: u64,
}

pub(crate) fn stats() -> Stats {
    Stats {
        expert_balance: enabled(),
        expert_balance_replicated: plan().map_or(0, |p| p.len() as u64),
        expert_balance_passes: PASSES.load(Relaxed),
        expert_balance_movable_jobs: MOVABLE_JOBS.load(Relaxed),
        expert_balance_moved_jobs: MOVED_JOBS.load(Relaxed),
        expert_jobs_dev0: JOBS_DEV[0].load(Relaxed),
        expert_jobs_dev1: JOBS_DEV[1].load(Relaxed),
        expert_ms_dev0: EXPERT_NS_DEV[0].load(Relaxed) as f64 / 1e6,
        expert_ms_dev1: EXPERT_NS_DEV[1].load(Relaxed) as f64 / 1e6,
        hop_wait_ms: HOP_WAIT_NS.load(Relaxed) as f64 / 1e6,
        expert_timing_spans: TIMED_SPANS.load(Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    #[test]
    fn plan_parses_layers_and_experts() -> Result<()> {
        let plan = Plan::parse(r#"{"source": "x", "replicate": {"0": [4, 2], "39": [383], "7": []}}"#)?;
        assert_eq!(plan.len(), 3);
        assert!(plan.contains(0, 2) && plan.contains(0, 4) && plan.contains(39, 383));
        assert!(!plan.contains(0, 3) && !plan.contains(7, 0) && !plan.contains(40, 2));
        assert_eq!(plan.experts(0).collect::<Vec<_>>(), vec![2, 4]);
        Ok(())
    }

    #[test]
    fn plan_rejects_bad_files() {
        for (text, want) in [
            ("not json", "not JSON"),
            (r#"{"cold": {}}"#, "missing \"replicate\""),
            (r#"{"replicate": []}"#, "missing \"replicate\""),
            (r#"{"replicate": {"x": [1]}}"#, "not an integer"),
            (r#"{"replicate": {"40": [1]}}"#, "out of range"),
            (r#"{"replicate": {"3": [384]}}"#, "out of range"),
            (r#"{"replicate": {"3": [-1]}}"#, "non-negative integer"),
            (r#"{"replicate": {"3": [1.5]}}"#, "non-negative integer"),
            (r#"{"replicate": {"3": 5}}"#, "not an array"),
            (r#"{"replicate": {"3": [5, 5]}}"#, "listed twice"),
            (r#"{"replicate": {"3": []}}"#, "replicates no expert"),
        ] {
            let err = format!("{:#}", Plan::parse(text).unwrap_err());
            assert!(err.contains(want), "{text}: {err}");
        }
    }

    #[test]
    fn bias_values_round_trip() {
        assert_eq!(decode_bias(encode_bias(None)), BIAS_DEFAULT);
        for b in -8..=8 {
            assert!(valid_bias(&b.to_string()));
            assert_eq!(decode_bias(encode_bias(Some(&b.to_string()))), b);
        }
        for bad in ["9", "-9", "x", "1.5", "", " 1", "+1", "-"] {
            assert!(!valid_bias(bad), "{bad}");
            assert_eq!(decode_bias(encode_bias(Some(bad))), BIAS_DEFAULT);
        }
    }

    #[test]
    fn fixed_experts_keep_their_device() {
        let items: Vec<Item> = (0..10)
            .map(|e| Item { expert: e * 3, jobs: 1 + e % 2, primary: e % 3 == 0, movable: false })
            .collect();
        let on = assign(&items, 1);
        assert_eq!(on, items.iter().map(|i| i.primary).collect::<Vec<_>>());
        let pass = place(&items, 1);
        assert_eq!((pass.movable_jobs, pass.moved_jobs), (0, 0));
    }

    /// Synthetic passes at the session O shape (7-8 jobs per device, sd 3.7)
    /// with a share of replicated experts: the rule reaches the best
    /// achievable `primary - peer` (closest to the bias), never moves a fixed
    /// expert, does not depend on the input order, and cuts the mean
    /// imbalance.
    #[test]
    fn rule_balances_synthetic_loads() {
        let mut next = xorshift(0x9e37_79b9_7f4a_7c15);
        let (mut before, mut after, mut passes) = (0i64, 0i64, 0i64);
        for _ in 0..5_000 {
            let n = 4 + (next() % 24) as usize;
            let mut experts: Vec<usize> = (0..E).collect();
            for i in 0..n {
                let j = i + (next() % (E - i) as u64) as usize;
                experts.swap(i, j);
            }
            let bias = (next() % 3) as i64 - 1;
            let items: Vec<Item> = experts[..n]
                .iter()
                .map(|&e| Item {
                    expert: e,
                    jobs: if next() % 20 == 0 { 2 } else { 1 },
                    primary: e % 2 == 0,
                    movable: next() % 4 == 0,
                })
                .collect();
            let on = assign(&items, bias);
            let load = |on: &[bool]| -> i64 {
                items.iter().zip(on).map(|(i, &p)| if p { i.jobs as i64 } else { -(i.jobs as i64) }).sum()
            };
            let d = load(&on);
            for (i, &p) in items.iter().zip(&on) {
                if !i.movable {
                    assert_eq!(p, i.primary);
                }
            }
            // Best achievable over every placement of the movable experts.
            let movable: Vec<usize> = (0..n).filter(|&k| items[k].movable).collect();
            if movable.len() <= 12 {
                let mut best = i64::MAX;
                for mask in 0u32..(1 << movable.len()) {
                    let mut o: Vec<bool> = items.iter().map(|i| i.primary).collect();
                    for (b, &k) in movable.iter().enumerate() {
                        o[k] = mask >> b & 1 == 1;
                    }
                    best = best.min((load(&o) - bias).abs());
                }
                // Unit jobs: optimal; a two-job expert can leave one job.
                let unit = items.iter().all(|i| i.jobs == 1);
                assert!((d - bias).abs() <= best + i64::from(!unit), "d {d} bias {bias} best {best}");
            }
            // Order independence.
            let mut shuffled: Vec<(usize, Item)> = items.iter().copied().enumerate().collect();
            shuffled.reverse();
            let on2 = assign(&shuffled.iter().map(|x| x.1).collect::<Vec<_>>(), bias);
            for ((k, _), p) in shuffled.iter().zip(on2) {
                assert_eq!(p, on[*k]);
            }
            before += (load(&items.iter().map(|i| i.primary).collect::<Vec<_>>()) - bias).abs();
            after += (d - bias).abs();
            passes += 1;
        }
        // A quarter of the experts movable removes most of the spread.
        assert!(after * 3 < before, "mean |d - bias| {} -> {}", before as f64 / passes as f64, after as f64 / passes as f64);
    }

    #[test]
    fn side_mask_follows_roles() {
        let items = [
            Item { expert: 4, jobs: 1, primary: true, movable: true },
            Item { expert: 9, jobs: 1, primary: false, movable: false },
            Item { expert: 6, jobs: 1, primary: true, movable: true },
        ];
        // Force expert 4 to the peer, keep 6 on the primary.
        let mut pass = Pass::default();
        set_bit(&mut pass.primary, 6, true);
        let even = |e: usize| e % 2 == 0;
        for swapped in [false, true] {
            let bits = side_mask(&pass, &items, swapped, even);
            for e in 0..E {
                let want = match e {
                    4 => swapped,  // on the peer: side 0 only when roles are swapped
                    6 => !swapped, // on the primary
                    9 => swapped,
                    _ => even(e),
                };
                assert_eq!(bit(&bits, e), want, "expert {e} swapped {swapped}");
            }
        }
    }
}
