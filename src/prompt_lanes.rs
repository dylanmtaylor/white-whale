//! `DS4_PROMPT_LANES=1|2` (docs/prompt-lanes-2026-12-08.md): two sessions'
//! prompt chunks per scheduler step, issued layer by layer on their own CUDA
//! streams ("lanes"), so each GPU fills the time it waits for the other GPU
//! with the other chunk's work (stage 1 of docs/prefill-interleave-2026-12-08.md).
//!
//! `1` (default, also when unset): today's path, untouched: `step_batch` runs
//! one `prefill_step` per prefilling session and nothing here is consulted.
//!
//! `2`: `step_batch` takes the sessions that run a chunk this step (all
//! prefilling sessions under `DS4_PROMPT_ORDER=rr`, the two earliest under
//! `arrival`), pairs the pairable chunks in issue order and runs each pair
//! through layers 0–19 with lane-private resources; layer 20 onwards (the
//! hand-off, the bounded-replay tail, the logits) runs per chunk afterwards,
//! one lane at a time. Chunks that cannot pair run alone (`fallback_one`).
//!
//! This module is the CPU part: configuration, boot refusals, which chunks pair
//! (`group`), the half-layer issue order (`issue_plan`) and the counters. The
//! GPU part is `prompt_lanes_forward.rs`, `runtime_lanes.rs` and
//! `native/lanes.cu`.
use anyhow::{bail, Result};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    OnceLock,
};

/// `DS4_PROMPT_LANES`: unset, empty or `1` = one lane; `2` = two lanes.
pub(crate) fn parse(value: Option<&str>) -> Result<usize> {
    match value.map(str::trim) {
        None | Some("") | Some("1") => Ok(1),
        Some("2") => Ok(2),
        Some(other) => bail!("DS4_PROMPT_LANES must be 1 or 2 (got {other:?})"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// Requested lanes (1 or 2). The engine may still run one lane if the
    /// second could not be created at boot (`stats::boot_fallback`).
    pub lanes: usize,
    /// `DS4_PROMPT_LANES` was set (any value): `/metrics` reports `prompt_lanes`.
    pub reported: bool,
}

static CONFIG: OnceLock<std::result::Result<Config, String>> = OnceLock::new();

/// The process configuration: parsed once, a bad value fails `Model::open`.
pub(crate) fn configured() -> Result<Config> {
    CONFIG
        .get_or_init(|| {
            let raw = match std::env::var("DS4_PROMPT_LANES") {
                Ok(v) => Some(v),
                Err(std::env::VarError::NotPresent) => None,
                Err(e) => return Err(format!("invalid DS4_PROMPT_LANES: {e}")),
            };
            parse(raw.as_deref())
                .map(|lanes| Config {
                    lanes,
                    reported: raw.is_some(),
                })
                .map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Settings the two-lane path has not been audited with (each one adds a
/// per-device singleton or a second issuing thread on the prompt path, or
/// keeps device state that both lanes would write). `DS4_PROMPT_LANES=2`
/// refuses to boot with any of them, like the other refusal tables
/// (`hop.rs`, `upload_stream.rs`, `decode_arena_v2.rs`).
pub(crate) fn refusals(get: impl Fn(&str) -> Option<String>) -> Vec<&'static str> {
    let on = |name: &str, value: &str| get(name).is_some_and(|v| v.trim() == value);
    let mut out = Vec::new();
    for (name, value, why) in [
        ("DS4_HOMES", "2", "DS4_HOMES=2 (per-session prompt homes)"),
        ("DS4_HOMES_THREADS", "1", "DS4_HOMES_THREADS=1 (a second issuing thread)"),
        ("DS4_PIPELINE_PREFILL", "1", "DS4_PIPELINE_PREFILL=1 (same-prompt two-chunk pipeline)"),
        ("DS4_MOE_CUDA_GRAPH", "1", "DS4_MOE_CUDA_GRAPH=1 (captured expert groups)"),
        ("DS4_POOL_TRIM", "1", "DS4_POOL_TRIM=1 (pool trims inside a prompt)"),
        ("DS4_CPU_EXPERTS", "1", "DS4_CPU_EXPERTS=1 (slot promotions on a side stream)"),
        ("DS4_GPU_PROMPT_DESC", "1", "DS4_GPU_PROMPT_DESC=1 (kernels read the shared slot table)"),
        ("DS4_DEFER_FINISH", "1", "DS4_DEFER_FINISH=1 (per-device deferred finish)"),
        ("DS4_PREFETCH", "1", "DS4_PREFETCH=1 (per-device lookahead state)"),
    ] {
        if on(name, value) {
            out.push(why);
        }
    }
    out
}

/// One unit of prompt work in a step: two chunks issued as lanes A and B, or
/// one chunk alone (today's `prefill_step`). Indices are step slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Group {
    Pair(usize, usize),
    Single(usize),
}

/// The order in which the step's prompt chunks are issued: every prefilling
/// slot in slot order (round robin: `mask` is `None`), or the selected slots
/// in arrival order (`arrival`: lane A is the earlier arrival).
pub(crate) fn run_order(prefilling: &[Option<u64>], mask: Option<&[bool]>) -> Vec<usize> {
    let mut run: Vec<usize> = (0..prefilling.len())
        .filter(|&i| prefilling[i].is_some() && mask.is_none_or(|m| m[i]))
        .collect();
    if mask.is_some() {
        run.sort_by_key(|&i| (prefilling[i], i));
    }
    run
}

/// Pair the pairable chunks of `run` in issue order (first with second,
/// third with fourth, ...); every other chunk, and an odd one out, runs
/// alone. Groups come out in issue order of their last member, so a pair
/// never waits for a single that was issued after it.
pub(crate) fn group(run: &[usize], pairable: impl Fn(usize) -> bool) -> Vec<Group> {
    let mut out = Vec::with_capacity(run.len());
    let mut waiting: Option<usize> = None;
    for &slot in run {
        if !pairable(slot) {
            out.push(Group::Single(slot));
        } else if let Some(first) = waiting.take() {
            out.push(Group::Pair(first, slot));
        } else {
            waiting = Some(slot);
        }
    }
    if let Some(last) = waiting {
        out.push(Group::Single(last));
    }
    out
}

/// Which half of a layer a lane issues: the attention half (Engram apply,
/// attention input, attention, expand and FFN input) or the MoE half (router,
/// experts, expand into the next layer's input).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Half {
    Attention,
    Moe,
}

/// The host issue order of a pair over `layers` layers: lane B runs half a
/// layer behind lane A, so whenever the host blocks in one lane's MoE half
/// (router read-back, descriptor counts) the other lane's previous half is
/// already queued on its own streams:
///
/// `A.attn(0), A.moe(0), B.attn(0), A.attn(1), B.moe(0), A.moe(1), B.attn(1), ...`
///
/// i.e. per layer L: `A.attn(L)`, `B.moe(L-1)`, `A.moe(L)`, `B.attn(L)`, and
/// `B.moe(last)` at the end. Entries are `(lane, layer, half)`.
pub(crate) fn issue_plan(layers: usize) -> Vec<(usize, usize, Half)> {
    let mut out = Vec::with_capacity(4 * layers);
    for layer in 0..layers {
        out.push((0, layer, Half::Attention));
        if layer > 0 {
            out.push((1, layer - 1, Half::Moe));
        }
        out.push((0, layer, Half::Moe));
        out.push((1, layer, Half::Attention));
    }
    if layers > 0 {
        out.push((1, layers - 1, Half::Moe));
    }
    out
}

/// `/metrics` `prompt_lanes` (present whenever `DS4_PROMPT_LANES` is set).
pub(crate) mod stats {
    use super::*;

    pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);
    static LANES: AtomicU64 = AtomicU64::new(1);
    static STEPS_TWO: AtomicU64 = AtomicU64::new(0);
    static FALLBACK_ONE: AtomicU64 = AtomicU64::new(0);
    static ADMISSION_REFUSED: AtomicU64 = AtomicU64::new(0);
    static PAIR_FAILURES: AtomicU64 = AtomicU64::new(0);
    static PAIR_MS_SUM: AtomicU64 = AtomicU64::new(0);
    static PAIR_ROWS: AtomicU64 = AtomicU64::new(0);
    static BOOT_FALLBACK: AtomicBool = AtomicBool::new(false);
    static BOOT_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static LANE_B_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    static LANE_B_PEAK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    pub(crate) fn enable(lanes: usize) {
        ENABLED.store(true, Relaxed);
        LANES.store(lanes as u64, Relaxed);
    }
    pub(crate) fn boot(bytes: Option<[usize; 2]>) {
        match bytes {
            Some(b) => {
                for (slot, v) in BOOT_BYTES.iter().zip(b) {
                    slot.store(v as u64, Relaxed);
                }
            }
            None => {
                BOOT_FALLBACK.store(true, Relaxed);
                LANES.store(1, Relaxed);
            }
        }
    }
    /// A pair step ran (two chunks through layers 0–19 as two lanes).
    pub(crate) fn pair(rows: usize, elapsed: std::time::Duration) {
        STEPS_TWO.fetch_add(1, Relaxed);
        PAIR_ROWS.fetch_add(rows as u64, Relaxed);
        PAIR_MS_SUM.fetch_add(elapsed.as_millis() as u64, Relaxed);
    }
    /// A chunk ran alone in a two-lane engine (odd one out, not pairable,
    /// admission refused).
    pub(crate) fn fallback_one() {
        FALLBACK_ONE.fetch_add(1, Relaxed);
    }
    pub(crate) fn admission_refused() {
        ADMISSION_REFUSED.fetch_add(1, Relaxed);
    }
    pub(crate) fn pair_failure() {
        PAIR_FAILURES.fetch_add(1, Relaxed);
    }
    /// Lane B's grow-only buffers after a pair, per runtime device.
    pub(crate) fn lane_b_bytes(bytes: [usize; 2]) {
        for i in 0..2 {
            LANE_B_BYTES[i].store(bytes[i] as u64, Relaxed);
            LANE_B_PEAK[i].fetch_max(bytes[i] as u64, Relaxed);
        }
    }

    #[derive(Clone, Debug, serde::Serialize)]
    pub(crate) struct Stats {
        /// Lanes in use (1 after a boot fallback).
        pub lanes: u64,
        /// The second lane could not be created at boot (one lane serves).
        pub boot_fallback: bool,
        /// Device bytes lane B's boot objects took (cuBLAS handles and
        /// workspaces, TP link events and streams), per runtime device.
        pub boot_bytes: [u64; 2],
        /// Pair steps: two chunks issued as lanes A and B.
        pub prompt_lanes_steps_two: u64,
        /// Chunks that ran alone in a two-lane engine.
        pub prompt_lanes_fallback_one: u64,
        /// Of those, pairs split because lane B's working set could not be reserved.
        pub admission_refused: u64,
        /// Pairs in which a lane failed (its session failed, the other completed).
        pub pair_failures: u64,
        /// Host wall time of the pair steps (both chunks, layers 0–39), ms.
        pub pair_ms_sum: u64,
        /// Rows of the paired chunks.
        pub pair_rows: u64,
        /// Lane B's grow-only buffers now / at most, per runtime device (bytes).
        pub lane_b_bytes: [u64; 2],
        pub lane_b_peak_bytes: [u64; 2],
        /// Native: other-lane waits for shared fills, slot frees retired behind
        /// every stream, cross-lane object uses refused, lane enters refused.
        pub publish_fences: u64,
        pub fenced_slot_frees: u64,
        pub lane_tag_violations: u64,
        pub enter_refusals: u64,
    }

    pub(crate) fn stats() -> Option<Stats> {
        if !ENABLED.load(Relaxed) {
            return None;
        }
        let native = crate::runtime::lanes::native_counters();
        let load2 = |a: &[AtomicU64; 2]| [a[0].load(Relaxed), a[1].load(Relaxed)];
        Some(Stats {
            lanes: LANES.load(Relaxed),
            boot_fallback: BOOT_FALLBACK.load(Relaxed),
            boot_bytes: load2(&BOOT_BYTES),
            prompt_lanes_steps_two: STEPS_TWO.load(Relaxed),
            prompt_lanes_fallback_one: FALLBACK_ONE.load(Relaxed),
            admission_refused: ADMISSION_REFUSED.load(Relaxed),
            pair_failures: PAIR_FAILURES.load(Relaxed),
            pair_ms_sum: PAIR_MS_SUM.load(Relaxed),
            pair_rows: PAIR_ROWS.load(Relaxed),
            lane_b_bytes: load2(&LANE_B_BYTES),
            lane_b_peak_bytes: load2(&LANE_B_PEAK),
            publish_fences: native[2],
            fenced_slot_frees: native[6],
            lane_tag_violations: native[5],
            enter_refusals: native[7],
        })
    }
}

/// Boot line for the configuration (`None`: one lane, nothing printed).
pub(crate) fn boot_line(lanes: usize, bytes: Option<[usize; 2]>) -> Option<String> {
    let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
    match (lanes, bytes) {
        (1, _) => None,
        (_, Some(b)) => Some(format!(
            "prompt lanes: 2 (lane B boot objects: device0 {:.1} MiB, device1 {:.1} MiB; its grow-only prompt buffers are sized by its first chunks and reported in /metrics prompt_lanes.lane_b_bytes)",
            mib(b[0]),
            mib(b[1])
        )),
        (_, None) => Some(
            "prompt lanes: 2 requested, the second lane is unavailable (no stream tracking: needs DS4_FREE_ALL_DEVICES=1); serving with 1 lane"
                .into(),
        ),
    }
}

/// Read an environment variable for `refusals`.
pub(crate) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Refuse to boot with an unaudited setting (see `refusals`).
pub(crate) fn check_refusals() -> Result<()> {
    let refused = refusals(env);
    if !refused.is_empty() {
        bail!(
            "DS4_PROMPT_LANES=2 is not audited with {}",
            refused.join(", ")
        );
    }
    Ok(())
}

/// The lane B working-set reservation of a pair (admission): per device, the
/// bytes lane B still has to grow to match lane A's buffers (which the same
/// chunk shapes sized). Zero when lane B already holds as much.
pub(crate) fn admission_bytes(lane_a: [usize; 2], lane_b: [usize; 2]) -> [usize; 2] {
    [lane_a[0].saturating_sub(lane_b[0]), lane_a[1].saturating_sub(lane_b[1])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::prompt_order::{Order, Scheduler};

    #[test]
    fn parses_strictly() {
        assert_eq!(parse(None).unwrap(), 1);
        assert_eq!(parse(Some("")).unwrap(), 1);
        assert_eq!(parse(Some(" 1 ")).unwrap(), 1);
        assert_eq!(parse(Some("2")).unwrap(), 2);
        for bad in ["0", "3", "two", "1,2", "-1"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn refuses_unaudited_settings_only_when_on() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
        };
        assert!(refusals(env(&[])).is_empty());
        assert!(refusals(env(&[("DS4_HOMES", "1"), ("DS4_POOL_TRIM", "0"), ("DS4_PREFETCH", "0")])).is_empty());
        let all = refusals(env(&[
            ("DS4_HOMES", "2"),
            ("DS4_HOMES_THREADS", "1"),
            ("DS4_PIPELINE_PREFILL", "1"),
            ("DS4_MOE_CUDA_GRAPH", "1"),
            ("DS4_POOL_TRIM", "1"),
            ("DS4_CPU_EXPERTS", "1"),
            ("DS4_GPU_PROMPT_DESC", "1"),
            ("DS4_DEFER_FINISH", "1"),
            ("DS4_PREFETCH", "1"),
        ]));
        assert_eq!(all.len(), 9);
        // The production set refuses nothing.
        let prod = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/benchmarks/harness/production.env")).unwrap();
        let kv: Vec<(String, String)> = prod
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .filter_map(|l| l.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
            .collect();
        let got = refusals(|k| kv.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()));
        assert!(got.is_empty(), "production.env is refused by DS4_PROMPT_LANES=2: {got:?}");
        assert!(kv.iter().any(|(k, v)| k == "DS4_FREE_ALL_DEVICES" && v == "1"), "lanes need stream tracking");
    }

    #[test]
    fn pairs_in_issue_order_with_an_odd_one_out() {
        assert_eq!(group(&[], |_| true), vec![]);
        assert_eq!(group(&[3], |_| true), vec![Group::Single(3)]);
        assert_eq!(group(&[0, 1], |_| true), vec![Group::Pair(0, 1)]);
        assert_eq!(
            group(&[0, 1, 2, 3, 4, 5], |_| true),
            vec![Group::Pair(0, 1), Group::Pair(2, 3), Group::Pair(4, 5)]
        );
        assert_eq!(
            group(&[0, 1, 2, 3, 4], |_| true),
            vec![Group::Pair(0, 1), Group::Pair(2, 3), Group::Single(4)]
        );
    }

    #[test]
    fn unpairable_chunks_run_alone_and_the_rest_still_pair() {
        // 1 is a 32-row tail (not pairable): 0 pairs with 2.
        assert_eq!(
            group(&[0, 1, 2, 3], |s| s != 1),
            vec![Group::Single(1), Group::Pair(0, 2), Group::Single(3)]
        );
        assert_eq!(group(&[0, 1], |_| false), vec![Group::Single(0), Group::Single(1)]);
        // Every slot appears exactly once.
        let run: Vec<usize> = (0..7).collect();
        let groups = group(&run, |s| s % 3 != 0);
        let mut seen: Vec<usize> = groups
            .iter()
            .flat_map(|g| match *g {
                Group::Pair(a, b) => vec![a, b],
                Group::Single(a) => vec![a],
            })
            .collect();
        seen.sort();
        assert_eq!(seen, run);
    }

    #[test]
    fn run_order_is_slot_order_for_rr_and_arrival_order_for_arrival() {
        let prefilling = [Some(5), None, Some(2), Some(9), Some(1)];
        assert_eq!(run_order(&prefilling, None), vec![0, 2, 3, 4]);
        // Arrival with two lanes: the two earliest arrivals (keys 1 and 2), earliest first.
        let mut s = Scheduler::new(Order::Arrival { guard: None });
        let mask = s.select_lanes(&prefilling, 2).unwrap();
        assert_eq!(mask, vec![false, false, true, false, true]);
        assert_eq!(run_order(&prefilling, Some(&mask)), vec![4, 2]);
        // One lane under arrival is exactly today's selection.
        let mut one = Scheduler::new(Order::Arrival { guard: None });
        let mut base = Scheduler::new(Order::Arrival { guard: None });
        assert_eq!(one.select_lanes(&prefilling, 1), base.select(&prefilling));
        // Round robin never masks.
        assert_eq!(Scheduler::new(Order::RoundRobin).select_lanes(&prefilling, 2), None);
        // A single prefilling session under arrival: one lane, one chunk.
        let mut s = Scheduler::new(Order::Arrival { guard: Some(2) });
        let mask = s.select_lanes(&[None, Some(7), None], 2).unwrap();
        assert_eq!(mask, vec![false, true, false]);
    }

    #[test]
    fn issue_plan_skews_lane_b_by_half_a_layer() {
        use Half::*;
        assert_eq!(issue_plan(0), vec![]);
        assert_eq!(
            issue_plan(2),
            vec![(0, 0, Attention), (0, 0, Moe), (1, 0, Attention), (0, 1, Attention), (1, 0, Moe), (0, 1, Moe), (1, 1, Attention), (1, 1, Moe)]
        );
        let layers = 20;
        let plan = issue_plan(layers);
        assert_eq!(plan.len(), 4 * layers);
        for lane in 0..2 {
            // Each lane issues its halves in model order, each exactly once.
            let own: Vec<(usize, Half)> = plan.iter().filter(|e| e.0 == lane).map(|e| (e.1, e.2)).collect();
            let want: Vec<(usize, Half)> = (0..layers).flat_map(|l| [(l, Attention), (l, Moe)]).collect();
            assert_eq!(own, want, "lane {lane}");
        }
        // Before every MoE half (where the host blocks on the router) the
        // other lane has issued at least one half since this lane's last one,
        // except lane A's very first MoE half (lane B has not started) and
        // lane B's very last one (lane A has finished).
        for (i, e) in plan.iter().enumerate() {
            if e.2 != Moe || (e.0 == 0 && e.1 == 0) || (e.0 == 1 && e.1 == layers - 1) {
                continue;
            }
            let prev_own = plan[..i].iter().rposition(|p| p.0 == e.0).unwrap();
            assert!(plan[prev_own + 1..i].iter().any(|p| p.0 != e.0), "{e:?} has nothing of the other lane queued");
        }
    }

    #[test]
    fn admission_reserves_only_what_lane_b_lacks() {
        assert_eq!(admission_bytes([5 << 30, 4 << 30], [0, 0]), [5 << 30, 4 << 30]);
        assert_eq!(admission_bytes([5 << 30, 4 << 30], [6 << 30, 1 << 30]), [0, 3 << 30]);
    }

    #[test]
    fn boot_lines() {
        assert_eq!(boot_line(1, None), None);
        let line = boot_line(2, Some([200 << 20, 150 << 20])).unwrap();
        assert!(line.contains("device0 200.0 MiB") && line.contains("device1 150.0 MiB"), "{line}");
        assert!(boot_line(2, None).unwrap().contains("serving with 1 lane"));
    }

    /// A mocked engine step loop with the real selection and grouping:
    /// sessions are (arrival, prompt chunks, output tokens); a step selects
    /// with `select_lanes`, orders with `run_order`, groups with `group`, runs
    /// every chunk of the step (a pair counts its two chunks together), then
    /// decodes every session whose prompt is done. Per-session outputs are a
    /// hash chain over the session's own chunks and tokens, so they must not
    /// depend on lanes, order or pairing; the pair/single counts are checked.
    fn simulate(order: Order, lanes: usize, sessions: &[(u64, usize, usize)], pairable_tail: bool) -> (Vec<u64>, usize, usize, Vec<usize>) {
        let mut sched = Scheduler::new(order);
        let mut left: Vec<usize> = sessions.iter().map(|s| s.1).collect();
        let mut out: Vec<usize> = vec![0; sessions.len()];
        let mut state: Vec<u64> = sessions.iter().map(|s| s.0.wrapping_mul(0x9e37_79b9)).collect();
        let mut first_token = vec![usize::MAX; sessions.len()];
        let (mut pairs, mut singles, mut step) = (0, 0, 0);
        while out.iter().zip(sessions).any(|(o, s)| *o < s.2) {
            step += 1;
            assert!(step < 10_000);
            let prefilling: Vec<Option<u64>> =
                (0..sessions.len()).map(|i| (left[i] > 0).then_some(sessions[i].0)).collect();
            let mask = if lanes == 2 { sched.select_lanes(&prefilling, 2) } else { sched.select(&prefilling) };
            let run = run_order(&prefilling, mask.as_deref());
            // A session's last chunk is a short tail: pairable only if asked.
            let pairable = |i: usize| pairable_tail || left[i] > 1;
            let groups = if lanes == 2 { group(&run, pairable) } else { run.iter().map(|&i| Group::Single(i)).collect() };
            let chunk = |i: usize, state: &mut Vec<u64>, left: &mut Vec<usize>| {
                state[i] = state[i].rotate_left(7) ^ (left[i] as u64 + 1);
                left[i] -= 1;
            };
            let decoding: Vec<usize> = (0..sessions.len()).filter(|&i| left[i] == 0 && out[i] < sessions[i].2).collect();
            for g in groups {
                match g {
                    Group::Pair(a, b) => {
                        assert_ne!(a, b);
                        pairs += 1;
                        chunk(a, &mut state, &mut left);
                        chunk(b, &mut state, &mut left);
                    }
                    Group::Single(a) => {
                        singles += 1;
                        chunk(a, &mut state, &mut left);
                    }
                }
            }
            // Sessions whose prompt finished in this step emit their first
            // token at its end; earlier finished ones decode one token.
            for i in 0..sessions.len() {
                if left[i] == 0 && out[i] < sessions[i].2 && (decoding.contains(&i) || first_token[i] == usize::MAX) {
                    if first_token[i] == usize::MAX {
                        first_token[i] = step;
                    }
                    state[i] = state[i].rotate_left(3) ^ out[i] as u64;
                    out[i] += 1;
                }
            }
        }
        (state, pairs, singles, first_token)
    }

    #[test]
    fn lane_scheduling_keeps_every_output_and_pairs_as_expected() {
        // Six 34-chunk prompts (33 full + one short tail each).
        let six: Vec<(u64, usize, usize)> = (0..6).map(|i| (i as u64, 34, 4)).collect();
        let (base, p0, s0, ft0) = simulate(Order::RoundRobin, 1, &six, false);
        assert_eq!((p0, s0), (0, 204));
        assert!(ft0.iter().all(|&s| s == 34), "round robin: every first token at step 34");
        // rr + 2 lanes: three pairs per step for the 33 full chunks, the six
        // tails alone (not pairable): 99 pairs, 6 singles, same outputs.
        let (two, p, s, ft) = simulate(Order::RoundRobin, 2, &six, false);
        assert_eq!(two, base);
        assert_eq!((p, s), (99, 6));
        assert_eq!(ft, ft0, "pairs do not change which step a session finishes in");
        // Pairable tails: every step is three pairs.
        let (two, p, s, _) = simulate(Order::RoundRobin, 2, &six, true);
        assert_eq!(two, base);
        assert_eq!((p, s), (102, 0));
        // Odd count: five sessions, two pairs and one single per step.
        let five: Vec<(u64, usize, usize)> = (0..5).map(|i| (i as u64, 10, 2)).collect();
        let (b5, _, _, _) = simulate(Order::RoundRobin, 1, &five, true);
        let (t5, p, s, _) = simulate(Order::RoundRobin, 2, &five, true);
        assert_eq!(t5, b5);
        assert_eq!((p, s), (20, 10));
    }

    #[test]
    fn a_session_finishing_mid_pair_hands_its_lane_to_the_next() {
        // A short prompt (3 chunks) next to two long ones (8 chunks): after the
        // short one finishes in its pair, the third session takes its lane.
        let mixed = [(0u64, 3usize, 2usize), (1, 8, 2), (2, 8, 2)];
        let (base, _, _, ft_base) = simulate(Order::RoundRobin, 1, &mixed, true);
        let (two, pairs, singles, ft) = simulate(Order::RoundRobin, 2, &mixed, true);
        assert_eq!(two, base);
        // Steps 1-3: pair (0,1) + single 2; steps 4-8: pair (1,2).
        assert_eq!((pairs, singles), (3 + 5, 3));
        assert_eq!(ft, ft_base);
    }

    #[test]
    fn arrival_with_two_lanes_runs_the_two_earliest() {
        let six: Vec<(u64, usize, usize)> = (0..6).map(|i| (10 - i as u64, 6, 3)).collect();
        let (base, _, _, ft1) = simulate(Order::Arrival { guard: None }, 1, &six, true);
        let (two, pairs, singles, ft2) = simulate(Order::Arrival { guard: None }, 2, &six, true);
        assert_eq!(two, base, "outputs do not depend on lanes under arrival");
        assert_eq!((pairs, singles), (18, 0));
        // One lane: FIFO, one prompt every 6 steps (arrival keys 10..5: the
        // last-listed session arrived first). Two lanes: two prompts every 6 steps.
        let mut one = ft1.clone();
        one.sort();
        assert_eq!(one, vec![6, 12, 18, 24, 30, 36]);
        let mut two_lanes = ft2.clone();
        two_lanes.sort();
        assert_eq!(two_lanes, vec![6, 6, 12, 12, 18, 18]);
        // The two earliest arrivals (keys 5 and 6 = sessions 5 and 4) finish first.
        assert_eq!((ft2[5], ft2[4]), (6, 6));
        // A guard does not change two-lane arrival (both earliest always run).
        let (guarded, _, _, ftg) = simulate(Order::Arrival { guard: Some(1) }, 2, &six, true);
        assert_eq!(guarded, base);
        assert_eq!(ftg, ft2);
    }
}
