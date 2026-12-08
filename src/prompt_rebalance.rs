//! Prompt-path owner-work rebalance (docs/prompt-owner-rebalance-2026-12-08.md).
//! Three boot-only, default-off flags; with a flag unset every call site takes
//! its previous path unchanged (same calls, same arguments).
//!
//! - `DS4_PROMPT_PEER_WORK=1`: on prompt chunks the hyper-connection
//!   projection and mix update of every fused residual boundary run on the
//!   owner's side stream (`residual::expand_prepare_to`), so the next
//!   branch's input, the router and the x push to the peer no longer queue
//!   behind them. The shared expert and the residual stay on the owner
//!   (rejected with numbers in the doc).
//! - `DS4_PREFIX_STORE_ASYNC=1`: prefix-checkpoint stores copy the KV state
//!   to pinned memory on a per-device store stream (`prefix_store`;
//!   deliberately not registered with the allocator's stream tracking: it
//!   reads only session-owned attention buffers, freed by `cudaFree`),
//!   assemble it off the engine thread and publish the entry when the bytes
//!   landed.
//! - `DS4_ENGRAM_RETURN_SLICED=1`: the Engram `wkv` tensor-parallel return
//!   (layers 1 and 14) is copied back in token slices and the owner's
//!   interleave and Engram apply run per landed slice. The GEMMs are not
//!   sliced.
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::OnceLock;

fn parse_enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Test overrides: 0 = environment, 1 = forced off, 2 = forced on.
static FORCED: [AtomicU8; 3] = [AtomicU8::new(0), AtomicU8::new(0), AtomicU8::new(0)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flag {
    PeerWork = 0,
    StoreAsync = 1,
    EngramSliced = 2,
}

impl Flag {
    pub(crate) const ALL: [Flag; 3] = [Flag::PeerWork, Flag::StoreAsync, Flag::EngramSliced];
    pub(crate) fn env(self) -> &'static str {
        match self {
            Flag::PeerWork => "DS4_PROMPT_PEER_WORK",
            Flag::StoreAsync => "DS4_PREFIX_STORE_ASYNC",
            Flag::EngramSliced => "DS4_ENGRAM_RETURN_SLICED",
        }
    }
}

/// Tests only (A/B/A identity, CPU dispatch tests): `Some(on)` overrides the
/// environment for `flag`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn force(flag: Flag, value: Option<bool>) {
    FORCED[flag as usize].store(value.map_or(0, |on| 1 + u8::from(on)), Relaxed);
}

pub(crate) fn enabled(flag: Flag) -> bool {
    match FORCED[flag as usize].load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: [OnceLock<bool>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    *ON[flag as usize].get_or_init(|| {
        let on = parse_enabled(std::env::var(flag.env()).ok().as_deref());
        if on {
            eprintln!("prompt rebalance: {}=1", flag.env());
        }
        on
    })
}

pub(crate) fn peer_work() -> bool {
    enabled(Flag::PeerWork)
}
pub(crate) fn store_async() -> bool {
    enabled(Flag::StoreAsync)
}
pub(crate) fn engram_sliced() -> bool {
    enabled(Flag::EngramSliced)
}

// ---- item 1: where the hyper-connection tail of a fused boundary runs ----

/// Where the projection + mix update of a fused residual boundary run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HcTail {
    /// Legacy stream, between the fused kernel and the next branch.
    Legacy,
    /// The device's side stream (`DS4_HC_SIDE_STREAM=1`, decode boundaries).
    DecodeSide,
    /// The device's side stream on a prompt chunk (`DS4_PROMPT_PEER_WORK=1`).
    PromptSide,
}

/// The dispatch rule (pure, CPU-tested). `decode_side`: `DS4_HC_SIDE_STREAM=1`;
/// `prompt_side`: `DS4_PROMPT_PEER_WORK=1`. Decode boundaries keep the c1
/// rule (FP32 streams, no decode graph, not recording or warming a segment).
/// Prompt boundaries never record a graph and never adopt `h`/`mix` into the
/// graph arena, so the graph mode does not matter there; recording or a
/// segment warm-up still refuse (a prompt never runs inside one).
pub(crate) fn hc_tail(
    decode_side: bool,
    prompt_side: bool,
    target_prefill: bool,
    b16: bool,
    graph_mode: u8,
    capturing: bool,
    graph_cursor: bool,
) -> HcTail {
    if capturing || graph_cursor {
        return HcTail::Legacy;
    }
    if target_prefill {
        return if prompt_side { HcTail::PromptSide } else { HcTail::Legacy };
    }
    if decode_side && !b16 && graph_mode == 0 {
        HcTail::DecodeSide
    } else {
        HcTail::Legacy
    }
}

// ---- item 3: token slices of the Engram return ----

pub(crate) const DEFAULT_ENGRAM_SLICES: usize = 4;
/// `Link` has eight slice events per direction (`pd`, `od`).
pub(crate) const MAX_ENGRAM_SLICES: usize = 8;

fn parse_slices(value: Option<&str>) -> usize {
    match value.map(str::trim).and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if (1..=MAX_ENGRAM_SLICES).contains(&n) => n,
        _ => DEFAULT_ENGRAM_SLICES,
    }
}

/// `DS4_ENGRAM_RETURN_SLICES` (1–8, default 4).
pub(crate) fn engram_slices() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| parse_slices(std::env::var("DS4_ENGRAM_RETURN_SLICES").ok().as_deref()))
}

/// Token boundaries of the return slices: `n` = `slices` clamped to [1, 8]
/// and to `tokens`; slice `i` = `[tokens * i / n, tokens * (i + 1) / n)`.
/// `bounds[0] = 0`, `bounds[n] = tokens`, strictly increasing.
pub(crate) fn engram_bounds(tokens: usize, slices: usize) -> Vec<i32> {
    let n = slices.clamp(1, MAX_ENGRAM_SLICES).min(tokens.max(1));
    (0..=n).map(|i| (tokens * i / n) as i32).collect()
}

/// Minimum rows for the sliced return (smaller calls take `ds_tp_project`;
/// the packed wire itself needs > 128 rows).
pub(crate) const ENGRAM_SLICED_MIN_ROWS: usize = 1024;

pub(crate) fn engram_sliced_eligible(on: bool, target_prefill: bool, tp: bool, batch: usize) -> bool {
    on && target_prefill && tp && batch >= ENGRAM_SLICED_MIN_ROWS
}

// ---- counters (`/metrics`, present only when a flag is on) ----

pub(crate) static PROMPT_HC_SIDE_TAILS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_ASYNC: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_ASYNC_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_SYNC_FALLBACK: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_LANDED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_LAND_WAITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static STORE_FAILED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ENGRAM_SLICED: AtomicU64 = AtomicU64::new(0);
pub(crate) static ENGRAM_SLICES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    /// Prompt fused boundaries whose HC tail ran on the side stream.
    pub prompt_hc_side_tails: u64,
    /// Prefix stores issued on the copy stream.
    pub prefix_store_async: u64,
    /// Their payload bytes.
    pub prefix_store_async_bytes: u64,
    /// Stores that took the synchronous encode (lanes, host-side parts, errors).
    pub prefix_store_sync_fallback: u64,
    /// Async stores published to the prefix tier.
    pub prefix_store_landed: u64,
    /// Lookups that had to wait for an in-flight store to land.
    pub prefix_store_land_waits: u64,
    /// Async stores that failed after the copies (entry not published).
    pub prefix_store_failed: u64,
    /// Engram TP projections with the sliced return.
    pub engram_return_sliced: u64,
    /// Their slices.
    pub engram_return_slices: u64,
}

pub(crate) fn raw_stats() -> Stats {
    Stats {
        prompt_hc_side_tails: PROMPT_HC_SIDE_TAILS.load(Relaxed),
        prefix_store_async: STORE_ASYNC.load(Relaxed),
        prefix_store_async_bytes: STORE_ASYNC_BYTES.load(Relaxed),
        prefix_store_sync_fallback: STORE_SYNC_FALLBACK.load(Relaxed),
        prefix_store_landed: STORE_LANDED.load(Relaxed),
        prefix_store_land_waits: STORE_LAND_WAITS.load(Relaxed),
        prefix_store_failed: STORE_FAILED.load(Relaxed),
        engram_return_sliced: ENGRAM_SLICED.load(Relaxed),
        engram_return_slices: ENGRAM_SLICES.load(Relaxed),
    }
}

/// `/metrics` counters (top level); present only when one of the flags is on.
pub(crate) fn stats() -> Option<Stats> {
    Flag::ALL.iter().any(|&f| enabled(f)).then(raw_stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_parse_strictly() {
        assert!(parse_enabled(Some("1")));
        for off in [None, Some(""), Some("0"), Some("true"), Some("2"), Some(" 1")] {
            assert!(!parse_enabled(off), "{off:?}");
        }
        assert_eq!(parse_slices(None), DEFAULT_ENGRAM_SLICES);
        assert_eq!(parse_slices(Some("8")), 8);
        assert_eq!(parse_slices(Some(" 2 ")), 2);
        for bad in ["0", "9", "-1", "x", ""] {
            assert_eq!(parse_slices(Some(bad)), DEFAULT_ENGRAM_SLICES, "{bad}");
        }
        let names: Vec<_> = Flag::ALL.iter().map(|f| f.env()).collect();
        assert_eq!(names, ["DS4_PROMPT_PEER_WORK", "DS4_PREFIX_STORE_ASYNC", "DS4_ENGRAM_RETURN_SLICED"]);
    }

    /// The HC tail dispatch: prompt chunks take the side stream only under
    /// `DS4_PROMPT_PEER_WORK` (BF16 streams included, any graph mode);
    /// decode keeps the c1 rule; recording / warm-up always refuse.
    #[test]
    fn hc_tail_dispatch() {
        use HcTail::*;
        // Flags off: legacy everywhere (the production default before this work).
        for prefill in [false, true] {
            for b16 in [false, true] {
                assert_eq!(hc_tail(false, false, prefill, b16, 0, false, false), Legacy);
            }
        }
        // Prompt side: prompt chunks only, FP32 or BF16, any graph mode.
        for b16 in [false, true] {
            for mode in [0, 1, 2] {
                assert_eq!(hc_tail(false, true, true, b16, mode, false, false), PromptSide);
                assert_eq!(hc_tail(true, true, true, b16, mode, false, false), PromptSide);
            }
        }
        assert_eq!(hc_tail(false, true, false, false, 0, false, false), Legacy, "decode needs DS4_HC_SIDE_STREAM");
        // Decode side: unchanged c1 rule, never on a prompt chunk by itself.
        assert_eq!(hc_tail(true, false, false, false, 0, false, false), DecodeSide);
        assert_eq!(hc_tail(true, false, true, false, 0, false, false), Legacy, "prompt chunks keep the legacy order");
        assert_eq!(hc_tail(true, false, false, true, 0, false, false), Legacy);
        for mode in [1, 2] {
            assert_eq!(hc_tail(true, true, false, false, mode, false, false), Legacy);
        }
        // Recording or warming a graph segment: always legacy.
        for (capturing, cursor) in [(true, false), (false, true), (true, true)] {
            for prefill in [false, true] {
                assert_eq!(hc_tail(true, true, prefill, false, 0, capturing, cursor), Legacy);
            }
        }
    }

    #[test]
    fn engram_bounds_tile_tokens_in_order() {
        for tokens in [1usize, 2, 3, 7, 8, 9, 1024, 10752, 12288, 12320] {
            for slices in [0usize, 1, 2, 3, 4, 7, 8, 9, 64] {
                let b = engram_bounds(tokens, slices);
                let n = b.len() - 1;
                assert_eq!(n, slices.clamp(1, 8).min(tokens), "tokens {tokens} slices {slices}");
                assert_eq!(b[0], 0);
                assert_eq!(b[n] as usize, tokens);
                for w in b.windows(2) {
                    assert!(w[1] > w[0], "non-empty, increasing");
                    let size = (w[1] - w[0]) as usize;
                    assert!(size == tokens / n || size == tokens / n + 1, "balanced");
                }
            }
        }
        assert_eq!(engram_bounds(12288, 4), [0, 3072, 6144, 9216, 12288]);
    }

    #[test]
    fn engram_sliced_only_on_wide_tp_prompt_calls() {
        assert!(engram_sliced_eligible(true, true, true, 12288));
        assert!(engram_sliced_eligible(true, true, true, ENGRAM_SLICED_MIN_ROWS));
        assert!(!engram_sliced_eligible(true, true, true, ENGRAM_SLICED_MIN_ROWS - 1));
        assert!(!engram_sliced_eligible(false, true, true, 12288), "flag off");
        assert!(!engram_sliced_eligible(true, false, true, 12288), "decode");
        assert!(!engram_sliced_eligible(true, true, false, 12288), "not tensor-parallel");
    }

    #[test]
    fn stats_absent_unless_a_flag_is_on() {
        for f in Flag::ALL {
            force(f, Some(false));
        }
        assert!(stats().is_none());
        force(Flag::EngramSliced, Some(true));
        assert!(stats().is_some());
        for f in Flag::ALL {
            force(f, None);
        }
    }
}
