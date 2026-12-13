//! Adaptive expert-cache cap (lever g2 of
//! docs/notes/planning-gap-round2-2026-12-13.md, section "g1 and g2 built").
//!
//! `WW_MOE_CACHE_GIB` (boot-only) is a fixed per-GPU budget for routed
//! expert slots. Below it the cache already follows free VRAM:
//! `DeviceCache::capacity` keeps `WW_MOE_HEADROOM_MIB` free and evicts when
//! KV, scratch or pooled buffers take memory, and every allocation site
//! reserves (evicts) before it allocates (`MoeCache::reserve`, the scratch
//! preflight, the OOM recovery). Above it nothing grows, even while short
//! live contexts leave VRAM unused.
//!
//! `WW_MOE_CACHE_ADAPTIVE=1` (runtime, default off) lets full slots grow
//! above the budget, up to `WW_MOE_CACHE_MAX_GIB` (unset = no bound but VRAM),
//! but only into VRAM that stays free beyond the headroom **plus**
//! `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB` (default 2048). The slots above the
//! budget are ordinary LFU slots; they go back through the existing paths:
//!
//! - a capacity check that finds less free VRAM than headroom + reserve
//!   evicts down to what fits (never below the budget on this account), before
//!   it reclaims pooled transients for a new slot;
//! - an allocation that reserves first (KV growth, scratch, dense uploads)
//!   evicts LFU slots before it allocates, as it does today at long context;
//! - prompt rank-shard checks (TP2 prompts) use the plain budget, so a long
//!   prompt's first MoE layer returns the cache to `WW_MOE_CACHE_GIB`. Only
//!   prompts of at least `WW_FULL_TAIL_ROWS` new tokens take that path; the
//!   production profile sets 524288, so there every prompt runs on full slots
//!   and this retreat does not happen (review 2026-12-13): the KV, scratch
//!   and pressure-pass paths above are what makes room for a long prompt.
//!
//! Evicted slots go back to the stream-ordered slot pool (`WW_SLOT_ASYNC_ALLOC=1`):
//! a plain `cudaMalloc` sees those bytes only after a synchronize or the
//! pressure pass's pool trim, so `reserve` alone does not make physical room;
//! the allocations with an OOM retry (pressure pass) do.
//!
//! Safety argument: growth above the budget never leaves less than headroom +
//! reserve free, so every allocation that does not reserve first (CUDA
//! libraries, native scratch, graph capture) sees at least what it sees today
//! at long context (the headroom alone), and at long context (free below
//! headroom + reserve) the cap equals today's exactly. Residency only: which
//! experts sit in VRAM changes, the arithmetic of every expert does not
//! (decode outputs bit-exact).

use std::sync::OnceLock;

/// Reserve above the headroom for growth above the budget (MiB, unset).
pub(crate) const RESERVE_MIB_DEFAULT: u64 = 2048;
/// Upper bound accepted for `WW_MOE_CACHE_MAX_GIB` (GiB).
const MAX_GIB_LIMIT: u64 = 1024;
/// Upper bound accepted for `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB`.
const RESERVE_MIB_LIMIT: u64 = 65536;

/// Decimal digits only (no sign, no spaces, no leading zero), at most `max`.
fn digits_upto(v: &str, max: u64) -> bool {
    !v.is_empty()
        && v.len() <= 6
        && v.bytes().all(|b| b.is_ascii_digit())
        && (v == "0" || !v.starts_with('0'))
        && v.parse::<u64>().is_ok_and(|n| n <= max)
}

/// `WW_MOE_CACHE_ADAPTIVE`: `1` on, anything else off.
pub(crate) fn parse_enabled(v: Option<&str>) -> bool {
    crate::runtime_flags::one(v)
}

/// `WW_MOE_CACHE_MAX_GIB`: whole GiB in 1..=1024.
pub(crate) fn valid_max_gib(v: &str) -> bool {
    digits_upto(v, MAX_GIB_LIMIT) && v != "0"
}
/// The cell code: GiB, 0 = unset or invalid (no bound but VRAM).
pub(crate) fn encode_max_gib(v: Option<&str>) -> u64 {
    v.filter(|s| valid_max_gib(s)).and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB`: whole MiB in 0..=65536.
pub(crate) fn valid_reserve_mib(v: &str) -> bool {
    digits_upto(v, RESERVE_MIB_LIMIT)
}
/// The cell code: MiB; unset or invalid = the default.
pub(crate) fn encode_reserve_mib(v: Option<&str>) -> u64 {
    v.filter(|s| valid_reserve_mib(s)).and_then(|s| s.parse().ok()).unwrap_or(RESERVE_MIB_DEFAULT)
}

fn boot(name: &str) -> Option<String> {
    crate::env::var(name).ok()
}

/// The settings in effect (read at each full-slot capacity check: cells
/// change only between engine calls, so one step sees one value).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub enabled: bool,
    /// Bytes; `usize::MAX` = no bound but VRAM.
    pub max_bytes: usize,
    pub reserve_bytes: usize,
}

pub(crate) fn settings() -> Settings {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static MAX: OnceLock<u64> = OnceLock::new();
    static RESERVE: OnceLock<u64> = OnceLock::new();
    use crate::runtime_flags::{MOE_CACHE_ADAPTIVE, MOE_CACHE_ADAPTIVE_RESERVE_MIB, MOE_CACHE_MAX_GIB};
    let enabled = MOE_CACHE_ADAPTIVE
        .flag()
        .unwrap_or_else(|| *ENABLED.get_or_init(|| parse_enabled(boot("WW_MOE_CACHE_ADAPTIVE").as_deref())));
    let max_gib = MOE_CACHE_MAX_GIB
        .get()
        .unwrap_or_else(|| *MAX.get_or_init(|| encode_max_gib(boot("WW_MOE_CACHE_MAX_GIB").as_deref())));
    let reserve_mib = MOE_CACHE_ADAPTIVE_RESERVE_MIB.get().unwrap_or_else(|| {
        *RESERVE.get_or_init(|| encode_reserve_mib(boot("WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB").as_deref()))
    });
    Settings {
        enabled,
        max_bytes: if max_gib == 0 { usize::MAX } else { (max_gib as usize) << 30 },
        reserve_bytes: (reserve_mib as usize) << 20,
    }
}

/// Full slots allowed above the budget, or `None` when the cap adds nothing
/// (then `DeviceCache::capacity` keeps today's rule).
///
/// `resident`: resident expert bytes; `free`: free VRAM as the capacity
/// check measured it, **before** any pool reclaim; `limit`: the
/// `WW_MOE_CACHE_GIB` budget. The returned capacity `c` satisfies
/// `c * slot > limit`, `c * slot <= max` and
/// `resident + free - c * slot >= headroom + reserve`: holding `c` slots
/// leaves at least headroom + reserve free.
pub(crate) fn slots_above_budget(
    s: Settings,
    resident: usize,
    free: usize,
    headroom: usize,
    limit: usize,
    slot: usize,
) -> Option<usize> {
    if !s.enabled || slot == 0 {
        return None;
    }
    let room = (resident.saturating_add(free)).saturating_sub(headroom.saturating_add(s.reserve_bytes));
    let slots = room.min(s.max_bytes) / slot;
    (slots * slot > limit).then_some(slots)
}

/// Whether a capacity check may reclaim pooled transients for a new slot.
/// While slots above the budget are resident they go first: a check that is
/// short of free VRAM evicts them instead of freeing idle buffers the next
/// prompt would allocate again.
pub(crate) fn reclaim_allowed(s: Settings, resident: usize, limit: usize) -> bool {
    !(s.enabled && resident > limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    const SLOT: usize = 13_315_584; // src/moe.rs SLOT_BYTES
    const GIB: usize = 1 << 30;
    const MIB: usize = 1 << 20;

    fn on(max_gib: u64, reserve_mib: u64) -> Settings {
        Settings {
            enabled: true,
            max_bytes: if max_gib == 0 { usize::MAX } else { (max_gib as usize) << 30 },
            reserve_bytes: (reserve_mib as usize) << 20,
        }
    }

    #[test]
    fn off_adds_nothing() {
        let off = Settings { enabled: false, ..on(0, 2048) };
        assert_eq!(slots_above_budget(off, 80 * GIB, 16 * GIB, GIB, 80 * GIB, SLOT), None);
        assert!(reclaim_allowed(off, 90 * GIB, 80 * GIB));
    }

    #[test]
    fn grows_only_into_vram_beyond_headroom_and_reserve() {
        // Budget 80 GiB, cache full at 80, 6 GiB free, 1 GiB headroom, 2 GiB reserve:
        // 3 GiB may be used (the 80 + 3 GiB rounded down to whole slots).
        let s = on(0, 2048);
        let c = slots_above_budget(s, 80 * GIB, 6 * GIB, GIB, 80 * GIB, SLOT).unwrap();
        assert_eq!(c, (83 * GIB) / SLOT);
        assert!(80 * GIB + 6 * GIB - c * SLOT >= GIB + 2048 * MIB, "headroom + reserve stay free");
        // Free at or below headroom + reserve: nothing above the budget.
        assert_eq!(slots_above_budget(s, 80 * GIB, 3 * GIB, GIB, 80 * GIB, SLOT), None);
        assert_eq!(slots_above_budget(s, 70 * GIB, 12 * GIB, GIB, 80 * GIB, SLOT), None, "79 GiB fits the budget");
    }

    #[test]
    fn retreats_when_free_vram_shrinks() {
        // 90 GiB resident (10 above the budget), then KV takes memory: free 1.5 GiB.
        let s = on(0, 2048);
        let c = slots_above_budget(s, 90 * GIB, 1536 * MIB, GIB, 80 * GIB, SLOT).unwrap();
        // 90 + 1.5 - 3 = 88.5 GiB: the check evicts ~1.5 GiB of slots, not more.
        assert_eq!(c, (88 * GIB + 512 * MIB) / SLOT);
        assert!(c * SLOT < 90 * GIB);
        // Free below what even the budget needs: no loan; today's rule (below the budget) decides.
        assert_eq!(slots_above_budget(s, 81 * GIB, 0, GIB, 80 * GIB, SLOT), None);
        // While slots above the budget are resident, no pool reclaim.
        assert!(!reclaim_allowed(s, 81 * GIB, 80 * GIB));
        assert!(reclaim_allowed(s, 80 * GIB, 80 * GIB));
    }

    #[test]
    fn respects_the_max() {
        let s = on(82, 0);
        let c = slots_above_budget(s, 80 * GIB, 16 * GIB, GIB, 80 * GIB, SLOT).unwrap();
        assert_eq!(c, (82 * GIB) / SLOT);
        // A max at or below the budget adds nothing.
        assert_eq!(slots_above_budget(on(80, 0), 80 * GIB, 16 * GIB, GIB, 80 * GIB, SLOT), None);
    }

    #[test]
    fn invariant_over_a_grid() {
        for max in [0u64, 81, 84, 96] {
            for reserve in [0u64, 512, 2048, 8192] {
                let s = on(max, reserve);
                for resident_gib in [60usize, 80, 85, 95] {
                    for free_mib in [0usize, 512, 1024, 3000, 6144, 20000] {
                        let (r, f) = (resident_gib * GIB, free_mib * MIB);
                        if let Some(c) = slots_above_budget(s, r, f, GIB, 80 * GIB, SLOT) {
                            assert!(c * SLOT > 80 * GIB);
                            assert!(c * SLOT <= s.max_bytes);
                            assert!(r + f - c * SLOT >= GIB + s.reserve_bytes, "{max} {reserve} {resident_gib} {free_mib}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parsers_match_the_documented_values() {
        assert!(parse_enabled(Some("1")) && !parse_enabled(Some("0")) && !parse_enabled(None));
        for good in ["1", "80", "96", "1024"] {
            assert!(valid_max_gib(good), "{good}");
        }
        for bad in ["0", "1025", "08", "+8", " 8", "8.5", "x", ""] {
            assert!(!valid_max_gib(bad), "{bad:?}");
        }
        assert_eq!((encode_max_gib(Some("96")), encode_max_gib(None), encode_max_gib(Some("x"))), (96, 0, 0));
        for good in ["0", "512", "2048", "65536"] {
            assert!(valid_reserve_mib(good), "{good}");
        }
        for bad in ["65537", "-1", "01", "1.5", ""] {
            assert!(!valid_reserve_mib(bad), "{bad:?}");
        }
        assert_eq!((encode_reserve_mib(Some("512")), encode_reserve_mib(None)), (512, RESERVE_MIB_DEFAULT));
    }
}
