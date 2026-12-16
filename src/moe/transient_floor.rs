//! `WW_TRANSIENT_FLOOR_MIB`: free VRAM every transient allocation leaves on its
//! GPU (docs/notes/transient-headroom-2026-12-15.md).
//!
//! The expert cache keeps `WW_MOE_HEADROOM_MIB` free when it grows, but
//! transient prompt buffers (TP staging, peer staging, kernel and pooled
//! scratch) are allocated into that headroom: most reserve nothing, the
//! reservations keep 64 MiB (`TRANSIENT_MARGIN`) and the OOM recovery of
//! kernel scratch and peer buffers evicts to exactly the request. With a floor
//! `F > 0` every reservation, recovery and preflight targets the request plus
//! max(its own margin, F), the allocations that reserve nothing check first,
//! and native growth is topped up after the fact. `0` (the default) keeps every
//! path's own margin: today's behaviour.
//!
//! Residency only: the pressure pass evicts LFU expert slots (after idle
//! pooled buffers), which changes which experts sit in VRAM, not how any is
//! computed. Runtime-switchable: read at each allocation and prompt chunk.
//!
//! Measured 2026-12-15 (note sections 4–6): most of the gain comes from the
//! drains the raised targets trigger (deferred frees, pool slack), not from
//! evictions; 1536–2048 cost +21 % cold-prime wall time. A non-blocking variant
//! (evict to the floor after growth, never drain) found almost nothing
//! evictable in prompt phases and was reverted.
use std::sync::OnceLock;

/// Upper bound accepted (MiB).
const LIMIT_MIB: u64 = 65536;

/// Whole MiB in 0..=65536: decimal digits only, no sign, no leading zero.
pub(crate) fn valid_mib(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 5
        && v.bytes().all(|b| b.is_ascii_digit())
        && (v == "0" || !v.starts_with('0'))
        && v.parse::<u64>().is_ok_and(|n| n <= LIMIT_MIB)
}

/// The cell code: MiB; unset (or invalid, refused before it gets here) = 0.
pub(crate) fn encode_mib(v: Option<&str>) -> u64 {
    v.filter(|s| valid_mib(s)).and_then(|s| s.parse().ok()).unwrap_or(0)
}

/// The floor in effect, in bytes (0 = off). Cells change only between engine
/// calls, so one step or prompt chunk sees one value.
pub(crate) fn bytes() -> usize {
    static BOOT: OnceLock<u64> = OnceLock::new();
    let mib = crate::runtime_flags::TRANSIENT_FLOOR_MIB
        .get()
        .unwrap_or_else(|| *BOOT.get_or_init(|| encode_mib(crate::env::var("WW_TRANSIENT_FLOOR_MIB").ok().as_deref())));
    (mib as usize) << 20
}

/// The free bytes an allocation of `bytes` must find first: the request plus
/// the larger of the path's own `margin` and the floor. `floor == 0` returns
/// `bytes + margin`, today's target.
pub(crate) fn target(bytes: usize, margin: usize, floor: usize) -> usize {
    bytes.saturating_add(margin.max(floor))
}

/// The pressure target a check needs when `free` cannot hold `bytes` and still
/// leave `floor` free; `None` when the floor is off or already met. Used where
/// a path reserved nothing (before the allocation, `bytes` = the request) and
/// after native growth or at a prompt chunk (`bytes` = 0).
pub(crate) fn shortfall(free: usize, bytes: usize, floor: usize) -> Option<usize> {
    if floor == 0 {
        return None;
    }
    let target = bytes.saturating_add(floor);
    (free < target).then_some(target)
}

#[cfg(test)]
mod tests {
    use super::*;
    const MIB: usize = 1 << 20;

    #[test]
    fn floor_values_parse_strictly() {
        for ok in ["0", "1", "64", "768", "1536", "65536"] {
            assert!(valid_mib(ok), "{ok}");
        }
        for bad in ["", "-1", "+1", "01", "1.5", "1G", "65537", "999999", " 1"] {
            assert!(!valid_mib(bad), "{bad:?}");
        }
        assert_eq!(encode_mib(None), 0);
        assert_eq!(encode_mib(Some("1536")), 1536);
    }

    #[test]
    fn floor_off_keeps_every_path_margin() {
        let request = 1_325_400_064;
        // reserve_storage / recover_transient_allocation: 64 MiB.
        assert_eq!(target(request, crate::moe::TRANSIENT_MARGIN, 0), request + 64 * MIB);
        // recover_allocation (kernel scratch, peer buffers): the request alone.
        assert_eq!(target(request, 0, 0), request);
        // Scratch recovery with WW_SCRATCH_RECOVERY_MARGIN_MIB=512.
        assert_eq!(target(request, 512 * MIB, 0), request + 512 * MIB);
        assert_eq!(shortfall(0, request, 0), None, "off: never a check");
    }

    #[test]
    fn floor_raises_every_margin_below_it_and_keeps_larger_ones() {
        let request = 788_529_152;
        let floor = 1536 * MIB;
        assert_eq!(target(request, crate::moe::TRANSIENT_MARGIN, floor), request + floor);
        assert_eq!(target(request, 0, floor), request + floor);
        assert_eq!(target(request, 512 * MIB, floor), request + floor);
        assert_eq!(target(request, 2048 * MIB, floor), request + 2048 * MIB, "a larger margin stays");
        assert_eq!(target(usize::MAX - 1, 0, floor), usize::MAX, "saturates");
    }

    #[test]
    fn shortfall_asks_for_request_plus_floor_only_when_short() {
        let floor = 1536 * MIB;
        // Session pack-1214-inv boot A1: TP staging 1,325 MB with 1,350 MB free.
        let (request, free) = (1_325_400_064, 1_350_000_000);
        assert_eq!(shortfall(free, request, floor), Some(request + floor));
        assert_eq!(shortfall(request + floor, request, floor), None, "exactly met");
        assert_eq!(shortfall(request + floor - 1, request, floor), Some(request + floor));
        // After the fact (native growth, chunk start): the floor alone.
        assert_eq!(shortfall(36 * MIB, 0, floor), Some(floor));
        assert_eq!(shortfall(floor, 0, floor), None);
    }
}
