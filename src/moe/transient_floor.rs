//! `WW_TRANSIENT_FLOOR_MIB`: free VRAM the expert cache gives back while
//! transient buffers grow (docs/notes/transient-headroom-2026-12-15.md).
//!
//! The expert cache keeps `WW_MOE_HEADROOM_MIB` free when it grows, but
//! transient prompt buffers (TP staging, peer staging, kernel and pooled
//! scratch) are allocated into that headroom: most reserve nothing, the
//! reservations keep 64 MiB (`TRANSIENT_MARGIN`) and the OOM recovery of
//! kernel scratch and peer buffers evicts to exactly the request. With a floor
//! `F > 0`, after such a buffer grew and at every prompt chunk the cache evicts
//! LFU expert slots until free VRAM is back at `F` (`DeviceCache::top_up_floor`).
//! The evictions are ordinary fenced frees: nothing drains or waits, and no
//! allocation target, preflight or idle pooled buffer changes. `0` (the
//! default) does nothing: today's behaviour.
//!
//! A first version raised every reservation, recovery and preflight target to
//! the floor instead; its large-scratch preflights then drained both GPUs
//! thousands of times per cold prime (+20 % prime wall time in session
//! transient-headroom, boot F1).
//!
//! Residency only: which experts sit in VRAM changes, not how any is computed.
//! Runtime-switchable: read at each top-up.
use anyhow::Result;
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};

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

/// Bytes to release so `free` reaches `floor`; 0 when the floor is off or met.
pub(crate) fn shortfall(free: usize, floor: usize) -> usize {
    if floor == 0 {
        return 0;
    }
    floor.saturating_sub(free)
}

/// Evict through `evict_one` (one LFU slot per call: its bytes, or `None` when
/// no candidate is left) until `needed` bytes are released. Returns the slots
/// evicted and the bytes released.
pub(crate) fn release(needed: usize, mut evict_one: impl FnMut() -> Result<Option<usize>>) -> Result<(usize, usize)> {
    let (mut slots, mut bytes) = (0, 0);
    while bytes < needed {
        let Some(size) = evict_one()? else { break };
        slots += 1;
        bytes += size;
    }
    Ok((slots, bytes))
}

/// Bytes earlier top-ups evicted that the driver does not show as free yet
/// (their fences have not passed). Every byte free VRAM rose by since the last
/// top-up counts as returned; a fall (other allocations) returns nothing.
/// Without it, top-ups in quick succession would evict the same shortfall
/// again before the first evictions land.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Pending {
    bytes: usize,
    seen_free: usize,
}

impl Pending {
    /// The bytes still pending at a measurement of `free`; records `free`.
    pub(crate) fn observe(&mut self, free: usize) -> usize {
        self.bytes = self.bytes.saturating_sub(free.saturating_sub(self.seen_free));
        self.seen_free = free;
        self.bytes
    }
    /// A top-up evicted `bytes` more.
    pub(crate) fn add(&mut self, bytes: usize) {
        self.bytes = self.bytes.saturating_add(bytes);
    }
}

static TOP_UPS: AtomicU64 = AtomicU64::new(0);
static SLOTS: AtomicU64 = AtomicU64::new(0);

/// One top-up that found a shortfall and evicted `slots`.
pub(crate) fn note(slots: usize) {
    TOP_UPS.fetch_add(1, Relaxed);
    SLOTS.fetch_add(slots as u64, Relaxed);
}

/// Top-ups that found a shortfall, and the slots they evicted (process totals).
#[allow(dead_code)]
pub(crate) fn counts() -> (u64, u64) {
    (TOP_UPS.load(Relaxed), SLOTS.load(Relaxed))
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
    fn shortfall_is_zero_when_off_or_met() {
        let floor = 1536 * MIB;
        assert_eq!(shortfall(0, 0), 0, "off");
        assert_eq!(shortfall(floor, floor), 0);
        assert_eq!(shortfall(3 * floor, floor), 0);
        // Session pack-1214-inv boot A1: 36 MiB free after the TP staging.
        assert_eq!(shortfall(36 * MIB, floor), 1500 * MIB);
    }

    /// Fake allocator: a device with `free` bytes and slots of `slot` bytes;
    /// a top-up evicts until the floor is met.
    #[test]
    fn release_evicts_only_until_the_floor_is_met() {
        let slot = 9 * MIB + 123;
        let floor = 1536 * MIB;
        for free in [0, 36 * MIB, 800 * MIB, floor - 1, floor] {
            let mut resident = 1000;
            let (slots, bytes) = release(shortfall(free, floor), || {
                Ok((resident > 0).then(|| {
                    resident -= 1;
                    slot
                }))
            })
            .unwrap();
            assert_eq!(slots, (floor - free.min(floor)).div_ceil(slot), "free {free}");
            assert_eq!(bytes, slots * slot);
            assert!(free + bytes >= floor && free + bytes < floor.max(free) + slot, "free {free}: lands at {}", free + bytes);
        }
        // Too few slots: every one goes, then the pass ends short.
        let mut resident = 3;
        let (slots, bytes) = release(floor, || {
            Ok((resident > 0).then(|| {
                resident -= 1;
                slot
            }))
        })
        .unwrap();
        assert_eq!((slots, bytes), (3, 3 * slot));
        // An eviction error stops the pass.
        assert!(release(floor, || anyhow::bail!("mirror update failed")).is_err());
    }

    /// Two top-ups before the first one's frees land evict the shortfall once.
    #[test]
    fn pending_evictions_are_not_evicted_twice() {
        let floor = 1536 * MIB;
        let cycle = |p: &mut Pending, free: usize| {
            let pending = p.observe(free);
            let needed = shortfall(free + pending, floor);
            p.add(needed);
            needed
        };
        let mut p = Pending::default();
        assert_eq!(cycle(&mut p, 500 * MIB), 1036 * MIB);
        assert_eq!(cycle(&mut p, 500 * MIB), 0, "nothing landed yet: still pending");
        // A new 300 MiB buffer before the frees land: only its 300 MiB.
        assert_eq!(cycle(&mut p, 200 * MIB), 300 * MIB);
        // Everything lands: free is the floor, nothing pending.
        assert_eq!(cycle(&mut p, floor), 0);
        assert_eq!(p.observe(floor), 0);
        // Half landed: half still pending, nothing more to evict.
        let mut p = Pending::default();
        assert_eq!(cycle(&mut p, 0), floor);
        assert_eq!(cycle(&mut p, floor / 2), 0);
        assert_eq!(p.observe(floor / 2), floor / 2);
    }
}
