//! Evict-and-retry for plain (cudaMalloc) scratch growth on the prompt path
//! (docs/notes/prefill-scratch-recovery-2026-12-08.md).
//!
//! A grow-only scratch buffer is regrown right before the work that uses it.
//! When the native growth reports a refused cudaMalloc (`malloc_oom`), it has
//! submitted nothing and the buffer is consistent (old allocation freed,
//! capacity 0), so the growth may run again: release memory through the
//! expert cache's pressure pass (`MoeCache::recover_scratch`, the same pass
//! the MoE allocations use: idle pools first, then LFU expert slots behind
//! their slot-lifetime fences, pinned slots never) down to the bytes still
//! needed plus `WW_SCRATCH_RECOVERY_MARGIN_MIB`, then grow once more.
//! Allocation placement is the only thing that changes; outputs are the same.

use anyhow::Result;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static RECOVERIES: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);

/// `/metrics` counters (top level): growths that succeeded after a recovery,
/// and recoveries after which the growth failed again (or the pressure pass
/// itself failed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Stats {
    pub scratch_recoveries: u64,
    pub scratch_recovery_failures: u64,
}

pub(crate) fn stats() -> Stats {
    Stats { scratch_recoveries: RECOVERIES.load(Relaxed), scratch_recovery_failures: FAILURES.load(Relaxed) }
}

/// `WW_SCRATCH_RECOVERY_MARGIN_MIB` (default 64 MiB), as the transient
/// scratch recovery reads it, raised to the transient floor
/// (`WW_TRANSIENT_FLOOR_MIB`, 0 = off) in effect. `Runtime::open` already
/// rejects a bad value.
pub(crate) fn margin() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let boot = *BYTES.get_or_init(|| {
        crate::runtime::scratch_recovery_margin(crate::env::var("WW_SCRATCH_RECOVERY_MARGIN_MIB"))
            .unwrap_or(crate::moe::TRANSIENT_MARGIN)
    });
    boot.max(crate::moe::transient_floor::bytes())
}

/// The one log line per recovery (kept in one place for the log test).
pub(crate) fn recovery_line(buffer: &str, device: i32, needed: usize, evicted: usize, ok: bool) -> String {
    let mib = needed.div_ceil(1 << 20);
    if ok {
        format!("scratch recovery: {buffer} device={device} needed {mib} MiB, evicted {evicted} slots")
    } else {
        format!("scratch recovery failed: {buffer} device={device} needed {mib} MiB, evicted {evicted} slots")
    }
}

/// Run a plain scratch growth with at most one evict-and-retry.
///
/// `grow(&mut malloc_oom)` returns the native status and sets `malloc_oom`
/// only when the cudaMalloc itself was refused (nothing submitted, the buffer
/// consistent). Any other failure, and a success, return unchanged: no
/// recovery, no retry. After a refusal `remaining()` gives the bytes the
/// growth still has to allocate (the failed buffer is empty by then), and
/// `recover(target)` releases memory until `target` bytes are physically free
/// (`remaining + margin`) and returns the expert slots it evicted. The growth
/// then runs exactly once more; its status is returned.
pub(crate) fn grow_with_recovery(
    buffer: &str,
    device: i32,
    margin: usize,
    mut grow: impl FnMut(&mut i32) -> i32,
    remaining: impl FnOnce() -> usize,
    recover: impl FnOnce(usize) -> Result<usize>,
) -> Result<i32> {
    let mut malloc_oom = 0;
    let status = grow(&mut malloc_oom);
    if status == 0 || malloc_oom == 0 {
        return Ok(status);
    }
    let needed = remaining();
    let evicted = match recover(needed.saturating_add(margin)) {
        Ok(n) => n,
        Err(e) => {
            FAILURES.fetch_add(1, Relaxed);
            eprintln!("{}", recovery_line(buffer, device, needed, 0, false));
            return Err(e.context(format!("scratch recovery for {buffer} on device {device}")));
        }
    };
    let mut again = 0;
    let status = grow(&mut again);
    if status == 0 {
        RECOVERIES.fetch_add(1, Relaxed);
    } else {
        FAILURES.fetch_add(1, Relaxed);
    }
    eprintln!("{}", recovery_line(buffer, device, needed, evicted, status == 0));
    Ok(status)
}

/// Count a recovery done by a path with its own retry helper (attention
/// buffers, TP staging), so `/metrics` covers every scratch recovery.
pub(crate) fn note(buffer: &str, device: i32, needed: usize, evicted: usize, ok: bool) {
    if ok {
        RECOVERIES.fetch_add(1, Relaxed);
    } else {
        FAILURES.fetch_add(1, Relaxed);
    }
    eprintln!("{}", recovery_line(buffer, device, needed, evicted, ok));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    // The counters are process-wide and tests run in parallel: compare deltas
    // under one lock.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn retries_once_only_after_a_refused_malloc_and_counts() {
        let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        const MIB: usize = 1 << 20;
        // (first status, first oom, second status, recover ok) ->
        // (grow calls, recover calls, result status or Err, recoveries+, failures+)
        for (first, oom, second, recover_ok, calls, recovers, result, ok_d, fail_d) in [
            (0, 0, 0, true, 1, 0, Some(0), 0, 0),      // fits: no recovery
            (-1, 0, 0, true, 1, 0, Some(-1), 0, 0),    // other error: never retried
            (-1, 1, 0, true, 2, 1, Some(0), 1, 0),     // refused, evict, retry succeeds
            (-1, 1, -1, true, 2, 1, Some(-1), 0, 1),   // refused twice: one retry only
            (-1, 1, 0, false, 1, 1, None, 0, 1),       // pressure pass failed: no retry
        ] {
            let before = stats();
            let calls_seen = Cell::new(0);
            let targets = RefCell::new(Vec::new());
            let r = grow_with_recovery(
                "test",
                1,
                64 * MIB,
                |m| {
                    calls_seen.set(calls_seen.get() + 1);
                    if calls_seen.get() == 1 {
                        *m = oom;
                        first
                    } else {
                        assert_eq!(*m, 0, "the retry starts with a clear flag");
                        second
                    }
                },
                || 300 * MIB,
                |target| {
                    targets.borrow_mut().push(target);
                    if recover_ok { Ok(7) } else { anyhow::bail!("pressure failed") }
                },
            );
            assert_eq!(calls_seen.get(), calls);
            assert_eq!(targets.borrow().len(), recovers);
            if recovers > 0 {
                // needed (after the failure) + margin
                assert_eq!(targets.borrow()[0], 364 * MIB);
            }
            assert_eq!(r.ok(), result);
            let after = stats();
            assert_eq!(after.scratch_recoveries - before.scratch_recoveries, ok_d);
            assert_eq!(after.scratch_recovery_failures - before.scratch_recovery_failures, fail_d);
        }
    }

    #[test]
    fn note_counts_by_outcome() {
        let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let before = stats();
        note("attention", 0, 1, 2, true);
        note("attention", 0, 1, 0, false);
        let after = stats();
        assert_eq!(after.scratch_recoveries - before.scratch_recoveries, 1);
        assert_eq!(after.scratch_recovery_failures - before.scratch_recovery_failures, 1);
    }

    #[test]
    fn log_line_names_buffer_size_and_evictions() {
        assert_eq!(
            recovery_line("dense layers.0.attn.wq_b.weight", 2, 805 << 20, 12, true),
            "scratch recovery: dense layers.0.attn.wq_b.weight device=2 needed 805 MiB, evicted 12 slots"
        );
        assert_eq!(
            recovery_line("tp-staging", 1, (1 << 20) + 1, 0, false),
            "scratch recovery failed: tp-staging device=1 needed 2 MiB, evicted 0 slots"
        );
    }
}
