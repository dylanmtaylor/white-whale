//! Step-progress watchdog (code review API pass 3, Q2, docs/notes/code-review-api-pass3-2026-12-13.md).
//!
//! An inference thread that blocks inside the driver without returning an error used to stay
//! "up": `/health` 200, the queue filling with 429s, `restart: always` never firing. The scheduler
//! now records two monotonic times here, and the liveness tick in `serve`
//! (`api::liveness::step_watchdog`) marks the engine down with the reason "step hang" when work is
//! pending and no engine call completed for `WW_STEP_HANG_S`:
//!
//! - **pending since:** when a request was admitted or queued while none was pending (set by the
//!   HTTP handler as it queues a job and by the scheduler while it holds one); cleared when the
//!   scheduler has nothing resident, waiting or queued. No pending work, no hang: an idle engine
//!   (idle own-output replay and prefix-tier ticks included) never trips it.
//! - **last step:** when the last engine call of the scheduler returned (`step`, an admission's
//!   `start`, a `resume`).
//! - **pauses:** a section that may legitimately run long without completing a step holds a
//!   [`Pause`] (a decode-graph recording, `decode_graph::record`); the gap restarts when the last
//!   pause ends.
//!
//! The watchdog runs only while serving (the tick starts after warm-up), so boot and warm-up never
//! trip it. The gap it measures is `now - max(pending since, last step, last pause end)`.

use anyhow::{anyhow, Result};
use std::{
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

/// Default `WW_STEP_HANG_S` (derivation: the pass-3 note's "Q2 fixed" section): more than 3x the
/// longest legitimate gap between engine-call completions measured in this repository.
pub(crate) const DEFAULT_STEP_HANG_S: u64 = 300;
const MAX_STEP_HANG_S: u64 = 86_400;

/// `WW_STEP_HANG_S`: `None` = watchdog off (0), else the longest gap between step completions
/// with work pending before the engine is marked down.
pub(crate) fn parse_step_hang(raw: Option<&str>) -> Result<Option<Duration>> {
    let seconds = match raw.map(str::trim).filter(|v| !v.is_empty()) {
        None => DEFAULT_STEP_HANG_S,
        Some(v) => v.parse::<u64>().ok().filter(|s| *s <= MAX_STEP_HANG_S).ok_or_else(|| {
            anyhow!("WW_STEP_HANG_S must be a whole number of seconds from 0 to {MAX_STEP_HANG_S} (0 = off), got {v:?}")
        })?,
    };
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

/// The scheduler's progress clock. Times are milliseconds since `origin` plus 1 (0 = unset).
#[derive(Debug)]
pub(crate) struct StepWatch {
    origin: Instant,
    pending_since: AtomicU64,
    last_step: AtomicU64,
    paused: AtomicUsize,
    pause_end: AtomicU64,
}

impl Default for StepWatch {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            pending_since: AtomicU64::new(0),
            last_step: AtomicU64::new(0),
            paused: AtomicUsize::new(0),
            pause_end: AtomicU64::new(0),
        }
    }
}

/// While held, the watchdog does not count the gap; dropping the last one restarts it.
pub(crate) struct Pause<'a>(&'a StepWatch);
impl Drop for Pause<'_> {
    fn drop(&mut self) {
        self.0.pause_end.store(self.0.stamp(Instant::now()), Relaxed);
        self.0.paused.fetch_sub(1, Relaxed);
    }
}

/// What `/metrics` publishes about the watchdog.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Sample {
    /// Seconds since the last engine call returned (`None`: none yet).
    pub last_step_age_s: Option<f64>,
    /// The gap the watchdog measures (0 without pending work or while paused).
    pub stall_s: f64,
}

impl StepWatch {
    fn stamp(&self, at: Instant) -> u64 {
        at.saturating_duration_since(self.origin).as_millis() as u64 + 1
    }
    fn age(&self, stamp: u64, now: Instant) -> Option<Duration> {
        (stamp != 0).then(|| {
            let now = self.stamp(now);
            Duration::from_millis(now.saturating_sub(stamp))
        })
    }
    /// A request was queued or is held by the scheduler: pending from now unless already pending.
    pub(crate) fn pending(&self) {
        let _ = self.pending_since.compare_exchange(0, self.stamp(Instant::now()), Relaxed, Relaxed);
    }
    /// The scheduler holds nothing (no resident, waiting or queued request).
    pub(crate) fn idle(&self) {
        self.pending_since.store(0, Relaxed);
    }
    /// An engine call returned.
    pub(crate) fn stepped(&self) {
        self.last_step.store(self.stamp(Instant::now()), Relaxed);
    }
    /// Pause the watchdog for the life of the guard.
    pub(crate) fn pause(&self) -> Pause<'_> {
        self.paused.fetch_add(1, Relaxed);
        Pause(self)
    }
    /// The gap counted against `WW_STEP_HANG_S` at `now`: `None` without pending work or while
    /// paused.
    pub(crate) fn stall(&self, now: Instant) -> Option<Duration> {
        let pending = self.pending_since.load(Relaxed);
        if pending == 0 || self.paused.load(Relaxed) != 0 {
            return None;
        }
        let from = pending.max(self.last_step.load(Relaxed)).max(self.pause_end.load(Relaxed));
        self.age(from, now)
    }
    pub(crate) fn sample(&self, now: Instant) -> Sample {
        Sample {
            last_step_age_s: self.age(self.last_step.load(Relaxed), now).map(|d| d.as_secs_f64()),
            stall_s: self.stall(now).map_or(0.0, |d| d.as_secs_f64()),
        }
    }
}

/// The serving process's clock (`api::serve` hands it to the scheduler; the decode-graph recording
/// pauses it).
pub(crate) fn global() -> &'static Arc<StepWatch> {
    static GLOBAL: OnceLock<Arc<StepWatch>> = OnceLock::new();
    GLOBAL.get_or_init(Default::default)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_hang_parses_default_zero_and_rejects_garbage() {
        let default = Some(Duration::from_secs(DEFAULT_STEP_HANG_S));
        assert_eq!(parse_step_hang(None).unwrap(), default);
        assert_eq!(parse_step_hang(Some(" ")).unwrap(), default);
        assert_eq!(parse_step_hang(Some("0")).unwrap(), None);
        assert_eq!(parse_step_hang(Some("45")).unwrap(), Some(Duration::from_secs(45)));
        for bad in ["-1", "5m", "1.5", "86401"] {
            assert!(parse_step_hang(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_gap_counts_only_with_pending_work_and_not_while_paused() {
        let w = StepWatch::default();
        let later = |ms| Instant::now() + Duration::from_millis(ms);
        // Idle: no gap however long nothing stepped.
        assert_eq!(w.stall(later(10_000)), None);
        assert_eq!(w.sample(later(10_000)).last_step_age_s, None);
        w.pending();
        let gap = w.stall(later(500)).unwrap();
        assert!(gap >= Duration::from_millis(500) && gap < Duration::from_millis(700), "{gap:?}");
        // A second request while pending keeps the earlier start.
        std::thread::sleep(Duration::from_millis(20));
        w.pending();
        assert!(w.stall(later(500)).unwrap() >= Duration::from_millis(520));
        // A step restarts the gap.
        w.stepped();
        assert!(w.stall(later(100)).unwrap() < Duration::from_millis(200));
        // Paused: no gap; the end of the pause restarts it.
        let pause = w.pause();
        assert_eq!(w.stall(later(10_000)), None);
        std::thread::sleep(Duration::from_millis(50));
        drop(pause);
        assert!(w.stall(Instant::now()).unwrap() < Duration::from_millis(40));
        w.idle();
        assert_eq!(w.stall(later(10_000)), None);
        assert!(w.sample(Instant::now()).last_step_age_s.unwrap() >= 0.05);
    }
}
