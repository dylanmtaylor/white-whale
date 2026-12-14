//! Engine liveness behind `GET /health` (review H1, docs/notes/code-review-api-2026-12-13.md).
//!
//! - The inference thread marks the engine down when it panics or exits while serving (not after
//!   the listener began a normal stop), and when the model reports
//!   a lasting GPU fault (`BatchEngine::fault`).
//! - `GET /health` then answers 503 `{"status":"down","reason":...}`; `/metrics` `health` mirrors it.
//! - `serve` stops the listener `WW_FAULT_EXIT_SECONDS` after the fault (default 30; 0 = only
//!   report) and returns an error, so the process exits non-zero and `restart: always` restarts it.

use anyhow::{anyhow, Result};
use std::time::Duration;
use tokio::sync::watch;

/// Default `WW_FAULT_EXIT_SECONDS`.
pub(super) const DEFAULT_FAULT_EXIT_SECONDS: u64 = 30;
/// After the fault shutdown starts: how long open connections may take to finish.
pub(super) const DRAIN: Duration = Duration::from_secs(10);
/// After the listener stopped on a fault: how long the inference thread may take to leave its loop
/// and drop the engine (the prefix tier writes its pending persists in that drop).
pub(super) const FLUSH_WAIT: Duration = Duration::from_secs(30);
/// Review N2 (docs/notes/code-review-prefix-pass2-2026-12-13.md): the inference thread is still busy
/// after `FLUSH_WAIT` (stuck in a faulted device): how long the exit waits for the prefix tier's
/// parked and pending disk writes, which `crate::prefix::persist::flush_process` runs host-only.
pub(super) const PERSIST_FLUSH_WAIT: Duration = Duration::from_secs(20);

/// The log line of a stuck exit (the fault exit, or a stop with a stuck inference thread: pass 3,
/// Q1): the inference thread did not finish within `FLUSH_WAIT`; what the host-only flush of the
/// prefix tier wrote (`flushed`: `None` = no serving tier). `context` names the exit. The one
/// "still busy" mention of the exit (pass 3, L1: it used to be logged twice).
pub(super) fn stuck_flush_line(context: &str, flushed: Option<crate::prefix::persist::Drained>) -> String {
    let busy = format!("{context}: inference thread still busy after {} s", FLUSH_WAIT.as_secs());
    match flushed {
        None => format!("{busy}; no prefix tier to flush"),
        Some(d) if d.left == 0 => format!(
            "{busy}; the prefix tier's disk writes finished ({} deferred written)",
            d.parked
        ),
        Some(d) => format!(
            "{busy}; {} prefix disk writes still pending after {} s are lost ({} deferred queued; their \
             temporary files are removed at the next boot)",
            d.left,
            PERSIST_FLUSH_WAIT.as_secs(),
            d.parked
        ),
    }
}

/// The context of the stuck-exit log lines: the stop arm (exit 0) or the fault exit (exit 1).
pub(super) fn stuck_context(status: i32) -> &'static str {
    if status == 0 {
        "stop with a stuck inference thread"
    } else {
        "fault exit"
    }
}

/// Up until the first `mark_down`; the first reason wins.
pub(super) struct Liveness {
    down: watch::Sender<Option<String>>,
}
impl Default for Liveness {
    fn default() -> Self {
        Self { down: watch::channel(None).0 }
    }
}
impl std::fmt::Debug for Liveness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Liveness").field("down", &*self.down.borrow()).finish()
    }
}
impl Liveness {
    /// Mark the engine down (first reason wins; one log line).
    pub(super) fn mark_down(&self, reason: impl Into<String>) {
        let reason = reason.into();
        let changed = self.down.send_if_modified(|d| {
            if d.is_some() {
                return false;
            }
            *d = Some(reason.clone());
            true
        });
        if changed {
            eprintln!("engine down: {reason} (GET /health answers 503)");
        }
    }
    pub(super) fn is_up(&self) -> bool {
        self.down.borrow().is_none()
    }
    /// Why the engine is down; None while it is up.
    pub(super) fn reason(&self) -> Option<String> {
        self.down.borrow().clone()
    }
    /// `/metrics` `health`: what `GET /health` answers.
    pub(super) fn health(&self) -> super::live::Health {
        match self.reason() {
            None => super::live::Health::default(),
            Some(reason) => super::live::Health { status: 503, ok: false, reason: Some(reason) },
        }
    }
    /// Resolves once the engine is down.
    pub(super) async fn wait_down(&self) {
        let mut rx = self.down.subscribe();
        // The sender lives in `self`, so the channel cannot close while we wait.
        let _ = rx.wait_for(Option::is_some).await;
    }
}

/// `WW_FAULT_EXIT_SECONDS`: `None` = never exit (0), else the grace before the exit.
pub(super) fn parse_fault_exit(raw: Option<&str>) -> Result<Option<Duration>> {
    let seconds = match raw.map(str::trim).filter(|v| !v.is_empty()) {
        None => DEFAULT_FAULT_EXIT_SECONDS,
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|s| *s <= 86_400)
            .ok_or_else(|| anyhow!("WW_FAULT_EXIT_SECONDS must be a whole number of seconds from 0 to 86400, got {v:?}"))?,
    };
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

/// Resolves when the listener must stop because the engine is down: `grace` after the fault.
/// Never resolves with `grace == None` (`WW_FAULT_EXIT_SECONDS=0`: report only).
pub(super) async fn fault_shutdown(liveness: &Liveness, grace: Option<Duration>) {
    let Some(grace) = grace else { return std::future::pending().await };
    liveness.wait_down().await;
    tokio::time::sleep(grace).await;
}

/// Pass 3, Q2: the step watchdog's check at `now`: marks the engine down (reason "step hang")
/// when work is pending and no engine call returned for `bound`. True when it marked it down.
pub(super) fn check_step_hang(
    liveness: &Liveness,
    watch: &crate::step_watch::StepWatch,
    bound: Duration,
    now: std::time::Instant,
) -> bool {
    match watch.stall(now) {
        Some(gap) if gap >= bound && liveness.is_up() => {
            liveness.mark_down(format!(
                "step hang: no inference step completed for {} s with requests pending (WW_STEP_HANG_S={})",
                gap.as_secs(),
                bound.as_secs()
            ));
            true
        }
        _ => false,
    }
}

/// How often the step watchdog looks: once a second, more often for a short test bound.
pub(super) fn step_tick(bound: Duration) -> Duration {
    (bound / 4).clamp(Duration::from_millis(10), Duration::from_secs(1))
}

/// Pass 3, Q2: the liveness tick for step progress. Runs on the serving runtime (no thread of its
/// own) from the moment the engine serves; ends once the engine is down (whatever the cause), at
/// once with `bound == None` (`WW_STEP_HANG_S=0`). A hang then takes the fault path: `/health`
/// 503, admissions refused, the exit after `WW_FAULT_EXIT_SECONDS` with the busy-thread hard exit.
pub(super) async fn step_watchdog(
    liveness: std::sync::Arc<Liveness>,
    watch: std::sync::Arc<crate::step_watch::StepWatch>,
    bound: Option<Duration>,
) {
    let Some(bound) = bound else { return };
    let mut tick = tokio::time::interval(step_tick(bound));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    while liveness.is_up() {
        tick.tick().await;
        if check_step_hang(&liveness, &watch, bound, std::time::Instant::now()) {
            return;
        }
    }
}

/// What `serve` returns once the listener stopped: an error (the process exits non-zero, so the
/// restart policy restarts it) when the engine was down as the listener began to stop and the
/// fault exit is on. `down` is `Liveness::reason` read at that moment, not later: the worker's exit
/// after a normal SIGTERM stop is no fault (review F1).
pub(super) fn exit_result(down: Option<&str>, grace: Option<Duration>) -> Result<()> {
    match (down, grace) {
        (Some(reason), Some(_)) => Err(anyhow!("engine down, exiting so the restart policy restarts it: {reason}")),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_reason_wins_and_health_turns_503() {
        let l = Liveness::default();
        assert!(l.is_up());
        assert_eq!((l.health().status, l.health().ok), (200, true));
        l.mark_down("inference thread panicked: boom");
        l.mark_down("later reason");
        assert!(!l.is_up());
        let h = l.health();
        assert_eq!((h.status, h.ok, h.reason.as_deref()), (503, false, Some("inference thread panicked: boom")));
    }

    #[test]
    fn fault_exit_parses_default_zero_and_rejects_garbage() {
        assert_eq!(parse_fault_exit(None).unwrap(), Some(Duration::from_secs(30)));
        assert_eq!(parse_fault_exit(Some("")).unwrap(), Some(Duration::from_secs(30)));
        assert_eq!(parse_fault_exit(Some("0")).unwrap(), None);
        assert_eq!(parse_fault_exit(Some("5")).unwrap(), Some(Duration::from_secs(5)));
        for bad in ["-1", "1.5", "x", "86401"] {
            assert!(parse_fault_exit(Some(bad)).is_err(), "{bad}");
        }
    }

    /// The exit decision without exiting: the shutdown future resolves `grace` after the fault and
    /// `serve`'s result is then an error; with the exit off it never resolves and the result is Ok.
    #[test]
    fn fault_shutdown_fires_after_the_grace_and_only_when_enabled() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let l = std::sync::Arc::new(Liveness::default());
            let grace = Some(Duration::from_millis(50));
            // Up: nothing fires.
            let idle = tokio::time::timeout(Duration::from_millis(100), fault_shutdown(&l, grace)).await;
            assert!(idle.is_err());
            assert!(exit_result(l.reason().as_deref(), grace).is_ok());
            let l2 = l.clone();
            let waiter = tokio::spawn(async move { fault_shutdown(&l2, grace).await });
            tokio::time::sleep(Duration::from_millis(20)).await;
            let marked = std::time::Instant::now();
            l.mark_down("GPU fault: test");
            tokio::time::timeout(Duration::from_secs(5), waiter).await.unwrap().unwrap();
            assert!(marked.elapsed() >= Duration::from_millis(50));
            assert!(exit_result(l.reason().as_deref(), grace).unwrap_err().to_string().contains("GPU fault: test"));
            // WW_FAULT_EXIT_SECONDS=0: report only.
            let never = tokio::time::timeout(Duration::from_millis(100), fault_shutdown(&l, None)).await;
            assert!(never.is_err());
            assert!(exit_result(l.reason().as_deref(), None).is_ok());
            // Review F1: the decision uses the state when the listener began to stop; a later
            // `mark_down` (the worker leaving after a normal SIGTERM stop) is not a fault exit.
            let clean = Liveness::default();
            let at_stop = clean.reason();
            clean.mark_down("inference thread exited while serving (job queue closed)");
            assert!(exit_result(at_stop.as_deref(), grace).is_ok());
        });
    }
}
