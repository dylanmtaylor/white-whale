//! How `serve` ends (code review API pass 2, docs/notes/code-review-api-pass2-2026-12-13.md).
//!
//! - **N1, drain deadline.** A graceful stop (SIGTERM, SIGINT) lets open requests finish for
//!   `WW_SHUTDOWN_DRAIN_S` (default 120 s, below Compose's 4 min `stop_grace_period`), then closes
//!   the remaining connections, so the inference thread is joined and the prefix tier flushes
//!   before Docker's SIGKILL. A second signal during the drain shortens the rest to
//!   [`SECOND_SIGNAL_DRAIN`]. The exit code is unchanged: 0 for a stop.
//! - **N3, busy worker on the fault exit.** When the inference thread is still busy after the
//!   fault wait (stuck in the driver), the process ends with `_exit(1)`: no `atexit` handlers, no
//!   static destructors (the CUDA runtime's among them), which could block on a lock the stuck
//!   thread holds. The branch where the thread finished returns normally.
//! - **Pass 3, Q1, a stop with a stuck inference thread.** The stop arm ends the same way as the
//!   fault arm ([`finish_worker`]): a bounded wait for the thread, then (still busy) the host-only
//!   prefix flush and `_exit(0)`. A stop stays exit 0; a fault that began during the drain takes
//!   the fault arm (exit 1).

use anyhow::{anyhow, Result};
use std::{
    future::Future,
    io::Write,
    time::{Duration, Instant},
};

/// Default `WW_SHUTDOWN_DRAIN_S`.
pub(super) const DEFAULT_DRAIN_S: u64 = 120;
const MAX_DRAIN_S: u64 = 86_400;
/// What remains of the drain after a second stop signal.
pub(super) const SECOND_SIGNAL_DRAIN: Duration = Duration::from_secs(5);
/// After the connections were told to close: how long the listener task may take to end.
pub(super) const CLOSE_WAIT: Duration = Duration::from_secs(5);

/// `WW_SHUTDOWN_DRAIN_S`: `None` = no deadline (0), else how long a stop waits for open requests.
pub(super) fn parse_drain(raw: Option<&str>) -> Result<Option<Duration>> {
    let seconds = match raw.map(str::trim).filter(|v| !v.is_empty()) {
        None => DEFAULT_DRAIN_S,
        Some(v) => v
            .parse::<u64>()
            .ok()
            .filter(|s| *s <= MAX_DRAIN_S)
            .ok_or_else(|| {
                anyhow!("WW_SHUTDOWN_DRAIN_S must be a whole number of seconds from 0 to {MAX_DRAIN_S} (0 = no deadline), got {v:?}")
            })?,
    };
    Ok((seconds > 0).then(|| Duration::from_secs(seconds)))
}

/// How the drain ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Drained {
    /// Every connection finished within the deadline.
    Clean,
    /// The deadline passed; the remaining connections were closed and the listener ended.
    Closed,
    /// The listener did not end within [`CLOSE_WAIT`] after the close (no result).
    Abandoned,
}

/// Waits for the listener task `server` after a graceful stop began: until it ends, or until
/// `limit` passes (shortened to [`SECOND_SIGNAL_DRAIN`] when `again` resolves: a second signal),
/// then calls `close` (every remaining connection closes) and waits [`CLOSE_WAIT`] more.
pub(super) async fn drain<S: Future + Unpin>(
    server: &mut S,
    limit: Option<Duration>,
    again: impl Future<Output = ()>,
    close: impl FnOnce(),
) -> (Option<S::Output>, Drained) {
    tokio::pin!(again);
    let mut deadline = limit.map(|d| tokio::time::Instant::now() + d);
    let mut signalled = false;
    loop {
        let wait = async {
            match deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            out = &mut *server => return (Some(out), Drained::Clean),
            () = wait => break,
            () = &mut again, if !signalled => {
                signalled = true;
                let short = tokio::time::Instant::now() + SECOND_SIGNAL_DRAIN;
                deadline = Some(deadline.map_or(short, |at| at.min(short)));
                eprintln!("second stop signal: closing open connections within {} s", SECOND_SIGNAL_DRAIN.as_secs());
            }
        }
    }
    eprintln!("shutdown: drain deadline passed (WW_SHUTDOWN_DRAIN_S): closing the remaining connections");
    close();
    match tokio::time::timeout(CLOSE_WAIT, &mut *server).await {
        Ok(out) => (Some(out), Drained::Closed),
        Err(_) => (None, Drained::Abandoned),
    }
}

/// What the fault exit does once the inference thread had its bounded wait (review N3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AfterFault {
    /// The thread ended: join it and return the error (normal process exit).
    Join,
    /// Still busy: end the process with `_exit(1)`, skipping exit handlers ([`hard_exit`]).
    HardExit,
}

/// Waits up to `wait` for `finished()` (polled every `poll`) and decides the fault exit's path.
pub(super) fn wait_for_worker(finished: impl Fn() -> bool, wait: Duration, poll: Duration) -> AfterFault {
    let deadline = Instant::now() + wait;
    while !finished() && Instant::now() < deadline {
        std::thread::sleep(poll);
    }
    if finished() {
        AfterFault::Join
    } else {
        AfterFault::HardExit
    }
}

/// How `serve` ends with the inference thread (pass 3, Q1: one sequence for the stop and the fault
/// arm).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Finish {
    /// The thread ended: join it and return normally.
    Join,
    /// Still busy after the wait and the flush: end the process with `_exit(status)` ([`hard_exit`]).
    HardExit(i32),
}

/// The bounded end of the inference thread, shared by the stop arm (`status` 0) and the fault arm
/// (`status` 1): wait up to `wait` for `finished()`; when the thread is still busy, run `flush`
/// (the host-only prefix flush, `crate::prefix::persist::flush_process`) once, then decide again: a
/// thread that ended meanwhile is joined, else the process takes [`Finish::HardExit`].
pub(super) fn finish_worker(
    finished: impl Fn() -> bool,
    wait: Duration,
    poll: Duration,
    status: i32,
    flush: impl FnOnce(),
) -> Finish {
    if wait_for_worker(&finished, wait, poll) == AfterFault::Join {
        return Finish::Join;
    }
    flush();
    if finished() {
        Finish::Join
    } else {
        Finish::HardExit(status)
    }
}

extern "C" {
    /// POSIX `_exit` (libc, linked by std): ends the process without `atexit` handlers or flushes.
    fn _exit(status: i32) -> !;
}

/// Flush stdout and stderr, then end the process at once with `status` (review N3).
pub(super) fn hard_exit(status: i32) -> ! {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: `_exit` takes no pointers and never returns.
    unsafe { _exit(status) }
}

#[cfg(test)]
mod tests;
