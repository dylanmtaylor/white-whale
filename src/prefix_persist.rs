//! `WW_PREFIX_PERSIST_THREADS`, `WW_PREFIX_PERSIST_QUEUE`,
//! `WW_PREFIX_PERSIST_MIB`: the bounded pool that writes disk prefix
//! snapshots off the serving thread (code review P6,
//! docs/notes/code-review-prefix-2026-12-13.md).
//!
//! Before, every disk store spawned its own thread holding a clone of the
//! image; the threads queued on the tier's directory lock without a bound,
//! and an image the RAM tier had evicted (or kept out) stayed alive in its
//! waiting thread, outside the RAM budget and outside `/metrics`.
//!
//! Now:
//!
//! - **Workers.** At most `WW_PREFIX_PERSIST_THREADS` (default 2) threads
//!   write; they start when work arrives and end when the queue is empty.
//!   Each persist still takes the directory lock for its trim and write, so
//!   the lock semantics are unchanged (writes to one tier are serialised).
//! - **Bound.** At most `WW_PREFIX_PERSIST_QUEUE` (default 8) persists are
//!   accepted and not finished (waiting or writing), holding at most
//!   `WW_PREFIX_PERSIST_MIB` (default 2048) of image bytes. One image larger
//!   than the budget is accepted when nothing else is pending, so a large
//!   snapshot is never refused for good.
//! - **Refusal.** A store that does not fit is not written now: the caller
//!   keeps it in RAM only (`/metrics` `prefix_disk_io.persist_refused`) and
//!   retries it from the RAM bytes when the pool has room, or at exit
//!   (`persist_deferred_written`; `persist_deferred_dropped` when the entry
//!   left RAM first).
//! - **Accounting.** A persist's bytes count until its write ends (success,
//!   error or panic); `/metrics` `prefix_disk_io` shows the pending count and
//!   bytes and their peaks.
//! - **Parked writes** (review N2, docs/notes/code-review-prefix-pass2-2026-12-13.md):
//!   a refused persist is parked here with its bytes until the tier retries
//!   it (`park` / `unpark`), so that a fault exit can still write it while
//!   the inference thread is stuck (`flush_process`).
//! - **Overflow** (review N3): a parked write whose entry has to leave RAM
//!   (or never entered it) is written beyond the bounds, within a second
//!   budget of `WW_PREFIX_PERSIST_MIB` (`persist_overflow`).
//! - **Failures** (review N4): a failed write is counted (`persist_failed`)
//!   and handed back with its bytes (`take_failed`); the tier keeps the key
//!   RAM-only and retries it with a backoff.
//!
//! All three values are read at each store, so they are runtime-switchable;
//! a lower bound takes effect as pending persists finish.
use anyhow::{bail, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

pub(crate) const THREADS_DEFAULT: usize = 2;
pub(crate) const THREADS_MAX: usize = 8;
pub(crate) const QUEUE_DEFAULT: usize = 8;
pub(crate) const QUEUE_MAX: usize = 64;
pub(crate) const MIB_DEFAULT: usize = 2048;
pub(crate) const MIB_MAX: usize = 1 << 20;
/// `WW_PREFIX_DISK_TOUCH_S` default and bound (0 = off).
pub(crate) const TOUCH_S_DEFAULT: u64 = 60;
pub(crate) const TOUCH_S_MAX: u64 = 86_400;

/// A positive decimal integer without sign or leading zero in `lo..=hi`.
fn parse_int(name: &str, value: Option<&str>, default: u64, lo: u64, hi: u64) -> Result<u64> {
    match value.map(str::trim) {
        None | Some("") => Ok(default),
        Some(v) => match v.parse::<u64>() {
            Ok(n) if (lo..=hi).contains(&n)
                && v.bytes().all(|b| b.is_ascii_digit())
                && (v == "0" || !v.starts_with('0')) =>
            {
                Ok(n)
            }
            _ => bail!("{name} must be an integer in {lo}..={hi}, got {v:?}"),
        },
    }
}

/// `WW_PREFIX_PERSIST_THREADS`: unset or empty = 2; else 1..=8.
pub(crate) fn parse_threads(value: Option<&str>) -> Result<usize> {
    parse_int("WW_PREFIX_PERSIST_THREADS", value, THREADS_DEFAULT as u64, 1, THREADS_MAX as u64).map(|n| n as usize)
}
/// `WW_PREFIX_PERSIST_QUEUE`: unset or empty = 8; else 1..=64.
pub(crate) fn parse_queue(value: Option<&str>) -> Result<usize> {
    parse_int("WW_PREFIX_PERSIST_QUEUE", value, QUEUE_DEFAULT as u64, 1, QUEUE_MAX as u64).map(|n| n as usize)
}
/// `WW_PREFIX_PERSIST_MIB`: unset or empty = 2048; else 1..=1048576.
pub(crate) fn parse_mib(value: Option<&str>) -> Result<usize> {
    parse_int("WW_PREFIX_PERSIST_MIB", value, MIB_DEFAULT as u64, 1, MIB_MAX as u64).map(|n| n as usize)
}
/// `WW_PREFIX_DISK_TOUCH_S`: unset or empty = 60; 0 = off; else up to 86400.
pub(crate) fn parse_touch_s(value: Option<&str>) -> Result<u64> {
    parse_int("WW_PREFIX_DISK_TOUCH_S", value, TOUCH_S_DEFAULT, 0, TOUCH_S_MAX)
}

/// Runtime-flag validators and encoders (`src/runtime_flags.rs` FLAGS).
pub(crate) fn valid_threads(v: &str) -> bool {
    parse_threads(Some(v)).is_ok() && v.trim() == v && !v.is_empty()
}
pub(crate) fn encode_threads(v: Option<&str>) -> u64 {
    parse_threads(v).unwrap_or(THREADS_DEFAULT) as u64
}
pub(crate) fn valid_queue(v: &str) -> bool {
    parse_queue(Some(v)).is_ok() && v.trim() == v && !v.is_empty()
}
pub(crate) fn encode_queue(v: Option<&str>) -> u64 {
    parse_queue(v).unwrap_or(QUEUE_DEFAULT) as u64
}
pub(crate) fn valid_mib(v: &str) -> bool {
    parse_mib(Some(v)).is_ok() && v.trim() == v && !v.is_empty()
}
pub(crate) fn encode_mib(v: Option<&str>) -> u64 {
    parse_mib(v).unwrap_or(MIB_DEFAULT) as u64
}
pub(crate) fn valid_touch_s(v: &str) -> bool {
    parse_touch_s(Some(v)).is_ok() && v.trim() == v && !v.is_empty()
}
pub(crate) fn encode_touch_s(v: Option<&str>) -> u64 {
    parse_touch_s(v).unwrap_or(TOUCH_S_DEFAULT)
}

/// A bad value fails the boot (`PrefixCache::new`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_threads(var("WW_PREFIX_PERSIST_THREADS").as_deref())?;
    parse_queue(var("WW_PREFIX_PERSIST_QUEUE").as_deref())?;
    parse_mib(var("WW_PREFIX_PERSIST_MIB").as_deref())?;
    parse_touch_s(var("WW_PREFIX_DISK_TOUCH_S").as_deref())?;
    Ok(())
}

fn boot() -> (Limits, u64) {
    static BOOT: OnceLock<(Limits, u64)> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        (
            Limits {
                threads: parse_threads(var("WW_PREFIX_PERSIST_THREADS").as_deref()).unwrap_or(THREADS_DEFAULT),
                queue: parse_queue(var("WW_PREFIX_PERSIST_QUEUE").as_deref()).unwrap_or(QUEUE_DEFAULT),
                bytes: parse_mib(var("WW_PREFIX_PERSIST_MIB").as_deref()).unwrap_or(MIB_DEFAULT) << 20,
            },
            parse_touch_s(var("WW_PREFIX_DISK_TOUCH_S").as_deref()).unwrap_or(TOUCH_S_DEFAULT),
        )
    })
}

/// The persist bounds in effect now (a runtime override wins). Read at each store.
pub(crate) fn limits_now() -> Limits {
    use crate::runtime_flags::{PREFIX_PERSIST_MIB, PREFIX_PERSIST_QUEUE, PREFIX_PERSIST_THREADS};
    let b = boot().0;
    Limits {
        threads: PREFIX_PERSIST_THREADS.get().map_or(b.threads, |v| v as usize),
        queue: PREFIX_PERSIST_QUEUE.get().map_or(b.queue, |v| v as usize),
        bytes: PREFIX_PERSIST_MIB.get().map_or(b.bytes, |v| (v as usize) << 20),
    }
}

/// `WW_PREFIX_DISK_TOUCH_S` in effect now (a runtime override wins). Read
/// at each RAM hit.
pub(crate) fn touch_s_now() -> u64 {
    crate::runtime_flags::PREFIX_DISK_TOUCH_S.get().unwrap_or_else(|| boot().1)
}

/// The persist bounds: worker threads, pending persists, pending bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Limits {
    pub threads: usize,
    pub queue: usize,
    pub bytes: usize,
}

/// A tier key (`crate::prefix::Key`): failures and parked writes are named by it.
pub(crate) type Tag = [u8; 32];

/// A failed write: the error text and the image bytes, handed back to the
/// tier (`take_failed`) so it can keep them in RAM and retry (review N4).
pub(crate) struct Failure {
    pub error: String,
    pub data: Option<bytes::Bytes>,
}

/// One persist: `Ok` when written (or not needed), `Err` when the write failed.
pub(crate) type Write = Box<dyn FnOnce() -> std::result::Result<(), Failure> + Send>;

/// How a persist is admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admit {
    /// Within `Limits` (`queue`, `bytes`); a refusal is counted.
    Bounded,
    /// Beyond the bounds, within a second budget of `Limits::bytes` for such
    /// persists together (review N3: a deferred checkpoint that has to leave
    /// RAM). A refusal is not counted here (the caller counts the loss).
    Overflow,
}

struct Queued {
    key: Option<Tag>,
    bytes: usize,
    overflow: bool,
    job: Write,
    /// Disconnects once the persist's accounting (and failure) is recorded.
    done: Option<std::sync::mpsc::Sender<()>>,
}

#[derive(Default)]
struct State {
    jobs: VecDeque<Queued>,
    /// Persists accepted and not finished (waiting or writing), and their bytes.
    pending: usize,
    pending_bytes: usize,
    /// The part of `pending_bytes` admitted as `Admit::Overflow`.
    overflow_bytes: usize,
    /// Worker threads running.
    workers: usize,
    /// Refused persists parked until their retry (review N2): the tier's
    /// deferred writes with their bytes (`Bytes` clones of the RAM entries,
    /// so no extra memory while the entry stays in RAM). Kept here, not in
    /// the tier, so that a fault exit can write them while the inference
    /// thread is stuck (`flush_process`).
    parked: HashMap<Tag, (usize, Write)>,
    /// Failed writes the tier has not collected yet (review N4).
    failed: Vec<(Tag, Failure)>,
}

#[derive(Default)]
pub(crate) struct Shared {
    state: Mutex<State>,
    /// Signalled whenever a persist finishes.
    done: Condvar,
}

/// The persist pool of one prefix tier.
#[derive(Default)]
pub(crate) struct Persister {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

fn lock(shared: &Shared) -> std::sync::MutexGuard<'_, State> {
    shared.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// The serving tier's pool (`register_process`), for `flush_process`.
static PROCESS: Mutex<Option<std::sync::Weak<Shared>>> = Mutex::new(None);

/// Start a worker if fewer than `threads` run. `Err(())`: no thread could
/// be started and none runs (the caller writes inline).
fn spawn_worker(shared: &Arc<Shared>, threads: usize) -> std::result::Result<Option<JoinHandle<()>>, ()> {
    let mut st = lock(shared);
    if st.workers >= threads.max(1) || st.jobs.is_empty() {
        return Ok(None);
    }
    st.workers += 1;
    drop(st);
    let worker = shared.clone();
    match std::thread::Builder::new().name("ww-prefix-persist".into()).spawn(move || work(&worker)) {
        Ok(h) => Ok(Some(h)),
        Err(error) => {
            eprintln!("prefix persist thread: {error}");
            let mut st = lock(shared);
            st.workers -= 1;
            if st.workers == 0 {
                Err(())
            } else {
                Ok(None)
            }
        }
    }
}

impl Persister {
    /// Queue `job` (a persist of `bytes` image bytes) under `limits`.
    /// `Some(done)`: accepted; `done` disconnects when the job has ended.
    /// `None`: refused (the queue or the byte budget is full); counted.
    /// Tests; the tier submits named writes (`submit_write`).
    #[cfg(test)]
    pub(crate) fn submit(
        &mut self,
        bytes: usize,
        limits: Limits,
        job: impl FnOnce() + Send + 'static,
    ) -> Option<std::sync::mpsc::Receiver<()>> {
        let job: Write = Box::new(move || {
            job();
            Ok(())
        });
        self.submit_write(None, bytes, limits, Admit::Bounded, job).ok()
    }

    /// `submit` of a write named `key` (its failure comes back through
    /// `take_failed`) under `admit`. `Err(job)`: refused, the job comes back
    /// unrun (a `Bounded` refusal is counted).
    pub(crate) fn submit_write(
        &mut self,
        key: Option<Tag>,
        bytes: usize,
        limits: Limits,
        admit: Admit,
        job: Write,
    ) -> std::result::Result<std::sync::mpsc::Receiver<()>, Write> {
        self.handles.retain(|h| !h.is_finished());
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let mut st = lock(&self.shared);
        let accept = match admit {
            Admit::Bounded => {
                let over_bytes = st.pending > 0 && st.pending_bytes.saturating_add(bytes) > limits.bytes;
                st.pending < limits.queue && !over_bytes
            }
            Admit::Overflow => st.overflow_bytes.saturating_add(bytes) <= limits.bytes,
        };
        if !accept {
            if admit == Admit::Bounded {
                stats::REFUSED.fetch_add(1, Relaxed);
            }
            return Err(job);
        }
        let overflow = admit == Admit::Overflow;
        st.jobs.push_back(Queued { key, bytes, overflow, job, done: Some(tx) });
        st.pending += 1;
        st.pending_bytes += bytes;
        if overflow {
            st.overflow_bytes += bytes;
            stats::OVERFLOW.fetch_add(1, Relaxed);
        }
        stats::ACCEPTED.fetch_add(1, Relaxed);
        stats::publish(&st);
        drop(st);
        self.start_workers(limits.threads);
        Ok(rx)
    }

    fn start_workers(&mut self, threads: usize) {
        match spawn_worker(&self.shared, threads) {
            Ok(Some(h)) => self.handles.push(h),
            Ok(None) => (),
            // No worker at all: write on this thread rather than never.
            Err(()) => work_inline(&self.shared),
        }
    }

    /// Whether `submit(bytes, limits, ..)` would accept now (no refusal counted).
    pub(crate) fn fits(&self, bytes: usize, limits: Limits) -> bool {
        let st = lock(&self.shared);
        let over_bytes = st.pending > 0 && st.pending_bytes.saturating_add(bytes) > limits.bytes;
        st.pending < limits.queue && !over_bytes
    }

    /// Park a refused write of `bytes` under `key` until `unpark` (a retry or
    /// a drop), `flush_parked` (exit) or `flush_process` (fault exit).
    /// Replaces an earlier parked write of the key.
    pub(crate) fn park(&self, key: Tag, bytes: usize, job: Write) {
        lock(&self.shared).parked.insert(key, (bytes, job));
    }
    /// Take `key`'s parked write back (to submit it, or to drop it).
    pub(crate) fn unpark(&self, key: &Tag) -> Option<(usize, Write)> {
        lock(&self.shared).parked.remove(key)
    }
    /// The size of `key`'s parked write.
    pub(crate) fn parked_bytes(&self, key: &Tag) -> Option<usize> {
        lock(&self.shared).parked.get(key).map(|(n, _)| *n)
    }
    /// Queue every parked write beyond the bounds (exit). Returns how many.
    pub(crate) fn flush_parked(&mut self, threads: usize) -> usize {
        let n = flush_parked_in(&self.shared);
        if n > 0 {
            self.start_workers(threads);
        }
        n
    }

    /// Failed writes since the last call: (key, error and image bytes).
    pub(crate) fn take_failed(&self) -> Vec<(Tag, Failure)> {
        std::mem::take(&mut lock(&self.shared).failed)
    }
    /// Persists accepted and not finished, or failures not collected: the
    /// tier has work for its idle tick (`PrefixCache::idle_work`).
    pub(crate) fn busy(&self) -> bool {
        let st = lock(&self.shared);
        st.pending > 0 || !st.failed.is_empty()
    }

    /// This pool is the serving tier's: `flush_process` writes its parked
    /// and pending persists at a fault exit.
    pub(crate) fn register_process(&self) {
        *PROCESS.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&self.shared));
    }

    /// `flush_process` on this pool (tests: the process registration is global).
    #[cfg(test)]
    pub(crate) fn drain(&self, threads: usize, timeout: std::time::Duration) -> Drained {
        drain_shared(&self.shared, threads, timeout)
    }

    /// Wait until every accepted persist has ended, then join the workers.
    pub(crate) fn finish(&mut self) {
        let mut st = lock(&self.shared);
        while st.pending > 0 {
            st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        drop(st);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }

    /// Tests: (pending, pending bytes, workers).
    #[cfg(test)]
    pub(crate) fn counts(&self) -> (usize, usize, usize) {
        let st = lock(&self.shared);
        (st.pending, st.pending_bytes, st.workers)
    }
}

impl Drop for Persister {
    fn drop(&mut self) {
        self.finish();
    }
}

fn flush_parked_in(shared: &Shared) -> usize {
    let mut st = lock(shared);
    let parked: Vec<_> = st.parked.drain().collect();
    let n = parked.len();
    for (key, (bytes, job)) in parked {
        st.jobs.push_back(Queued { key: Some(key), bytes, overflow: false, job, done: None });
        st.pending += 1;
        st.pending_bytes += bytes;
        stats::ACCEPTED.fetch_add(1, Relaxed);
    }
    stats::publish(&st);
    n
}

/// What a fault-exit flush did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Drained {
    /// Parked (deferred) writes it queued.
    pub parked: usize,
    /// Persists still pending at its bound (abandoned by the exit).
    pub left: usize,
}

fn drain_shared(shared: &Arc<Shared>, threads: usize, timeout: std::time::Duration) -> Drained {
    let parked = flush_parked_in(shared);
    // Detached workers: the process exits after this.
    for _ in 0..threads.max(1) {
        if spawn_worker(shared, threads).is_err() {
            work_inline(shared);
            break;
        }
    }
    let deadline = std::time::Instant::now() + timeout;
    let mut st = lock(shared);
    while st.pending > 0 {
        let now = std::time::Instant::now();
        if now >= deadline {
            break;
        }
        st = shared.done.wait_timeout(st, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
    }
    let left = st.pending;
    stats::ABANDONED.fetch_add(left as u64, Relaxed);
    if let Some((_, first)) = st.failed.first() {
        eprintln!("prefix tier: {} disk writes failed during the exit flush (first: {})", st.failed.len(), first.error);
    }
    Drained { parked, left }
}

/// Review N2: the fault exit (`src/api.rs`, the inference thread still busy
/// after `liveness::FLUSH_WAIT`) writes the serving tier's parked (deferred)
/// persists and waits up to `timeout` for every pending one. The writes are
/// host-only, so a thread stuck in a faulted GPU does not block them.
/// `None`: no serving tier.
pub(crate) fn flush_process(timeout: std::time::Duration) -> Option<Drained> {
    let shared = PROCESS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|w| w.upgrade())?;
    Some(drain_shared(&shared, limits_now().threads, timeout))
}

/// A worker: run queued persists until none is left, then end.
fn work(shared: &Shared) {
    loop {
        let mut st = lock(shared);
        let Some(job) = st.jobs.pop_front() else {
            st.workers -= 1;
            return;
        };
        drop(st);
        run(shared, job);
    }
}

/// No worker could be started: run what is queued on the caller.
fn work_inline(shared: &Shared) {
    loop {
        let next = lock(shared).jobs.pop_front();
        let Some(job) = next else { return };
        run(shared, job);
    }
}

/// One persist; its accounting is released however it ends, and a failure
/// is recorded for the tier before `done` disconnects.
fn run(shared: &Shared, queued: Queued) {
    let Queued { key, bytes, overflow, job, done } = queued;
    let failure = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)) {
        Ok(Ok(())) => None,
        Ok(Err(failure)) => {
            stats::FAILED.fetch_add(1, Relaxed);
            Some(failure)
        }
        Err(_) => {
            stats::PANICKED.fetch_add(1, Relaxed);
            eprintln!("prefix persist panicked");
            None
        }
    };
    let mut st = lock(shared);
    if let (Some(key), Some(failure)) = (key, failure) {
        st.failed.push((key, failure));
    }
    st.pending -= 1;
    st.pending_bytes -= bytes;
    if overflow {
        st.overflow_bytes -= bytes;
    }
    stats::FINISHED.fetch_add(1, Relaxed);
    stats::publish(&st);
    drop(st);
    drop(done);
    shared.done.notify_all();
}

/// `/metrics` `prefix_disk_io` (process-wide: one tier).
pub(crate) mod stats {
    use super::*;

    pub(super) static ACCEPTED: AtomicU64 = AtomicU64::new(0);
    pub(super) static FINISHED: AtomicU64 = AtomicU64::new(0);
    pub(super) static REFUSED: AtomicU64 = AtomicU64::new(0);
    pub(super) static PANICKED: AtomicU64 = AtomicU64::new(0);
    pub(super) static FAILED: AtomicU64 = AtomicU64::new(0);
    pub(super) static OVERFLOW: AtomicU64 = AtomicU64::new(0);
    pub(super) static ABANDONED: AtomicU64 = AtomicU64::new(0);
    static GIVEN_UP: AtomicU64 = AtomicU64::new(0);
    static TRIM_SKIPPED: AtomicU64 = AtomicU64::new(0);
    static INFLIGHT_UPGRADES: AtomicU64 = AtomicU64::new(0);
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static PENDING_BYTES: AtomicU64 = AtomicU64::new(0);
    static PEAK_PENDING: AtomicU64 = AtomicU64::new(0);
    static PEAK_PENDING_BYTES: AtomicU64 = AtomicU64::new(0);
    static TOUCHES: AtomicU64 = AtomicU64::new(0);
    static DURABLE_UPGRADES: AtomicU64 = AtomicU64::new(0);
    static DEFERRED_WRITTEN: AtomicU64 = AtomicU64::new(0);
    static DEFERRED_DROPPED: AtomicU64 = AtomicU64::new(0);
    /// Set when a disk tier is configured (`PrefixCache::new`).
    static DISK_TIER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    pub(super) fn publish(st: &State) {
        PENDING.store(st.pending as u64, Relaxed);
        PENDING_BYTES.store(st.pending_bytes as u64, Relaxed);
        PEAK_PENDING.fetch_max(st.pending as u64, Relaxed);
        PEAK_PENDING_BYTES.fetch_max(st.pending_bytes as u64, Relaxed);
    }
    /// A RAM hit refreshed its disk file's mtime (`WW_PREFIX_DISK_TOUCH_S`).
    pub(crate) fn touched() {
        TOUCHES.fetch_add(1, Relaxed);
    }
    /// A durable store found its key in RAM as a RAM-only entry and wrote
    /// that entry to disk (review P5).
    pub(crate) fn durable_upgrade() {
        DURABLE_UPGRADES.fetch_add(1, Relaxed);
    }
    /// A refused persist was retried from RAM and accepted.
    pub(crate) fn deferred_written() {
        DEFERRED_WRITTEN.fetch_add(1, Relaxed);
    }
    /// A refused persist's entry left RAM before its retry and the overflow
    /// budget was full: no copy is left.
    pub(crate) fn deferred_dropped() {
        DEFERRED_DROPPED.fetch_add(1, Relaxed);
    }
    /// A write failed `MAX_ATTEMPTS` times: no more retries (review N4).
    pub(crate) fn given_up() {
        GIVEN_UP.fetch_add(1, Relaxed);
    }
    /// A durable store found a RAM-only store of its key in flight and made
    /// it durable (review N5).
    pub(crate) fn inflight_upgrade() {
        INFLIGHT_UPGRADES.fetch_add(1, Relaxed);
    }
    #[cfg(test)]
    pub(crate) fn inflight_upgrades() -> u64 {
        INFLIGHT_UPGRADES.load(Relaxed)
    }
    /// The disk trim could not remove a snapshot file and skipped it (review N4).
    pub(crate) fn trim_skipped() {
        TRIM_SKIPPED.fetch_add(1, Relaxed);
    }
    /// Tests: (failed, given up, overflow, trim skipped).
    #[cfg(test)]
    pub(crate) fn failure_counts() -> (u64, u64, u64, u64) {
        (FAILED.load(Relaxed), GIVEN_UP.load(Relaxed), OVERFLOW.load(Relaxed), TRIM_SKIPPED.load(Relaxed))
    }
    #[cfg(test)]
    pub(crate) fn deferred_counts() -> (u64, u64) {
        (DEFERRED_WRITTEN.load(Relaxed), DEFERRED_DROPPED.load(Relaxed))
    }
    #[cfg(test)]
    pub(crate) fn refused() -> u64 {
        REFUSED.load(Relaxed)
    }
    pub(crate) fn set_disk_tier(on: bool) {
        DISK_TIER.store(on, Relaxed);
    }

    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
    pub(crate) struct Stats {
        /// `WW_PREFIX_PERSIST_THREADS`, `_QUEUE`, `_MIB` (as bytes) and `WW_PREFIX_DISK_TOUCH_S` in effect.
        pub persist_threads: u64,
        pub persist_queue: u64,
        pub persist_budget_bytes: u64,
        pub disk_touch_s: u64,
        /// Persists accepted, finished (written, failed or panicked) and refused (stored RAM-only).
        pub persist_accepted: u64,
        pub persist_finished: u64,
        pub persist_refused: u64,
        pub persist_panicked: u64,
        /// Writes that failed (ENOSPC, EIO, a read-only file system): the key stays RAM-only and is retried
        /// with a backoff; `persist_given_up`: keys left RAM-only after `MAX_ATTEMPTS` failed writes.
        pub persist_failed: u64,
        pub persist_given_up: u64,
        /// Deferred checkpoints that had to leave RAM (or never entered it) and were written beyond the
        /// pool bounds, within a second budget of `WW_PREFIX_PERSIST_MIB`.
        pub persist_overflow: u64,
        /// Persists still pending when a fault exit stopped waiting for them.
        pub persist_abandoned: u64,
        /// Snapshot files the disk trim could not remove and skipped (counted against the limit).
        pub trim_skipped: u64,
        /// Persists waiting or writing now, their image bytes, and the most at once.
        pub persist_pending: u64,
        pub persist_pending_bytes: u64,
        pub peak_persist_pending: u64,
        pub peak_persist_pending_bytes: u64,
        /// RAM hits that refreshed their disk file's mtime.
        pub disk_touches: u64,
        /// Durable stores that wrote a RAM-only entry of the same key to disk.
        pub durable_upgrades: u64,
        /// Durable stores that found a RAM-only store of the same key in flight and made it durable.
        pub inflight_durable_upgrades: u64,
        /// Refused persists later written from their parked bytes, and those lost: their entry left RAM and the
        /// overflow budget was full.
        pub persist_deferred_written: u64,
        pub persist_deferred_dropped: u64,
    }

    /// Present when a disk tier is configured or a persist was accepted.
    pub(crate) fn stats() -> Option<Stats> {
        if !DISK_TIER.load(Relaxed) && ACCEPTED.load(Relaxed) == 0 {
            return None;
        }
        let l = super::limits_now();
        Some(Stats {
            persist_threads: l.threads as u64,
            persist_queue: l.queue as u64,
            persist_budget_bytes: l.bytes as u64,
            disk_touch_s: super::touch_s_now(),
            persist_accepted: ACCEPTED.load(Relaxed),
            persist_finished: FINISHED.load(Relaxed),
            persist_refused: REFUSED.load(Relaxed),
            persist_panicked: PANICKED.load(Relaxed),
            persist_failed: FAILED.load(Relaxed),
            persist_given_up: GIVEN_UP.load(Relaxed),
            persist_overflow: OVERFLOW.load(Relaxed),
            persist_abandoned: ABANDONED.load(Relaxed),
            trim_skipped: TRIM_SKIPPED.load(Relaxed),
            persist_pending: PENDING.load(Relaxed),
            persist_pending_bytes: PENDING_BYTES.load(Relaxed),
            peak_persist_pending: PEAK_PENDING.load(Relaxed),
            peak_persist_pending_bytes: PEAK_PENDING_BYTES.load(Relaxed),
            disk_touches: TOUCHES.load(Relaxed),
            durable_upgrades: DURABLE_UPGRADES.load(Relaxed),
            inflight_durable_upgrades: INFLIGHT_UPGRADES.load(Relaxed),
            persist_deferred_written: DEFERRED_WRITTEN.load(Relaxed),
            persist_deferred_dropped: DEFERRED_DROPPED.load(Relaxed),
        })
    }
}

#[cfg(test)]
#[path = "prefix_persist_tests.rs"]
mod tests;
