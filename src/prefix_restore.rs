//! `WW_PREFIX_RESTORE_ASYNC` and `WW_PREFIX_RESTORE_READERS`: disk prefix
//! restores read and verified off the scheduler thread, in parallel, from the
//! moment a request is queued (docs/notes/context-restore-400k-2026-12-13.md,
//! E1, and its "Built" section).
//!
//! Without the flag a disk restore runs inside `PrefixCache::restore_at` on
//! the scheduler thread: `read_exact` of the whole snapshot plus SHA-256 over
//! it (0.42-0.51 s at ~401k tokens), one admission after another, with both
//! GPUs idle.
//!
//! With the flag:
//!
//! - **Start.** When a job enters the scheduler's waiting list,
//!   `Model::prefetch_restore` computes the admission's restore candidates (the
//!   same function `start_request` uses) and `PrefixCache::prefetch` walks them
//!   deepest first, as `restore_at` does. A key in the RAM tier (or an
//!   asynchronous store in flight) ends the walk with nothing to do; the first
//!   key with a disk file gets a reader (or joins the reader already reading
//!   it). The reader runs `PrefixCache::read_file`, the exact function the
//!   synchronous path calls: size and identity checks, the whole payload, its
//!   SHA-256 against the header.
//! - **Ordering guarantee.** A job holding a [`Ticket`] is not runnable
//!   (`Waiting::runnable`) until the ticket's read has landed (bytes or an
//!   error), so it is never admitted to prefill before its bytes exist. Other
//!   jobs and resident sessions keep running meanwhile; admission order among
//!   ready jobs is unchanged (FIFO), only a job whose read is in flight is
//!   passed over.
//! - **Use.** At admission `restore_at` walks the candidates exactly as before.
//!   At each position it checks RAM first (as before), then the staged bytes of
//!   that key ([`Pool::take`]), then the disk file (as before). Staged bytes go
//!   through the same decode and the same `remember` as a synchronous disk hit,
//!   so the same bytes are restored (SHA-256 checked) and the tiers end in the
//!   same state.
//! - **Failure.** A read that failed (or bytes that do not decode) fall through
//!   to the synchronous path for that key, which reads the file again and, if
//!   it is still bad, discards it and continues with the next shallower
//!   candidate: exactly today's fallback, down to a cold prefill.
//! - **Bound.** A reader slot is held from the read's start until its bytes are
//!   taken by an admission or dropped (the job was admitted elsewhere, cancelled
//!   or restored deeper from RAM). At most `WW_PREFIX_RESTORE_READERS` slots
//!   exist (reads in flight plus landed bytes not yet taken), so staging is at
//!   most that many snapshot images (0.72 GB each at ~401k tokens). A job that
//!   finds every slot busy is retried when one frees; if it is admitted before
//!   that, it reads synchronously as today (`/metrics` `sync_reads`).
//! - **Runtime switch.** Both flags are read when a job is queued (and the
//!   readers limit again at each retry). Turning the flag off leaves started
//!   reads to finish; their bytes are still used by their admission.
//! - **Generations** (code review P2, docs/notes/code-review-prefix-2026-12-13.md).
//!   Each slot carries the ticket number of the read that created it. A reader
//!   lands only in the slot it was started for: when every ticket of a read
//!   dropped mid-read and the same key was queued again (a new slot, a new
//!   read), the old reader drops its bytes and frees its thread count instead
//!   of filling the new slot.
//! - **Panics** (review P10). A panic inside a read is caught and lands as a
//!   failed read (`/metrics` `panicked`): the job is admitted and reads
//!   synchronously, and the reader's count is released.
//!
//! `WW_PREFIX_QUEUE_PIN` ([`QueuePins`], docs/notes/context-restore-400k-2026-12-13.md
//! §10): when the same walk finds the deepest present candidate in RAM (or an
//! asynchronous store in flight to it), the job pins that key and its DSpark
//! sidecar key until its hold drops (after `start` at admission, or with the
//! job when it is cancelled). `PrefixCache::remember` never picks a pinned
//! key as a victim, so another admission's disk image can no longer evict a
//! queued job's RAM hit and turn it into a synchronous disk read (session Y,
//! A1: two such reads). One pin per queued job; the queue pins hold at most
//! 3/4 of the RAM tier. Works with or without `WW_PREFIX_RESTORE_ASYNC`.
//!
//! `WW_PREFIX_RESTORE_DIRECT` (src/prefix_direct.rs): the readers' (and the
//! synchronous path's) snapshot reads use `O_DIRECT`; same checks, same bytes.
use super::Key;
use anyhow::{bail, Result};
use bytes::Bytes;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `WW_PREFIX_RESTORE_READERS` default and bounds.
pub(crate) const READERS_DEFAULT: usize = 6;
pub(crate) const READERS_MAX: usize = 16;

/// `WW_PREFIX_RESTORE_ASYNC`: unset, empty or `0` = off; `1` = on.
pub(crate) fn parse_async(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_RESTORE_ASYNC must be 0 or 1, got {other:?}"),
    }
}

/// `WW_PREFIX_RESTORE_READERS`: unset or empty = 6; else 1..=16.
pub(crate) fn parse_readers(value: Option<&str>) -> Result<usize> {
    match value.map(str::trim) {
        None | Some("") => Ok(READERS_DEFAULT),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=READERS_MAX).contains(&n) && !v.starts_with('0') && v.bytes().all(|b| b.is_ascii_digit()) => Ok(n),
            _ => bail!("WW_PREFIX_RESTORE_READERS must be an integer in 1..={READERS_MAX}, got {v:?}"),
        },
    }
}

/// Runtime-flag validators and encoders (`src/runtime_flags.rs` FLAGS).
pub(crate) fn valid_readers(v: &str) -> bool {
    parse_readers(Some(v)).is_ok() && v.trim() == v
}
pub(crate) fn encode_readers(v: Option<&str>) -> u64 {
    parse_readers(v).unwrap_or(READERS_DEFAULT) as u64
}

fn boot() -> (bool, usize) {
    static BOOT: OnceLock<(bool, usize)> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        (
            parse_async(var("WW_PREFIX_RESTORE_ASYNC").as_deref()).unwrap_or(false),
            parse_readers(var("WW_PREFIX_RESTORE_READERS").as_deref()).unwrap_or(READERS_DEFAULT),
        )
    })
}

/// A bad value fails the boot (`PrefixCache::new`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_async(var("WW_PREFIX_RESTORE_ASYNC").as_deref())?;
    parse_readers(var("WW_PREFIX_RESTORE_READERS").as_deref())?;
    parse_queue_pin(var("WW_PREFIX_QUEUE_PIN").as_deref())?;
    Ok(())
}

/// `WW_PREFIX_RESTORE_ASYNC` in effect now (a runtime override wins). Read
/// when a job is queued.
pub(crate) fn async_now() -> bool {
    crate::runtime_flags::PREFIX_RESTORE_ASYNC.flag().unwrap_or_else(|| boot().0)
}

/// `WW_PREFIX_RESTORE_READERS` in effect now. Read at each reader start.
pub(crate) fn readers_now() -> usize {
    crate::runtime_flags::PREFIX_RESTORE_READERS.get().map_or_else(|| boot().1, |v| v as usize)
}

/// What a read produced: the verified payload and the reader's wall time, or
/// the error text.
pub(crate) type Landed = std::result::Result<(Bytes, Duration), String>;

/// `WW_PREFIX_QUEUE_PIN`: unset, empty or `0` = off; `1` = on.
pub(crate) fn parse_queue_pin(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_QUEUE_PIN must be 0 or 1, got {other:?}"),
    }
}

/// `WW_PREFIX_QUEUE_PIN` in effect now (a runtime override wins). Read when
/// a job is queued.
pub(crate) fn queue_pin_now() -> bool {
    static BOOT: OnceLock<bool> = OnceLock::new();
    crate::runtime_flags::PREFIX_QUEUE_PIN.flag().unwrap_or_else(|| {
        *BOOT.get_or_init(|| parse_queue_pin(crate::env::var("WW_PREFIX_QUEUE_PIN").ok().as_deref()).unwrap_or(false))
    })
}

/// `WW_PREFIX_QUEUE_PIN`: the RAM entries queued jobs will restore at their
/// admission, with the number of queued jobs naming each. `PrefixCache`
/// never evicts a key in this set (`PrefixCache::pinned`); a [`QueuePin`]
/// adds its keys and removes them when it drops (the job was admitted,
/// cancelled or failed). Cloning shares the set. Each key also keeps its
/// size when pinned (an asynchronous store in flight: its bound), so that
/// the cap counts pins whose bytes are not in RAM yet.
#[derive(Clone, Default)]
pub(crate) struct QueuePins {
    keys: Arc<Mutex<HashMap<Key, (usize, usize)>>>,
}

/// One queued job's hold on its admission's RAM entries (the target
/// snapshot and its DSpark sidecar). Dropping it releases them.
pub(crate) struct QueuePin {
    keys: Vec<Key>,
    pins: QueuePins,
}

impl QueuePins {
    pub(crate) fn contains(&self, key: &Key) -> bool {
        self.keys.lock().unwrap().contains_key(key)
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.lock().unwrap().is_empty()
    }
    /// Tests: the pinned keys now (each once).
    #[cfg(test)]
    pub(crate) fn keys(&self) -> Vec<Key> {
        self.keys.lock().unwrap().keys().copied().collect()
    }
    /// Each pinned key once with the size recorded when it was pinned.
    pub(crate) fn entries(&self) -> Vec<(Key, usize)> {
        self.keys.lock().unwrap().iter().map(|(k, &(_, bytes))| (*k, bytes)).collect()
    }
    /// The bytes the queue pins hold: each key once, its size in RAM now
    /// (`in_ram`), else the size recorded when it was pinned.
    pub(crate) fn held_bytes(&self, in_ram: impl Fn(&Key) -> Option<usize>) -> usize {
        self.keys.lock().unwrap().iter().map(|(k, &(_, bytes))| in_ram(k).unwrap_or(bytes)).sum()
    }
    /// Pin `keys` (each with its size, or its bound while not in RAM) for
    /// one queued job.
    pub(crate) fn pin(&self, keys: Vec<(Key, usize)>) -> QueuePin {
        let mut map = self.keys.lock().unwrap();
        for &(k, bytes) in &keys {
            let e = map.entry(k).or_insert((0, bytes));
            e.0 += 1;
            e.1 = e.1.max(bytes);
        }
        let keys: Vec<Key> = keys.into_iter().map(|(k, _)| k).collect();
        stats::QPIN_TAKEN.fetch_add(1, Relaxed);
        stats::QPIN_HELD.fetch_add(1, Relaxed);
        stats::QPIN_PEAK.fetch_max(stats::QPIN_HELD.load(Relaxed), Relaxed);
        drop(map);
        QueuePin { keys, pins: self.clone() }
    }
}

impl QueuePin {
    #[cfg(test)]
    pub(crate) fn keys(&self) -> &[Key] {
        &self.keys
    }
}

impl Drop for QueuePin {
    fn drop(&mut self) {
        let mut map = self.pins.keys.lock().unwrap();
        for k in &self.keys {
            if let Some((n, _)) = map.get_mut(k) {
                *n -= 1;
                if *n == 0 {
                    map.remove(k);
                }
            }
        }
        stats::QPIN_RELEASED.fetch_add(1, Relaxed);
        stats::QPIN_HELD.fetch_sub(1, Relaxed);
    }
}

/// The answer to a prefetch.
pub(crate) enum Prefetch {
    /// Nothing to read: no candidate, the deepest present one is in RAM, or
    /// the disk tier is off.
    NotNeeded,
    /// `WW_PREFIX_QUEUE_PIN`: the deepest present candidate is in RAM (or an
    /// asynchronous store in flight) and stays there until the job's
    /// admission: nothing to read, nothing to wait for.
    Pinned(QueuePin),
    /// A read of the deepest present candidate is in flight or has landed.
    Started(Ticket),
    /// Every reader slot is busy: retry when one frees (`Pool::has_room`).
    Full,
}

struct Slot {
    /// The read that created this slot (`State::next_gen`): only that
    /// reader lands here, and only that read's tickets release it.
    gen: u64,
    /// Tickets naming this key.
    refs: usize,
    landed: bool,
    result: Option<Landed>,
    landed_at: Option<Instant>,
}

#[derive(Default)]
struct State {
    slots: HashMap<Key, Slot>,
    /// Reader threads running (a dropped slot's thread still counts).
    reading: usize,
    /// Landed results held in slots (not yet taken or dropped), and their bytes.
    staged: usize,
    staged_bytes: usize,
    /// The last slot generation handed out.
    next_gen: u64,
}

impl State {
    fn slot(&self, key: &Key, gen: u64) -> Option<&Slot> {
        self.slots.get(key).filter(|s| s.gen == gen)
    }
    fn slot_mut(&mut self, key: &Key, gen: u64) -> Option<&mut Slot> {
        self.slots.get_mut(key).filter(|s| s.gen == gen)
    }
    /// A read of generation `gen` ended with `result`: it fills its own slot
    /// if that still exists, else its bytes are dropped. Either way its
    /// thread count is released.
    fn land(&mut self, key: &Key, gen: u64, result: Landed) {
        self.reading -= 1;
        let failed = result.is_err();
        let bytes = result.as_ref().map_or(0, |(b, _)| b.len());
        if let Some(slot) = self.slot_mut(key, gen) {
            slot.landed = true;
            slot.landed_at = Some(Instant::now());
            slot.result = Some(result);
            self.staged += 1;
            self.staged_bytes += bytes;
            if failed {
                stats::FAILED.fetch_add(1, Relaxed);
            } else {
                stats::LANDED.fetch_add(1, Relaxed);
            }
        } else {
            // Every ticket of this read was dropped meanwhile (counted as
            // unused there), and the key may have a newer read: drop the
            // bytes, never fill another generation's slot.
            stats::STALE.fetch_add(1, Relaxed);
            if failed {
                stats::FAILED.fetch_add(1, Relaxed);
            }
        }
        stats::publish(self);
    }
}

/// The pool lock. A panic never happens while it is held (reads run
/// outside it), but a poisoned lock is still usable: the counters are only
/// changed in whole steps under it.
fn lock(state: &Mutex<State>) -> std::sync::MutexGuard<'_, State> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

/// The reader slots of one prefix tier. Cloning shares them.
#[derive(Clone, Default)]
pub(crate) struct Pool {
    state: Arc<Mutex<State>>,
}

/// One queued job's claim on a read. While it lives the slot (and its landed
/// bytes) stays; dropping the last ticket of a key frees both.
pub(crate) struct Ticket {
    key: Key,
    gen: u64,
    state: Arc<Mutex<State>>,
    created: Instant,
}

impl Ticket {
    /// The read has landed (bytes or an error): the job may be admitted.
    pub(crate) fn ready(&self) -> bool {
        lock(&self.state).slot(&self.key, self.gen).is_some_and(|s| s.landed)
    }
    /// From this ticket's creation to the read's landing (so far, while in
    /// flight): the admission wait the read caused.
    pub(crate) fn waited(&self) -> Duration {
        let st = lock(&self.state);
        let end = st.slot(&self.key, self.gen).and_then(|s| s.landed_at).unwrap_or_else(Instant::now);
        end.saturating_duration_since(self.created)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut st = lock(&self.state);
        let Some(slot) = st.slot_mut(&self.key, self.gen) else { return };
        slot.refs -= 1;
        if slot.refs > 0 {
            return;
        }
        let slot = st.slots.remove(&self.key).unwrap();
        if let Some(result) = slot.result {
            st.staged -= 1;
            if let Ok((bytes, _)) = &result {
                st.staged_bytes -= bytes.len();
            }
            stats::UNUSED.fetch_add(1, Relaxed);
        } else if !slot.landed {
            // The reader still runs; it finds no slot of its generation and
            // drops its bytes.
            stats::UNUSED.fetch_add(1, Relaxed);
        }
        stats::publish(&st);
    }
}

impl Pool {
    /// A free reader slot under `limit` (reads in flight + landed bytes held).
    pub(crate) fn has_room(&self, limit: usize) -> bool {
        let st = lock(&self.state);
        st.reading + st.staged < limit
    }

    /// A new ticket on the read of `key` already started (in flight or
    /// landed, bytes not yet taken), if any.
    pub(crate) fn join(&self, key: &Key) -> Option<Ticket> {
        let mut st = lock(&self.state);
        let slot = st.slots.get_mut(key)?;
        let gen = slot.gen;
        // A landed slot whose bytes were taken holds nothing to join: the
        // bytes are in the RAM tier now (or failed and were read again).
        if slot.landed && slot.result.is_none() {
            return None;
        }
        slot.refs += 1;
        stats::JOINED.fetch_add(1, Relaxed);
        Some(Ticket { key: *key, gen, state: self.state.clone(), created: Instant::now() })
    }

    /// Start reading `key` with `read` on its own thread, if fewer than
    /// `limit` slots are taken. The caller has checked `join` first.
    pub(crate) fn start<D: Into<Bytes> + 'static>(
        &self,
        key: Key,
        limit: usize,
        read: impl FnOnce() -> Result<D> + Send + 'static,
    ) -> Prefetch {
        let mut st = lock(&self.state);
        if st.slots.contains_key(&key) {
            drop(st);
            return self.join(&key).map_or(Prefetch::NotNeeded, Prefetch::Started);
        }
        if st.reading + st.staged >= limit {
            stats::FULL.fetch_add(1, Relaxed);
            return Prefetch::Full;
        }
        let now = Instant::now();
        st.next_gen += 1;
        let gen = st.next_gen;
        st.slots.insert(key, Slot { gen, refs: 1, landed: false, result: None, landed_at: None });
        st.reading += 1;
        stats::STARTED.fetch_add(1, Relaxed);
        stats::publish(&st);
        drop(st);
        let state = self.state.clone();
        let spawned = std::thread::Builder::new().name("ww-prefix-read".into()).spawn(move || {
            let begun = Instant::now();
            // Review P10: a panic in the read (or in the conversion) lands as
            // a failed read; the slot, the thread count and the job are
            // released as for an I/O error.
            let read = std::panic::AssertUnwindSafe(move || -> Result<Bytes> { read().map(Into::into) });
            let result = match std::panic::catch_unwind(read) {
                Ok(Ok(data)) => Ok((data, begun.elapsed())),
                Ok(Err(e)) => Err(format!("{e:#}")),
                Err(panic) => {
                    stats::PANICKED.fetch_add(1, Relaxed);
                    let what = panic
                        .downcast_ref::<&str>()
                        .map(|s| s.to_string())
                        .or_else(|| panic.downcast_ref::<String>().cloned())
                        .unwrap_or_default();
                    eprintln!("prefix reader panicked: {what}");
                    Err(format!("prefix reader panicked: {what}"))
                }
            };
            if let Ok((_, took)) = &result {
                stats::READ_US.fetch_add(took.as_micros() as u64, Relaxed);
            }
            lock(&state).land(&key, gen, result);
        });
        if let Err(error) = spawned {
            // No thread: the slot lands at once with the error, so the job is
            // admitted and reads synchronously.
            lock(&self.state).land(&key, gen, Err(format!("prefix reader thread: {error}")));
        }
        Prefetch::Started(Ticket { key, gen, state: self.state.clone(), created: now })
    }

    /// The landed result of `key`, taken out of its slot (the slot stays,
    /// empty, until its tickets drop). `None` when no read of `key` landed or
    /// its result was taken already.
    pub(crate) fn take(&self, key: &Key) -> Option<Landed> {
        let mut st = lock(&self.state);
        let result = st.slots.get_mut(key)?.result.take()?;
        st.staged -= 1;
        if let Ok((bytes, _)) = &result {
            st.staged_bytes -= bytes.len();
        }
        stats::publish(&st);
        Some(result)
    }

    /// Tests: (readers running, landed results held, their bytes, slots).
    #[cfg(test)]
    fn counts(&self) -> (usize, usize, usize, usize) {
        let st = lock(&self.state);
        (st.reading, st.staged, st.staged_bytes, st.slots.len())
    }
}

/// `/metrics` `prefix_restore_async` and its counters (process-wide: one tier).
pub(crate) mod stats {
    use super::*;

    pub(super) static STARTED: AtomicU64 = AtomicU64::new(0);
    pub(super) static JOINED: AtomicU64 = AtomicU64::new(0);
    pub(super) static LANDED: AtomicU64 = AtomicU64::new(0);
    pub(super) static FAILED: AtomicU64 = AtomicU64::new(0);
    pub(super) static UNUSED: AtomicU64 = AtomicU64::new(0);
    pub(super) static FULL: AtomicU64 = AtomicU64::new(0);
    pub(super) static READ_US: AtomicU64 = AtomicU64::new(0);
    pub(super) static STALE: AtomicU64 = AtomicU64::new(0);
    pub(super) static PANICKED: AtomicU64 = AtomicU64::new(0);
    static CONSUMED: AtomicU64 = AtomicU64::new(0);
    static SYNC_READS: AtomicU64 = AtomicU64::new(0);
    static SYNC_READ_US: AtomicU64 = AtomicU64::new(0);
    static WAIT_US: AtomicU64 = AtomicU64::new(0);
    static WAITS: AtomicU64 = AtomicU64::new(0);
    static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
    static PEAK_IN_FLIGHT: AtomicU64 = AtomicU64::new(0);
    static STAGING: AtomicU64 = AtomicU64::new(0);
    static PEAK_STAGING: AtomicU64 = AtomicU64::new(0);
    pub(super) static QPIN_TAKEN: AtomicU64 = AtomicU64::new(0);
    pub(super) static QPIN_RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(super) static QPIN_HELD: AtomicU64 = AtomicU64::new(0);
    pub(super) static QPIN_PEAK: AtomicU64 = AtomicU64::new(0);
    static QPIN_CAPPED: AtomicU64 = AtomicU64::new(0);
    static QPIN_KEPT_OUT: AtomicU64 = AtomicU64::new(0);

    /// `WW_PREFIX_QUEUE_PIN`: a pin refused because the queue pins would
    /// hold more than their share of the RAM tier.
    pub(crate) fn queue_pin_capped() {
        QPIN_CAPPED.fetch_add(1, Relaxed);
    }
    /// `WW_PREFIX_QUEUE_PIN`: an insert into a full RAM tier found a
    /// queue-pinned entry there (which it may not evict).
    pub(crate) fn queue_pin_kept() {
        QPIN_KEPT_OUT.fetch_add(1, Relaxed);
    }

    /// `/metrics` `prefix_queue_pin`.
    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
    pub(crate) struct QueuePinStats {
        pub enabled: bool,
        /// Queued jobs that pinned their admission's RAM entries, and pins released (admitted, cancelled).
        pub taken: u64,
        pub released: u64,
        /// Pins refused at the cap (3/4 of the RAM tier held by queue pins).
        pub capped: u64,
        /// Inserts into a full RAM tier that found queue-pinned entries (not victims).
        pub evictions_refused: u64,
        /// Jobs holding a pin now, and the most at once.
        pub held: u64,
        pub peak_held: u64,
    }

    /// Present when `WW_PREFIX_QUEUE_PIN` is set (environment or runtime) or a pin was taken.
    pub(crate) fn queue_pin_stats() -> Option<QueuePinStats> {
        let set = crate::runtime_flags::PREFIX_QUEUE_PIN.get().is_some()
            || crate::env::var_os("WW_PREFIX_QUEUE_PIN").is_some();
        if !set && QPIN_TAKEN.load(Relaxed) == 0 {
            return None;
        }
        Some(QueuePinStats {
            enabled: super::queue_pin_now(),
            taken: QPIN_TAKEN.load(Relaxed),
            released: QPIN_RELEASED.load(Relaxed),
            capped: QPIN_CAPPED.load(Relaxed),
            evictions_refused: QPIN_KEPT_OUT.load(Relaxed),
            held: QPIN_HELD.load(Relaxed),
            peak_held: QPIN_PEAK.load(Relaxed),
        })
    }

    pub(super) fn publish(st: &State) {
        IN_FLIGHT.store(st.reading as u64, Relaxed);
        PEAK_IN_FLIGHT.fetch_max(st.reading as u64, Relaxed);
        STAGING.store(st.staged_bytes as u64, Relaxed);
        PEAK_STAGING.fetch_max(st.staged_bytes as u64, Relaxed);
    }
    /// An admission restored from staged bytes.
    pub(crate) fn consumed() {
        CONSUMED.fetch_add(1, Relaxed);
    }
    /// A disk restore read on the scheduler thread while the flag was on.
    pub(crate) fn sync_read(took: Duration) {
        if super::async_now() {
            SYNC_READS.fetch_add(1, Relaxed);
            SYNC_READ_US.fetch_add(took.as_micros() as u64, Relaxed);
        }
    }
    /// A job admitted after waiting for its read (`Ticket::waited`).
    pub(crate) fn waited(wait: Duration) {
        WAITS.fetch_add(1, Relaxed);
        WAIT_US.fetch_add(wait.as_micros() as u64, Relaxed);
    }

    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
    pub(crate) struct Stats {
        pub enabled: bool,
        pub readers: usize,
        /// Reads started, and tickets that joined a read already started.
        pub started: u64,
        pub joined: u64,
        /// Reads that landed verified bytes / failed (size, identity, SHA-256, I/O).
        pub landed: u64,
        pub failed: u64,
        /// Admissions that restored from staged bytes.
        pub consumed: u64,
        /// Reads whose bytes no admission used (dropped: restored deeper from
        /// RAM, cancelled, or other candidates).
        pub unused: u64,
        /// Prefetches refused because every reader slot was busy (retried).
        pub full: u64,
        /// Reads that ended after every ticket of theirs was dropped (bytes
        /// dropped, never landed in a newer read's slot; review P2).
        pub stale: u64,
        /// Reads that panicked (landed as failed reads; review P10).
        pub panicked: u64,
        /// Disk restores read on the scheduler thread while the flag was on, and their ms.
        pub sync_reads: u64,
        pub sync_read_ms: f64,
        /// Reader wall time of the landed reads (read + SHA-256), ms in total.
        pub read_ms: f64,
        /// Admissions that waited for a read, and their total wait (queue to landing), ms.
        pub waits: u64,
        pub wait_ms: f64,
        pub in_flight: u64,
        pub peak_in_flight: u64,
        pub staging_bytes: u64,
        pub peak_staging_bytes: u64,
    }

    /// Present when `WW_PREFIX_RESTORE_ASYNC` is set (environment or runtime)
    /// or a read was started.
    pub(crate) fn stats() -> Option<Stats> {
        let set = crate::runtime_flags::PREFIX_RESTORE_ASYNC.get().is_some()
            || crate::env::var_os("WW_PREFIX_RESTORE_ASYNC").is_some();
        if !set && STARTED.load(Relaxed) == 0 {
            return None;
        }
        let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e3;
        Some(Stats {
            enabled: super::async_now(),
            readers: super::readers_now(),
            started: STARTED.load(Relaxed),
            joined: JOINED.load(Relaxed),
            landed: LANDED.load(Relaxed),
            failed: FAILED.load(Relaxed),
            consumed: CONSUMED.load(Relaxed),
            unused: UNUSED.load(Relaxed),
            full: FULL.load(Relaxed),
            stale: STALE.load(Relaxed),
            panicked: PANICKED.load(Relaxed),
            sync_reads: SYNC_READS.load(Relaxed),
            sync_read_ms: ms(&SYNC_READ_US),
            read_ms: ms(&READ_US),
            waits: WAITS.load(Relaxed),
            wait_ms: ms(&WAIT_US),
            in_flight: IN_FLIGHT.load(Relaxed),
            peak_in_flight: PEAK_IN_FLIGHT.load(Relaxed),
            staging_bytes: STAGING.load(Relaxed),
            peak_staging_bytes: PEAK_STAGING.load(Relaxed),
        })
    }
}

#[cfg(test)]
#[path = "prefix_restore_tests.rs"]
mod tests;
