//! `WW_PREFIX_STORE_ASYNC=1` (docs/notes/prompt-owner-rebalance-2026-12-08.md §3):
//! a prefix-checkpoint store becomes D2H copies on each device's store stream
//! into a pinned image laid out exactly as `encode_snapshot` writes it, an
//! assembly into the entry's `Vec` on a worker thread, and a publication into
//! the prefix tier once the bytes have landed (`PrefixCache::land`).
//!
//! Lifetime and reuse (every point the synchronous store relied on):
//! - **Window rings** are overwritten by the very next chunk of the same
//!   session: the legacy stream of each ring's device waits for the ring
//!   copies (`ds4_store_mark(guard = 1)`) before that chunk is enqueued.
//! - **Compressed rows** are append-only below the stored length; a growth
//!   frees the old buffer with `cudaFree`, which waits for the device, and
//!   the engine thread waits for every store copy on the host at the end of
//!   the chunk that follows the store point (`Model::finish_store_copies`),
//!   before any other operation (decode, suspend, drop) can touch the session.
//! - **Readers of the tier** (restore, the prefix-wait probe, the DSpark
//!   sidecar, a later store) see the entry exactly when it is published:
//!   `PrefixCache` lands every in-flight store (blocking) before a lookup, and
//!   `best_present` counts an in-flight key as present.
//! - **Pinned slots** are reused only after their worker copied the image out
//!   (`busy`), and their GPU copies were waited for before the worker started.
//! - The store streams are not registered with the allocator's stream
//!   tracking: they touch no pooled or transient allocation, and a registered
//!   stream would make every pooled buffer freed after a store point wait for
//!   the whole store copy before its reuse.
use anyhow::{ensure, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

unsafe extern "C" {
    fn ds4_store_begin(dev: i32) -> i32;
    fn ds4_store_window(dev: i32, handle: *mut c_void, start: i32, rows: i32, host: *mut c_void) -> i32;
    fn ds4_store_copy(dev: i32, src: *const c_void, host: *mut c_void, bytes: usize) -> i32;
    fn ds4_store_mark(dev: i32, event: *mut *mut c_void, guard: i32) -> i32;
    fn ds4_store_wait(event: *mut c_void) -> i32;
    fn ds4_store_drain(dev: i32) -> i32;
    fn ds4_store_pinned_alloc(out: *mut *mut c_void, bytes: usize) -> i32;
    fn ds4_store_pinned_free(ptr: *mut c_void);
}

fn cuda(code: i32, op: &str) -> Result<()> {
    ensure!(code == 0, "CUDA {op} failed with error {code}");
    Ok(())
}

/// One part of a snapshot image, at its byte offset in the image.
pub(crate) enum CopyPart {
    /// Bytes already on the host (header, host-resident rows, pending rows).
    Host(Vec<u8>),
    /// A window ring's live suffix in chronological order (`rows` rows that
    /// start at absolute position `start`).
    Window { dev: i32, ring: *mut c_void, start: usize, rows: usize },
    /// A device range (compressed values or index keys).
    Device { dev: i32, src: *const c_void, bytes: usize },
}

impl CopyPart {
    pub(crate) fn bytes(&self) -> usize {
        match self {
            CopyPart::Host(b) => b.len(),
            CopyPart::Window { rows, .. } => rows * crate::attention::WINDOW_ROW_BYTES,
            CopyPart::Device { bytes, .. } => *bytes,
        }
    }
    fn device(&self) -> Option<i32> {
        match self {
            CopyPart::Host(_) => None,
            CopyPart::Window { dev, .. } | CopyPart::Device { dev, .. } => Some(*dev),
        }
    }
}

/// The parts of one image in payload order; they tile `[0, len)`.
pub(crate) struct CopyPlan {
    pub len: usize,
    pub parts: Vec<(usize, CopyPart)>,
}

impl CopyPlan {
    /// Parts tile the image exactly, in order (checked before any copy).
    pub(crate) fn check(&self) -> Result<()> {
        let mut at = 0;
        for (offset, part) in &self.parts {
            ensure!(*offset == at, "snapshot plan gap at {at}");
            at += part.bytes();
        }
        ensure!(at == self.len, "snapshot plan covers {at} of {} bytes", self.len);
        Ok(())
    }

    /// Per device, in ascending device order: the window parts (copied first,
    /// then guarded) and the device parts, each in payload order.
    pub(crate) fn schedule(&self) -> Vec<(i32, Vec<usize>, Vec<usize>)> {
        let mut devices: Vec<i32> = self.parts.iter().filter_map(|(_, p)| p.device()).collect();
        devices.sort_unstable();
        devices.dedup();
        devices
            .into_iter()
            .map(|d| {
                let windows = (0..self.parts.len())
                    .filter(|&i| matches!(self.parts[i].1, CopyPart::Window { dev, .. } if dev == d))
                    .collect();
                let ranges = (0..self.parts.len())
                    .filter(|&i| matches!(self.parts[i].1, CopyPart::Device { dev, .. } if dev == d))
                    .collect();
                (d, windows, ranges)
            })
            .collect()
    }
}

/// Grow-only pinned staging; `busy` while a worker copies an image out.
struct Slot {
    ptr: *mut u8,
    capacity: usize,
    busy: Arc<AtomicBool>,
}
// The pinned pointer is only written by the store stream (ordered by the
// events the engine thread waits for) and read by the one worker that owns
// the slot while `busy`.
unsafe impl Send for Slot {}

impl Drop for Slot {
    fn drop(&mut self) {
        while self.busy.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        host_free(self.ptr, self.capacity);
    }
}

#[cfg(not(test))]
fn host_alloc(bytes: usize) -> Result<*mut u8> {
    let mut ptr = std::ptr::null_mut();
    cuda(unsafe { ds4_store_pinned_alloc(&mut ptr, bytes) }, "pinning prefix store staging")?;
    Ok(ptr.cast())
}
#[cfg(not(test))]
fn host_free(ptr: *mut u8, _bytes: usize) {
    unsafe { ds4_store_pinned_free(ptr.cast()) };
}
// CPU tests have no device: plain heap memory stands in for the pinned slots
// (the GPU identity test runs the release build's pinned path).
#[cfg(test)]
fn host_alloc(bytes: usize) -> Result<*mut u8> {
    if crate::env::var_os("WW_TEST_PACK").is_some() {
        let mut ptr = std::ptr::null_mut();
        cuda(unsafe { ds4_store_pinned_alloc(&mut ptr, bytes) }, "pinning prefix store staging")?;
        return Ok(ptr.cast());
    }
    Ok(Box::leak(vec![0u8; bytes].into_boxed_slice()).as_mut_ptr())
}
#[cfg(test)]
fn host_free(ptr: *mut u8, bytes: usize) {
    if ptr.is_null() {
        return;
    }
    if crate::env::var_os("WW_TEST_PACK").is_some() {
        unsafe { ds4_store_pinned_free(ptr.cast()) };
        return;
    }
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, bytes)) });
}

/// Two pinned slots (a store point comes once per chunk of a session; an
/// image is copied out in ~0.1 s, so a third store finding both busy waits).
#[derive(Default)]
pub(crate) struct Stager {
    slots: Vec<Slot>,
}

pub(crate) const SLOTS: usize = 2;

/// Slot capacity for an image of `len` bytes: geometric growth (fewer
/// re-pins while a prompt's checkpoints grow), at least `len`.
pub(crate) fn slot_capacity(current: usize, len: usize) -> usize {
    if current >= len {
        current
    } else {
        len.max(current + current / 2)
    }
}

impl Stager {
    /// A free slot of at least `len` bytes (waits for a worker if both are
    /// busy). Returns the slot index; the slot is marked busy.
    fn acquire(&mut self, len: usize) -> Result<usize> {
        if self.slots.len() < SLOTS {
            self.slots.push(Slot { ptr: std::ptr::null_mut(), capacity: 0, busy: Arc::new(AtomicBool::new(false)) });
        }
        let index = loop {
            if let Some(i) = self.slots.iter().position(|s| !s.busy.load(Ordering::Acquire)) {
                break i;
            }
            crate::prompt_rebalance::STORE_LAND_WAITS.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        let slot = &mut self.slots[index];
        if slot.capacity < len {
            let capacity = slot_capacity(slot.capacity, len);
            host_free(slot.ptr, slot.capacity);
            slot.ptr = std::ptr::null_mut();
            slot.capacity = 0;
            slot.ptr = host_alloc(capacity)?;
            slot.capacity = capacity;
        }
        slot.busy.store(true, Ordering::Release);
        Ok(index)
    }

    fn release(&mut self, index: usize) {
        self.slots[index].busy.store(false, Ordering::Release);
    }
}

/// A store whose copies are queued; the engine thread waits for `events` at
/// the end of the chunk, then hands the slot to a worker.
pub(crate) struct GpuPending {
    slot: usize,
    len: usize,
    events: Vec<StoreEvent>,
    pub key: crate::prefix::Key,
    pub ram_only: bool,
    pub draft: Option<(crate::prefix::Key, usize, Vec<u8>)>,
}

/// Bytes per compressed-row copy: a small read-back (router routes, D2H on
/// the owner's legacy stream) queued behind the store on the same copy
/// engine waits for at most one piece (~0.6 ms at 25 GB/s), not for the
/// whole 0.7 GB image (r80 found the read-back queued behind a large push).
pub(crate) const PIECE_BYTES: usize = 16 << 20;

/// `[a, b)` byte ranges of at most `PIECE_BYTES` tiling `[0, bytes)`.
pub(crate) fn pieces(bytes: usize) -> Vec<(usize, usize)> {
    (0..bytes).step_by(PIECE_BYTES).map(|a| (a, (a + PIECE_BYTES).min(bytes))).collect()
}

/// A store-stream event (created by `ds4_store_mark`, released by
/// `ds4_store_wait`); only the engine thread that owns the model touches it.
struct StoreEvent(*mut c_void);
unsafe impl Send for StoreEvent {}

impl Drop for GpuPending {
    /// A store dropped without `finish` (engine teardown): its copies still
    /// target the pinned slot, so wait for them before the slot can go.
    fn drop(&mut self) {
        for event in self.events.drain(..) {
            unsafe { ds4_store_wait(event.0) };
        }
    }
}

/// Queue the copies of `plan` into a pinned slot. On error nothing stays
/// queued (the touched store streams are drained) and the slot is free.
pub(crate) fn issue(
    stager: &mut Stager,
    plan: CopyPlan,
    key: crate::prefix::Key,
    ram_only: bool,
    draft: Option<(crate::prefix::Key, usize, Vec<u8>)>,
) -> Result<GpuPending> {
    plan.check()?;
    let slot = stager.acquire(plan.len)?;
    let base = stager.slots[slot].ptr;
    let mut events = Vec::new();
    let mut touched = Vec::new();
    let result = (|| -> Result<()> {
        for (offset, part) in &plan.parts {
            if let CopyPart::Host(bytes) = part {
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), base.add(*offset), bytes.len()) };
            }
        }
        for (dev, windows, ranges) in plan.schedule() {
            touched.push(dev);
            cuda(unsafe { ds4_store_begin(dev) }, "ordering a prefix store")?;
            for i in windows {
                let (offset, CopyPart::Window { ring, start, rows, .. }) = &plan.parts[i] else { unreachable!() };
                cuda(
                    unsafe {
                        ds4_store_window(dev, *ring, (*start).try_into()?, (*rows).try_into()?, base.add(*offset).cast())
                    },
                    "copying an attention window",
                )?;
            }
            let mut guard = std::ptr::null_mut();
            cuda(unsafe { ds4_store_mark(dev, &mut guard, 1) }, "guarding the window rings")?;
            events.push(StoreEvent(guard));
            for i in ranges {
                let (offset, CopyPart::Device { src, bytes, .. }) = &plan.parts[i] else { unreachable!() };
                for (a, b) in pieces(*bytes) {
                    cuda(
                        unsafe {
                            ds4_store_copy(dev, src.cast::<u8>().add(a).cast(), base.add(*offset + a).cast(), b - a)
                        },
                        "copying compressed rows",
                    )?;
                }
            }
            let mut done = std::ptr::null_mut();
            cuda(unsafe { ds4_store_mark(dev, &mut done, 0) }, "marking a prefix store")?;
            events.push(StoreEvent(done));
        }
        Ok(())
    })();
    if let Err(error) = result {
        for dev in touched {
            unsafe { ds4_store_drain(dev) };
        }
        for event in events {
            unsafe { ds4_store_wait(event.0) };
        }
        stager.release(slot);
        return Err(error);
    }
    crate::prompt_rebalance::STORE_ASYNC.fetch_add(1, Ordering::Relaxed);
    crate::prompt_rebalance::STORE_ASYNC_BYTES.fetch_add(plan.len as u64, Ordering::Relaxed);
    Ok(GpuPending { slot, len: plan.len, events, key, ram_only, draft })
}

struct SendPtr(*const u8);
unsafe impl Send for SendPtr {}

/// Wait (host) for the copies of `pending`, then start the worker that
/// copies the image out of the pinned slot. Returns the receiver of the
/// image (an error if a copy failed: the entry is then not published).
pub(crate) fn finish(
    stager: &mut Stager,
    mut pending: GpuPending,
) -> std::sync::mpsc::Receiver<Result<Vec<u8>>> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let mut failed = None;
    for event in std::mem::take(&mut pending.events) {
        let code = unsafe { ds4_store_wait(event.0) };
        if code != 0 && failed.is_none() {
            failed = Some(code);
        }
    }
    if let Some(code) = failed {
        stager.release(pending.slot);
        let _ = tx.send(Err(anyhow::anyhow!("CUDA prefix store copy failed with error {code}")));
        return rx;
    }
    let slot = &stager.slots[pending.slot];
    let (src, len, busy) = (SendPtr(slot.ptr), pending.len, slot.busy.clone());
    let spawned = std::thread::Builder::new().name("prefix-store".into()).spawn(move || {
        let src = src;
        let image = (|| -> Result<Vec<u8>> {
            let mut out = Vec::new();
            out.try_reserve_exact(len)?;
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(src.0, len) });
            Ok(out)
        })();
        busy.store(false, Ordering::Release);
        let _ = tx.send(image);
    });
    if let Err(error) = spawned {
        // The closure (and its sender) is gone: report through a new channel.
        stager.release(pending.slot);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let _ = tx.send(Err(anyhow::anyhow!("prefix store worker: {error}")));
        return rx;
    }
    rx
}

/// Tests: run `issue` + `finish` + the worker synchronously and return the
/// image (the GPU identity test compares it with `encode_snapshot`).
#[cfg(test)]
pub(crate) fn image_now(stager: &mut Stager, plan: CopyPlan) -> Result<Vec<u8>> {
    let pending = issue(stager, plan, [0; 32], true, None)?;
    match finish(stager, pending).recv() {
        Ok(image) => image,
        Err(_) => anyhow::bail!("prefix store worker ended without a result"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window(dev: i32, rows: usize) -> CopyPart {
        CopyPart::Window { dev, ring: std::ptr::null_mut(), start: 0, rows }
    }
    fn range(dev: i32, bytes: usize) -> CopyPart {
        CopyPart::Device { dev, src: std::ptr::null(), bytes }
    }

    #[test]
    fn plan_tiles_the_image_and_schedules_windows_before_ranges_per_device() {
        let row = crate::attention::WINDOW_ROW_BYTES;
        let parts = vec![
            CopyPart::Host(vec![0; 16]),
            window(0, 3),
            window(1, 3),
            range(0, 100),
            range(1, 50),
            CopyPart::Host(vec![1; 8]),
            range(0, 7),
        ];
        let mut offset = 0;
        let mut placed = Vec::new();
        for p in parts {
            let n = p.bytes();
            placed.push((offset, p));
            offset += n;
        }
        let plan = CopyPlan { len: offset, parts: placed };
        plan.check().unwrap();
        assert_eq!(plan.len, 16 + 6 * row + 157 + 8);
        let s = plan.schedule();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0], (0, vec![1], vec![3, 6]));
        assert_eq!(s[1], (1, vec![2], vec![4]));
        // A gap or a short plan is refused before any copy.
        let bad = CopyPlan { len: plan.len + 1, parts: plan.parts };
        assert!(bad.check().is_err());
        let gap = CopyPlan { len: 24, parts: vec![(0, CopyPart::Host(vec![0; 8])), (16, CopyPart::Host(vec![0; 8]))] };
        assert!(gap.check().is_err());
    }

    #[test]
    fn pieces_tile_each_range_in_order() {
        assert!(pieces(0).is_empty());
        assert_eq!(pieces(5), [(0, 5)]);
        assert_eq!(pieces(PIECE_BYTES), [(0, PIECE_BYTES)]);
        assert_eq!(pieces(PIECE_BYTES + 1), [(0, PIECE_BYTES), (PIECE_BYTES, PIECE_BYTES + 1)]);
        let n = 700 << 20;
        let p = pieces(n);
        assert_eq!(p.len(), n.div_ceil(PIECE_BYTES));
        assert_eq!(p[0].0, 0);
        assert_eq!(p.last().unwrap().1, n);
        assert!(p.windows(2).all(|w| w[0].1 == w[1].0));
    }

    /// Slot reuse: a slot is handed out again only after its worker copied
    /// the image out (`busy` cleared); with both slots busy `acquire` waits;
    /// a host-only image round-trips through `issue` + `finish` byte for
    /// byte, and the worker frees its slot.
    #[test]
    fn slots_are_reused_only_after_their_worker_finished() {
        let mut stager = Stager::default();
        let a = stager.acquire(100).unwrap();
        let b = stager.acquire(50).unwrap();
        assert_ne!(a, b);
        assert_eq!(stager.slots.len(), SLOTS);
        let busy = stager.slots[a].busy.clone();
        let started = std::time::Instant::now();
        let freer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            busy.store(false, Ordering::Release);
        });
        let c = stager.acquire(80).unwrap();
        assert_eq!(c, a, "the slot freed by its worker");
        assert!(started.elapsed() >= std::time::Duration::from_millis(25), "acquire waited for the worker");
        freer.join().unwrap();
        stager.release(b);
        stager.release(c);
        // Growth keeps the image intact through issue + finish (host parts).
        let image: Vec<u8> = (0..1000u32).map(|i| (i * 7 % 251) as u8).collect();
        let plan = CopyPlan {
            len: image.len(),
            parts: vec![(0, CopyPart::Host(image[..600].to_vec())), (600, CopyPart::Host(image[600..].to_vec()))],
        };
        assert_eq!(image_now(&mut stager, plan).unwrap(), image);
        // The worker cleared `busy`: both slots are free again.
        for _ in 0..1000 {
            if stager.slots.iter().all(|s| !s.busy.load(Ordering::Acquire)) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(stager.slots.iter().all(|s| !s.busy.load(Ordering::Acquire)));
        assert!(stager.slots.iter().any(|s| s.capacity >= 1000));
    }

    #[test]
    fn slot_capacity_grows_geometrically_and_never_shrinks() {
        assert_eq!(slot_capacity(0, 100), 100);
        assert_eq!(slot_capacity(100, 120), 150);
        assert_eq!(slot_capacity(100, 400), 400);
        assert_eq!(slot_capacity(400, 10), 400);
    }
}
