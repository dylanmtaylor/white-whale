//! `DS4_PEER_OUTPUT_RING=<slots>` (lever F1, 2026-12-05): persistent per-device
//! destinations for the decode peer collect.
//!
//! Every expert-parallel decode layer copies the peer GPU's expert outputs into
//! a `compact` buffer on the primary and scatters them into `weighted`. Until
//! now that buffer came from `Runtime::pooled_buffer` once per layer and was
//! parked in `retired_collect` until the next MoE call; `capacity()` then
//! reclaimed it, so production paid ~35 `cudaMalloc` and ~5.5 large `cudaFree`
//! per 404k step for it (E0 on r68c). With the ring, each device owns `slots`
//! grow-only buffers that are reused round-robin.
//!
//! Ordering (see `docs/peer-output-buffers-2026-12-05.md`): in decode the
//! collect copy (`peer_collect_copy`, `cudaMemcpyPeerAsync`) and its readers
//! (`scatter_peer*`) are both enqueued on the primary's legacy stream, so the
//! copy of a later layer into a slot is ordered after every earlier reader of
//! that slot by stream order alone. The ring clears any stale transfer-stream
//! mark first (`ds_moe_peer_unmark_compact`) so the copy cannot move to the
//! link's off-stream path. The bookkeeping still records which stream last
//! read each slot; a writer on another stream gets an explicit "consumed" join
//! (event recorded on the reader's stream, waited on by the writer's), counted
//! as a slot wait. On the production path that join never fires.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

pub(crate) const MAX_SLOTS: usize = 8;
const DEVICES: usize = 16;
const GRANULE: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub slots: usize,
    /// Requests above this many bytes take the pooled path (counted).
    pub max_bytes: usize,
}

/// Flags whose non-default value takes the decode collect outside the audited
/// path (another issuing thread, a captured stream, deferred readers).
const REFUSE: &[(&str, &str)] = &[
    ("DS4_MOE_CUDA_GRAPH", "graph decode replays raw buffer pointers on a non-blocking stream"),
    ("DS4_HOMES_THREADS", "per-home issuing threads would share a device's ring"),
    ("DS4_DECODE_PIPELINE", "pipelined decode is not audited"),
    ("DS4_DEFER_FINISH", "deferred finish slices are enqueued after the collect call returns"),
];

pub(crate) fn parse(slots: Option<&str>, max_mib: Option<&str>) -> Result<Option<Config>, String> {
    let slots = match slots.map(str::trim) {
        None | Some("") | Some("0") => return Ok(None),
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=MAX_SLOTS).contains(n))
            .ok_or_else(|| format!("DS4_PEER_OUTPUT_RING must be 0..={MAX_SLOTS}, got {v:?}"))?,
    };
    let mib = match max_mib.map(str::trim) {
        None | Some("") => 64,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=1024).contains(n))
            .ok_or_else(|| format!("DS4_PEER_OUTPUT_RING_MAX_MIB must be 1..=1024, got {v:?}"))?,
    };
    Ok(Some(Config { slots, max_bytes: mib << 20 }))
}

/// First flag in `REFUSE` set to something other than unset/`0`.
pub(crate) fn refused(get: impl Fn(&str) -> Option<String>) -> Option<(&'static str, String, &'static str)> {
    REFUSE.iter().find_map(|&(flag, why)| {
        let value = get(flag)?;
        (!value.is_empty() && value != "0").then(|| (flag, value, why))
    })
}

/// The process configuration (logged once). `None`: the pooled path, as before.
pub(crate) fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok();
        let config = match parse(env("DS4_PEER_OUTPUT_RING").as_deref(), env("DS4_PEER_OUTPUT_RING_MAX_MIB").as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("peer output ring: {e}; running without it");
                None
            }
        };
        REPORTED.store(env("DS4_PEER_OUTPUT_RING").is_some(), Relaxed);
        let config = config?;
        if let Some((flag, value, why)) = refused(env) {
            eprintln!("peer output ring: DS4_PEER_OUTPUT_RING={} refused: {flag}={value} ({why})", config.slots);
            return None;
        }
        eprintln!(
            "peer output ring: {} slot(s) per device, requests above {} MiB stay pooled",
            config.slots,
            config.max_bytes >> 20
        );
        ENABLED.store(true, Relaxed);
        Some(config)
    })
}

/// Which stream touched a slot. `Side` carries the raw stream handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StreamTag {
    /// The primary device's legacy stream (`ds_stream()` outside capture).
    Legacy,
    /// A non-blocking stream (the GPU ordering test; no production collect).
    #[cfg_attr(not(test), allow(dead_code))]
    Side(usize),
}

#[derive(Clone, Copy, Debug, Default)]
struct SlotBook {
    bytes: usize,
    /// The stream of the last enqueued reader; `None` while never read.
    reader: Option<StreamTag>,
}

/// What the writer of the next collect must do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plan {
    /// Larger than the ring's limit: the pooled path serves it.
    Pooled,
    Slot {
        index: usize,
        /// Replace the slot's buffer by one of this many bytes first.
        grow_to: Option<usize>,
        /// Order the write after the slot's last reader on this stream
        /// (record there, wait on the writer's stream).
        join_from: Option<StreamTag>,
    },
}

/// Slot selection and ordering bookkeeping, free of CUDA (unit-tested).
#[derive(Debug)]
pub(crate) struct RingBook {
    slots: Vec<SlotBook>,
    next: usize,
    max_bytes: usize,
}

impl RingBook {
    pub(crate) fn new(config: Config) -> Self {
        Self { slots: vec![SlotBook::default(); config.slots.clamp(1, MAX_SLOTS)], next: 0, max_bytes: config.max_bytes }
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    /// Round-robin: with two slots this is layer parity whenever every layer
    /// collects. The slot index advances only for requests the ring serves.
    pub(crate) fn plan(&mut self, bytes: usize, writer: StreamTag) -> Plan {
        if bytes == 0 || bytes > self.max_bytes {
            return Plan::Pooled;
        }
        let index = self.next;
        self.next = (self.next + 1) % self.slots.len();
        let slot = &self.slots[index];
        let grow_to = (slot.bytes < bytes).then(|| grow_size(bytes, self.max_bytes));
        let join_from = slot.reader.filter(|r| *r != writer);
        Plan::Slot { index, grow_to, join_from }
    }

    /// The slot's buffer was (re)allocated with `bytes`.
    pub(crate) fn grown(&mut self, index: usize, bytes: usize) {
        self.slots[index] = SlotBook { bytes, reader: None };
    }

    /// The last reader of the slot's current contents was enqueued on `reader`.
    pub(crate) fn consumed(&mut self, index: usize, reader: StreamTag) {
        self.slots[index].reader = Some(reader);
    }

    /// The slot's buffer was dropped (growth failed or memory pressure).
    pub(crate) fn released(&mut self, index: usize) -> usize {
        std::mem::take(&mut self.slots[index]).bytes
    }

    pub(crate) fn bytes(&self) -> usize {
        self.slots.iter().map(|s| s.bytes).sum()
    }

    pub(crate) fn slot_bytes(&self, index: usize) -> usize {
        self.slots[index].bytes
    }
}

/// Growth size: the request rounded up to 2 MiB, capped at the ring limit.
pub(crate) fn grow_size(bytes: usize, max_bytes: usize) -> usize {
    bytes.div_ceil(GRANULE).saturating_mul(GRANULE).min(max_bytes).max(bytes)
}

/// The ring of one device: bookkeeping plus the buffers. A slot's `Dev` is
/// taken out while a collect uses it, so the pressure path (`release_idle`)
/// can never drop a buffer a collect is about to write.
pub(crate) struct PeerRing {
    pub(crate) book: RingBook,
    pub(crate) bufs: Vec<Option<crate::runtime::Dev>>,
    /// Consumed-join events, created on first use (never on the legacy path).
    pub(crate) events: Vec<usize>,
}

impl PeerRing {
    pub(crate) fn new(config: Config) -> Self {
        let book = RingBook::new(config);
        let n = book.len();
        Self { book, bufs: (0..n).map(|_| None).collect(), events: vec![0; n] }
    }

    /// Drop every buffer not taken by a collect (allocation pressure). They go
    /// back to the device's transient pool like any pooled buffer: every use
    /// was enqueued on the owner's legacy stream before this drop.
    pub(crate) fn release_idle(&mut self, device: i32) -> usize {
        let mut bytes = 0;
        for (index, buf) in self.bufs.iter_mut().enumerate() {
            if buf.take().is_some() {
                bytes += self.book.released(index);
                released();
            }
        }
        set_bytes(device, self.book.bytes());
        bytes
    }
}

// Process-wide counters for `/metrics`.
static REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);
static GROWS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static SLOT_WAITS: AtomicU64 = AtomicU64::new(0);
static RELEASES: AtomicU64 = AtomicU64::new(0);
static STALE_MARKS: AtomicU64 = AtomicU64::new(0);
static BYTES: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];

pub(crate) fn hit() {
    HITS.fetch_add(1, Relaxed);
}
pub(crate) fn grew() {
    GROWS.fetch_add(1, Relaxed);
}
pub(crate) fn fallback() {
    FALLBACKS.fetch_add(1, Relaxed);
}
pub(crate) fn slot_wait() {
    SLOT_WAITS.fetch_add(1, Relaxed);
}
pub(crate) fn stale_mark_cleared() {
    STALE_MARKS.fetch_add(1, Relaxed);
}
pub(crate) fn released() {
    RELEASES.fetch_add(1, Relaxed);
}
pub(crate) fn set_bytes(device: i32, bytes: usize) {
    if let Some(b) = usize::try_from(device).ok().and_then(|d| BYTES.get(d)) {
        b.store(bytes, Relaxed);
    }
}

/// Whether `/metrics` carries the block (the variable is set, in any arm).
pub(crate) fn reported() -> bool {
    config();
    REPORTED.load(Relaxed)
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    enabled: bool,
    /// Bytes held by the ring buffers, summed over devices.
    ring_bytes: usize,
    device_ring_bytes: Vec<usize>,
    /// Collects served from a ring slot.
    hits: u64,
    /// Slot (re)allocations: first use and grow-only growth.
    grows: u64,
    /// Requests above `DS4_PEER_OUTPUT_RING_MAX_MIB`, served pooled.
    fallbacks: u64,
    /// Explicit consumed-event joins (writer on another stream than the
    /// slot's last reader). Always 0 today: every collect writes and reads on
    /// the legacy stream, so the join path exists only for a future
    /// off-stream writer. `stale_marks_cleared` is the live signal.
    slot_waits: u64,
    /// Slots dropped by the allocation-pressure path.
    releases: u64,
    /// Ring collects that found a live transfer-stream mark on the link (a
    /// prompt layer that marked and failed before its collect) and cleared
    /// it, keeping the copy on the legacy stream. Expected 0.
    stale_marks_cleared: u64,
}

pub(crate) fn stats() -> Stats {
    let device_ring_bytes: Vec<usize> = BYTES.iter().map(|b| b.load(Relaxed)).collect();
    let last = device_ring_bytes.iter().rposition(|&b| b > 0).map_or(0, |i| i + 1);
    Stats {
        enabled: ENABLED.load(Relaxed),
        ring_bytes: device_ring_bytes.iter().sum(),
        device_ring_bytes: device_ring_bytes[..last].to_vec(),
        hits: HITS.load(Relaxed),
        grows: GROWS.load(Relaxed),
        fallbacks: FALLBACKS.load(Relaxed),
        slot_waits: SLOT_WAITS.load(Relaxed),
        releases: RELEASES.load(Relaxed),
        stale_marks_cleared: STALE_MARKS.load(Relaxed),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(slots: usize) -> Config {
        Config { slots, max_bytes: 64 << 20 }
    }

    #[test]
    fn parse_defaults_and_validation() {
        assert_eq!(parse(None, None), Ok(None));
        assert_eq!(parse(Some("0"), None), Ok(None));
        assert_eq!(parse(Some(""), Some("8")), Ok(None));
        assert_eq!(parse(Some("2"), None), Ok(Some(Config { slots: 2, max_bytes: 64 << 20 })));
        assert_eq!(parse(Some("1"), Some("16")), Ok(Some(Config { slots: 1, max_bytes: 16 << 20 })));
        assert!(parse(Some("9"), None).is_err());
        assert!(parse(Some("x"), None).is_err());
        assert!(parse(Some("2"), Some("0")).is_err());
    }

    #[test]
    fn refusal_list() {
        assert!(refused(|_| None).is_none());
        assert!(refused(|k| (k == "DS4_MOE_CUDA_GRAPH").then(|| "0".into())).is_none());
        for &(flag, _) in REFUSE {
            let hit = refused(|k| (k == flag).then(|| "1".into())).expect(flag);
            assert_eq!(hit.0, flag);
        }
    }

    #[test]
    fn parity_slots_alternate_and_grow_only() {
        let mut ring = RingBook::new(cfg(2));
        let row = 5120 * 4;
        // Layer 0 and 1: both slots allocate (first use).
        let p0 = ring.plan(40 * row, StreamTag::Legacy);
        assert_eq!(p0, Plan::Slot { index: 0, grow_to: Some(grow_size(40 * row, 64 << 20)), join_from: None });
        ring.grown(0, grow_size(40 * row, 64 << 20));
        ring.consumed(0, StreamTag::Legacy);
        let p1 = ring.plan(10 * row, StreamTag::Legacy);
        assert!(matches!(p1, Plan::Slot { index: 1, grow_to: Some(_), join_from: None }));
        ring.grown(1, grow_size(10 * row, 64 << 20));
        ring.consumed(1, StreamTag::Legacy);
        // Layer 2 reuses slot 0 without growth; smaller requests never shrink.
        assert_eq!(ring.plan(3 * row, StreamTag::Legacy), Plan::Slot { index: 0, grow_to: None, join_from: None });
        ring.consumed(0, StreamTag::Legacy);
        // Layer 3 needs more than slot 1 holds: grow only that slot.
        let before = ring.slot_bytes(0);
        let p3 = ring.plan(300 * row, StreamTag::Legacy);
        assert!(matches!(p3, Plan::Slot { index: 1, grow_to: Some(b), .. } if b >= 300 * row && b % GRANULE == 0));
        ring.grown(1, grow_size(300 * row, 64 << 20));
        assert_eq!(ring.slot_bytes(0), before);
        assert_eq!(ring.bytes(), before + grow_size(300 * row, 64 << 20));
    }

    #[test]
    fn one_slot_serves_every_layer() {
        let mut ring = RingBook::new(cfg(1));
        for layer in 0..40 {
            let plan = ring.plan(6 * 5120 * 4, StreamTag::Legacy);
            let Plan::Slot { index, grow_to, join_from } = plan else { panic!() };
            assert_eq!(index, 0);
            assert_eq!(grow_to.is_some(), layer == 0);
            assert_eq!(join_from, None);
            if let Some(b) = grow_to {
                ring.grown(0, b);
            }
            ring.consumed(0, StreamTag::Legacy);
        }
    }

    #[test]
    fn oversize_requests_stay_pooled_and_do_not_advance() {
        let mut ring = RingBook::new(Config { slots: 2, max_bytes: 4 << 20 });
        assert_eq!(ring.plan((4 << 20) + 1, StreamTag::Legacy), Plan::Pooled);
        assert_eq!(ring.plan(0, StreamTag::Legacy), Plan::Pooled);
        assert!(matches!(ring.plan(1 << 20, StreamTag::Legacy), Plan::Slot { index: 0, .. }));
        // Growth never exceeds the limit (but always covers the request).
        assert_eq!(grow_size(3 << 20, 4 << 20), 4 << 20);
        assert_eq!(grow_size(1, 4 << 20), GRANULE);
    }

    /// Fake event model: a slot read on one stream and written on another
    /// needs the consumed join; same-stream reuse needs none.
    #[test]
    fn cross_stream_reuse_requires_the_consumed_join() {
        #[derive(Default)]
        struct Streams {
            // Per stream: ordered list of (op, slot).
            queue: std::collections::HashMap<StreamTag, Vec<(&'static str, usize)>>,
            // Cross-stream edges: (from stream, position) happens-before (to stream, position).
            edges: Vec<((StreamTag, usize), (StreamTag, usize))>,
        }
        impl Streams {
            fn push(&mut self, s: StreamTag, op: &'static str, slot: usize) -> (StreamTag, usize) {
                let q = self.queue.entry(s).or_default();
                q.push((op, slot));
                (s, q.len() - 1)
            }
            fn join(&mut self, from: StreamTag, to: StreamTag) {
                let f = (from, self.queue.get(&from).map_or(0, |q| q.len()).saturating_sub(1));
                let t = (to, self.queue.get(&to).map_or(0, Vec::len));
                self.edges.push((f, t));
            }
            /// Whether `a` is ordered before `b` (same stream order or one edge).
            fn before(&self, a: (StreamTag, usize), b: (StreamTag, usize)) -> bool {
                if a.0 == b.0 {
                    return a.1 < b.1;
                }
                self.edges.iter().any(|&(f, t)| f.0 == a.0 && f.1 >= a.1 && t.0 == b.0 && t.1 <= b.1)
            }
        }
        let side = StreamTag::Side(0xabc);
        for (writer_stream, use_join) in [(StreamTag::Legacy, true), (side, true), (side, false)] {
            let mut ring = RingBook::new(cfg(1));
            let mut s = Streams::default();
            let mut readers = Vec::new();
            let mut hazards = 0;
            let mut joins = 0;
            for layer in 0..4 {
                let writer = if layer == 0 { StreamTag::Legacy } else { writer_stream };
                let Plan::Slot { index, grow_to, join_from } = ring.plan(1024, writer) else { panic!() };
                if let Some(b) = grow_to {
                    ring.grown(index, b);
                }
                if let (Some(from), true) = (join_from, use_join) {
                    s.join(from, writer);
                    joins += 1;
                }
                let write = s.push(writer, "copy", index);
                hazards += readers.iter().filter(|&&r| !s.before(r, write)).count();
                readers.clear();
                readers.push(s.push(StreamTag::Legacy, "scatter", index));
                ring.consumed(index, StreamTag::Legacy);
            }
            match (writer_stream, use_join) {
                (StreamTag::Legacy, _) => assert_eq!((hazards, joins), (0, 0), "same stream: no join, no hazard"),
                (_, true) => assert_eq!((hazards, joins), (0, 3), "side writer: joined every reuse"),
                (_, false) => assert_eq!(hazards, 3, "negative control: the harness sees the race"),
            }
        }
    }

    #[test]
    fn release_forgets_size_and_reader() {
        let mut ring = RingBook::new(cfg(2));
        let Plan::Slot { index, grow_to: Some(b), .. } = ring.plan(1 << 20, StreamTag::Legacy) else { panic!() };
        ring.grown(index, b);
        ring.consumed(index, StreamTag::Side(1));
        assert_eq!(ring.released(index), b);
        assert_eq!(ring.bytes(), 0);
        ring.plan(1 << 20, StreamTag::Legacy); // slot 1
        assert_eq!(
            ring.plan(1 << 20, StreamTag::Legacy),
            Plan::Slot { index: 0, grow_to: Some(b), join_from: None },
            "a released slot re-grows and has no reader to join"
        );
    }

    /// Two-GPU write-after-read check for the ring (lever F1), adapted from
    /// `cuda_decode_arena_v2_peer_read_needs_a_join_before_drop`. Layer A's
    /// collect (peer copy into the slot, then the scatter "combine" reading it)
    /// is held behind a host-function gate on the owner's legacy stream; layer
    /// B then writes the same slot. Three writers for layer B:
    ///
    /// - `legacy`: the production path (`ds_moe_peer_collect` after the ring's
    ///   `prepare`): stream order alone must hold the copy behind the combine;
    /// - `side-unjoined` (negative control): a copy on a non-blocking stream
    ///   without the consumed join must overwrite the slot first (proves the
    ///   harness sees the race);
    /// - `side-joined`: the same copy after the ring's consumed join
    ///   (`ds_peer_ring_join`) must still be pending while the gate holds,
    ///   and layer A's combine must read layer A's rows.
    ///
    /// The side writer is a same-device copy from an owner-resident copy of
    /// layer B's rows, not a peer copy: on this driver (RTX PRO 6000 pair,
    /// 2026-12-06) a peer copy on a non-blocking stream is serialized behind a
    /// peer copy already queued on the held legacy stream (layer A's collect),
    /// so a peer-copy side writer can neither show the race nor exercise the
    /// join. Same-device copies and memsets on the side stream are not
    /// serialized. The collect kernels are launched once before the gate: the
    /// first launch of a lazily loaded module synchronizes the context and
    /// would block the test thread behind the gate.
    ///
    /// Run (GPU agent, both inference GPUs idle):
    /// DS4_TEST_DEVICE=0 DS4_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   nice -n 19 env CUDA_HOME=/usr/local/cuda DS4_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_peer_output_ring_orders_reuse_after_the_combine -- --ignored
    #[test]
    #[ignore = "requires two peer-capable GPUs (DS4_TEST_DEVICE, DS4_TEST_PEER)"]
    fn cuda_peer_output_ring_orders_reuse_after_the_combine() -> anyhow::Result<()> {
        use anyhow::{ensure, Context};
        use std::ffi::c_void;
        use std::ptr;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        unsafe extern "C" {
            fn cudaLaunchHostFunc(stream: *mut c_void, callback: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
            fn cudaStreamQuery(stream: *mut c_void) -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, stream: *mut c_void) -> i32;
            fn ds_set_device(device: i32) -> i32;
            fn ds_alloc_f32(device: i32, out: *mut *mut f32, len: usize) -> i32;
            fn ds_free(device: i32, ptr: *mut c_void);
            fn ds_fill_bytes(device: i32, ptr: *mut c_void, bytes: usize, value: i32) -> i32;
            fn ds_copy_f32(device: i32, dst: *mut f32, src: *const f32, len: usize, to_host: i32) -> i32;
            fn ds_tracked_stream_create(stream: *mut *mut c_void, flags: u32) -> i32;
            fn ds_tracked_stream_destroy(stream: *mut c_void) -> i32;
            fn ds_moe_peer_begin(link: *mut *mut c_void, primary: i32, peer: i32) -> i32;
            fn ds_moe_peer_end(link: *mut c_void) -> i32;
            fn ds_moe_peer_unmark_compact(link: *mut c_void, cleared: *mut i32) -> i32;
            fn ds_moe_peer_collect(
                link: *mut c_void,
                peer_output: *const f32,
                compact: *mut f32,
                destinations: *const i32,
                rows: i32,
                weighted: *mut f32,
            ) -> i32;
            fn ds_peer_ring_join(device: i32, reader: *mut c_void, writer: *mut c_void, event: *mut *mut c_void) -> i32;
        }
        fn ok(code: i32, what: &str) -> anyhow::Result<()> {
            ensure!(code == 0, "{what} failed ({code})");
            Ok(())
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold(data: *mut c_void) {
            let gate = unsafe { Arc::from_raw(data.cast::<Gate>()) };
            gate.0.store(true, Ordering::SeqCst);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !gate.1.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if !gate.1.load(Ordering::SeqCst) {
                gate.2.store(true, Ordering::SeqCst);
            }
        }
        struct Open(Arc<Gate>);
        impl Drop for Open {
            fn drop(&mut self) {
                self.0 .1.store(true, Ordering::SeqCst);
            }
        }
        struct Buffer(i32, *mut f32);
        impl Drop for Buffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1.cast()) };
            }
        }
        const H: usize = 5120;
        const A: u8 = 0x3f;
        const B: u8 = 0x7f;
        let owner: i32 = std::env::var("DS4_TEST_DEVICE")?.parse()?;
        let peer: i32 = std::env::var("DS4_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");
        let alloc = |device: i32, fill: Option<u8>| -> anyhow::Result<Buffer> {
            let mut raw = ptr::null_mut();
            ok(unsafe { ds_alloc_f32(device, &mut raw, H) }, "alloc")?;
            let buffer = Buffer(device, raw);
            if let Some(v) = fill {
                ok(unsafe { ds_fill_bytes(device, raw.cast(), H * 4, v.into()) }, "fill")?;
            }
            Ok(buffer)
        };
        let read = |b: &Buffer| -> anyhow::Result<Vec<u32>> {
            let mut out = vec![0f32; H];
            ok(unsafe { ds_copy_f32(b.0, out.as_mut_ptr(), b.1, H, 1) }, "read back")?;
            Ok(out.into_iter().map(f32::to_bits).collect())
        };
        let word = |v: u8| u32::from_ne_bytes([v; 4]);
        let src_a = alloc(peer, Some(A))?;
        let src_b = alloc(peer, Some(B))?;
        let local_b = alloc(owner, Some(B))?;
        let mut link = ptr::null_mut();
        ok(unsafe { ds_moe_peer_begin(&mut link, owner, peer) }, "peer begin")?;
        ok(unsafe { ds_moe_peer_end(link) }, "peer end")?;
        {
            // Load the collect kernels before any gate (lazy module loading).
            let warm_slot = alloc(owner, Some(0))?;
            let warm_out = alloc(owner, Some(0))?;
            let ids = [0i32];
            ok(unsafe { ds_moe_peer_collect(link, src_a.1, warm_slot.1, ids.as_ptr(), 1, warm_out.1) }, "warm collect")?;
            ok(unsafe { ds_set_device(owner) }, "set device")?;
            ok(unsafe { cudaDeviceSynchronize() }, "warm sync")?;
        }
        ok(unsafe { ds_set_device(owner) }, "set device")?;
        let mut side = ptr::null_mut();
        ok(unsafe { ds_tracked_stream_create(&mut side, 1) }, "side stream")?; // non-blocking
        struct Stream(i32, *mut c_void);
        impl Drop for Stream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.0);
                    ds_tracked_stream_destroy(self.1);
                }
            }
        }
        let side = Stream(owner, side);
        let ids = [0i32];
        let mut report = Vec::new();
        for mode in ["legacy", "side-unjoined", "side-joined"] {
            let slot = alloc(owner, Some(0))?;
            let weighted_a = alloc(owner, Some(0))?;
            let weighted_b = alloc(owner, Some(0))?;
            let read_sink = alloc(owner, Some(0))?;
            ok(unsafe { ds_set_device(owner) }, "set device")?;
            ok(unsafe { cudaDeviceSynchronize() }, "setup sync")?;
            let mut ring = RingBook::new(Config { slots: 1, max_bytes: 64 << 20 });
            let Plan::Slot { index, grow_to: Some(bytes), .. } = ring.plan(H * 4, StreamTag::Legacy) else {
                anyhow::bail!("first plan must grow slot 0");
            };
            ring.grown(index, bytes);

            if mode != "legacy" {
                // Side modes: layer A's collect writes the slot before the
                // gate; only its reader queues behind the gate (below).
                ok(unsafe { ds_moe_peer_unmark_compact(link, ptr::null_mut()) }, "unmark A")?;
                ok(unsafe { ds_moe_peer_collect(link, src_a.1, slot.1, ids.as_ptr(), 1, read_sink.1) }, "collect A")?;
                ok(unsafe { ds_set_device(owner) }, "set device")?;
                ok(unsafe { cudaDeviceSynchronize() }, "collect A sync")?;
            }
            // Hold the owner's legacy stream: layer A's collect queues behind it.
            let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
            let open = Open(gate.clone());
            let ticket = Arc::into_raw(gate.clone());
            let rc = unsafe { cudaLaunchHostFunc(ptr::null_mut(), hold, ticket.cast_mut().cast()) };
            if rc != 0 {
                drop(unsafe { Arc::from_raw(ticket) });
                anyhow::bail!("could not hold the owner stream ({rc})");
            }
            for _ in 0..5000 {
                if gate.0.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            ensure!(gate.0.load(Ordering::SeqCst), "owner gate did not start");
            // Layer A: peer copy into the slot + the combine (scatter) reading
            // it. No begin/end here: the link's events would make the peer's
            // legacy stream wait on the held one, which the side modes must
            // not depend on (the sources were filled before the gate).
            //
            // The fused collect writes and reads the slot in one call, so a
            // writer can only race it between its copy and its scatter. The
            // legacy mode runs the real pair behind the gate (production
            // order). The side modes need the race window to be observable:
            // the slot already holds layer A's rows, and layer A's combine is
            // a legacy-stream read of the slot (slot -> weighted_a) queued
            // behind the gate, which is the reader/writer pair the consumed
            // join orders.
            if mode == "legacy" {
                ok(unsafe { ds_moe_peer_unmark_compact(link, ptr::null_mut()) }, "unmark A")?;
                ok(unsafe { ds_moe_peer_collect(link, src_a.1, slot.1, ids.as_ptr(), 1, weighted_a.1) }, "collect A")?;
            } else {
                ok(unsafe { cudaMemcpyAsync(weighted_a.1.cast(), slot.1.cast(), H * 4, 3, ptr::null_mut()) }, "combine A")?;
            }
            ring.consumed(index, StreamTag::Legacy);
            // Layer B writes the same slot.
            let writer = if mode == "legacy" { StreamTag::Legacy } else { StreamTag::Side(side.1 as usize) };
            let Plan::Slot { index: again, grow_to: None, join_from } = ring.plan(H * 4, writer) else {
                anyhow::bail!("second plan must reuse slot 0 without growth");
            };
            ensure!(again == index, "one slot: same index");
            let mut pending_while_held = None;
            match mode {
                "legacy" => {
                    ensure!(join_from.is_none(), "legacy writer after legacy reader needs no join");
                    ok(unsafe { ds_moe_peer_begin(&mut link, owner, peer) }, "peer begin B")?;
                    ok(unsafe { ds_moe_peer_end(link) }, "peer end B")?;
                    ok(unsafe { ds_moe_peer_unmark_compact(link, ptr::null_mut()) }, "unmark B")?;
                    ok(unsafe { ds_moe_peer_collect(link, src_b.1, slot.1, ids.as_ptr(), 1, weighted_b.1) }, "collect B")?;
                    pending_while_held = Some(unsafe { cudaStreamQuery(ptr::null_mut()) } != 0);
                    unsafe { cudaGetLastError() };
                }
                "side-unjoined" => {
                    ensure!(join_from == Some(StreamTag::Legacy), "side writer must be told to join");
                    ok(unsafe { cudaMemcpyAsync(slot.1.cast(), local_b.1.cast(), H * 4, 3, side.1) }, "side copy")?;
                    // Not ordered behind the gate: it completes now.
                    ok(unsafe { cudaStreamSynchronize(side.1) }, "side sync")?;
                }
                _ => {
                    let from = join_from.context("side writer must be told to join")?;
                    ensure!(from == StreamTag::Legacy);
                    let mut event = ptr::null_mut();
                    ok(unsafe { ds_peer_ring_join(owner, ptr::null_mut(), side.1, &mut event) }, "consumed join")?;
                    ok(unsafe { cudaMemcpyAsync(slot.1.cast(), local_b.1.cast(), H * 4, 3, side.1) }, "side copy")?;
                    std::thread::sleep(std::time::Duration::from_millis(50));
                    pending_while_held = Some(unsafe { cudaStreamQuery(side.1) } != 0);
                    unsafe { cudaGetLastError() };
                }
            }
            drop(open);
            ok(unsafe { ds_set_device(owner) }, "set device")?;
            ok(unsafe { cudaDeviceSynchronize() }, "owner sync")?;
            ok(unsafe { cudaStreamSynchronize(side.1) }, "side sync")?;
            ensure!(!gate.2.load(Ordering::SeqCst), "{mode}: gate timed out (a writer blocked the test thread)");
            let a = read(&weighted_a)?;
            let s = read(&slot)?;
            report.push(format!(
                "{mode}: combine A read {:#x}, slot holds {:#x}, B pending while held: {pending_while_held:?}",
                a[0], s[0]
            ));
            match mode {
                "side-unjoined" => ensure!(
                    a.iter().all(|&w| w == word(B)),
                    "negative control: the unjoined side copy should have overwritten the slot before the combine ({report:?})"
                ),
                _ => {
                    ensure!(a.iter().all(|&w| w == word(A)), "{mode}: layer A's combine read layer B's rows ({report:?})");
                    ensure!(s.iter().all(|&w| w == word(B)), "{mode}: layer B's copy did not land ({report:?})");
                    ensure!(pending_while_held == Some(true), "{mode}: layer B's copy ran while the combine was held ({report:?})");
                }
            }
            if mode == "legacy" {
                ensure!(read(&weighted_b)?.iter().all(|&w| w == word(B)), "legacy: layer B's combine");
            }
        }
        eprintln!("{}", report.join("\n"));
        Ok(())
    }
}
