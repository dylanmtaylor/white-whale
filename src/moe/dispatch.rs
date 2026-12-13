//! `WW_RESIDENT_DISPATCH=0|1` (docs/notes/resident-dispatch-2026-12-13.md):
//! the decode MoE layer without the per-layer route read-back.
//!
//! The waiting path (`forward_resident`) blocks the host on every layer's
//! routes (`res_wait`), touches and uploads on the host, then builds and
//! launches the expert passes. Here the host enqueues the whole layer at once
//! and never waits for it:
//!
//! 1. the router top-k, the shared expert and the staging (unchanged, minus
//!    the route read-back's copy and event);
//! 2. per device, `build_decode_descriptors_dispatch` (native/moe.cu): the
//!    fast builder reading the device slot table, with the residency decision
//!    completed on the device: a routed expert without a slot takes its
//!    pinned host copy (the cold plan's address, which the GPU reads over
//!    PCIe through unified addressing), so every route is computed. It also
//!    publishes the counts and the routed experts to a mapped host report;
//! 3. per device, the expert pass over those descriptors at the upper-bound
//!    grid (padded jobs exit at once);
//! 4. the peer's rows gathered in place over P2P (count and destinations
//!    from the peer's builder), then the finish.
//!
//! The host reads the reports later ([`drain`], no CUDA call): the LFU
//! touches the waiting path makes for every routed expert, and a promotion
//! (a copy on the promotion stream, landed by a later layer) for every
//! routed expert that was served from host memory.
//!
//! Exactness: every route is computed by the same kernels from the same
//! bytes (a slot and its pinned copy hold the same bytes; the cold plan
//! validated them at load), at the same rows and output slots, and the
//! finish sums the rank slots in the same order. Only where the weights are
//! read from changes. Residency stays consistent without a generation count:
//! the slot table and slot memory change only in stream order (in-stream
//! table writes; refills ordered after all queued work), so a descriptor
//! built from the table points at the bytes the table named when the pass
//! reads them.
//!
//! Runtime-switchable (`/admin/flags`, read per layer; a step never mixes
//! two values: cells change only between engine calls). Declined, and
//! counted, under a decode-graph recording, on paths the host must see the
//! routes for (expert stats, `WW_MOE_STATS`, dispatch verify, prefetch,
//! CPU experts, expert balance, prompt lanes; and on boots with per-home
//! issuing threads or the pipelined decode), above
//! [`ROUTES`] routes, and on layers whose experts are not all pinned or in
//! the cold plan (`WW_HOT_PIN=1` with `WW_COLD_PLAN` covers all).
use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Routes (batch x K) a dispatched layer may have (native `DISPATCH_ROUTES`).
pub(super) const ROUTES: usize = 384;
/// Reports in flight per device (native `DISPATCH_RING`).
pub(super) const RING: usize = 64;

/// One build's report in the mapped ring (native `DispatchReport`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Report {
    pub(super) seq: u32,
    pub(super) missing: i32,
    pub(super) cold_routes: i32,
    pub(super) n: i32,
    pub(super) experts: [u16; ROUTES],
}

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn ds_moe_build_decode_dispatch(
        packed: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        slots: *const c_void,
        parity: i32,
        div: i32,
        staged: i32,
        job_size: i32,
        jobs: *mut c_void,
        rows: *mut c_void,
        counts: *mut i32,
        max_jobs: i32,
        max_rows: i32,
        cold: *const c_void,
        dest: *mut i32,
        report: *mut c_void,
        seq: u32,
        report_routes: i32,
    ) -> i32;
    fn ds_dispatch_limits(routes: *mut i32, ring: *mut i32, report_bytes: *mut i32) -> i32;
    fn ds_dispatch_ring(device: i32, ring: *mut *mut c_void) -> i32;
    fn ds_dispatch_cold_table(device: i32, values: *const u64, entries: i32, table: *mut *mut c_void) -> i32;
    fn ds_dispatch_host_mapped(device: i32, p: *const c_void) -> i32;
    fn ds_dispatch_preload(device: i32, peer: i32) -> i32;
    fn ds_moe_peer_gather_dev_n(
        link: *mut c_void,
        peer_output: *const f32,
        dest: *const i32,
        count: *const i32,
        max_rows: i32,
        weighted: *mut f32,
    ) -> i32;
}

// ---- The flag ---------------------------------------------------------------

/// `WW_RESIDENT_DISPATCH`: `1` on; unset, empty or `0` off.
pub(crate) fn parse(value: Option<&str>) -> bool {
    value == Some("1")
}

fn boot() -> bool {
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| parse(crate::env::var("WW_RESIDENT_DISPATCH").ok().as_deref()))
}

/// The value in effect: the runtime cell, else the boot environment.
pub(crate) fn enabled() -> bool {
    crate::runtime_flags::RESIDENT_DISPATCH.flag().unwrap_or_else(boot)
}

// ---- Counters (`/metrics` `decode_moe`) --------------------------------------

static LAYERS: AtomicU64 = AtomicU64::new(0);
static MISS_LAYERS: AtomicU64 = AtomicU64::new(0);
static MISS_ROUTES: AtomicU64 = AtomicU64::new(0);
static PROMOTIONS: AtomicU64 = AtomicU64::new(0);
static UNSERVED: AtomicU64 = AtomicU64::new(0);
static BLOCKING_DRAINS: AtomicU64 = AtomicU64::new(0);
static DECLINED_GRAPH: AtomicU64 = AtomicU64::new(0);
static DECLINED_PATH: AtomicU64 = AtomicU64::new(0);
static DECLINED_ROWS: AtomicU64 = AtomicU64::new(0);
static DECLINED_COVERAGE: AtomicU64 = AtomicU64::new(0);

/// `/metrics` `decode_moe.resident_dispatch*` (flattened into the block).
#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// The flag in effect now.
    resident_dispatch: bool,
    /// Whether the boot prepared the path (cold plan, tables, report rings).
    resident_dispatch_ready: bool,
    /// Decode layers dispatched without a route read-back.
    resident_dispatch_layers: u64,
    /// Of those, layers with at least one route served from pinned host memory
    /// (the misses, found by the device), and those routes.
    resident_dispatch_miss_layers: u64,
    resident_dispatch_miss_routes: u64,
    /// Background copies started for experts served from host memory.
    resident_dispatch_promotions: u64,
    /// Routes with neither a slot nor a pinned copy (must stay 0: the step fails).
    resident_dispatch_unserved_routes: u64,
    /// The host waited for a report because the ring was full.
    resident_dispatch_blocking_drains: u64,
    /// Layers the flag did not dispatch: a decode-graph recording or entry; a
    /// path the host must see the routes for; more than 384 routes; experts
    /// neither pinned nor in the cold plan.
    resident_dispatch_declined_graph: u64,
    resident_dispatch_declined_path: u64,
    resident_dispatch_declined_rows: u64,
    resident_dispatch_declined_coverage: u64,
}

pub(crate) fn stats() -> Stats {
    Stats {
        resident_dispatch: enabled(),
        resident_dispatch_ready: READY.load(Relaxed),
        resident_dispatch_layers: LAYERS.load(Relaxed),
        resident_dispatch_miss_layers: MISS_LAYERS.load(Relaxed),
        resident_dispatch_miss_routes: MISS_ROUTES.load(Relaxed),
        resident_dispatch_promotions: PROMOTIONS.load(Relaxed),
        resident_dispatch_unserved_routes: UNSERVED.load(Relaxed),
        resident_dispatch_blocking_drains: BLOCKING_DRAINS.load(Relaxed),
        resident_dispatch_declined_graph: DECLINED_GRAPH.load(Relaxed),
        resident_dispatch_declined_path: DECLINED_PATH.load(Relaxed),
        resident_dispatch_declined_rows: DECLINED_ROWS.load(Relaxed),
        resident_dispatch_declined_coverage: DECLINED_COVERAGE.load(Relaxed),
    }
}

// ---- Boot ---------------------------------------------------------------------

/// Per device: the mapped report ring (host address) and the cold-copy table
/// (device address, the slot table's indexing).
#[derive(Clone, Copy)]
struct DeviceState {
    ring: usize,
    cold: usize,
}
static STATE: [OnceLock<DeviceState>; 16] = [const { OnceLock::new() }; 16];
static READY: AtomicBool = AtomicBool::new(false);

/// Boot, after the cold plan and the hot set loaded, before any decode
/// (warm-up included). Always runs with a cold plan (the flag is
/// runtime-switchable): the cold-copy tables, the report rings, the kernels
/// loaded and peer access both ways. A failure only leaves the path
/// unprepared (every dispatched layer then declines as `path`); it never
/// stops the boot.
pub(crate) fn init(rt: &mut Runtime) -> Result<()> {
    let cold = cold_experts();
    if cold.is_empty() {
        return Ok(());
    }
    let (mut routes, mut ring, mut bytes) = (0, 0, 0);
    unsafe { ds_dispatch_limits(&mut routes, &mut ring, &mut bytes) };
    ensure!(
        routes as usize == ROUTES && ring as usize == RING && bytes as usize == size_of::<Report>(),
        "resident dispatch: native limits {routes}/{ring}/{bytes} differ from the host's"
    );
    let mut values = vec![0u64; EXPERT_KEYS];
    for (key, &ptr) in cold {
        if key.2 == SlotFormat::Full && matches!(key.0, Layer::Backbone(_)) {
            values[frequency_index(*key)] = ptr as u64;
        }
    }
    let devices = rt.devices;
    let prepared = (|| -> Result<()> {
        for (i, &device) in devices.iter().enumerate() {
            let peer = devices[1 - i];
            // Every cold copy must be readable by this device through its own address.
            for &ptr in cold.values() {
                let mapped = unsafe { ds_dispatch_host_mapped(device, ptr as *const c_void) };
                ensure!(mapped == 1, "cold copy {ptr:#x} is not mapped into device {device} ({mapped})");
            }
            let mut table = ptr::null_mut();
            cuda(unsafe { ds_dispatch_cold_table(device, values.as_ptr(), EXPERT_KEYS as i32, &mut table) })
                .with_context(|| format!("cold-copy table on device {device}"))?;
            let mut ring = ptr::null_mut();
            cuda(unsafe { ds_dispatch_ring(device, &mut ring) })
                .with_context(|| format!("report ring on device {device}"))?;
            cuda(unsafe { ds_dispatch_preload(device, if peer != device { peer } else { -1 }) })
                .with_context(|| format!("kernels and peer access on device {device}"))?;
            let _ = STATE[device as usize].set(DeviceState { ring: ring as usize, cold: table as usize });
        }
        Ok(())
    })();
    match prepared {
        Ok(()) => READY.store(true, Relaxed),
        Err(e) => eprintln!("resident dispatch: not prepared ({e:#}); WW_RESIDENT_DISPATCH=1 will decline every layer"),
    }
    if boot() {
        eprintln!("resident dispatch: on (decode MoE layers without the route read-back; WW_RESIDENT_DISPATCH=1)");
    }
    Ok(())
}

// ---- The decision -------------------------------------------------------------

/// Why a layer is not dispatched (counted only while the flag is on).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Decline {
    /// A decode-graph recording, or a graph segment that already routed.
    Graph,
    /// A draft layer, an unprepared boot, or a path the host must see the
    /// routes for before the kernels.
    Path,
    /// More than [`ROUTES`] routes.
    Rows,
    /// An expert of this layer is neither pinned on its device nor in the cold plan.
    Coverage,
}

/// What the decision reads (everything but the coverage, asked last).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Inputs {
    pub(super) backbone: bool,
    pub(super) capturing: bool,
    pub(super) graph_entry: bool,
    pub(super) ready: bool,
    /// Expert stats, `WW_MOE_STATS`, dispatch verify, prefetch, the lookahead
    /// probe, CPU experts, expert balance, a prompt lane, or a boot with
    /// per-home issuing threads or the pipelined decode.
    pub(super) vetoed: bool,
    pub(super) routes: usize,
}

/// The decision, in order (coverage last: it is the only check with a cost).
pub(super) fn decline(inputs: &Inputs, covered: impl FnOnce() -> bool) -> Option<Decline> {
    if inputs.capturing || inputs.graph_entry {
        return Some(Decline::Graph);
    }
    if !inputs.backbone || !inputs.ready || inputs.vetoed {
        return Some(Decline::Path);
    }
    if inputs.routes > ROUTES {
        return Some(Decline::Rows);
    }
    if !covered() {
        return Some(Decline::Coverage);
    }
    None
}

fn count(decline: Decline) {
    match decline {
        Decline::Graph => &DECLINED_GRAPH,
        Decline::Path => &DECLINED_PATH,
        Decline::Rows => &DECLINED_ROWS,
        Decline::Coverage => &DECLINED_COVERAGE,
    }
    .fetch_add(1, Relaxed);
}

/// Whether every expert of `layer` has a pinned slot on the device that
/// computes it (`primary_has`'s split) or a pinned host copy. Pins are made
/// once at boot, so the answer is cached per placement.
fn covered(rt: &mut Runtime, index: usize, primary: i32, peer: i32, parallel: bool, swapped: bool) -> Result<bool> {
    type Placement = (usize, i32, i32, bool, bool);
    static CACHE: Mutex<Option<HashMap<Placement, bool>>> = Mutex::new(None);
    let key = (index, primary, peer, parallel, swapped);
    if let Some(&known) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&key) {
        return Ok(known);
    }
    let cold = cold_experts();
    let mut all = true;
    for expert in 0..EXPERTS {
        let device = if !parallel || (on_primary(expert) != swapped) { primary } else { peer };
        let full = Layer::Backbone(index).full(expert);
        if !cold.contains_key(&full) && !rt.moe_cache.device(device)?.pinned.contains(&full) {
            all = false;
            break;
        }
    }
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(key, all);
    Ok(all)
}

/// Whether this decode layer is dispatched. Called before the MoE entry (the
/// router then starts no read-back). Off: one relaxed load, nothing counted.
pub(super) fn decide(
    rt: &mut Runtime,
    layer: Layer,
    batch: usize,
    parallel: bool,
    peer_id: i32,
    graph_entry: bool,
) -> Result<bool> {
    if !enabled() {
        return Ok(false);
    }
    let primary = rt.device;
    let vetoed = gpu_dispatch_verify()
        || expert_stats::path().is_some()
        || rt.moe_cache.device(primary)?.metrics
        || prefetch()
        || lookahead_probe()
        || cpu_experts_max_t() > 0
        || (balance::enabled() && balance::plan().is_some())
        || crate::runtime::lanes::current() >= 0
        // One issuing thread per device (as `WW_FETCH_EARLY`): the report
        // queue is processed in issue order and the stream-order argument
        // assumes one issuer; per-home threads and the pipelined decode are
        // not audited.
        || !fetch_early_allowed();
    let inputs = Inputs {
        backbone: matches!(layer, Layer::Backbone(_)),
        capturing: crate::decode_graph::capturing(),
        graph_entry,
        ready: READY.load(Relaxed)
            && STATE[primary as usize].get().is_some()
            && (!parallel || STATE[peer_id as usize].get().is_some()),
        vetoed,
        routes: batch * TOP_K,
    };
    let mut failed = None;
    let decision = decline(&inputs, || {
        let Layer::Backbone(index) = layer else { return false };
        let swapped = rt.swapped_roles(index);
        covered(rt, index, primary, peer_id, parallel, swapped).unwrap_or_else(|e| {
            failed = Some(e);
            false
        })
    });
    if let Some(e) = failed {
        return Err(e);
    }
    match decision {
        None => Ok(true),
        Some(d) => {
            count(d);
            Ok(false)
        }
    }
}

// ---- Reports and the deferred bookkeeping --------------------------------------

/// A dispatched layer whose report the host has not read yet.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Pending {
    pub(super) seq: u32,
    pub(super) layer: usize,
    pub(super) primary: i32,
    pub(super) peer: Option<i32>,
    pub(super) parallel: bool,
    pub(super) swapped: bool,
}

static QUEUE: Mutex<VecDeque<Pending>> = Mutex::new(VecDeque::new());
static QUEUED: AtomicUsize = AtomicUsize::new(0);
static SEQ: AtomicU32 = AtomicU32::new(0);

/// The next sequence number (never 0: a zeroed report is never ready).
pub(super) fn next_seq(counter: &AtomicU32) -> u32 {
    loop {
        let s = counter.fetch_add(1, Relaxed).wrapping_add(1);
        if s != 0 {
            return s;
        }
    }
}

/// The ring slot of `seq` on `device`.
fn slot(device: i32, seq: u32) -> *mut Report {
    let ring = STATE[device as usize].get().map_or(0, |s| s.ring);
    (ring + (seq as usize % RING) * size_of::<Report>()) as *mut Report
}

/// The report of `seq` if its builder has published it (sequence word read
/// first, with acquire ordering, then the rest).
pub(super) fn read_ready(report: *const Report, seq: u32) -> Option<Report> {
    // SAFETY: a valid ring slot; the device stores into it concurrently, so
    // every read is volatile and the payload is read after the sequence word.
    unsafe {
        let published = ptr::read_volatile(ptr::addr_of!((*report).seq));
        if published != seq {
            return None;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Some(ptr::read_volatile(report))
    }
}

/// Unique experts of one side, ascending (the order the waiting path acquires in).
pub(super) fn side_experts(experts: &[u16], mine: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut v: Vec<usize> = experts.iter().map(|&e| e as usize).filter(|&e| mine(e)).collect();
    v.sort_unstable();
    v.dedup();
    v
}

impl DeviceCache {
    /// The hit path of `acquire_for_group` for one routed expert of a
    /// dispatched layer: one clock tick, the LFU touch and the hit count when
    /// resident; a miss count otherwise (the device already served it from
    /// host memory). Returns whether it was resident.
    fn dispatch_touch(&mut self, key: Key) -> bool {
        self.clock += 1;
        let stamp = self.clock;
        self.decoding = key.2 == SlotFormat::Full;
        if self.touch(key, stamp).is_some() {
            expert_cache::hit(self.device);
            true
        } else {
            expert_cache::miss(self.device);
            false
        }
    }
}

/// One side's bookkeeping of a dispatched layer: the touches of the
/// waiting path's `acquire_routed` (same experts, same order, same clock),
/// then `promote` for each expert that had no slot, with the group's start
/// as the eviction guard (no expert touched here is evicted). Returns the
/// promotions started.
pub(super) fn bookkeeping(
    cache: &mut DeviceCache,
    layer: Layer,
    experts: &[usize],
    mut promote: impl FnMut(&mut DeviceCache, Key, u64) -> Result<bool>,
) -> Result<usize> {
    let group_start = cache.clock;
    let missed: Vec<Key> = experts
        .iter()
        .map(|&e| layer.full(e))
        .filter(|&key| !cache.dispatch_touch(key))
        .collect();
    let mut started = 0;
    for key in missed {
        if promote(cache, key, group_start)? {
            started += 1;
        }
    }
    Ok(started)
}

/// The production `promote` of [`bookkeeping`]: a cold expert not resident
/// and not in flight, while fewer than `WW_CPU_PROMOTE` copies run.
fn promote_cold(cache: &mut DeviceCache, key: Key, group_start: u64, capacity: &mut Option<usize>) -> Result<bool> {
    if cache.slots.contains_key(&key)
        || !cold_experts().contains_key(&key)
        || cache.promoting.len() >= promote_limit()
        || cache.promoting.iter().any(|p| p.0 == key)
    {
        return Ok(false);
    }
    let capacity = match *capacity {
        Some(c) => c,
        None => *capacity.insert(cache.capacity(SLOT_BYTES)?),
    };
    let before = cache.promoting.len();
    cache.promote(key, capacity, group_start)?;
    Ok(cache.promoting.len() > before)
}

/// Read one report pair and do its bookkeeping. Fails the step when the
/// device left a route out (no slot and no pinned copy: impossible on a
/// covered layer).
fn process(rt: &mut Runtime, p: &Pending, primary: &Report, peer: Option<&Report>) -> Result<()> {
    let missing = primary.missing as i64 + peer.map_or(0, |r| r.missing as i64);
    if missing > 0 {
        UNSERVED.fetch_add(missing as u64, Relaxed);
        bail!(
            "resident dispatch: {missing} routes of backbone layer {} had neither a slot nor a pinned host copy",
            p.layer
        );
    }
    let cold_routes = primary.cold_routes as u64 + peer.map_or(0, |r| r.cold_routes as u64);
    if cold_routes > 0 {
        MISS_LAYERS.fetch_add(1, Relaxed);
        MISS_ROUTES.fetch_add(cold_routes, Relaxed);
    }
    let n = (primary.n.max(0) as usize).min(ROUTES);
    let experts = &primary.experts[..n];
    let layer = Layer::Backbone(p.layer);
    let current = rt.device;
    let sides: Vec<(i32, bool)> = std::iter::once((p.primary, true)).chain(p.peer.map(|q| (q, false))).collect();
    for (device, primary_side) in sides {
        let unique = side_experts(experts, |e| !p.parallel || (on_primary(e) != p.swapped) == primary_side);
        if unique.is_empty() {
            continue;
        }
        cuda(unsafe { cudaSetDevice(device) })?;
        let result = (|| -> Result<usize> {
            let cache = rt.moe_cache.device(device)?;
            let mut capacity = None;
            bookkeeping(cache, layer, &unique, |c, key, start| promote_cold(c, key, start, &mut capacity))
        })();
        cuda(unsafe { cudaSetDevice(current) })?;
        PROMOTIONS.fetch_add(result? as u64, Relaxed);
    }
    Ok(())
}

/// Reports not read yet (one relaxed load: the waiting path asks every layer).
pub(super) fn pending() -> bool {
    QUEUED.load(Relaxed) > 0
}

/// Read the published reports, oldest first, and do their bookkeeping.
/// `wait_oldest`: wait for the oldest report (the ring is full); the GPU
/// always gets there (no kernel waits for the host). Stops at the first
/// report not yet published otherwise.
pub(super) fn drain(rt: &mut Runtime, wait_oldest: bool) -> Result<()> {
    let mut wait = wait_oldest;
    loop {
        let Some(front) = QUEUE.lock().unwrap_or_else(|e| e.into_inner()).front().copied() else {
            return Ok(());
        };
        let ready = |front: &Pending| -> Option<(Report, Option<Report>)> {
            let p = read_ready(slot(front.primary, front.seq), front.seq)?;
            let q = match front.peer {
                Some(q) => Some(read_ready(slot(q, front.seq), front.seq)?),
                None => None,
            };
            Some((p, q))
        };
        let reports = match ready(&front) {
            Some(r) => r,
            None if wait => {
                BLOCKING_DRAINS.fetch_add(1, Relaxed);
                let started = std::time::Instant::now();
                loop {
                    if let Some(r) = ready(&front) {
                        break r;
                    }
                    ensure!(
                        started.elapsed() < std::time::Duration::from_secs(60),
                        "resident dispatch: report {} of backbone layer {} not published after 60 s",
                        front.seq,
                        front.layer
                    );
                    std::thread::yield_now();
                }
            }
            None => return Ok(()),
        };
        wait = false;
        QUEUE.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        QUEUED.fetch_sub(1, Relaxed);
        process(rt, &front, &reports.0, reports.1.as_ref())?;
    }
}

/// Whether report `seq` would reuse the ring slot of the oldest unread report
/// `oldest` (or come too close to it): their distance, wrapping, is at least
/// `RING - 1` (2^32 is a multiple of `RING`, so the wrap keeps slot = seq % RING).
pub(super) fn ring_full(oldest: Option<u32>, seq: u32) -> bool {
    oldest.is_some_and(|o| seq.wrapping_sub(o) >= RING as u32 - 1)
}

fn enqueue(p: Pending) {
    QUEUE.lock().unwrap_or_else(|e| e.into_inner()).push_back(p);
    QUEUED.fetch_add(1, Relaxed);
}

// ---- The dispatched layer ---------------------------------------------------------

/// One peer's descriptor storage as `forward_resident` stages it: packed
/// routes, buffers, jobs, rows, counts, destinations (all on the peer).
pub(super) type PeerDesc = (*mut f32, PeerBuffers, *mut c_void, *mut c_void, *mut i32, *mut i32);

/// The rest of a dispatched decode layer after its MoE entry (router,
/// shared expert, staging): builds, expert passes, gather, finish. No host
/// wait; the bookkeeping of earlier layers runs first.
#[allow(clippy::too_many_arguments)]
pub(super) fn layer<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    x: &Dev,
    batch: usize,
    packed: *mut f32,
    peer_work: Option<PeerWork>,
    peer_desc: Option<PeerDesc>,
    primary: (*mut c_void, *mut c_void, *mut i32),
    shape: (usize, usize, i32, i32),
    weighted: &mut Dev,
    mut shared_out: Dev,
    peer_id: i32,
    parallel: bool,
) -> Result<Option<Dev>> {
    let Layer::Backbone(index) = layer else { bail!("resident dispatch: not a backbone layer") };
    ensure!(batch * K <= ROUTES, "resident dispatch: {} routes", batch * K);
    let primary_id = rt.device;
    let (jobs, rows, counts) = primary;
    let (max_jobs, max_rows, splits, fused) = shape;
    let swapped = rt.swapped_roles(index);
    let (primary_code, peer_code) = parities(rt, layer);
    let layer_base = frequency_index(Key(layer, 0, SlotFormat::Full));
    LAYERS.fetch_add(1, Relaxed);
    // 0. Earlier layers' reports (published ones only), then the promotions
    //    that have landed: their slot-table entries go out in stream order,
    //    before this layer's builders read the table.
    drain(rt, false)?;
    for device in [primary_id, peer_id] {
        if device == primary_id || peer_desc.is_some() {
            cuda(unsafe { cudaSetDevice(device) })?;
            let landed = rt.moe_cache.device(device)?.land_promoted();
            cuda(unsafe { cudaSetDevice(primary_id) })?;
            landed?;
        }
    }
    // The ring is full when the oldest unread report is RING - 1 sequence
    // numbers behind this one (not when RING - 1 reports are queued: a layer
    // that failed after taking its number leaves a gap, and the new report
    // would then overwrite an unread one in the same ring slot).
    let seq = next_seq(&SEQ);
    while ring_full(QUEUE.lock().unwrap_or_else(|e| e.into_inner()).front().map(|p| p.seq), seq) {
        drain(rt, true)?;
    }
    // 1. The builders: every route gets a slot or its pinned copy.
    let build = |rt: &mut Runtime,
                 device: i32,
                 packed: *const f32,
                 parity: i32,
                 staged: bool,
                 (jobs, rows, counts, dest): (*mut c_void, *mut c_void, *mut i32, *mut i32),
                 report_routes: bool|
     -> Result<()> {
        let table = rt.moe_cache.device(device)?.slot_table as *const u64;
        let state = STATE[device as usize].get().copied().context("resident dispatch: device not prepared")?;
        cuda(unsafe { cudaSetDevice(device) })?;
        let status = unsafe {
            ds_moe_build_decode_dispatch(
                packed,
                batch as i32,
                E as i32,
                K as i32,
                table.add(layer_base) as *const c_void,
                parity,
                device_div(),
                staged.into(),
                JOB_ROWS as i32,
                jobs,
                rows,
                counts,
                max_jobs as i32,
                max_rows as i32,
                (state.cold as *const u64).add(layer_base) as *const c_void,
                dest,
                slot(device, seq) as *mut c_void,
                seq,
                report_routes.into(),
            )
        };
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)
    };
    let primary_parity = if parallel { primary_code } else { -1 };
    build(rt, primary_id, packed as *const f32, primary_parity, false, (jobs, rows, counts, ptr::null_mut()), true)?;
    if let Some((pp, _, pj, pr, pc, pd)) = &peer_desc {
        build(rt, peer_id, *pp as *const f32, peer_code, true, (*pj, *pr, *pc, *pd), false)?;
    }
    enqueue(Pending {
        seq,
        layer: index,
        primary: primary_id,
        peer: peer_desc.as_ref().map(|_| peer_id),
        parallel,
        swapped,
    });
    // 2. The expert passes at the upper bound (padded jobs exit at once).
    {
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                jobs as *const c_void,
                max_jobs as i32,
                rows as *const c_void,
                max_rows as i32,
                x.as_ptr(),
                weighted.as_mut_ptr(),
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    if let Some((_, buffers, pj, pr, _, _)) = &peer_desc {
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                *pj as *const c_void,
                max_jobs as i32,
                *pr as *const c_void,
                max_rows as i32,
                buffers.x,
                buffers.output,
                0,
                splits,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
    }
    // 3. The peer's rows into their rank slots, read in place, then the finish.
    if let (Some(work), Some((_, buffers, _, _, pc, pd))) = (&peer_work, &peer_desc) {
        let link = work.0;
        cuda(unsafe { ds_moe_peer_end(link) })?;
        cuda(unsafe {
            ds_moe_peer_gather_dev_n(link, buffers.output, *pd, *pc, max_rows as i32, weighted.as_mut_ptr())
        })?;
    }
    drop(peer_work);
    cuda(unsafe { ds_moe_finish(weighted.as_ptr(), shared_out.as_mut_ptr(), shared_out.len(), K as i32) })?;
    Ok(Some(shared_out))
}

#[cfg(test)]
#[path = "dispatch_tests.rs"]
mod tests;
