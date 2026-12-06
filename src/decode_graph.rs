//! `DS4_DECODE_GRAPH=1` (default off): CUDA graphs for the routing-insensitive
//! part of each resident decode layer, bucketed by the step's row count.
//!
//! Per (device, layer, bucket) one graph records the segment between the
//! attention output and the expert dispatch:
//!
//! `expand(h, y_attn)` → `prepare(ffn)` (hyper-connection projection and
//! norm; one `expand_prepare` with `DS4_FUSE_RESIDUAL=1`) → router GEMM → GPU top-k → router read-back start (pinned D2H and an
//! external event record) → shared expert (w1, w3, SwiGLU, w2).
//!
//! The segment's inputs (`h`, `mix`, the attention output) live in a fixed
//! per-device arena for the whole step, and every transient it allocates is
//! bump-allocated from the same arena, so a replay sees the addresses the
//! capture saw. Steps are padded to a bucket (vLLM's capture sizes by
//! default) unless padding would cross a dense-kernel tile switch, in which
//! case the exact row count is its own bucket. The first sighting of a key
//! runs the segment eagerly (warming weight caches and scratch sizes), the
//! second captures it, later ones replay. Anything that cannot replay runs
//! the eager code and is counted in `/metrics` (`decode_graph`).
//!
//! The expert dispatch, the attention and everything else stay eager: see
//! docs/decode-step-graphs-2026-12-05.md for what blocks a full-step graph.

use crate::model::DIM;
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

extern "C" {
    fn ds_dg_capture_begin(device: i32) -> i32;
    fn ds_dg_capture_end(instantiate: i32, exec: *mut *mut c_void, nodes: *mut usize) -> i32;
    fn ds_dg_launch(exec: *mut c_void) -> i32;
    fn ds_dg_destroy(device: i32, exec: *mut c_void);
    fn ds_dg_copy(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_dg_zero(dst: *mut c_void, bytes: usize) -> i32;
    fn ds_dg_scratch_epoch() -> u64;
}

fn cuda(code: i32, what: &str) -> Result<()> {
    ensure!(code == 0, "decode graph: {what} failed (CUDA error {code})");
    Ok(())
}

/// Hyper-connection controls per row (`residual::CONTROLS`).
const CONTROLS: usize = 24;
/// Hyper-connection streams per row (`h` holds `4 * DIM` floats per row).
const STREAMS: usize = 4;
/// Per-row arena transients of the segment, in allocation order
/// (`moe::graph_ffn_segment`): FFN input (DIM), inverse norm (1, fused
/// residual), hc projection (24), router logits (384), packed routes (12),
/// shared w1/w3 outputs (2 x 2304) and w2 output (DIM). The unfused residual
/// allocates the projection before the input and no inverse norm (smaller).
const SEGMENT_TRANSIENTS: [usize; 8] = [DIM, 1, CONTROLS, 384, 12, 2304, 2304, DIM];
/// Arena elements per bucket row for the segment's transients (15,269 by
/// the list above), rounded up.
const SCRATCH_PER_ROW: usize = 16384;
/// Scratch a bucket needs with per-allocation alignment (checked before a
/// segment runs, so the cursor cannot run out halfway through).
fn segment_elements(bucket: usize) -> usize {
    SEGMENT_TRANSIENTS
        .iter()
        .map(|t| (bucket * t).next_multiple_of(ALIGN))
        .sum::<usize>()
        + ALIGN
}
/// Per-allocation alignment (elements): 256 bytes, like `cudaMalloc`.
const ALIGN: usize = 64;
/// Capture attempts per key before the key stays eager for the process.
const CAPTURE_ATTEMPTS: u32 = 3;

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_GRAPH").as_deref() == Ok("1"))
}

/// `DS4_DECODE_GRAPH_BUCKETS` (comma-separated row counts, default vLLM's
/// `1,2,4,6,8,12,16,24,32,36`).
fn buckets() -> &'static [usize] {
    static B: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        parse_buckets(std::env::var("DS4_DECODE_GRAPH_BUCKETS").ok().as_deref())
            .unwrap_or_else(|e| {
                eprintln!("DS4_DECODE_GRAPH_BUCKETS ignored: {e:#}");
                parse_buckets(None).unwrap()
            })
    })
}

fn parse_buckets(spec: Option<&str>) -> Result<Vec<usize>> {
    let spec = spec.unwrap_or("1,2,4,6,8,12,16,24,32,36");
    let mut out = spec
        .split(',')
        .map(|s| s.trim().parse::<usize>().context("bucket is not a row count"))
        .collect::<Result<Vec<_>>>()?;
    out.sort_unstable();
    out.dedup();
    ensure!(
        !out.is_empty() && out[0] > 0 && *out.last().unwrap() <= 256,
        "buckets must be 1..=256"
    );
    Ok(out)
}

/// Row counts at which a dense projection changes kernel shape for the same
/// weights (`native/dense.cu` `ds_project`): MXFP8 projections reuse decoded
/// weights across `DS4_VERIFY_MX_TILES` fragments from 32 rows, and with
/// `DS4_DOT_TILE=1` the stable dot switches tiles at 12 and 32. Padding
/// across a switch would change the kernel the real rows run through.
fn tile_switches() -> &'static [usize] {
    static T: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        if std::env::var("DS4_DOT_TILE").as_deref() == Ok("1") {
            vec![12, 32]
        } else {
            vec![32]
        }
    })
}

/// The graph row count for a step of `rows` rows: the smallest bucket that
/// holds it, or `rows` itself when padding would cross a kernel switch.
/// `None` above the largest bucket.
fn bucket_for(rows: usize, buckets: &[usize], switches: &[usize]) -> Option<usize> {
    let padded = *buckets.iter().find(|&&b| b >= rows)?;
    let crosses = switches.iter().any(|&t| rows < t && padded >= t);
    Some(if crosses { rows } else { padded })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Reason {
    /// The step has more rows than the largest bucket.
    RowsOverMax,
    /// `forward_layers` step that is not a resident decode step: prefill or a
    /// mixed batch, a decoder skip, bounded replay, BF16 streams, a plain
    /// multi-row decode, or an MoE configuration without the resident path
    /// (`DS4_MOE_CUDA_GRAPH=1`, no GPU dispatch/slot table, unfused or
    /// unstaged experts). Two-home steps (`DS4_HOMES=2` with sessions on both
    /// homes) run `forward_layers_lanes` and are never planned or counted.
    Ineligible,
    /// The key's first sighting: ran eagerly to warm caches and scratch.
    Warmup,
    /// Recording failed (a synchronous, allocating or legacy-stream call
    /// inside the segment); the segment ran eagerly.
    CaptureFailed,
    /// Every capture attempt for this key failed; it stays eager.
    CaptureDisabled,
    /// A captured address moved (dense scratch, router read-back buffer),
    /// before a replay or during a recording: the graph was dropped and the
    /// key will be recaptured.
    Stale,
    /// The MoE layer did not take the resident path and recomputed the
    /// router and shared expert itself.
    EntryUnused,
    /// `DS4_DECODE_GRAPH_MAX` executable graphs are held; ran eagerly.
    GraphLimit,
    /// The step's inputs are not where a graph expects them (the arena could
    /// not be allocated or adopted, or the bucket does not fit it); the
    /// original eager FFN entry ran.
    InputMismatch,
    /// A recording's node count differs from the first recording's (the
    /// segment has the same launches for every layer and bucket): discarded.
    NodeMismatch,
}

impl Reason {
    const ALL: [Reason; 10] = [
        Reason::RowsOverMax,
        Reason::Ineligible,
        Reason::Warmup,
        Reason::CaptureFailed,
        Reason::CaptureDisabled,
        Reason::Stale,
        Reason::EntryUnused,
        Reason::GraphLimit,
        Reason::InputMismatch,
        Reason::NodeMismatch,
    ];
    fn name(self) -> &'static str {
        match self {
            Reason::RowsOverMax => "rows_over_max",
            Reason::Ineligible => "ineligible",
            Reason::Warmup => "warmup",
            Reason::CaptureFailed => "capture_failed",
            Reason::CaptureDisabled => "capture_disabled",
            Reason::Stale => "stale",
            Reason::EntryUnused => "entry_unused",
            Reason::GraphLimit => "graph_limit",
            Reason::InputMismatch => "input_mismatch",
            Reason::NodeMismatch => "node_mismatch",
        }
    }
}

static REPLAYS: AtomicU64 = AtomicU64::new(0);
static CAPTURES: AtomicU64 = AtomicU64::new(0);
static REAL_ROWS: AtomicU64 = AtomicU64::new(0);
static PADDED_ROWS: AtomicU64 = AtomicU64::new(0);
static GRAPHS: AtomicU64 = AtomicU64::new(0);
static NODES: AtomicU64 = AtomicU64::new(0);
static VERIFIED: AtomicU64 = AtomicU64::new(0);
static VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Counted per layer segment (40 per decode step).
pub(crate) fn fallback(reason: Reason) {
    FALLBACKS[reason as usize].fetch_add(1, Relaxed);
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// Layer segments replayed from a captured graph.
    graph_replays: u64,
    /// Graphs recorded (including recaptures after `stale`).
    graph_captures: u64,
    /// Executable graphs currently held.
    graphs: u64,
    /// Node count of the first recording (every recording must match).
    graph_nodes: u64,
    /// Rows of the replayed/warmed segments before and after bucket padding.
    real_rows: u64,
    padded_rows: u64,
    /// `DS4_DECODE_GRAPH_VERIFY=1`: route read-backs compared against a
    /// synchronous copy, and how many differed.
    routes_verified: u64,
    routes_mismatched: u64,
    /// Layer segments that ran eagerly, by reason.
    graph_fallbacks: BTreeMap<&'static str, u64>,
}

/// `/metrics` section; `None` (omitted) unless `DS4_DECODE_GRAPH=1`.
pub(crate) fn stats() -> Option<Stats> {
    if !enabled() {
        return None;
    }
    Some(Stats {
        graph_replays: REPLAYS.load(Relaxed),
        graph_captures: CAPTURES.load(Relaxed),
        graphs: GRAPHS.load(Relaxed),
        graph_nodes: NODES.load(Relaxed),
        real_rows: REAL_ROWS.load(Relaxed),
        padded_rows: PADDED_ROWS.load(Relaxed),
        routes_verified: VERIFIED.load(Relaxed),
        routes_mismatched: VERIFY_MISMATCHES.load(Relaxed),
        graph_fallbacks: Reason::ALL
            .iter()
            .map(|&r| (r.name(), FALLBACKS[r as usize].load(Relaxed)))
            .collect(),
    })
}

thread_local! {
    static CAPTURING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is recording a decode graph. Host entry points that
/// would allocate, free, reserve, upload or evict check it and fail (failing
/// the capture, so the segment runs eagerly) before any native call: those
/// calls are illegal inside a capture and some take the allocator's
/// non-reentrant lifetime mutex.
pub(crate) fn capturing() -> bool {
    CAPTURING.with(|c| c.get())
}

#[cfg(test)]
pub(crate) fn set_capturing_for_test(on: bool) {
    CAPTURING.with(|c| c.set(on));
}

/// `DS4_DECODE_GRAPH_VERIFY=1` (debug): after each replayed layer's router
/// wait, compare the pinned read-back the graph's external event released
/// with a synchronous copy of the routes.
pub(crate) fn verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_GRAPH_VERIFY").as_deref() == Ok("1"))
}

pub(crate) fn verify_routes(layer: usize, released: &[f32], synchronous: &[f32]) {
    VERIFIED.fetch_add(1, Relaxed);
    let same = released.len() == synchronous.len()
        && released.iter().zip(synchronous).all(|(a, b)| a.to_bits() == b.to_bits());
    if !same {
        let n = VERIFY_MISMATCHES.fetch_add(1, Relaxed);
        if n < 20 {
            eprintln!("decode graph route read-back mismatch at layer {layer}");
        }
    }
}

/// Bump allocator over an arena's scratch region (see `Runtime::buffer`).
pub(crate) struct Cursor {
    device: i32,
    base: *mut f32,
    capacity: usize,
    offset: usize,
}
// The cursor only lives on the inference thread, like the Runtime it is in.
unsafe impl Send for Cursor {}

impl Cursor {
    pub(crate) fn take(&mut self, device: i32, len: usize) -> Result<*mut f32> {
        ensure!(
            device == self.device,
            "decode graph segment allocated on device {device}, recording device {}",
            self.device
        );
        let start = self.offset.next_multiple_of(ALIGN);
        let end = start.checked_add(len).context("arena offset overflow")?;
        ensure!(
            end <= self.capacity,
            "decode graph arena exhausted ({end} > {} elements)",
            self.capacity
        );
        self.offset = end;
        Ok(self.base.wrapping_add(start))
    }
}

/// Fixed per-device storage: `[h | mix | y | scratch]`, sized for the
/// largest bucket. Held for the process (about 6 MiB per device at 36 rows).
struct Arena {
    _storage: Dev,
    h: *mut f32,
    mix: *mut f32,
    y: *mut f32,
    scratch: *mut f32,
    scratch_len: usize,
    rows: usize,
}

fn arena_layout(rows: usize) -> [usize; 4] {
    let align = |n: usize| n.next_multiple_of(ALIGN);
    [
        align(rows * STREAMS * DIM),
        align(rows * CONTROLS),
        align(rows * DIM),
        rows * SCRATCH_PER_ROW + 16 * ALIGN,
    ]
}

/// Captured address assumptions; a replay requires an exact match.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fingerprint {
    scratch_epoch: u64,
    router_host: usize,
    arena: usize,
}

/// Arena offsets (elements) of the segment outputs.
#[derive(Clone, Copy)]
struct Outputs {
    x: usize,
    logits: usize,
    packed: usize,
    shared: usize,
}

enum Slot {
    /// Ran eagerly once; the next sighting records.
    Warm { failures: u32 },
    Ready {
        exec: *mut c_void,
        fingerprint: Fingerprint,
        outputs: Outputs,
    },
    /// Every recording attempt failed.
    Eager,
}

type Key = (i32, usize, usize, bool);

/// The router/shared-expert results a replayed (or warmed) segment left for
/// `moe::forward` of the same layer.
pub(crate) struct FfnEntry {
    pub(crate) layer: usize,
    pub(crate) device: i32,
    pub(crate) batch: usize,
    pub(crate) x: *const f32,
    pub(crate) logits: *mut f32,
    pub(crate) packed: *mut f32,
    pub(crate) shared: *mut f32,
}

#[derive(Default)]
pub(crate) struct DecodeGraphs {
    arenas: HashMap<i32, Arena>,
    graphs: HashMap<Key, Slot>,
    entry: Option<FfnEntry>,
}

impl DecodeGraphs {
    /// Destroy every executable graph. `Runtime` calls this before its dense
    /// contexts and the expert cache (router read-back buffer and event, which
    /// the graphs reference) are torn down.
    pub(crate) fn release(&mut self) {
        self.entry = None;
        for (key, slot) in self.graphs.drain() {
            if let Slot::Ready { exec, .. } = slot {
                unsafe { ds_dg_destroy(key.0, exec) };
                GRAPHS.fetch_sub(1, Relaxed);
            }
        }
    }
}

impl Drop for DecodeGraphs {
    fn drop(&mut self) {
        self.release();
    }
}

/// Eligibility and bucket of a target step (called once per
/// `forward_layers`). Counts the per-layer fallbacks of an ineligible step.
pub(crate) fn plan_step(rows: usize, eligible: bool) -> Option<usize> {
    if !enabled() {
        return None;
    }
    if !eligible {
        FALLBACKS[Reason::Ineligible as usize].fetch_add(40, Relaxed);
        return None;
    }
    match bucket_for(rows, buckets(), tile_switches()) {
        Some(b) => Some(b),
        None => {
            FALLBACKS[Reason::RowsOverMax as usize].fetch_add(40, Relaxed);
            None
        }
    }
}

fn arena<'a>(rt: &'a mut Runtime, device: i32) -> Result<&'a Arena> {
    if !rt.decode_graphs.arenas.contains_key(&device) {
        ensure!(rt.graph_cursor.is_none(), "arena allocation inside a segment");
        let rows = *buckets().last().unwrap();
        let layout = arena_layout(rows);
        let total: usize = layout.iter().sum();
        let saved = rt.device;
        // Held for the process: never a v1/v2 decode-arena slice (those are
        // reset or reused within the step); the pooled path keeps it live.
        let mut storage = rt.on_device(device, |rt| rt.pooled_buffer(total))?;
        rt.on_device(device, |_| {
            cuda(
                unsafe { ds_dg_zero(storage.as_mut_ptr().cast(), total * 4) },
                "arena zero",
            )
        })?;
        ensure!(rt.device == saved, "device not restored");
        let base = storage.as_mut_ptr();
        let at = |i: usize| unsafe { base.add(layout[..i].iter().sum::<usize>()) };
        let arena = Arena {
            h: at(0),
            mix: at(1),
            y: at(2),
            scratch: at(3),
            scratch_len: layout[3],
            rows,
            _storage: storage,
        };
        rt.decode_graphs.arenas.insert(device, arena);
    }
    Ok(&rt.decode_graphs.arenas[&device])
}

#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// The hyper-connection streams (`rows * 4 * DIM`).
    H,
    /// The hyper-connection controls (`rows * 24`).
    Mix,
}

/// Move a step-lifetime activation into the fixed arena of the current
/// device and return a borrowed view of its `rows` rows. Rows up to the
/// bucket are zeroed (with the attention-output padding when `part` is `H`),
/// so padded rows compute on zeros. If the arena is unavailable the
/// activation is returned unchanged; `ffn_entry` then sees inputs outside the
/// arena and runs the eager FFN entry (`input_mismatch`). CUDA errors from the
/// copies are real faults and propagate.
pub(crate) fn adopt(rt: &mut Runtime, src: Dev, part: Part, rows: usize, bucket: usize) -> Result<Dev> {
    let device = rt.device;
    let width = match part {
        Part::H => STREAMS * DIM,
        Part::Mix => CONTROLS,
    };
    if src.device() != device || src.len() != rows * width || rows > bucket {
        return Ok(src);
    }
    let (ptr, y) = match arena(rt, device) {
        Ok(a) if bucket <= a.rows => match part {
            Part::H => (a.h, Some(a.y)),
            Part::Mix => (a.mix, None),
        },
        Ok(_) => return Ok(src),
        Err(e) => {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 5 {
                eprintln!("decode graph arena unavailable on device {device}: {e:#}");
            }
            return Ok(src);
        }
    };
    unsafe {
        // A same-device layer-20 "move" (one home) hands back the arena view.
        if src.as_ptr() != ptr.cast_const() {
            cuda(ds_dg_copy(ptr.cast(), src.as_ptr().cast(), rows * width * 4), "adopt copy")?;
        }
        cuda(ds_dg_zero(ptr.add(rows * width).cast(), (bucket - rows) * width * 4), "adopt pad")?;
        if let Some(y) = y {
            cuda(ds_dg_zero(y.add(rows * DIM).cast(), (bucket - rows) * DIM * 4), "y pad")?;
        }
    }
    drop(src);
    Ok(rt.borrow_dev(device, ptr, rows * width))
}

fn fingerprint(rt: &mut Runtime, device: i32) -> Result<Fingerprint> {
    Ok(Fingerprint {
        scratch_epoch: unsafe { ds_dg_scratch_epoch() },
        router_host: crate::moe::router_host(rt, device)?,
        arena: rt.decode_graphs.arenas[&device].h as usize,
    })
}

/// Run the segment with the arena cursor set (recorded instead of executed
/// while a capture is open; the caller then launches the instantiated graph).
fn run_segment(rt: &mut Runtime, layer: usize, bucket: usize) -> Result<Outputs> {
    let device = rt.device;
    let (h, mix, y, scratch, scratch_len) = {
        let a = &rt.decode_graphs.arenas[&device];
        (a.h, a.mix, a.y, a.scratch, a.scratch_len)
    };
    let mut h = rt.borrow_dev(device, h, bucket * STREAMS * DIM);
    let mut mix = rt.borrow_dev(device, mix, bucket * CONTROLS);
    let y = rt.borrow_dev(device, y, bucket * DIM);
    ensure!(rt.graph_cursor.is_none(), "nested decode graph segment");
    rt.graph_cursor = Some(Cursor {
        device,
        base: scratch,
        capacity: scratch_len,
        offset: 0,
    });
    let result = crate::moe::graph_ffn_segment(rt, layer, &mut h, &y, &mut mix, bucket);
    rt.graph_cursor = None;
    let [x, logits, packed, shared] = result?;
    let offset = |p: *mut f32| (p as usize - scratch as usize) / 4;
    Ok(Outputs {
        x: offset(x),
        logits: offset(logits),
        packed: offset(packed),
        shared: offset(shared),
    })
}

/// Record the segment. Returns the outputs and the executable graph with
/// its node count, or the recording error (the GPU executed nothing).
fn record(rt: &mut Runtime, layer: usize, bucket: usize) -> Result<(Outputs, *mut c_void, usize)> {
    let device = rt.device;
    cuda(unsafe { ds_dg_capture_begin(device) }, "capture begin")?;
    CAPTURING.with(|c| c.set(true));
    let recorded = run_segment(rt, layer, bucket);
    CAPTURING.with(|c| c.set(false));
    let mut exec = std::ptr::null_mut();
    let mut nodes = 0;
    let ended = unsafe { ds_dg_capture_end(recorded.is_ok().into(), &mut exec, &mut nodes) };
    // Pool returns deferred while recording (none are expected: the segment
    // only touches the arena).
    crate::runtime::release_capture_drops();
    if trace() {
        eprintln!(
            "decode-graph capture device {device} layer {layer} bucket {bucket} nodes {nodes} status {ended} ok {}",
            recorded.is_ok()
        );
    }
    match recorded {
        Ok(outputs) if ended == 0 && !exec.is_null() => Ok((outputs, exec, nodes)),
        Ok(_) => {
            if !exec.is_null() {
                unsafe { ds_dg_destroy(device, exec) };
            }
            anyhow::bail!("end-capture error {ended}")
        }
        Err(e) => Err(e.context(format!("end-capture status {ended}"))),
    }
}

/// `DS4_DECODE_GRAPH_TRACE=1`: log every capture with its node count. The
/// count must equal `graph_nodes` in `/metrics` (`node_mismatch` otherwise);
/// with `DS4_DECODE_GRAPH_STRICT=1` (default) a launch that bypasses
/// `ds_stream()` fails the recording instead of going missing.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_DECODE_GRAPH_TRACE").as_deref() == Ok("1"))
}

/// `DS4_DECODE_GRAPH_MAX` (default 2048): executable graphs held at once.
fn graph_limit() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("DS4_DECODE_GRAPH_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2048)
    })
}

/// The unchanged eager FFN entry of `forward_layers` (no graph, no entry).
fn eager_entry(
    rt: &mut Runtime,
    layer: usize,
    h: &mut Dev,
    y: Dev,
    mix: &mut Dev,
    rows: usize,
) -> Result<Dev> {
    use crate::model::residual;
    let stem = format!("layers.{layer}");
    if residual::fuse_residual() {
        residual::expand_prepare(rt, &stem, "ffn", h, &y, mix, rows)
    } else {
        residual::expand(rt, h, &y, mix, rows)?;
        residual::prepare(rt, &stem, "ffn", h, mix, rows)
    }
}

/// Expand the attention output into the streams, prepare the FFN input and
/// run the router and shared expert for `layer` on the current device:
/// replayed from a graph when possible, else eagerly (same kernels, same
/// order). Returns the FFN input; for a graph or arena run, `moe::forward`
/// for the same layer and input picks up the router and shared-expert
/// results. Inputs outside the arena run the original eager entry.
pub(crate) fn ffn_entry(
    rt: &mut Runtime,
    layer: usize,
    h: &mut Dev,
    y: Dev,
    mix: &mut Dev,
    rows: usize,
    bucket: usize,
) -> Result<Dev> {
    let device = rt.device;
    rt.decode_graphs.entry = None;
    let arena = rt
        .decode_graphs
        .arenas
        .get(&device)
        .map(|a| (a.h, a.mix, a.y, a.rows, a.scratch_len));
    let fits = arena.is_some_and(|(ah, am, _, arows, scratch_len)| {
        h.as_ptr() == ah.cast_const()
            && mix.as_ptr() == am.cast_const()
            && h.len() == rows * STREAMS * DIM
            && mix.len() == rows * CONTROLS
            && y.len() == rows * DIM
            && y.device() == device
            && bucket <= arows
            && segment_elements(bucket) <= scratch_len
    });
    let Some((_, _, arena_y, _, _)) = arena.filter(|_| fits) else {
        fallback(Reason::InputMismatch);
        return eager_entry(rt, layer, h, y, mix, rows);
    };
    cuda(
        unsafe { ds_dg_copy(arena_y.cast(), y.as_ptr().cast(), rows * DIM * 4) },
        "attention output copy",
    )?;
    drop(y);
    let key = (device, layer, bucket, rt.verification);
    // Before the slot leaves the map: nothing below may return early while
    // it holds an executable graph.
    let current = fingerprint(rt, device)?;
    let slot = rt.decode_graphs.graphs.remove(&key);
    let (outputs, slot) = match slot {
        Some(Slot::Ready { exec, fingerprint, outputs }) if fingerprint == current => {
            if let Err(e) = cuda(unsafe { ds_dg_launch(exec) }, "graph launch") {
                unsafe { ds_dg_destroy(device, exec) };
                GRAPHS.fetch_sub(1, Relaxed);
                return Err(e);
            }
            REPLAYS.fetch_add(1, Relaxed);
            (outputs, Slot::Ready { exec, fingerprint, outputs })
        }
        Some(Slot::Ready { exec, .. }) => {
            // Destroying synchronizes the device's legacy stream (a replay of
            // this graph may still be queued).
            unsafe { ds_dg_destroy(device, exec) };
            GRAPHS.fetch_sub(1, Relaxed);
            fallback(Reason::Stale);
            (run_segment(rt, layer, bucket)?, Slot::Warm { failures: 0 })
        }
        Some(Slot::Warm { failures }) if GRAPHS.load(Relaxed) >= graph_limit() => {
            fallback(Reason::GraphLimit);
            (run_segment(rt, layer, bucket)?, Slot::Warm { failures })
        }
        Some(Slot::Warm { failures }) => match record(rt, layer, bucket) {
            Ok((outputs, exec, nodes)) => {
                let expected = match NODES.compare_exchange(0, nodes as u64, Relaxed, Relaxed) {
                    Ok(_) => nodes as u64,
                    Err(first) => first,
                };
                let after = fingerprint(rt, device);
                let reason = match &after {
                    _ if nodes as u64 != expected => Some(Reason::NodeMismatch),
                    Ok(f) if *f != current => Some(Reason::Stale),
                    _ => None,
                };
                if after.is_err() || reason.is_some() {
                    unsafe { ds_dg_destroy(device, exec) };
                }
                let after = match after {
                    Ok(f) => f,
                    Err(e) => {
                        rt.decode_graphs.graphs.insert(key, Slot::Warm { failures });
                        return Err(e);
                    }
                };
                match reason {
                    None => {
                        if let Err(e) = cuda(unsafe { ds_dg_launch(exec) }, "first graph launch") {
                            unsafe { ds_dg_destroy(device, exec) };
                            rt.decode_graphs.graphs.insert(key, Slot::Warm { failures });
                            return Err(e);
                        }
                        CAPTURES.fetch_add(1, Relaxed);
                        GRAPHS.fetch_add(1, Relaxed);
                        (outputs, Slot::Ready { exec, fingerprint: after, outputs })
                    }
                    Some(reason) => {
                        if reason == Reason::NodeMismatch {
                            eprintln!(
                                "decode graph node mismatch: layer {layer} bucket {bucket} nodes {nodes}, first recording {expected}"
                            );
                        }
                        fallback(reason);
                        let outputs = run_segment(rt, layer, bucket)?;
                        let next = if reason == Reason::NodeMismatch {
                            Slot::Eager
                        } else {
                            Slot::Warm { failures }
                        };
                        (outputs, next)
                    }
                }
            }
            Err(e) => {
                report_capture_failure(layer, bucket, e);
                fallback(Reason::CaptureFailed);
                let outputs = run_segment(rt, layer, bucket)?;
                let failures = failures + 1;
                let next = if failures >= CAPTURE_ATTEMPTS {
                    Slot::Eager
                } else {
                    Slot::Warm { failures }
                };
                (outputs, next)
            }
        },
        Some(Slot::Eager) => {
            fallback(Reason::CaptureDisabled);
            (run_segment(rt, layer, bucket)?, Slot::Eager)
        }
        None => {
            fallback(Reason::Warmup);
            (run_segment(rt, layer, bucket)?, Slot::Warm { failures: 0 })
        }
    };
    rt.decode_graphs.graphs.insert(key, slot);
    REAL_ROWS.fetch_add(rows as u64, Relaxed);
    PADDED_ROWS.fetch_add(bucket as u64, Relaxed);
    let scratch = rt.decode_graphs.arenas[&device].scratch;
    let at = |offset: usize| unsafe { scratch.add(offset) };
    rt.decode_graphs.entry = Some(FfnEntry {
        layer,
        device,
        batch: rows,
        x: at(outputs.x),
        logits: at(outputs.logits),
        packed: at(outputs.packed),
        shared: at(outputs.shared),
    });
    Ok(rt.borrow_dev(device, at(outputs.x), rows * DIM))
}

fn report_capture_failure(layer: usize, bucket: usize, error: anyhow::Error) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 20 {
        eprintln!("decode graph capture failed: layer {layer} bucket {bucket}: {error:#}");
    }
}

/// The entry left by `ffn_entry` for exactly this backbone layer, device,
/// input and row count (taken: one use).
pub(crate) fn take_entry(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Option<FfnEntry> {
    let entry = rt.decode_graphs.entry.take()?;
    if entry.layer == layer && entry.device == rt.device && entry.batch == batch && entry.x == x.as_ptr() {
        Some(entry)
    } else {
        fallback(Reason::EntryUnused);
        None
    }
}

/// An entry that `moe::forward` did not consume (non-resident layer).
pub(crate) fn discard_entry(entry: Option<FfnEntry>) {
    if entry.is_some() {
        fallback(Reason::EntryUnused);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_pad_without_crossing_a_tile_switch() {
        let b = parse_buckets(None).unwrap();
        assert_eq!(b, [1, 2, 4, 6, 8, 12, 16, 24, 32, 36]);
        let s = [32];
        assert_eq!(bucket_for(1, &b, &s), Some(1));
        assert_eq!(bucket_for(3, &b, &s), Some(4));
        assert_eq!(bucket_for(5, &b, &s), Some(6));
        assert_eq!(bucket_for(13, &b, &s), Some(16));
        assert_eq!(bucket_for(24, &b, &s), Some(24));
        // 25..31 would pad into the 32-row MXFP8 tile switch: exact rows.
        for rows in 25..32 {
            assert_eq!(bucket_for(rows, &b, &s), Some(rows));
        }
        assert_eq!(bucket_for(32, &b, &s), Some(32));
        assert_eq!(bucket_for(33, &b, &s), Some(36));
        assert_eq!(bucket_for(37, &b, &s), None);
        // DS4_DOT_TILE=1 adds the 12-row switch.
        assert_eq!(bucket_for(9, &b, &[12, 32]), Some(9));
        assert_eq!(bucket_for(12, &b, &[12, 32]), Some(12));
    }

    #[test]
    fn bucket_spec_is_validated() {
        assert_eq!(parse_buckets(Some("8, 2,2,4")).unwrap(), [2, 4, 8]);
        assert!(parse_buckets(Some("0,4")).is_err());
        assert!(parse_buckets(Some("4,x")).is_err());
        assert!(parse_buckets(Some("512")).is_err());
    }

    #[test]
    fn arena_holds_the_largest_bucket() {
        let rows = 36;
        let layout = arena_layout(rows);
        assert_eq!(layout[0], rows * STREAMS * DIM);
        // Segment transients for one bucket fit the scratch region with
        // per-allocation alignment.
        // The segment's per-row transients (fused residual, the larger form).
        assert_eq!(SEGMENT_TRANSIENTS.iter().sum::<usize>(), 15_269);
        assert!(SEGMENT_TRANSIENTS.iter().sum::<usize>() <= SCRATCH_PER_ROW);
        assert!(segment_elements(rows) <= layout[3]);
        let mut cursor = Cursor {
            device: 0,
            base: std::ptr::null_mut::<f32>().wrapping_add(ALIGN),
            capacity: layout[3],
            offset: 0,
        };
        for t in SEGMENT_TRANSIENTS {
            cursor.take(0, rows * t).unwrap();
        }
        assert!(cursor.offset <= segment_elements(rows));
        assert!(cursor.take(1, 1).is_err());
        let total: usize = layout.iter().sum();
        assert!(total * 4 < 7 << 20, "arena {} bytes", total * 4);
    }
}
