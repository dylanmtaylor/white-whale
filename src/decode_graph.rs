//! Decode-step CUDA graphs for the resident decode path, bucketed by the
//! step's row count (default off; `WW_DECODE_GRAPH`).
//!
//! `WW_DECODE_GRAPH=1` (prototype, docs/notes/decode-step-graphs-2026-12-05.md):
//! per (device, layer, bucket) one graph records the segment between the
//! attention output and the expert dispatch:
//!
//! `expand(h, y_attn)` → `prepare(ffn)` (hyper-connection projection and
//! norm; one `expand_prepare` with `WW_FUSE_RESIDUAL=1`) → router GEMM → GPU
//! top-k → router read-back start (pinned D2H and an external event record) →
//! shared expert (w1, w3, SwiGLU, w2).
//!
//! `WW_DECODE_GRAPH=2` (stage B/C, docs/notes/decode-graph-stage-bc-2026-12-06.md):
//! the routing-free attention + dense part of every layer, as two graphs per
//! (device, layer, bucket):
//!
//! - **head**: `wq_a`, `q_norm`, `wq_b` (tensor-parallel: both devices),
//!   `wkv`, `kv_norm`, grouped query rotation and window packing, reading the
//!   step's rotary table from a fixed buffer;
//! - eager **body**: the per-session compressor, index selection and
//!   descriptor collection (their kernel geometry depends on each session's
//!   position and context, see the design note), which ends in one small
//!   upload of the descriptor/window-pair table into a fixed buffer;
//! - **tail** (also keyed by the descriptor column count): grouped sparse
//!   attention from the table, window-ring writes, output rotation, `wo_a`,
//!   `wo_b` (tensor-parallel), then the `=1` FFN entry above.
//!
//! Every segment's inputs and transients live in a fixed per-device arena
//! (outside the v1/v2 decode arenas), so a replay sees the addresses the
//! capture saw. Steps are padded to a bucket (vLLM's capture sizes by
//! default) unless padding would cross a dense-kernel tile switch, in which
//! case the exact row count is its own bucket. The first sighting of a key
//! runs the segment eagerly (warming weight caches and scratch sizes), the
//! second captures it, later ones replay. Anything that cannot replay runs
//! the same code eagerly and is counted in `/metrics` (`decode_graph`).

use crate::model::DIM;
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

extern "C" {
    fn ds_dg_capture_begin_peer(device: i32, peer: i32) -> i32;
    fn ds_dg_capture_end(instantiate: i32, exec: *mut *mut c_void, nodes: *mut usize) -> i32;
    fn ds_dg_launch(exec: *mut c_void) -> i32;
    fn ds_dg_launch_peer(exec: *mut c_void, peer: i32) -> i32;
    fn ds_dg_destroy(device: i32, exec: *mut c_void);
    fn ds_dg_copy(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_dg_zero(dst: *mut c_void, bytes: usize) -> i32;
    fn ds_dg_scratch_epoch() -> u64;
    fn ds_copy_f32(device: i32, dst: *mut f32, src: *const f32, n: usize, to_host: i32) -> i32;
    fn ds_dg_streams_capturing(device: i32, peer: i32) -> i32;
    fn ds_dg_inject_legacy_noop() -> i32;
    /// Host-only: the grouped attention version a launch of `rows` rows runs now.
    fn ds4_attn_fast_version_for_rows(rows: i32) -> i32;
}

fn cuda(code: i32, what: &str) -> Result<()> {
    ensure!(code == 0, "decode graph: {what} failed (CUDA error {code})");
    Ok(())
}

/// Hyper-connection controls per row (`residual::CONTROLS`).
const CONTROLS: usize = 24;
/// Hyper-connection streams per row (`h` holds `4 * DIM` floats per row).
const STREAMS: usize = 4;
/// Per-row arena transients of the FFN-entry segment, in allocation order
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
    region_elements(bucket, &SEGMENT_TRANSIENTS)
}
/// Cursor elements for allocations of `rows * t` for each `t`, each started
/// on an `ALIGN` boundary.
fn region_elements(rows: usize, per_row: &[usize]) -> usize {
    per_row
        .iter()
        .map(|t| (rows * t).next_multiple_of(ALIGN))
        .sum::<usize>()
        + ALIGN
}
/// Per-allocation alignment (elements): 256 bytes, like `cudaMalloc`.
const ALIGN: usize = 64;
/// Capture attempts per key before the key stays eager for the process.
const CAPTURE_ATTEMPTS: u32 = 3;

/// `WW_DECODE_GRAPH`: 0 (off, default), 1 (FFN-entry prototype) or 2 (stage
/// B/C attention + dense segments). Anything else is off.
pub(crate) fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(crate::env::var("WW_DECODE_GRAPH").ok().as_deref()))
}

fn parse_mode(v: Option<&str>) -> u8 {
    match v {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Whether this boot has a decode-graph mode (arena layout, the hop-fusion /
/// upload-stream / prompt-release refusals, `/metrics` block). Structural:
/// fixed at boot. Whether a step uses the graphs is [`active_mode`].
pub(crate) fn enabled() -> bool {
    mode() != 0
}

/// The mode steps dispatch with: the boot mode, or 0 while a runtime
/// `WW_DECODE_GRAPH=0` (or unset) is in effect (`POST /admin/flags`;
/// docs/notes/decode-graph-50k-2026-12-12.md §6). A runtime value can only
/// switch the boot mode off and on again: the arena layout and the refusals
/// of the other features are boot decisions, so any other value is refused
/// when the change is validated (`runtime_flags::condition_refusal`).
pub(crate) fn active_mode() -> u8 {
    dispatch_mode(mode(), crate::runtime_flags::DECODE_GRAPH.get())
}

fn dispatch_mode(boot: u8, runtime: Option<u64>) -> u8 {
    match runtime {
        Some(v) if v != u64::from(boot) => 0,
        _ => boot,
    }
}

/// The runtime cell code of a `WW_DECODE_GRAPH` value (unset = 0, off).
pub(crate) fn encode_mode(v: Option<&str>) -> u64 {
    u64::from(parse_mode(v))
}

/// The values `POST /admin/flags` accepts for `WW_DECODE_GRAPH`.
pub(crate) fn valid_mode(v: &str) -> bool {
    matches!(v, "0" | "1" | "2")
}

/// `None` when a merged runtime value of `WW_DECODE_GRAPH` (`view`) can run
/// on a boot whose value is `boot`: off, or the boot's own mode.
pub(crate) fn runtime_refusal(view: Option<&str>, boot: Option<&str>) -> Option<String> {
    let want = parse_mode(view.filter(|v| !v.is_empty()));
    let have = parse_mode(boot);
    (want != 0 && want != have).then(|| {
        format!(
            "WW_DECODE_GRAPH={want} needs a boot with WW_DECODE_GRAPH={want} (this boot: {have}); the \
             graph arena and the hop-fusion / upload-stream / prompt-release refusals are boot decisions"
        )
    })
}

// ---- Host decision points (docs/notes/decode-graph-50k-2026-12-12.md §1) ----

/// Every place a decode step makes the host wait for the GPU (a blocking
/// read-back, an event or stream wait, a synchronous copy). Each is a
/// boundary no captured region may contain: the host needs the value to
/// decide what to launch next, or the copy blocks the issuing thread. The
/// funnels call [`host_sync`] before the native call, so a sync inside a
/// recording fails the recording (the segment then runs eagerly) and is
/// counted (`capture_host_syncs`, which a correct build keeps at 0).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum HostSync {
    /// The per-layer route read-back (`RouterRead::scores`): the host turns
    /// the routes into expert residency, misses and the expert launches.
    RouteReadBack,
    /// The no-wait resident path's builder counts (`ds_desc_counts_wait`).
    BuilderCounts,
    /// The lookahead route event (`ds_event_wait_host`).
    LookaheadRoutes,
    /// A blocking device-to-host read (`Runtime::to_host*`, `read_dev`):
    /// sampled and verified ids, the drafter's proposals and confidences, the
    /// split-argmax rows, the layer-20 hand-off's D2H half, snapshots.
    DeviceRead,
    /// The Engram rows' synchronous pageable upload (`ds_engram_unpack`,
    /// layers 1 and 14).
    EngramUnpack,
    /// A scratch-lifetime fence wait (`ds_scratch_wait`).
    ScratchFence,
    /// The decode arena v2 poison check's stream sync (`ds_arena_sync`).
    ArenaSync,
    /// The expert-cache slot table read of `WW_SLOT_TABLE_VERIFY` (debug).
    SlotTableRead,
}

const HOST_SYNC_KINDS: usize = 8;

impl HostSync {
    pub(crate) const ALL: [HostSync; HOST_SYNC_KINDS] = [
        HostSync::RouteReadBack,
        HostSync::BuilderCounts,
        HostSync::LookaheadRoutes,
        HostSync::DeviceRead,
        HostSync::EngramUnpack,
        HostSync::ScratchFence,
        HostSync::ArenaSync,
        HostSync::SlotTableRead,
    ];
    pub(crate) fn name(self) -> &'static str {
        match self {
            HostSync::RouteReadBack => "route_read_back",
            HostSync::BuilderCounts => "builder_counts",
            HostSync::LookaheadRoutes => "lookahead_routes",
            HostSync::DeviceRead => "device_read",
            HostSync::EngramUnpack => "engram_unpack",
            HostSync::ScratchFence => "scratch_fence",
            HostSync::ArenaSync => "arena_sync",
            HostSync::SlotTableRead => "slot_table_read",
        }
    }
}

static HOST_SYNCS: [AtomicU64; HOST_SYNC_KINDS] = [const { AtomicU64::new(0) }; HOST_SYNC_KINDS];
static CAPTURE_HOST_SYNCS: AtomicU64 = AtomicU64::new(0);

/// Count a host sync at `site` and refuse it inside a decode graph recording
/// (before the native call: a blocking call on a capturing stream would
/// invalidate the capture, and one on another stream would not be recorded).
pub(crate) fn host_sync(site: HostSync) -> Result<()> {
    HOST_SYNCS[site as usize].fetch_add(1, Relaxed);
    if capturing() {
        CAPTURE_HOST_SYNCS.fetch_add(1, Relaxed);
        anyhow::bail!("host sync {} inside a decode graph recording", site.name());
    }
    Ok(())
}

/// [`host_sync`] for paths that cannot fail (a `Drop`): counted only.
pub(crate) fn note_host_sync(site: HostSync) {
    HOST_SYNCS[site as usize].fetch_add(1, Relaxed);
    if capturing() {
        CAPTURE_HOST_SYNCS.fetch_add(1, Relaxed);
    }
}

fn host_sync_total() -> u64 {
    HOST_SYNCS.iter().map(|c| c.load(Relaxed)).sum()
}

/// `WW_DECODE_GRAPH_BUCKETS` (comma-separated row counts, default vLLM's
/// `1,2,4,6,8,12,16,24,32,36`).
fn buckets() -> &'static [usize] {
    static B: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        parse_buckets(crate::env::var("WW_DECODE_GRAPH_BUCKETS").ok().as_deref())
            .unwrap_or_else(|e| {
                eprintln!("WW_DECODE_GRAPH_BUCKETS ignored: {e:#}");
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
/// weights across `WW_VERIFY_MX_TILES` fragments from 32 rows, and with
/// `WW_DOT_TILE=1` the stable dot switches tiles at 12 and 32. Padding
/// across a switch would change the kernel the real rows run through.
/// `WW_VERIFY_MX_TILES_UPTO=n` adds a switch at `n + 1` (one tile up to `n`
/// rows); the 32-row switch is kept, which only forgoes some padding.
///
/// Read per step: `WW_VERIFY_MX_TILES_UPTO` and the attention version flags
/// are runtime flags, so a change must move the switches of the next step's
/// bucket choice (graphs captured before it are dropped by
/// [`observe_flags`]). The grouped attention's v2/v3 row threshold
/// (`WW_FAST_ATTN_V3_MIN_ROWS`) is a switch too: a padded launch must run
/// the version the real rows would run.
fn tile_switches() -> Vec<usize> {
    static BOOT: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    let (dot_tile, boot_upto) = *BOOT.get_or_init(|| {
        let upto = crate::runtime::verification_single_upto(crate::env::var(
            "WW_VERIFY_MX_TILES_UPTO",
        ))
        .unwrap_or(0);
        (crate::env::var("WW_DOT_TILE").as_deref() == Ok("1"), upto)
    });
    let upto = crate::runtime_flags::VERIFY_MX_TILES_UPTO
        .get()
        .map_or(boot_upto, |v| v as usize);
    let mut v = tile_switches_for(dot_tile, upto);
    let max = buckets().last().copied().unwrap_or(0);
    v.extend(variant_switches(max, |rows| unsafe {
        ds4_attn_fast_version_for_rows(rows as i32)
    }));
    v.sort_unstable();
    v.dedup();
    v
}

/// Row counts `r` in `2..=max` at which `variant(r) != variant(r - 1)`: a
/// launch of `r` rows runs another kernel than one of `r - 1`.
fn variant_switches(max: usize, variant: impl Fn(usize) -> i32) -> Vec<usize> {
    (2..=max).filter(|&r| variant(r) != variant(r - 1)).collect()
}

fn tile_switches_for(dot_tile: bool, verify_single_upto: usize) -> Vec<usize> {
    let mut v = if dot_tile { vec![12, 32] } else { vec![32] };
    if verify_single_upto >= 32 {
        v.push(verify_single_upto + 1);
    }
    v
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
    /// (`WW_MOE_CUDA_GRAPH=1`, no GPU dispatch/slot table, unfused or
    /// unstaged experts); with `=2` also attention outside the grouped
    /// tensor-core decode path (a session below position 64, a replay
    /// window, `WW_DECODE_TP=1`, host index selection or ungrouped
    /// attention). Two-home steps (`WW_HOMES=2` with sessions on both homes)
    /// run `forward_layers_lanes` and are never planned or counted.
    Ineligible,
    /// The key's first sighting: ran eagerly to warm caches and scratch.
    Warmup,
    /// Recording failed (a synchronous, allocating or legacy-stream call
    /// inside the segment, or a peer stream left unjoined); the segment ran
    /// eagerly.
    CaptureFailed,
    /// Every capture attempt for this key failed; it stays eager.
    CaptureDisabled,
    /// A captured address moved (dense scratch, tensor-parallel staging,
    /// attention workspace, router read-back buffer), before a replay or
    /// during a recording: the graph was dropped and the key will be
    /// recaptured.
    Stale,
    /// The MoE layer did not take the resident path and recomputed the
    /// router and shared expert itself.
    EntryUnused,
    /// `WW_DECODE_GRAPH_MAX` executable graphs are held and none could be
    /// evicted (a limit of 0); ran eagerly.
    GraphLimit,
    /// The step's inputs are not where a graph expects them (the arena could
    /// not be allocated or adopted, or the bucket does not fit it); the
    /// original eager code ran.
    InputMismatch,
    /// A recording's node count differs from the first recording of the same
    /// segment kind (and, for `=2`, verification flag and bucket): discarded.
    NodeMismatch,
    /// `=2`: a session failed in this layer or earlier, so the tail's table
    /// has fewer descriptors than the bucket; the tail ran eagerly over the
    /// real descriptors (exactly `forward_group`'s launch).
    SpanError,
    /// An eager run of a segment inside its region failed (warm-up, stale,
    /// graph limit, disabled key, or the run after a failed recording). The
    /// segment's in-place inputs (`h`, `mix`) were restored from their
    /// snapshot and the layer's eager fallback ran (the original attention or
    /// FFN entry over pooled buffers).
    RegionFailed,
}

const REASONS: usize = 12;

impl Reason {
    const ALL: [Reason; REASONS] = [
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
        Reason::SpanError,
        Reason::RegionFailed,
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
            Reason::SpanError => "span_error",
            Reason::RegionFailed => "region_failed",
        }
    }
}

/// The recorded segments.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Kind {
    /// `=1`: expand, FFN prepare, router, top-k, read-back start, shared expert.
    Ffn,
    /// `=2`: attention projections, norms, grouped rotation and window packing.
    Head,
    /// `=2`: grouped attention, window writes, output rotation, `wo_a`,
    /// `wo_b` and the FFN entry; keyed by the descriptor column count.
    Tail { cols: usize },
}

impl Kind {
    fn index(self) -> usize {
        match self {
            Kind::Ffn => 0,
            Kind::Head => 1,
            Kind::Tail { .. } => 2,
        }
    }
    const NAMES: [&'static str; 3] = ["ffn", "head", "tail"];
}

static REPLAYS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static CAPTURES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static REAL_ROWS: AtomicU64 = AtomicU64::new(0);
static PADDED_ROWS: AtomicU64 = AtomicU64::new(0);
static GRAPHS: AtomicU64 = AtomicU64::new(0);
static NODES: AtomicU64 = AtomicU64::new(0);
static KIND_NODES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static VERIFIED: AtomicU64 = AtomicU64::new(0);
static VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static TABLE_UPLOADS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];
static DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// `forward_layers` calls on a graph boot (prompt chunks and decode steps):
/// the step boundaries of the per-step counters.
static STEPS: AtomicU64 = AtomicU64::new(0);
/// Runtime flag changes that dropped every graph (`observe_flags`).
static FLAG_INVALIDATIONS: AtomicU64 = AtomicU64::new(0);
/// Graphs destroyed to make room under `WW_DECODE_GRAPH_MAX` (least recently
/// launched first).
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
/// Per-step counters: [graph replays, graph captures, graph misses (segments
/// that ran eagerly, every reason), host syncs]. `LAST_STEP` holds the
/// previous step's deltas, `STEP_BASE` the totals at its start.
static LAST_STEP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static STEP_BASE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Set when a stream was left in capture mode after a recording: no segment
/// is recorded or replayed again in this process (every planned step then
/// runs its segments eagerly, counted `capture_disabled`).
fn disabled() -> bool {
    DISABLED.load(Relaxed)
}

/// `WW_DECODE_GRAPH_INJECT_FAIL=1` (GPU smoke test of the fallback): the first
/// head recording of the process launches an empty kernel on the legacy stream
/// after `wq_b` (the tensor-parallel fork has joined the peer). With strict
/// recording that invalidates the capture; the head runs eagerly
/// (`capture_failed` = 1) and the stream check after the recording runs on a
/// failed multi-device capture.
pub(crate) fn inject_fail_point() -> Result<()> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let on = *ON.get_or_init(|| crate::env::var("WW_DECODE_GRAPH_INJECT_FAIL").as_deref() == Ok("1"));
    if !on || !capturing() || DONE.swap(true, Relaxed) {
        return Ok(());
    }
    eprintln!("decode graph: WW_DECODE_GRAPH_INJECT_FAIL launching on the legacy stream inside a recording");
    cuda(unsafe { ds_dg_inject_legacy_noop() }, "injected legacy-stream launch")
}

/// Counted per layer segment (40 per decode step with `=1`; with `=2` the
/// step-level reasons count 40 per step and the others count per segment).
pub(crate) fn fallback(reason: Reason) {
    FALLBACKS[reason as usize].fetch_add(1, Relaxed);
}

/// The running totals the per-step counters difference: [replays, captures,
/// misses, host syncs].
fn step_totals() -> [u64; 4] {
    [
        REPLAYS.iter().map(|c| c.load(Relaxed)).sum(),
        CAPTURES.iter().map(|c| c.load(Relaxed)).sum(),
        FALLBACKS.iter().map(|c| c.load(Relaxed)).sum(),
        host_sync_total(),
    ]
}

/// Start of a `forward_layers` call on a graph boot (any active mode): closes
/// the previous step's counters (the previous forward plus its head,
/// sampling and drafter tail) and drops every graph if a runtime flag
/// changed since they were captured ([`observe_flags`]).
pub(crate) fn step_boundary(rt: &mut Runtime) {
    if !enabled() {
        return;
    }
    roll_step(step_totals(), &STEP_BASE, &LAST_STEP);
    STEPS.fetch_add(1, Relaxed);
    observe_flags(rt, crate::runtime_flags::generation());
}

/// Drop every captured graph when the runtime-flags generation moved: a
/// flag that picks kernel variants (attention version, dense tiling, fusion
/// switches) would otherwise not reach the replays. Flag changes are adopted
/// only between engine calls, so a step never straddles one; the first step
/// after a change warms every key up again, the second records it. Each
/// destroyed graph synchronizes its device once (the step start, outside
/// any recording).
pub(crate) fn observe_flags(rt: &mut Runtime, generation: u64) {
    if invalidates(rt.decode_graphs.generation, generation) {
        rt.decode_graphs.generation = generation;
        rt.decode_graphs.invalidate();
        FLAG_INVALIDATIONS.fetch_add(1, Relaxed);
    }
}

/// For the GPU identity test: [graph replays, graph captures, host syncs
/// refused inside recordings, failed or mismatched recordings (capture
/// failed, node mismatch, region failed, capture disabled), flag
/// invalidations].
#[cfg(test)]
pub(crate) fn identity_counters() -> [u64; 5] {
    let f = |r: Reason| FALLBACKS[r as usize].load(Relaxed);
    [
        REPLAYS.iter().map(|c| c.load(Relaxed)).sum(),
        CAPTURES.iter().map(|c| c.load(Relaxed)).sum(),
        CAPTURE_HOST_SYNCS.load(Relaxed),
        f(Reason::CaptureFailed) + f(Reason::NodeMismatch) + f(Reason::RegionFailed) + f(Reason::CaptureDisabled),
        FLAG_INVALIDATIONS.load(Relaxed),
    ]
}

/// Close a step: `last` = `now` - `base`, then `base` = `now`.
fn roll_step(now: [u64; 4], base: &[AtomicU64; 4], last: &[AtomicU64; 4]) {
    for (i, v) in now.iter().enumerate() {
        let start = base[i].swap(*v, Relaxed);
        last[i].store(v.saturating_sub(start), Relaxed);
    }
}

fn invalidates(captured_under: u64, current: u64) -> bool {
    captured_under != current
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// `WW_DECODE_GRAPH` mode (1 or 2).
    mode: u8,
    /// A stream was left capturing after a recording: graphs are off for the
    /// rest of the process.
    disabled: bool,
    /// Segments replayed from a captured graph (all kinds).
    graph_replays: u64,
    /// Graphs recorded (including recaptures after `stale`), all kinds.
    graph_captures: u64,
    /// Per segment kind (`ffn`, `head`, `tail`).
    replays_by_segment: BTreeMap<&'static str, u64>,
    captures_by_segment: BTreeMap<&'static str, u64>,
    /// Executable graphs currently held.
    graphs: u64,
    /// Node count of the first recording (`=1`: every recording must match).
    graph_nodes: u64,
    /// First recording's node count per segment kind.
    nodes_by_segment: BTreeMap<&'static str, u64>,
    /// Rows of the replayed/warmed segments before and after bucket padding.
    real_rows: u64,
    padded_rows: u64,
    /// `=2`: descriptor-table uploads (one per layer).
    table_uploads: u64,
    /// `WW_DECODE_GRAPH_VERIFY=1`: route read-backs compared against a
    /// synchronous copy, and how many differed.
    routes_verified: u64,
    routes_mismatched: u64,
    /// Segments that ran eagerly, by reason.
    graph_fallbacks: BTreeMap<&'static str, u64>,
    /// The mode steps dispatch with (`0` while a runtime `WW_DECODE_GRAPH=0`
    /// is in effect on this boot).
    active_mode: u8,
    /// `forward_layers` calls since boot (prompt chunks included).
    steps: u64,
    /// The previous step: replays, captures, misses (eager segments, any
    /// reason) and host syncs, from its forward to the next one's start.
    last_step: StepCounts,
    /// Runtime flag changes that dropped every graph.
    flag_invalidations: u64,
    /// Graphs evicted (least recently launched) under `WW_DECODE_GRAPH_MAX`.
    graph_evictions: u64,
    /// Host syncs by decision point since boot (`HostSync`).
    host_syncs: BTreeMap<&'static str, u64>,
    /// Host syncs refused inside a recording (a correct build keeps this 0).
    capture_host_syncs: u64,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct StepCounts {
    graph_replays: u64,
    graph_captures: u64,
    graph_misses: u64,
    host_syncs: u64,
}

/// `/metrics` section; `None` (omitted) unless `WW_DECODE_GRAPH` is 1 or 2.
pub(crate) fn stats() -> Option<Stats> {
    if !enabled() {
        return None;
    }
    let by = |counters: &[AtomicU64; 3]| {
        Kind::NAMES
            .iter()
            .zip(counters)
            .map(|(&n, c)| (n, c.load(Relaxed)))
            .collect::<BTreeMap<_, _>>()
    };
    Some(Stats {
        mode: mode(),
        disabled: disabled(),
        graph_replays: REPLAYS.iter().map(|c| c.load(Relaxed)).sum(),
        graph_captures: CAPTURES.iter().map(|c| c.load(Relaxed)).sum(),
        replays_by_segment: by(&REPLAYS),
        captures_by_segment: by(&CAPTURES),
        graphs: GRAPHS.load(Relaxed),
        graph_nodes: NODES.load(Relaxed),
        nodes_by_segment: by(&KIND_NODES),
        real_rows: REAL_ROWS.load(Relaxed),
        padded_rows: PADDED_ROWS.load(Relaxed),
        table_uploads: TABLE_UPLOADS.load(Relaxed),
        routes_verified: VERIFIED.load(Relaxed),
        routes_mismatched: VERIFY_MISMATCHES.load(Relaxed),
        graph_fallbacks: Reason::ALL
            .iter()
            .map(|&r| (r.name(), FALLBACKS[r as usize].load(Relaxed)))
            .collect(),
        active_mode: active_mode(),
        steps: STEPS.load(Relaxed),
        last_step: StepCounts {
            graph_replays: LAST_STEP[0].load(Relaxed),
            graph_captures: LAST_STEP[1].load(Relaxed),
            graph_misses: LAST_STEP[2].load(Relaxed),
            host_syncs: LAST_STEP[3].load(Relaxed),
        },
        flag_invalidations: FLAG_INVALIDATIONS.load(Relaxed),
        graph_evictions: EVICTIONS.load(Relaxed),
        host_syncs: HostSync::ALL
            .iter()
            .map(|&h| (h.name(), HOST_SYNCS[h as usize].load(Relaxed)))
            .collect(),
        capture_host_syncs: CAPTURE_HOST_SYNCS.load(Relaxed),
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

/// `WW_DECODE_GRAPH_VERIFY=1` (debug): after each replayed layer's router
/// wait, compare the pinned read-back the graph's external event released
/// with a synchronous copy of the routes.
pub(crate) fn verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_GRAPH_VERIFY").as_deref() == Ok("1"))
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

/// Bump allocator over a fixed arena region (see `Runtime::buffer`).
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

/// `=2` per-row elements of the head and tail regions.
fn head_rows() -> &'static [usize] {
    &crate::attention::GRAPH_HEAD_ROWS
}
fn tail_rows() -> Vec<usize> {
    crate::attention::GRAPH_TAIL_ROWS
        .iter()
        .chain(SEGMENT_TRANSIENTS.iter())
        .copied()
        .collect()
}
/// Table words per row: one descriptor and one window pair.
fn table_words() -> usize {
    crate::attention::GRAPH_TOK_WORDS + crate::attention::GRAPH_PAIR_WORDS
}

/// Fixed per-device storage, sized for the largest bucket and held for the
/// process. `=1`: `[h | mix | y | scratch | h' | mix']` (about 9 MiB per
/// device at 36 rows). `=2`: `[h | mix | x | freqs | table | dummy | head |
/// tail | h' | mix']` (about 19.6 MiB per device at 36 rows, see
/// `arena_layout`); `h'`/`mix'` are the snapshots for eager in-region runs.
struct Arena {
    _storage: Dev,
    h: *mut f32,
    mix: *mut f32,
    y: *mut f32,
    scratch: *mut f32,
    scratch_len: usize,
    /// `=2` regions (null and 0 with `=1`).
    x: *mut f32,
    freqs: *mut f32,
    table: *mut f32,
    dummy: *mut f32,
    head: *mut f32,
    head_len: usize,
    tail: *mut f32,
    tail_len: usize,
    /// Snapshots of `h` and `mix` taken before an eager in-region run of a
    /// segment that updates them in place (restored if that run fails).
    h_saved: *mut f32,
    mix_saved: *mut f32,
    rows: usize,
}

/// Region sizes (elements, each a multiple of `ALIGN`) in storage order:
/// h, mix, y, scratch, x, freqs, table, dummy, head, tail, h snapshot, mix
/// snapshot.
fn arena_layout(rows: usize, mode: u8) -> [usize; 12] {
    let align = |n: usize| n.next_multiple_of(ALIGN);
    let h = align(rows * STREAMS * DIM);
    let mix = align(rows * CONTROLS);
    if mode != 2 {
        return [h, mix, align(rows * DIM), rows * SCRATCH_PER_ROW + 16 * ALIGN, 0, 0, 0, 0, 0, 0, h, mix];
    }
    use crate::attention::{GRAPH_DUMMY_ROW, GRAPH_FREQ_ROW};
    [
        h,
        mix,
        0,
        0,
        align(rows * DIM),
        align(2 * rows * GRAPH_FREQ_ROW),
        align(rows * table_words()),
        align(GRAPH_DUMMY_ROW),
        align(region_elements(rows, head_rows())),
        align(region_elements(rows, &tail_rows())),
        h,
        mix,
    ]
}

/// Captured address assumptions; a replay requires an exact match. Fields a
/// segment kind does not capture are 0.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fingerprint {
    scratch_epoch: u64,
    tp_epoch: u64,
    router_host: usize,
    arena: usize,
    attn_work: usize,
}

enum Slot {
    /// Ran eagerly once; the next sighting records.
    Warm { failures: u32 },
    Ready {
        exec: *mut c_void,
        fingerprint: Fingerprint,
        /// Output offsets (elements) from the segment region's base.
        outputs: Vec<usize>,
        /// The step (`STEPS`) of the last launch: the least recently used
        /// graph is evicted when `WW_DECODE_GRAPH_MAX` graphs are held.
        used: u64,
    },
    /// Every recording attempt failed.
    Eager,
}

/// (device, layer, bucket, verification, segment).
type Key = (i32, usize, usize, bool, Kind);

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

/// `=2` step state: the sessions' (position, rows) in row order and the
/// devices whose rotary tables hold this step's rows.
struct Step {
    positions: Vec<(usize, usize)>,
    uploaded: Vec<i32>,
}

#[derive(Default)]
pub(crate) struct DecodeGraphs {
    /// The runtime-flags generation the held graphs were captured under
    /// (`observe_flags`).
    generation: u64,
    arenas: HashMap<i32, Arena>,
    graphs: HashMap<Key, Slot>,
    /// First node count per (segment kind, verification, bucket) (`=2`).
    nodes: HashMap<(usize, bool, usize), usize>,
    entry: Option<FfnEntry>,
    step: Option<Step>,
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

    /// Forget every captured graph and every per-key verdict (warm, eager
    /// after failed recordings, node-count references): after a runtime flag
    /// change the eager path may launch other kernel variants, so every key
    /// starts over from its warm-up. The arenas stay (their layout depends
    /// only on boot settings).
    fn invalidate(&mut self) {
        self.release();
        self.nodes.clear();
        NODES.store(0, Relaxed);
        for n in &KIND_NODES {
            n.store(0, Relaxed);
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
    match bucket_for(rows, buckets(), &tile_switches()) {
        Some(b) => Some(b),
        None => {
            FALLBACKS[Reason::RowsOverMax as usize].fetch_add(40, Relaxed);
            None
        }
    }
}

/// `=2`: record the step's sessions (position, rows) in row order; the
/// rotary tables are uploaded to each device's arena on its first layer.
pub(crate) fn begin_step(rt: &mut Runtime, positions: Vec<(usize, usize)>) {
    rt.decode_graphs.step = Some(Step {
        positions,
        uploaded: Vec::new(),
    });
}

fn arena<'a>(rt: &'a mut Runtime, device: i32) -> Result<&'a Arena> {
    if !rt.decode_graphs.arenas.contains_key(&device) {
        ensure!(rt.graph_cursor.is_none(), "arena allocation inside a segment");
        let rows = *buckets().last().unwrap();
        let layout = arena_layout(rows, mode());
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
        let some = |i: usize| if layout[i] == 0 { std::ptr::null_mut() } else { at(i) };
        let arena = Arena {
            h: at(0),
            mix: at(1),
            y: some(2),
            scratch: some(3),
            scratch_len: layout[3],
            x: some(4),
            freqs: some(5),
            table: some(6),
            dummy: some(7),
            head: some(8),
            head_len: layout[8],
            tail: some(9),
            tail_len: layout[9],
            h_saved: some(10),
            mix_saved: some(11),
            rows,
            _storage: storage,
        };
        if mode() == 2 {
            eprintln!(
                "decode graph arena on device {device}: {} MiB for {rows} rows",
                (total * 4).div_ceil(1 << 20)
            );
        }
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
/// bucket are zeroed (with the attention-output padding when `part` is `H`
/// and the arena has one), so padded rows compute on zeros. If the arena is
/// unavailable the activation is returned unchanged; the segments then see
/// inputs outside the arena and run the eager code (`input_mismatch`). CUDA
/// errors from the copies are real faults and propagate.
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
            Part::H => (a.h, (!a.y.is_null()).then_some(a.y)),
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

/// What a kind's fingerprint covers on `device` (`attn_work` is the tail's
/// grouped-attention workspace).
fn fingerprint(rt: &mut Runtime, device: i32, kind: Kind, attn_work: usize) -> Result<Fingerprint> {
    let router = |rt: &mut Runtime| crate::moe::router_host(rt, device);
    Ok(match kind {
        Kind::Ffn => Fingerprint {
            scratch_epoch: unsafe { ds_dg_scratch_epoch() },
            tp_epoch: 0,
            router_host: router(rt)?,
            arena: rt.decode_graphs.arenas[&device].h as usize,
            attn_work: 0,
        },
        Kind::Head => Fingerprint {
            scratch_epoch: unsafe { ds_dg_scratch_epoch() },
            tp_epoch: Runtime::tp_staging_epoch(),
            router_host: 0,
            arena: rt.decode_graphs.arenas[&device].h as usize,
            attn_work: 0,
        },
        Kind::Tail { .. } => Fingerprint {
            scratch_epoch: unsafe { ds_dg_scratch_epoch() },
            tp_epoch: Runtime::tp_staging_epoch(),
            router_host: router(rt)?,
            arena: rt.decode_graphs.arenas[&device].h as usize,
            attn_work,
        },
    })
}

/// A fixed arena region a segment bump-allocates from.
#[derive(Clone, Copy)]
struct Region {
    base: *mut f32,
    len: usize,
}

type Run<'a> = dyn FnMut(&mut Runtime) -> Result<Vec<*mut f32>> + 'a;

/// Run a segment with the cursor over `region` (recorded instead of executed
/// while a capture is open). Returns its outputs as region offsets.
fn run_region(rt: &mut Runtime, region: Region, run: &mut Run<'_>) -> Result<Vec<usize>> {
    let device = rt.device;
    ensure!(rt.graph_cursor.is_none(), "nested decode graph segment");
    rt.graph_cursor = Some(Cursor {
        device,
        base: region.base,
        capacity: region.len,
        offset: 0,
    });
    let result = run(rt);
    rt.graph_cursor = None;
    result?
        .into_iter()
        .map(|p| {
            let offset = (p as usize).wrapping_sub(region.base as usize) / 4;
            ensure!(
                p as usize >= region.base as usize && offset < region.len,
                "decode graph segment output outside its region"
            );
            Ok(offset)
        })
        .collect()
}

/// Record the segment. Returns the outputs and the executable graph with
/// its node count, or the recording error (the GPU executed nothing).
fn record(
    rt: &mut Runtime,
    key: Key,
    region: Region,
    peer: Option<i32>,
    run: &mut Run<'_>,
) -> Result<(Vec<usize>, *mut c_void, usize)> {
    let device = rt.device;
    let (_, layer, bucket, _, kind) = key;
    // Pass 3, Q2: the step watchdog does not count a recording (host-side, the GPU executes
    // nothing); its gap restarts when the recording ends.
    let _pause = crate::step_watch::global().pause();
    cuda(
        unsafe { ds_dg_capture_begin_peer(device, peer.unwrap_or(-1)) },
        "capture begin",
    )?;
    CAPTURING.with(|c| c.set(true));
    let recorded = run_region(rt, region, run);
    CAPTURING.with(|c| c.set(false));
    let mut exec = std::ptr::null_mut();
    let mut nodes = 0;
    let ended = unsafe { ds_dg_capture_end(recorded.is_ok().into(), &mut exec, &mut nodes) };
    // Every stream that could have joined (recording and side streams of
    // both devices, the tensor-parallel transfer streams) must have left
    // capture mode, or later eager work on it would be captured or fail.
    if unsafe { ds_dg_streams_capturing(device, peer.unwrap_or(-1)) } != 0
        && !DISABLED.swap(true, Relaxed)
    {
        eprintln!(
            "decode graph: a stream is still capturing after the recording of layer {layer} bucket {bucket} segment {kind:?} (status {ended}); WW_DECODE_GRAPH disabled for this process"
        );
    }
    // Pool returns deferred while recording (none are expected: the segment
    // only touches the arena).
    crate::runtime::release_capture_drops();
    if trace() {
        eprintln!(
            "decode-graph capture device {device} layer {layer} bucket {bucket} segment {kind:?} nodes {nodes} status {ended} ok {}",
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

/// `WW_DECODE_GRAPH_TRACE=1`: log every capture with its node count. With
/// `WW_DECODE_GRAPH_STRICT=1` (default) a launch that bypasses
/// `ds_stream()` fails the recording instead of going missing.
fn trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_GRAPH_TRACE").as_deref() == Ok("1"))
}

/// `WW_DECODE_GRAPH_MAX` (default 2048): executable graphs held at once.
fn graph_limit() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_DECODE_GRAPH_MAX", 2048)
    })
}

fn launch(exec: *mut c_void, peer: Option<i32>) -> i32 {
    match peer {
        Some(p) => unsafe { ds_dg_launch_peer(exec, p) },
        None => unsafe { ds_dg_launch(exec) },
    }
}

/// The node count every recording of `key`'s kind must repeat: `=1` keeps
/// one count for all its recordings; `=2` one per (kind, verification,
/// bucket), since dense kernels may differ across buckets.
fn expected_nodes(rt: &mut Runtime, key: Key, nodes: usize) -> usize {
    let (_, _, bucket, verification, kind) = key;
    let _ = KIND_NODES[kind.index()].compare_exchange(0, nodes as u64, Relaxed, Relaxed);
    if kind == Kind::Ffn {
        return match NODES.compare_exchange(0, nodes as u64, Relaxed, Relaxed) {
            Ok(_) => nodes,
            Err(first) => first as usize,
        };
    }
    let _ = NODES.compare_exchange(0, nodes as u64, Relaxed, Relaxed);
    *rt.decode_graphs
        .nodes
        .entry((kind.index(), verification, bucket))
        .or_insert(nodes)
}

/// An eager in-region run, after `before_eager` (snapshots).
fn eager_run(
    rt: &mut Runtime,
    region: Region,
    run: &mut Run<'_>,
    before_eager: &mut dyn FnMut(&mut Runtime) -> Result<()>,
) -> Result<Vec<usize>> {
    before_eager(rt)?;
    run_region(rt, region, run)
}

/// Save (`save`) or restore `bucket` rows of the arena's `h` and `mix`.
fn snapshot(rt: &Runtime, device: i32, bucket: usize, save: bool) -> Result<()> {
    let a = &rt.decode_graphs.arenas[&device];
    let (h, mix, hs, ms) = (a.h, a.mix, a.h_saved, a.mix_saved);
    let (dh, sh, dm, sm) = if save { (hs, h, ms, mix) } else { (h, hs, mix, ms) };
    unsafe {
        cuda(ds_dg_copy(dh.cast(), sh.cast(), bucket * STREAMS * DIM * 4), "h snapshot")?;
        cuda(ds_dg_copy(dm.cast(), sm.cast(), bucket * CONTROLS * 4), "mix snapshot")
    }
}

/// Replay `key`'s graph, or run the segment eagerly (warm-up, recapture,
/// fallback) and advance its state machine. `region` is the fixed region the
/// segment allocates from; `peer` the second device of a multi-device
/// segment; `attn_work` the tail's workspace (fingerprinted). Returns the
/// segment's outputs (absolute pointers), or `None` when an eager run of the
/// segment failed (`region_failed`: the caller runs its own eager fallback).
fn cached(
    rt: &mut Runtime,
    key: Key,
    region: Region,
    peer: Option<i32>,
    attn_work: usize,
    run: &mut Run<'_>,
    before_eager: &mut dyn FnMut(&mut Runtime) -> Result<()>,
) -> Result<Option<Vec<*mut f32>>> {
    let device = rt.device;
    let (_, layer, bucket, _, kind) = key;
    let k = kind.index();
    // Before the slot leaves the map: nothing below may return early while
    // it holds an executable graph.
    let current = fingerprint(rt, device, kind, attn_work)?;
    let slot = rt.decode_graphs.graphs.remove(&key);
    let mut decided = if disabled() {
        Action::Disabled
    } else {
        action(slot.as_ref(), &current, GRAPHS.load(Relaxed), graph_limit())
    };
    // A bounded cache of shapes: make room by evicting the least recently
    // launched graph instead of leaving the new key eager for the process.
    if decided == Action::Limit && evict_lru(rt) {
        decided = Action::Record;
    }
    let now = STEPS.load(Relaxed);
    let (outputs, slot) = match (decided, slot) {
        (Action::Replay, Some(Slot::Ready { exec, fingerprint, outputs, .. })) => {
            if let Err(e) = cuda(launch(exec, peer), "graph launch") {
                unsafe { ds_dg_destroy(device, exec) };
                GRAPHS.fetch_sub(1, Relaxed);
                return Err(e);
            }
            REPLAYS[k].fetch_add(1, Relaxed);
            (Ok(outputs.clone()), Slot::Ready { exec, fingerprint, outputs, used: now })
        }
        (Action::Stale, Some(Slot::Ready { exec, .. })) => {
            // Destroying synchronizes the device's legacy stream (a replay of
            // this graph may still be queued).
            unsafe { ds_dg_destroy(device, exec) };
            GRAPHS.fetch_sub(1, Relaxed);
            fallback(Reason::Stale);
            (eager_run(rt, region, run, before_eager), Slot::Warm { failures: 0 })
        }
        (Action::Limit, Some(Slot::Warm { failures })) => {
            fallback(Reason::GraphLimit);
            (eager_run(rt, region, run, before_eager), Slot::Warm { failures })
        }
        (Action::Record, Some(Slot::Warm { failures })) => match record(rt, key, region, peer, run) {
            Ok((outputs, exec, nodes)) => {
                let expected = expected_nodes(rt, key, nodes);
                let after = fingerprint(rt, device, kind, attn_work);
                let reason = match &after {
                    _ if nodes != expected => Some(Reason::NodeMismatch),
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
                        if let Err(e) = cuda(launch(exec, peer), "first graph launch") {
                            unsafe { ds_dg_destroy(device, exec) };
                            rt.decode_graphs.graphs.insert(key, Slot::Warm { failures });
                            return Err(e);
                        }
                        CAPTURES[k].fetch_add(1, Relaxed);
                        GRAPHS.fetch_add(1, Relaxed);
                        (Ok(outputs.clone()), Slot::Ready { exec, fingerprint: after, outputs, used: now })
                    }
                    Some(reason) => {
                        if reason == Reason::NodeMismatch {
                            eprintln!(
                                "decode graph node mismatch: layer {layer} bucket {bucket} segment {kind:?} nodes {nodes}, first recording {expected}"
                            );
                        }
                        fallback(reason);
                        (eager_run(rt, region, run, before_eager), after_recording(reason, failures))
                    }
                }
            }
            Err(e) => {
                report_capture_failure(layer, bucket, kind, e);
                fallback(Reason::CaptureFailed);
                (eager_run(rt, region, run, before_eager), after_recording(Reason::CaptureFailed, failures))
            }
        },
        (Action::Disabled, slot) => {
            // A key that gave up, or `=2` disabled for the process (a stream
            // left capturing): never replay or record again.
            if let Some(Slot::Ready { exec, .. }) = slot {
                unsafe { ds_dg_destroy(device, exec) };
                GRAPHS.fetch_sub(1, Relaxed);
            }
            fallback(Reason::CaptureDisabled);
            (eager_run(rt, region, run, before_eager), Slot::Eager)
        }
        (Action::Warmup, _) => {
            fallback(Reason::Warmup);
            (eager_run(rt, region, run, before_eager), Slot::Warm { failures: 0 })
        }
        // `action` derives the variant from the slot it was given.
        (_, slot) => {
            if let Some(slot) = slot {
                rt.decode_graphs.graphs.insert(key, slot);
            }
            anyhow::bail!("decode graph state machine inconsistency at layer {layer}")
        }
    };
    rt.decode_graphs.graphs.insert(key, slot);
    match outputs {
        Ok(outputs) => Ok(Some(outputs.into_iter().map(|o| region.base.wrapping_add(o)).collect())),
        Err(e) => {
            fallback(Reason::RegionFailed);
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Relaxed) < 20 {
                eprintln!("decode graph segment ran eagerly and failed: layer {layer} bucket {bucket} segment {kind:?}: {e:#}; running the eager fallback");
            }
            Ok(None)
        }
    }
}

/// What `cached` does with a key, from its slot alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    /// First sighting: run eagerly, record next time.
    Warmup,
    /// Ready and its captured addresses still hold: launch.
    Replay,
    /// Ready but an address moved: destroy, run eagerly, record again later.
    Stale,
    /// Warm, but `WW_DECODE_GRAPH_MAX` graphs are held: `cached` evicts the
    /// least recently launched one and records; with nothing to evict (a
    /// limit of 0) the key runs eagerly.
    Limit,
    /// Warm: record, check, launch.
    Record,
    /// Recording gave up for this key: run eagerly.
    Disabled,
}

/// The least recently launched held graph, if any: its key, from
/// (key, last launch step) of the ready slots.
fn lru_victim<K: Copy>(ready: impl Iterator<Item = (K, u64)>) -> Option<K> {
    ready.min_by_key(|&(_, used)| used).map(|(k, _)| k)
}

/// Destroy the least recently launched graph (its key goes back to warm, so
/// it records again on its next sighting). False when nothing is held.
fn evict_lru(rt: &mut Runtime) -> bool {
    let victim = lru_victim(rt.decode_graphs.graphs.iter().filter_map(|(k, s)| match s {
        Slot::Ready { used, .. } => Some((*k, *used)),
        _ => None,
    }));
    let Some(key) = victim else {
        return false;
    };
    if let Some(Slot::Ready { exec, .. }) = rt.decode_graphs.graphs.insert(key, Slot::Warm { failures: 0 }) {
        // Synchronizes the device's legacy stream (a replay may be queued).
        unsafe { ds_dg_destroy(key.0, exec) };
        GRAPHS.fetch_sub(1, Relaxed);
        EVICTIONS.fetch_add(1, Relaxed);
    }
    true
}

fn action(slot: Option<&Slot>, current: &Fingerprint, held: u64, limit: u64) -> Action {
    match slot {
        None => Action::Warmup,
        Some(Slot::Ready { fingerprint, .. }) if fingerprint == current => Action::Replay,
        Some(Slot::Ready { .. }) => Action::Stale,
        Some(Slot::Warm { .. }) if held >= limit => Action::Limit,
        Some(Slot::Warm { .. }) => Action::Record,
        Some(Slot::Eager) => Action::Disabled,
    }
}

/// The slot after a recording that did not produce a graph: a node-count
/// mismatch disables the key at once, a failed recording after
/// `CAPTURE_ATTEMPTS` failures, and a moved address (stale) retries.
fn after_recording(reason: Reason, failures: u32) -> Slot {
    match reason {
        Reason::NodeMismatch => Slot::Eager,
        Reason::CaptureFailed if failures + 1 >= CAPTURE_ATTEMPTS => Slot::Eager,
        Reason::CaptureFailed => Slot::Warm { failures: failures + 1 },
        _ => Slot::Warm { failures },
    }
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

/// The FFN entry's outputs as the entry `moe::forward` picks up; returns the
/// FFN input view.
fn publish_entry(rt: &mut Runtime, layer: usize, rows: usize, bucket: usize, out: &[*mut f32]) -> Dev {
    let device = rt.device;
    REAL_ROWS.fetch_add(rows as u64, Relaxed);
    PADDED_ROWS.fetch_add(bucket as u64, Relaxed);
    let [x, logits, packed, shared] = [out[0], out[1], out[2], out[3]];
    rt.decode_graphs.entry = Some(FfnEntry {
        layer,
        device,
        batch: rows,
        x,
        logits,
        packed,
        shared,
    });
    rt.borrow_dev(device, x, rows * DIM)
}

/// `=1`: expand the attention output into the streams, prepare the FFN input
/// and run the router and shared expert for `layer` on the current device:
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
        .map(|a| (a.h, a.mix, a.y, a.scratch, a.rows, a.scratch_len));
    let fits = arena.is_some_and(|(ah, am, ay, _, arows, scratch_len)| {
        !ay.is_null()
            && h.as_ptr() == ah.cast_const()
            && mix.as_ptr() == am.cast_const()
            && h.len() == rows * STREAMS * DIM
            && mix.len() == rows * CONTROLS
            && y.len() == rows * DIM
            && y.device() == device
            && bucket <= arows
            && segment_elements(bucket) <= scratch_len
    });
    let Some((ah, am, arena_y, scratch, _, scratch_len)) = arena.filter(|_| fits) else {
        fallback(Reason::InputMismatch);
        return eager_entry(rt, layer, h, y, mix, rows);
    };
    cuda(
        unsafe { ds_dg_copy(arena_y.cast(), y.as_ptr().cast(), rows * DIM * 4) },
        "attention output copy",
    )?;
    drop(y);
    let key = (device, layer, bucket, rt.verification, Kind::Ffn);
    let region = Region {
        base: scratch,
        len: scratch_len,
    };
    let out = cached(
        rt,
        key,
        region,
        None,
        0,
        &mut |rt| {
            let mut h = rt.borrow_dev(device, ah, bucket * STREAMS * DIM);
            let mut mix = rt.borrow_dev(device, am, bucket * CONTROLS);
            let y = rt.borrow_dev(device, arena_y, bucket * DIM);
            Ok(crate::moe::graph_ffn_segment(rt, layer, &mut h, &y, &mut mix, bucket)?.to_vec())
        },
        &mut |rt| snapshot(rt, device, bucket, true),
    )?;
    match out {
        Some(out) => Ok(publish_entry(rt, layer, rows, bucket, &out)),
        None => {
            // The segment expands h and mixes in place: undo, then the
            // original eager entry from the attention output copy.
            snapshot(rt, device, bucket, false)?;
            let y = rt.borrow_dev(device, arena_y, rows * DIM);
            eager_entry(rt, layer, h, y, mix, rows)
        }
    }
}

/// Upload this step's rotary tables (plain and compressed base) into the
/// arena of the current device, once per step and device.
fn step_tables(rt: &mut Runtime, device: i32, arena_rows: usize, freqs: *mut f32) -> Result<()> {
    let step = rt.decode_graphs.step.as_mut().context("decode graph step not begun")?;
    if step.uploaded.contains(&device) {
        return Ok(());
    }
    use crate::attention::{graph_freqs, GRAPH_FREQ_ROW};
    let mut host = graph_freqs(&step.positions, false, arena_rows);
    host.extend(graph_freqs(&step.positions, true, arena_rows));
    ensure!(host.len() == 2 * arena_rows * GRAPH_FREQ_ROW, "rotary table shape");
    cuda(
        unsafe { ds_copy_f32(device, freqs, host.as_ptr(), host.len(), 0) },
        "rotary table upload",
    )?;
    step.uploaded.push(device);
    Ok(())
}

/// `=2`: attention and FFN entry of `layer` for a planned step. `x` is the
/// prepared attention input (`rows` rows); `h` and `mix` must be the arena's
/// (see `adopt`). Runs head graph → eager body → table upload → tail graph,
/// or, if the inputs are not where the graphs expect them, the original eager
/// attention and FFN entry. Returns the FFN input (picked up with the router
/// and shared-expert results by `moe::forward`), or `None` when every
/// session failed (the caller returns their errors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn layer(
    rt: &mut Runtime,
    layer: usize,
    spans: &mut [crate::attention::Span<'_>],
    x: &Dev,
    h: &mut Dev,
    mix: &mut Dev,
    rows: usize,
    bucket: usize,
) -> Result<Option<Dev>> {
    use crate::attention;
    let device = rt.device;
    rt.decode_graphs.entry = None;
    let arena = rt.decode_graphs.arenas.get(&device).map(|a| {
        (
            a.h, a.mix, a.x, a.freqs, a.table, a.dummy, a.head, a.head_len, a.tail, a.tail_len, a.rows,
        )
    });
    let fits = arena.is_some_and(|(ah, am, ax, ..)| {
        !ax.is_null()
            && h.as_ptr() == ah.cast_const()
            && mix.as_ptr() == am.cast_const()
            && h.len() == rows * STREAMS * DIM
            && mix.len() == rows * CONTROLS
            && x.len() == rows * DIM
            && x.device() == device
            && spans.iter().map(|s| s.rows).sum::<usize>() == rows
    });
    let arena = arena.filter(|a| fits && bucket <= a.10 && rt.decode_graphs.step.is_some());
    let Some((ah, am, ax, freqs, table, dummy, head, head_len, tail, tail_len, arena_rows)) = arena else {
        fallback(Reason::InputMismatch);
        return eager_layer(rt, layer, spans, x, h, mix, rows);
    };
    step_tables(rt, device, arena_rows, freqs)?;
    cuda(
        unsafe { ds_dg_copy(ax.cast(), x.as_ptr().cast(), rows * DIM * 4) },
        "attention input copy",
    )?;
    let freqs = if attention::rotary_compressed(layer) {
        freqs.wrapping_add(arena_rows * attention::GRAPH_FREQ_ROW)
    } else {
        freqs
    };
    let verification = rt.verification;
    let peer = rt.tensor_parallel().then(|| rt.peer_device());
    // Head: projections, norms, rotations, window packing. It updates nothing
    // in place, so a failed eager run falls back to the whole eager layer.
    let Some(out) = cached(
        rt,
        (device, layer, bucket, verification, Kind::Head),
        Region { base: head, len: head_len },
        peer,
        0,
        &mut |rt| {
            let x = rt.borrow_dev(device, ax, bucket * DIM);
            let g = attention::graph_head(rt, layer, &x, bucket, freqs)?;
            Ok(vec![g.qr, g.q, g.kv, g.packed, g.o])
        },
        &mut |_| Ok(()),
    )?
    else {
        return eager_layer(rt, layer, spans, x, h, mix, rows);
    };
    let g = attention::GraphHead {
        qr: out[0],
        q: out[1],
        kv: out[2],
        packed: out[3],
        o: out[4],
    };
    // Body: per-session compressor, selection, descriptors (eager).
    let body = {
        let _r = crate::runtime::phase::range(c"attention");
        rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Attention, |rt| {
            attention::graph_body(rt, layer, spans, ax, &g, bucket, arena_rows, dummy)
        })?
    };
    let Some(body) = body else {
        return Ok(None);
    };
    cuda(
        unsafe { ds_copy_f32(device, table, body.table.as_ptr(), body.table.len(), 0) },
        "descriptor table upload",
    )?;
    TABLE_UPLOADS.fetch_add(1, Relaxed);
    let (toks, pairs, cols, work, o) = (body.toks, body.pairs, body.cols, body.work, g.o);
    let mut tail_run = |rt: &mut Runtime| {
        let y = attention::graph_tail(
            rt, layer, bucket, table, arena_rows, toks, pairs, cols, work, o, freqs,
        )?;
        let mut h = rt.borrow_dev(device, ah, bucket * STREAMS * DIM);
        let mut mix = rt.borrow_dev(device, am, bucket * CONTROLS);
        Ok(crate::moe::graph_ffn_segment(rt, layer, &mut h, &y, &mut mix, bucket)?.to_vec())
    };
    let region = Region { base: tail, len: tail_len };
    let out = if body.padded {
        cached(
            rt,
            (device, layer, bucket, verification, Kind::Tail { cols }),
            region,
            peer,
            body.work_data,
            &mut tail_run,
            &mut |rt| snapshot(rt, device, bucket, true),
        )?
    } else {
        // Fewer descriptors than rows (a failed session): the same tail,
        // eagerly, over the real descriptors.
        fallback(Reason::SpanError);
        snapshot(rt, device, bucket, true)?;
        match run_region(rt, region, &mut tail_run) {
            Ok(out) => Some(out.into_iter().map(|o| tail.wrapping_add(o)).collect()),
            Err(e) => {
                fallback(Reason::RegionFailed);
                eprintln!("decode graph eager tail failed at layer {layer}: {e:#}; running the eager fallback");
                None
            }
        }
    };
    if let Some(out) = out {
        return Ok(Some(publish_entry(rt, layer, rows, bucket, &out)));
    }
    // The tail failed after the body: undo its in-place expand, then the same
    // attention tail over pooled buffers (the grouped attention rewrites `o`
    // before rotating it, the window writes repeat the same rows) and the
    // original FFN entry.
    snapshot(rt, device, bucket, false)?;
    let y = attention::graph_tail(rt, layer, bucket, table, arena_rows, toks, pairs, cols, work, o, freqs)?;
    let y = if bucket == rows { y } else { rt.slice(&y, 0, rows * DIM)? };
    eager_entry(rt, layer, h, y, mix, rows).map(Some)
}

/// The original eager layer: `forward_group` (in the attention arena class
/// and phase range, as `forward_layers` runs it) and the eager FFN entry.
#[allow(clippy::too_many_arguments)]
fn eager_layer(
    rt: &mut Runtime,
    layer: usize,
    spans: &mut [crate::attention::Span<'_>],
    x: &Dev,
    h: &mut Dev,
    mix: &mut Dev,
    rows: usize,
) -> Result<Option<Dev>> {
    let y = {
        let _r = crate::runtime::phase::range(c"attention");
        rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Attention, |rt| {
            crate::attention::forward_group(rt, layer, x, spans)
        })?
    };
    if spans.iter().all(|s| s.error.is_some()) {
        return Ok(None);
    }
    eager_entry(rt, layer, h, y, mix, rows).map(Some)
}

fn report_capture_failure(layer: usize, bucket: usize, kind: Kind, error: anyhow::Error) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 20 {
        eprintln!("decode graph capture failed: layer {layer} bucket {bucket} segment {kind:?}: {error:#}");
    }
}

/// The entry left by `ffn_entry`/`layer` for exactly this backbone layer,
/// device, input and row count (taken: one use).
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
        // WW_DOT_TILE=1 adds the 12-row switch.
        assert_eq!(bucket_for(9, &b, &[12, 32]), Some(9));
        assert_eq!(bucket_for(12, &b, &[12, 32]), Some(12));
        // The maximum-padding check bucket (`WW_DECODE_GRAPH_BUCKETS=36`).
        let one = parse_buckets(Some("36")).unwrap();
        assert_eq!(bucket_for(7, &one, &s), Some(7));
        assert_eq!(bucket_for(33, &one, &s), Some(36));
        assert_eq!(bucket_for(7, &one, &[]), Some(36));
    }

    #[test]
    fn verify_single_tile_limit_adds_its_own_switch() {
        assert_eq!(tile_switches_for(false, 0), [32]);
        assert_eq!(tile_switches_for(true, 0), [12, 32]);
        // Below 32 rows the packed projections already run one tile.
        assert_eq!(tile_switches_for(false, 16), [32]);
        assert_eq!(tile_switches_for(false, 64), [32, 65]);
        let b = parse_buckets(Some("32,48,64,72")).unwrap();
        let s = tile_switches_for(false, 64);
        assert_eq!(bucket_for(40, &b, &s), Some(48));
        assert_eq!(bucket_for(64, &b, &s), Some(64));
        // 65..72 would pad across nothing new; 60 must not pad to 72.
        assert_eq!(bucket_for(66, &b, &s), Some(72));
        assert_eq!(bucket_for(60, &b, &s), Some(64));
        let b2 = parse_buckets(Some("60,70")).unwrap();
        assert_eq!(bucket_for(62, &b2, &s), Some(62));
    }

    #[test]
    fn bucket_spec_is_validated() {
        assert_eq!(parse_buckets(Some("8, 2,2,4")).unwrap(), [2, 4, 8]);
        assert!(parse_buckets(Some("0,4")).is_err());
        assert!(parse_buckets(Some("4,x")).is_err());
        assert!(parse_buckets(Some("512")).is_err());
    }

    #[test]
    fn mode_parsing() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some("2")), 2);
        assert_eq!(parse_mode(Some("3")), 0);
        assert_eq!(parse_mode(Some("yes")), 0);
    }

    #[test]
    fn arena_holds_the_largest_bucket() {
        let rows = 36;
        let layout = arena_layout(rows, 1);
        assert_eq!(layout[0], rows * STREAMS * DIM);
        // Segment transients for one bucket fit the scratch region with
        // per-allocation alignment.
        // The segment's per-row transients (fused residual, the larger form).
        assert_eq!(SEGMENT_TRANSIENTS.iter().sum::<usize>(), 15_269);
        assert!(SEGMENT_TRANSIENTS.iter().sum::<usize>() <= SCRATCH_PER_ROW);
        assert!(segment_elements(rows) <= layout[3]);
        assert!(layout[4..10].iter().all(|&n| n == 0));
        assert_eq!((layout[10], layout[11]), (layout[0], layout[1]), "h/mix snapshots");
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
        assert!(total * 4 < 10 << 20, "arena {} bytes", total * 4);
    }

    /// Every bucket's head and tail allocations fit their regions in
    /// allocation order (so the cursor can never run out halfway through a
    /// recording), and the whole `=2` arena stays small.
    #[test]
    fn stage_bc_regions_hold_every_bucket() {
        let rows = 36;
        let layout = arena_layout(rows, 2);
        assert_eq!(layout[2], 0, "no =1 attention-output copy region");
        assert_eq!(layout[3], 0, "no =1 scratch region");
        assert_eq!((layout[10], layout[11]), (layout[0], layout[1]), "h/mix snapshots");
        assert!(layout.iter().all(|n| n % ALIGN == 0));
        for bucket in parse_buckets(None).unwrap() {
            for (len, per_row) in [(layout[8], head_rows().to_vec()), (layout[9], tail_rows())] {
                let mut cursor = Cursor {
                    device: 0,
                    base: std::ptr::null_mut::<f32>().wrapping_add(ALIGN),
                    capacity: len,
                    offset: 0,
                };
                for t in &per_row {
                    cursor.take(0, bucket * t).unwrap();
                }
                assert!(cursor.offset <= region_elements(bucket, &per_row));
            }
        }
        assert_eq!(head_rows().iter().sum::<usize>(), 67_584);
        assert_eq!(tail_rows().iter().sum::<usize>(), 28_581);
        let total: usize = layout.iter().sum();
        assert!(total * 4 < 22 << 20, "arena {} bytes", total * 4);
        assert!(total * 4 > 16 << 20, "arena {} bytes", total * 4);
    }

    /// The descriptor table is one `FastTok` (80 bytes) plus one window pair
    /// per row; the rotary table two bases of `ROPE` floats per row.
    #[test]
    fn stage_bc_table_layout() {
        use crate::attention::{GRAPH_FREQ_ROW, GRAPH_PAIR_WORDS, GRAPH_TOK_WORDS};
        assert_eq!(GRAPH_TOK_WORDS, 20);
        assert_eq!(GRAPH_PAIR_WORDS, 4);
        assert_eq!(table_words(), 24);
        assert_eq!(GRAPH_FREQ_ROW, 64);
        // The pair block starts 8-byte aligned at any table capacity.
        for rows in 1..=64 {
            assert_eq!((rows * GRAPH_TOK_WORDS * 4) % 8, 0);
        }
    }

    #[test]
    fn regions_report_outputs_as_offsets() {
        let mut storage = vec![0f32; 4 * ALIGN];
        let region = Region {
            base: storage.as_mut_ptr(),
            len: storage.len(),
        };
        let inside = region.base.wrapping_add(ALIGN);
        let offset = (inside as usize - region.base as usize) / 4;
        assert_eq!(offset, ALIGN);
        let outside = region.base.wrapping_add(storage.len());
        assert!((outside as usize - region.base as usize) / 4 >= region.len);
    }

    fn print(n: u64) -> Fingerprint {
        Fingerprint {
            scratch_epoch: n,
            tp_epoch: 0,
            router_host: 0,
            arena: 0,
            attn_work: 0,
        }
    }

    /// warm-up → record → replay; a moved address recaptures; the graph
    /// limit keeps a warm key eager; failures disable after three attempts;
    /// a node mismatch disables at once.
    #[test]
    fn segment_state_machine() {
        let f = print(1);
        assert_eq!(action(None, &f, 0, 8), Action::Warmup);
        let warm = Slot::Warm { failures: 0 };
        assert_eq!(action(Some(&warm), &f, 0, 8), Action::Record);
        assert_eq!(action(Some(&warm), &f, 8, 8), Action::Limit);
        let ready = Slot::Ready {
            exec: std::ptr::null_mut(),
            fingerprint: f,
            outputs: vec![0],
            used: 0,
        };
        assert_eq!(action(Some(&ready), &f, 8, 8), Action::Replay);
        assert_eq!(action(Some(&ready), &print(2), 8, 8), Action::Stale);
        let tail_moved = Fingerprint { attn_work: 64, ..f };
        assert_eq!(action(Some(&ready), &tail_moved, 0, 8), Action::Stale);
        let tp_moved = Fingerprint { tp_epoch: 3, ..f };
        assert_eq!(action(Some(&ready), &tp_moved, 0, 8), Action::Stale);
        assert_eq!(action(Some(&Slot::Eager), &f, 0, 8), Action::Disabled);
        let mut failures = 0;
        for attempt in 1..=CAPTURE_ATTEMPTS {
            match after_recording(Reason::CaptureFailed, failures) {
                Slot::Warm { failures: n } => {
                    assert!(attempt < CAPTURE_ATTEMPTS);
                    assert_eq!(n, attempt);
                    failures = n;
                }
                Slot::Eager => assert_eq!(attempt, CAPTURE_ATTEMPTS),
                Slot::Ready { .. } => unreachable!(),
            }
        }
        assert!(matches!(after_recording(Reason::NodeMismatch, 0), Slot::Eager));
        assert!(matches!(after_recording(Reason::Stale, 2), Slot::Warm { failures: 2 }));
    }

    #[test]
    fn inject_point_is_inert_outside_a_recording() {
        assert!(!capturing());
        assert!(inject_fail_point().is_ok());
        assert!(!disabled());
    }

    /// A runtime value only switches the boot mode off and on again.
    #[test]
    fn runtime_mode_is_off_or_the_boot_mode() {
        assert_eq!(dispatch_mode(2, None), 2);
        assert_eq!(dispatch_mode(2, Some(2)), 2);
        assert_eq!(dispatch_mode(2, Some(0)), 0);
        // Never reachable through the store (refused), but never a mode the
        // boot did not set up either.
        assert_eq!(dispatch_mode(2, Some(1)), 0);
        assert_eq!(dispatch_mode(0, Some(2)), 0);
        assert_eq!(dispatch_mode(0, None), 0);
        assert_eq!(dispatch_mode(1, Some(1)), 1);
        assert_eq!(encode_mode(None), 0);
        assert_eq!(encode_mode(Some("2")), 2);
        assert!(valid_mode("0") && valid_mode("1") && valid_mode("2"));
        assert!(!valid_mode("3") && !valid_mode("") && !valid_mode(" 2"));
        assert_eq!(runtime_refusal(Some("0"), Some("2")), None);
        assert_eq!(runtime_refusal(Some(""), Some("2")), None);
        assert_eq!(runtime_refusal(None, None), None);
        assert_eq!(runtime_refusal(Some("2"), Some("2")), None);
        assert!(runtime_refusal(Some("2"), None).is_some());
        assert!(runtime_refusal(Some("1"), Some("2")).is_some());
    }

    /// The host-sync guard: counted everywhere, refused (and counted as a
    /// capture violation) only inside a recording.
    #[test]
    fn host_syncs_are_refused_inside_a_recording() {
        let site = HostSync::ScratchFence;
        let before = HOST_SYNCS[site as usize].load(Relaxed);
        let violations = CAPTURE_HOST_SYNCS.load(Relaxed);
        assert!(host_sync(site).is_ok());
        assert_eq!(CAPTURE_HOST_SYNCS.load(Relaxed), violations);
        set_capturing_for_test(true);
        let err = host_sync(site).unwrap_err().to_string();
        note_host_sync(site);
        set_capturing_for_test(false);
        assert!(err.contains("scratch_fence") && err.contains("recording"), "{err}");
        assert!(HOST_SYNCS[site as usize].load(Relaxed) >= before + 3);
        assert!(CAPTURE_HOST_SYNCS.load(Relaxed) >= violations + 2);
        let mut names: Vec<_> = HostSync::ALL.iter().map(|h| h.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), HOST_SYNC_KINDS);
        for (i, h) in HostSync::ALL.iter().enumerate() {
            assert_eq!(*h as usize, i);
        }
    }

    /// The host decision-point inventory (docs/notes/decode-graph-50k-2026-12-12.md
    /// §1): every blocking native call the engine makes outside its test
    /// modules sits behind the guard of its site, so no host sync can end up
    /// inside a captured region unnoticed. A new blocking call without a
    /// guard fails here.
    #[test]
    fn every_blocking_call_is_behind_its_host_sync_guard() {
        // (native call, required site). `ds_copy_f32` only with to_host = 1.
        const CALLS: [(&str, &str); 8] = [
            ("ds_moe_router_wait(", "RouteReadBack"),
            ("ds_desc_counts_wait(", "BuilderCounts"),
            ("ds_event_wait_host(", "LookaheadRoutes"),
            ("ds_engram_unpack(", "EngramUnpack"),
            ("ds_scratch_wait(", "ScratchFence"),
            ("ds_arena_sync(", "ArenaSync"),
            ("ds_slot_table_read(", "SlotTableRead"),
            ("ds_copy_f32(", "DeviceRead"),
        ];
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        let mut dirs = vec![root];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.file_name().unwrap().to_string_lossy().ends_with("_tests.rs")
                {
                    files.push(path);
                }
            }
        }
        let mut checked = 0;
        let mut missing = Vec::new();
        for path in files {
            let text = std::fs::read_to_string(&path).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            // Production code only: every line outside the test modules
            // (production code after a test module is scanned too).
            let test = test_module_lines(&lines);
            let end = lines.len();
            for (n, line) in lines.iter().enumerate() {
                if test[n] {
                    continue;
                }
                for (call, site) in CALLS {
                    let Some(at) = line.find(call) else { continue };
                    if line.contains("fn ds_") || line.trim_start().starts_with("//") {
                        continue;
                    }
                    if call == "ds_copy_f32(" {
                        // The call's last argument: 1 = device to host.
                        let rest: String = lines[n..(n + 10).min(end)].join(" ");
                        let rest = &rest[at..];
                        let (mut depth, mut close) = (0i32, None);
                        for (i, c) in rest.char_indices() {
                            match c {
                                '(' => depth += 1,
                                ')' => {
                                    depth -= 1;
                                    if depth == 0 {
                                        close = Some(i);
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                        let args = &rest[call.len()..close.expect("unclosed ds_copy_f32 call")];
                        let last = args.trim().trim_end_matches(',').rsplit(',').next().unwrap().trim();
                        if last != "1" {
                            continue;
                        }
                    }
                    checked += 1;
                    let guard = format!("host_sync(crate::decode_graph::HostSync::{site})");
                    let guarded = lines[n.saturating_sub(12)..n].iter().any(|l| l.contains(&guard));
                    if !guarded {
                        missing.push(format!("{}:{} {call} needs {guard}", path.display(), n + 1));
                    }
                }
            }
        }
        assert!(missing.is_empty(), "unguarded host syncs:\n{}", missing.join("\n"));
        // Router wait (2), builder counts (2), lookahead, Engram, scratch,
        // arena, slot table, two device reads.
        assert!(checked >= 11, "inventory scan found only {checked} blocking calls");
    }

    /// Lines of top-level test modules (rustfmt layout): a column-0 `mod`
    /// line under `#[cfg(test)]` or named `*tests*` up to the next column-0
    /// `}`.
    fn test_module_lines(lines: &[&str]) -> Vec<bool> {
        let mut out = vec![false; lines.len()];
        let mut inside = false;
        for (n, l) in lines.iter().enumerate() {
            let module = l.trim_end().ends_with('{')
                && (l.starts_with("mod ") || l.starts_with("pub(crate) mod ") || l.starts_with("pub mod "));
            let cfg_test = n > 0 && lines[n - 1].trim() == "#[cfg(test)]";
            if !inside && module && (cfg_test || l.contains("tests")) {
                inside = true;
            }
            out[n] = inside;
            if inside && *l == "}" {
                inside = false;
            }
        }
        out
    }

    #[test]
    fn test_module_lines_resume_after_a_test_module() {
        let src = ["fn a() {}", "#[cfg(test)]", "mod tests {", "    fn t() {}", "}", "fn b() {}", "#[cfg(test)]",
                   "mod gpu {", "}", "mod helpers {", "}"];
        let got = test_module_lines(&src);
        assert_eq!(got, [false, false, true, true, true, false, false, true, true, false, false]);
    }

    /// The bounded shape cache evicts the least recently launched graph.
    #[test]
    fn lru_picks_the_least_recently_launched_graph() {
        assert_eq!(lru_victim(std::iter::empty::<(u8, u64)>()), None);
        assert_eq!(lru_victim([(1u8, 7), (2, 3), (3, 9)].into_iter()), Some(2));
        assert_eq!(lru_victim([(1u8, 5)].into_iter()), Some(1));
    }

    /// The grouped attention's v2/v3 row threshold is a bucket switch: a step
    /// of 13 rows must not pad into a 16-row launch that runs v3.
    #[test]
    fn attention_version_threshold_is_a_switch() {
        let v3_from_16 = |rows: usize| if rows >= 16 { 3 } else { 2 };
        assert_eq!(variant_switches(36, v3_from_16), [16]);
        assert!(variant_switches(36, |_| 3).is_empty());
        let b = parse_buckets(None).unwrap();
        let mut s = tile_switches_for(false, 0);
        s.extend(variant_switches(36, v3_from_16));
        s.sort_unstable();
        assert_eq!(bucket_for(13, &b, &s), Some(13));
        assert_eq!(bucket_for(16, &b, &s), Some(16));
        assert_eq!(bucket_for(11, &b, &s), Some(12));
        assert_eq!(bucket_for(17, &b, &s), Some(24));
        // A runtime WW_VERIFY_MX_TILES_UPTO=48 adds 49 (beyond the default buckets).
        assert_eq!(tile_switches_for(false, 48), [32, 49]);
    }

    /// Per-step counters difference the running totals; a flag generation
    /// change invalidates the captured graphs.
    #[test]
    fn steps_roll_and_flag_changes_invalidate() {
        let base: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let last: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        roll_step([10, 2, 5, 40], &base, &last);
        assert_eq!(last.each_ref().map(|c| c.load(Relaxed)), [10, 2, 5, 40]);
        roll_step([90, 2, 5, 81], &base, &last);
        assert_eq!(last.each_ref().map(|c| c.load(Relaxed)), [80, 0, 0, 41]);
        assert_eq!(base.each_ref().map(|c| c.load(Relaxed)), [90, 2, 5, 81]);
        assert!(!invalidates(0, 0));
        assert!(invalidates(0, 1));
        assert!(invalidates(3, 4));
    }

    #[test]
    fn fallback_reasons_have_unique_names() {
        let mut names: Vec<_> = Reason::ALL.iter().map(|r| r.name()).collect();
        assert_eq!(names.len(), REASONS);
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), REASONS);
        for (i, r) in Reason::ALL.iter().enumerate() {
            assert_eq!(*r as usize, i);
        }
        assert_eq!(Kind::Tail { cols: 640 }.index(), 2);
        assert_ne!(Kind::Tail { cols: 640 }, Kind::Tail { cols: 128 });
    }
}
