//! `WW_DECODE_ARENA=2`: a per-device bump arena for decode-step transients
//! that only the owner device's main (legacy) stream touches, reused with no
//! event fence (design: `docs/notes/decode-arena-v2-2026-12-05.md`).
//!
//! The arena owns a few large chunks per device, allocated once through the
//! plain-scratch path (so they are ordinary used VRAM to the expert cache and
//! never reclaimable). They are freed only by the allocation-recovery last
//! resort, or replaced by one larger chunk at a step reset when no chunk had
//! a contiguous range for a request (consolidation; the largest chunk only
//! grows). Requests are bump-allocated as 256-byte-aligned slices with a
//! 256-byte tail pad. A dropped
//! slice is free at once: every use of it was enqueued on the owner device's
//! legacy stream before the drop, and every use of the next slice handed out
//! over the same bytes is enqueued on that stream after it, so stream order
//! alone orders the old reads before the new writes. Freed ranges coalesce;
//! a range that reaches a chunk's bump pointer lowers it. At the start of each
//! decode step every chunk with no live slice is reset to empty, so shape
//! changes from step to step never fragment it. A slice still live at the reset
//! (a buffer that outlived its step) keeps its range occupied and is counted;
//! it is never handed out twice.
//!
//! Which buffers may come from here is decided by the caller (`Runtime`):
//! anything a side stream, the peer GPU or its copy engine reads after the
//! issuing call returns, and anything kept across steps, takes the pooled
//! path. Over the cap (`WW_DECODE_ARENA_MIB`, default 256 per device) or
//! above the slice limit (`WW_DECODE_ARENA_MAX_SLICE_MIB`, default 64) a
//! request also takes the pooled path and is counted.
use super::Allocation;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::thread::ThreadId;

/// Slice alignment and granularity in bytes.
pub(super) const ALIGN: usize = 256;
/// Unused bytes after every slice. A `cudaMalloc`'d buffer normally has slack
/// after `len` (allocation granularity, oversized pool hits), so a kernel's
/// small tail overrun is harmless there; packed slices keep that property for
/// overruns up to this many bytes instead of writing into the next slice.
const TAIL_PAD: usize = 256;
const DEFAULT_MIB: usize = 256;
/// Default `WW_DECODE_ARENA_MAX_SLICE_MIB`: above the 46–48 MiB indexer
/// workspace (48 per 404k step), below the 25k step logits (~150 MiB, one per
/// step) and the warm-up's wide verifications.
const DEFAULT_MAX_SLICE_MIB: usize = 64;
/// Smallest chunk; a new chunk is at least the bytes the arena already owns
/// (so the chunk count stays logarithmic) and at most what the cap leaves.
const MIN_CHUNK: usize = 64 << 20;
const CHUNK_GRANULE: usize = 2 << 20;
const DEVICES: usize = 16;
const SURVIVOR_LOGS: u64 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Config {
    /// Hard cap in bytes per device.
    pub(super) limit: usize,
    /// Larger requests take the pooled path: they are few per step (step
    /// logits, warm-up shapes) but would pin the arena at its cap.
    pub(super) max_slice: usize,
}

/// [`config`]'s verdict only: the boot check (`env_registry::PARSED`) runs it before the model opens.
pub(crate) fn validate(
    flag: Result<String, std::env::VarError>,
    mib: Result<String, std::env::VarError>,
    max_slice_mib: Result<String, std::env::VarError>,
) -> anyhow::Result<()> {
    config(flag, mib, max_slice_mib).map(drop)
}

/// Parse `WW_DECODE_ARENA`, `WW_DECODE_ARENA_MIB` and
/// `WW_DECODE_ARENA_MAX_SLICE_MIB`: `Ok(Some)` only for
/// `WW_DECODE_ARENA=2`. `0`, `1` and unset are not this arena (`1` is v1,
/// parsed by `decode_arena::config`); anything else is rejected there.
pub(super) fn config(
    flag: Result<String, std::env::VarError>,
    mib: Result<String, std::env::VarError>,
    max_slice_mib: Result<String, std::env::VarError>,
) -> anyhow::Result<Option<Config>> {
    use anyhow::Context;
    use std::env::VarError::NotPresent;
    if flag.as_deref() != Ok("2") {
        return Ok(None);
    }
    let mib = match mib {
        Ok(raw) => raw.parse::<usize>().context("WW_DECODE_ARENA_MIB must be a positive integer")?,
        Err(NotPresent) => DEFAULT_MIB,
        Err(e) => return Err(e).context("invalid WW_DECODE_ARENA_MIB"),
    };
    anyhow::ensure!(mib > 0, "WW_DECODE_ARENA_MIB must be a positive integer");
    let limit = mib.checked_mul(1 << 20).context("WW_DECODE_ARENA_MIB overflows bytes")?;
    let max_slice = match max_slice_mib {
        Ok(raw) => raw.parse::<usize>().context("WW_DECODE_ARENA_MAX_SLICE_MIB must be a positive integer")?,
        Err(NotPresent) => DEFAULT_MAX_SLICE_MIB,
        Err(e) => return Err(e).context("invalid WW_DECODE_ARENA_MAX_SLICE_MIB"),
    };
    anyhow::ensure!(max_slice > 0, "WW_DECODE_ARENA_MAX_SLICE_MIB must be a positive integer");
    let max_slice = max_slice.checked_mul(1 << 20).context("WW_DECODE_ARENA_MAX_SLICE_MIB overflows bytes")?;
    Ok(Some(Config { limit, max_slice }))
}

/// The audited value of a decode flag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Audited {
    /// Unset, empty or `0`.
    Off,
    /// Unset or `1` (the flag defaults on).
    On,
    /// Unset, empty, `0` or `1`: both paths are audited.
    Either,
    /// `WW_HOP_FUSION`: unset, empty, or a comma list of the audited stages
    /// (`staging`, `tp`, `collect`).
    HopStages,
    /// `WW_UPLOAD_STREAM`: unset, empty, `0`, `attn` or `attn,route` (the
    /// values `upload_stream::parse` accepts).
    UploadStream,
    /// `WW_SPLIT_ARGMAX`: unset, empty, `0`, `1` or `greedy`.
    SplitArgmax,
    /// `WW_PDL`: unset, empty, `0`, `1` or `check`.
    Pdl,
    /// `WW_DECODE_FUSE`: unset, empty, or a comma list of `prep`, `hop`,
    /// `entry` (the values `decode_fuse::parse` accepts).
    DecodeFuse,
}

/// Allow-list: v2 runs only when every flag the per-site audit depends on has
/// its audited value (design note, "Eligibility"). Anything else, including
/// values the engine itself would read as off, refuses v2 for the process.
pub(super) const ALLOW_LIST: &[(&str, Audited, &str)] = &[
    ("WW_ASYNC_TRANSIENTS", Audited::Off, "transients retire through their own CUDA pool"),
    ("WW_DECODE_TP", Audited::Off, "the peer reads owner attention buffers on its own stream"),
    ("WW_DECODE_PEER_MOVE", Audited::Off, "the layer handoff copy reads the source on the peer's stream after return"),
    ("WW_DECODE_PIPELINE", Audited::Off, "pipelined decode is not audited"),
    ("WW_MOE_CUDA_GRAPH", Audited::Off, "MoE replays on a non-blocking stream with pointer-keyed graphs"),
    ("WW_CPU_EXPERTS", Audited::Off, "host threads and side streams read the MoE input"),
    ("WW_DEFER_FINISH", Audited::Off, "MoE finish slices are enqueued after the call returns"),
    ("WW_PREFETCH", Audited::Off, "the prefetch keeps a decode buffer past its call"),
    ("WW_LOOKAHEAD_PROBE", Audited::Off, "lookahead routing is not audited"),
    // Audited 2026-12-05 (docs/notes/nowait-arena-audit-2026-12-05.md): the no-wait
    // layer joins the peer like the waiting path and allocates nothing new.
    ("WW_RESIDENT_NOWAIT", Audited::Either, "only 0 and 1 are audited"),
    ("WW_SYNC_FREE", Audited::Off, "the sync-free MoE publishes its input to CPU expert threads"),
    ("WW_EXPERT_PARALLEL_DRAFT", Audited::Off, "the drafter's peer expert path is not audited"),
    ("WW_EXPERT_STAGED", Audited::On, "unstaged expert parallelism has the peer read owner buffers directly"),
    ("WW_HOMES_THREADS", Audited::Off, "per-home issuing threads would take arena ownership from each other"),
    // docs/context-parallel-attention-2026-12-05.md (c): the peer reads owner
    // arena buffers (index queries, weights, descriptors) only between the
    // link's begin and end, and the owner's legacy stream waits on end before
    // the selection returns; the peer writes only link-owned buffers.
    // Pending a GPU confirmation with WW_DECODE_ARENA_POISON=1.
    ("WW_CP_INDEX", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/early-staging-2026-12-06.md: with `1` the peer's stage stream reads
    // the arena MoE input `x` (and the persistent routes); the peer's legacy
    // stream waits for the copies before it records `done`, and the owner's
    // legacy stream waits on `done` (`ds_moe_peer_end`, also in `PeerWork`'s
    // drop) before `x` can be dropped. The same join as the legacy copy.
    ("WW_EARLY_STAGING", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/fetch-hiding-2026-12-06.md: the split resident layer allocates no
    // arena buffer; both expert passes, the views and the builds run on the
    // owner's (or the peer's) legacy stream like the single pass, and the
    // fetch stream reads only pinned cold copies and writes expert slots.
    // Pending a GPU confirmation with WW_DECODE_ARENA_POISON=1.
    ("WW_FETCH_SPLIT", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/c1-levers-2026-12-06.md (lever 2): with `1` a fused residual
    // boundary's projection and mix update run on a side stream of the same
    // device and read the arena slices `h_inv` and the projection output
    // (plus the step-long h and mix). Both slices are held until the legacy
    // stream has waited for the side stream's `done` event
    // (`residual::hc_join`, before the next op that reads mix or writes h,
    // and in `HcJoinGuard` on every exit of `forward_layers`); they are
    // dropped only after that wait is enqueued, so every later use of their
    // bytes is ordered after the side stream's last use.
    ("WW_HC_SIDE_STREAM", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/r4-9-hop-fusion-2026-12-06.md, "Implementation notes", arena audit:
    // no arena slice is ever the target of a P2P store (remote stores go only
    // to the boot-allocated landing buffers). The pushes read arena slices:
    // the staging push reads `x` on the owner's hop side stream, and
    // `forward_resident` joins that stream into the owner's legacy stream
    // (`hop::SideJoin`, every return path) before `x` can be dropped; the TP
    // input push reads `qr` / `down` on the owner's legacy stream itself
    // (stream order: same-stream reuse is safe). The peer reads only its
    // landings; `interleave_split` writes `out` on the owner's legacy stream.
    // Stage 2 (`collect`, §10.12): the peer's collect push reads its own
    // persistent `p->staging` tail on its legacy stream (direct mode: its
    // expert passes store into the owner's collect landing instead) and the
    // owner's `scatter_peer` reads the persistent collect landing and writes
    // `weighted` on the owner's legacy stream. The pooled collect destination
    // (outside the arena, the v1 bypass) is not taken in a fused layer. A
    // fully fused layer drops the link's `done` pairs: the only arena slice a
    // hop of such a layer reads is `x`, read by the owner's side push and
    // joined by `SideJoin` (also ordered by the collect chain: the push
    // publishes after its loads, the collect poller follows that publish); the
    // peer reads only its staging landing and writes only persistent buffers.
    // Fallback layers keep `done`, which still joins the `WW_EARLY_STAGING`
    // stage stream.
    // Direct producers (§10.13; `WW_HOP_FUSION_STAGING=direct`,
    // `WW_HOP_FUSION_TP_INPUT=direct`, no entry of their own: they only
    // remove readers): the FFN-input kernel (`expand_prepare` / `prepare`)
    // writes the arena `x` and the q norm writes the arena `qr` exactly as
    // before, on the owner's legacy stream, and additionally store the same
    // values into the peer's landing (never an arena slice); the top-k kernel
    // writes the persistent routes and the landing. No push reads `x` or `qr`
    // in a direct layer: the signal kernel reads nothing, so a direct staging
    // layer uses no hop side stream and holds no `SideJoin`; every later
    // reuse of `x` / `qr` is on the same legacy stream (same-stream reuse is
    // safe). A layer whose `x` was not stored by its producer pushes `x` on
    // the side stream as above (joined by `SideJoin`); `wo_b`'s input keeps
    // its legacy-stream push.
    ("WW_HOP_FUSION", Audited::HopStages, "only staging, tp and collect are audited"),
    // docs/notes/upload-stream-2026-12-07.md: with `attn` the three grouped decode
    // attention uploads no longer allocate an arena slice at all: the copy
    // stream writes only the persistent ring (plain cudaMalloc at boot,
    // outside the arena and the pools) from pinned host slots, and the
    // consumers on the legacy stream read the ring after a wait on the
    // copy's event. The copy stream reads and writes no arena slice. With
    // `route` the copy stream also reads the router logits / packed routes
    // (an arena slice in `moe::forward`, persistent descriptor storage in
    // `forward_resident`) after an event recorded on the legacy stream right
    // after the top-k. The host waits for that read (`RouterRead::scores`)
    // before the slice can drop, and `RouterDrain` waits on every other exit
    // of `forward` between the start and the wait (declared after the slice,
    // so it drops first); so every later legacy use of the slice's bytes
    // follows the copy stream's last read of them.
    ("WW_UPLOAD_STREAM", Audited::UploadStream, "only attn and attn,route are audited"),
    // docs/notes/split-argmax-2026-12-07.md, arena audit: the owner's logits half
    // is an ordinary owner buffer, written by the owner's head projection
    // and read by the owner's `score_parts` (or the fallback `interleave`),
    // both on the owner's legacy stream; the step input `x` is read by the
    // peer's input copy as in `ds_tp_project`, and `ds_tp_project_split`
    // makes the owner's legacy stream wait for the peer's projection before
    // it returns. The peer half is a pooled peer buffer (`buffer_on`), the
    // candidate buffers are persistent `cudaMalloc`s, and the fallback's
    // peer-written landing is pooled (`pooled_buffer`). No arena slice is
    // touched by the peer or a copy stream after the issuing call returns.
    ("WW_SPLIT_ARGMAX", Audited::SplitArgmax, "only 0, 1 and greedy are audited"),
    // docs/notes/index-select-batch-2026-12-07.md, arena audit: with `1` a grouped
    // decode layer keeps each session's index queries and weights (arena
    // slices from `project`) alive until the layer's flush, inside the same
    // `forward_group` call (never across steps), and the flush takes one
    // workspace slice per group (class Indexer) instead of one per session.
    // Every reader of those slices (batched ids, the per-job scorer, the
    // selection kernels, layer 20's block selection) is enqueued on the
    // owner's legacy stream before the slices drop; no side stream, copy
    // engine or peer touches them. The picks and blocks they write are
    // session-owned `GpuBuffer`s outside the arena. `WW_INDEX_SELECT_RADIX`
    // only changes the kernels inside the same workspace.
    ("WW_INDEX_SELECT_BATCH", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/expert-epilogue-2026-12-07.md, arena audit: with `1` the expert
    // passes' fused projections read and write the same scratch (the per-
    // device `DeviceCache` scratch, outside the arena) as the standalone
    // row kernels, on the same legacy stream, plus a persistent per-(device,
    // stream) counter block (plain cudaMalloc on first use, never freed). The
    // gathered finish reads the peer-collect destination (pooled or a peer
    // ring slot: the v1 bypass, never an arena slice) and `weighted` on the
    // owner's legacy stream instead of `scatter_peer` writing one into the
    // other there; the destination is retired after the finish is enqueued.
    // `WW_DRAFT_EXPERT_GROUP=1` only moves the drafter's descriptor write
    // into its rotation kernel (same scratch, same stream). No new arena
    // slice, side stream, copy engine or peer access.
    ("WW_EXPERT_EPILOGUE_FUSE", Audited::Either, "only 0 and 1 are audited"),
    ("WW_DRAFT_EXPERT_GROUP", Audited::Either, "only 0 and 1 are audited"),
    ("WW_INDEX_SELECT_RADIX", Audited::Either, "only 0 and 1 are audited"),
    // docs/notes/pdl-decode-2026-12-12.md §4, arena audit: `1` / `check` add a
    // launch attribute to kernels on the stream they already run on; every
    // converted kernel waits for its same-stream predecessor's completion
    // before its first global access, so each kernel's reads and writes of an
    // arena slice happen in the same order, on the same stream, as without the
    // attribute. A grid's completion (what events, the next kernel's wait and
    // the slice's reuse order against) still follows its own wait, so the
    // completion order every lifetime fence observes is unchanged. No new
    // slice, stream, copy or peer access.
    ("WW_PDL", Audited::Pdl, "only 0, 1 and check are audited"),
    // docs/notes/planning-gap-round2-2026-12-13.md §8, arena audit: every fused
    // kernel runs on the stream, and at the stream position, of the launches it
    // replaces, and touches the same bytes. `prep`: the projection reads the
    // arena input itself instead of `prepare` reading it (the BF16 copy was
    // context scratch, outside the arena). `hop`: the consumer that spins reads
    // the persistent landing as the poller's successor did; the split sum that
    // publishes writes the landing as before. `entry`: the split sum's output
    // slice is written as before and the consumer reads and rewrites it (or the
    // step-long mix, the persistent packed routes) on the same stream; its
    // counters are boot allocations. No new slice, stream, copy or peer access.
    ("WW_DECODE_FUSE", Audited::DecodeFuse, "only prep, hop and entry are audited"),
    // docs/notes/resident-dispatch-2026-12-13.md, arena audit: with `1` a
    // decode layer's MoE runs the no-wait path's launches on the same
    // streams (router, shared expert, staging, both builders, both expert
    // passes, the finish), minus the host waits, which order nothing in the
    // arena (it relies on stream order alone). The arena slices it touches
    // (`x`, `weighted`, the shared expert's output) are read and written only
    // on the owner's legacy stream, as there. The one new kernel, the peer
    // gather, runs on the owner's legacy stream: it writes `weighted` and
    // reads the peer's persistent staging output and descriptor storage (P2P),
    // neither an arena slice. The builders also write mapped host memory (the
    // report ring, a boot allocation). No new slice, side stream or copy.
    ("WW_RESIDENT_DISPATCH", Audited::Either, "only 0 and 1 are audited"),
];

fn audited(value: Option<&str>, want: Audited) -> bool {
    match want {
        Audited::Off => matches!(value, None | Some("" | "0")),
        Audited::On => matches!(value, None | Some("1")),
        Audited::Either => matches!(value, None | Some("" | "0" | "1")),
        Audited::SplitArgmax => matches!(value, None | Some("" | "0" | "1" | "greedy")),
        Audited::Pdl => matches!(value, None | Some("" | "0" | "1" | "check")),
        Audited::HopStages => value.is_none_or(|v| {
            v.split(',').map(str::trim).all(|item| matches!(item, "staging" | "tp" | "collect"))
                || v.trim().is_empty()
        }),
        Audited::UploadStream => crate::upload_stream::parse(value).is_ok(),
        Audited::DecodeFuse => crate::decode_fuse::parse(value).is_ok(),
    }
}

/// `requested` if every allow-listed flag (read through `get`) has its
/// audited value; otherwise `None` and the reason, for the boot log.
pub(super) fn effective(
    requested: Option<Config>,
    get: impl Fn(&str) -> Option<String>,
) -> (Option<Config>, Option<String>) {
    if requested.is_none() {
        return (None, None);
    }
    match refusal(get) {
        Some(reason) => (None, Some(reason)),
        None => (requested, None),
    }
}

/// The first allow-listed flag (read through `get`) outside its audited
/// value, as the boot-log reason; `None` when the audit holds.
pub(crate) fn refusal(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    ALLOW_LIST.iter().find_map(|&(flag, want, why)| {
        let value = get(flag);
        (!audited(value.as_deref(), want))
            .then(|| format!("{flag}={:?} is outside the audited decode path: {why}", value.unwrap_or_default()))
    })
}

/// Runtime flag changes (src/runtime_flags.rs): while the arena runs, a
/// merged flag view that would fail the boot audit is refused (400). The
/// arena is never turned off mid-run: every step keeps the audited path.
pub(crate) fn refusal_if_enabled(get: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    if ENABLED.load(Relaxed) {
        refusal(get).map(|r| format!("decode arena v2 is on and {r}"))
    } else {
        None
    }
}

/// `WW_DECODE_ARENA_POISON=1` (diagnostic, the GPU-run lifetime check):
/// every slice's tail past the request (rounding slack plus the pad) is
/// canary-filled at hand-out; at drop the tail is copied to pinned host memory
/// on the main stream and the request bytes are NaN-filled there; the next
/// step start synchronizes and checks every copy, aborting on a mismatch.
pub(super) fn poison_requested(flag: Result<String, std::env::VarError>) -> anyhow::Result<bool> {
    match flag.as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => anyhow::bail!("WW_DECODE_ARENA_POISON must be 0 or 1"),
    }
}
/// Canary byte of the slice tails.
pub(super) const CANARY: u8 = 0xA5;
/// NaN as bytes (f32 and BF16 alike) for returned ranges.
pub(super) const POISON: u8 = 0xFF;
/// Host bytes per checked return: a tail is at most 255 + `TAIL_PAD` bytes.
pub(super) const POISON_SLOT: usize = 2 * ALIGN;
/// Returns checked per step and device; later ones are counted unchecked.
pub(super) const POISON_SLOTS: usize = 8192;

struct PoisonRecord {
    slot: usize,
    bytes: usize,
    chunk: usize,
    offset: usize,
    used: usize,
    class: Class,
}

struct Poison {
    /// Pinned host memory of `POISON_SLOTS * POISON_SLOT` bytes.
    host: usize,
    records: Vec<PoisonRecord>,
}

/// Site classes for the sizing counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Class {
    Indexer,
    Attention,
    Moe,
    Drafter,
    #[default]
    Other,
}
const CLASSES: usize = 5;
const CLASS_NAMES: [&str; CLASSES] = ["indexer", "attention", "moe", "drafter", "other"];
impl Class {
    fn index(self) -> usize {
        self as usize
    }
}

/// Bytes a request occupies: whole 256-byte units plus the tail pad.
pub(super) fn slice_bytes(len: usize) -> Option<usize> {
    len.checked_mul(size_of::<f32>())?.max(1).checked_next_multiple_of(ALIGN)?.checked_add(TAIL_PAD)
}

/// A live slice: where it is and what to give back.
#[derive(Debug)]
pub(super) struct Slice {
    chunk: usize,
    offset: usize,
    bytes: usize,
    class: Class,
    /// Arena generation (bumped by the last-resort release) it came from.
    generation: u64,
}

struct Chunk {
    allocation: Allocation,
    bytes: usize,
    /// Bump pointer: everything at or above it is free.
    top: usize,
    /// Free ranges below `top`, by offset (coalesced: never adjacent).
    free: BTreeMap<usize, usize>,
    live: usize,
    /// Released by the last resort while slices were live: serves nothing,
    /// freed when its last slice returns.
    retired: bool,
}

impl Chunk {
    fn base(&self) -> usize {
        self.allocation.ptr as usize
    }
    /// Smallest free range below the bump pointer that holds `bytes`.
    fn best_free(&self, bytes: usize) -> Option<(usize, usize)> {
        self.free
            .iter()
            .filter(|&(_, &len)| len >= bytes)
            .min_by_key(|&(&offset, &len)| (len, offset))
            .map(|(&offset, &len)| (offset, len))
    }
    fn give_back(&mut self, offset: usize, bytes: usize) {
        let mut start = offset;
        let mut end = offset + bytes;
        if let Some((&prev, &len)) = self.free.range(..start).next_back() {
            debug_assert!(prev + len <= start, "overlapping free ranges");
            if prev + len == start {
                self.free.remove(&prev);
                start = prev;
            }
        }
        if let Some(len) = self.free.remove(&end) {
            end += len;
        }
        if end == self.top {
            self.top = start;
        } else {
            self.free.insert(start, end - start);
        }
    }
}

/// What `Arena::allocate` decided.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Fit {
    /// Served from existing chunks.
    Slice(*mut f32),
    /// No room: grow by a chunk of this many bytes, then retry.
    Grow(usize),
    /// Over the cap: take the pooled path.
    OverCap,
    /// Larger than the slice limit: take the pooled path.
    Oversize,
    /// Allocation from a thread that does not own this device's arena this
    /// step: take the pooled path.
    Foreign,
}

#[derive(Clone, Copy, Default)]
struct ClassCounters {
    allocs: u64,
    bytes: u64,
    live: usize,
    step_peak_live: usize,
}

/// Per-device arena (inside the device's `Pool`, under its mutex).
pub(super) struct Arena {
    device: i32,
    /// Cap in bytes (0 = arena off for this pool).
    limit: usize,
    max_slice: usize,
    chunks: Vec<Option<Chunk>>,
    owned: usize,
    generation: u64,
    owner: Option<ThreadId>,
    live_bytes: usize,
    /// Per-step peak of the bump extents (sum of chunk tops).
    step_peak: usize,
    step_peak_live: usize,
    classes: [ClassCounters; CLASSES],
    step_classes: [ClassCounters; CLASSES],
    /// Largest request this step that no chunk could hold and the cap did
    /// not let grow (drives consolidation at the next reset).
    step_fallback: usize,
    /// Size of the next chunk after a consolidation.
    next_chunk: usize,
    poison: Option<Poison>,
}

/// What the reset point did.
pub(super) struct Begin {
    /// Slices live at the reset (outlived the last step); the counters and
    /// the log already carry it, the tests read it here.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) survivors: usize,
    /// Chunks released by a consolidation, for the caller to drop (fenced
    /// `ds_free`).
    pub(super) freed: Vec<Allocation>,
}

impl Default for Arena {
    fn default() -> Self {
        Self::new(0, Config { limit: 0, max_slice: 0 })
    }
}

impl Arena {
    pub(super) fn new(device: i32, config: Config) -> Self {
        let arena = Self {
            device,
            limit: config.limit,
            max_slice: config.max_slice,
            chunks: Vec::new(),
            owned: 0,
            generation: 0,
            owner: None,
            live_bytes: 0,
            step_peak: 0,
            step_peak_live: 0,
            classes: Default::default(),
            step_classes: Default::default(),
            step_fallback: 0,
            next_chunk: 0,
            poison: None,
        };
        if arena.limit != 0 {
            arena.publish();
        }
        arena
    }

    pub(super) fn enabled(&self) -> bool {
        self.limit != 0
    }

    /// Turn on poison mode with `POISON_SLOTS * POISON_SLOT` bytes of pinned
    /// host memory at `host` (kept for the process).
    pub(super) fn set_poison_host(&mut self, host: *mut u8) {
        self.poison = Some(Poison { host: host as usize, records: Vec::new() });
    }

    pub(super) fn poisoning(&self) -> bool {
        self.poison.is_some()
    }

    /// Bytes of `slice` past a request of `len` elements: (offset, bytes).
    pub(super) fn tail(slice: &Slice, len: usize) -> (usize, usize) {
        let used = len * size_of::<f32>();
        (used, slice.bytes - used)
    }

    /// A host slot for the tail of a returning slice (its copy is enqueued by
    /// the caller); `None` when this step's slots are used up (counted).
    pub(super) fn poison_slot(&mut self, slice: &Slice, len: usize) -> Option<*mut u8> {
        let poison = self.poison.as_mut()?;
        let (used, bytes) = Self::tail(slice, len);
        if poison.records.len() == POISON_SLOTS || bytes > POISON_SLOT {
            POISON_UNCHECKED.fetch_add(1, Relaxed);
            return None;
        }
        let slot = poison.records.len();
        poison.records.push(PoisonRecord { slot, bytes, chunk: slice.chunk, offset: slice.offset, used, class: slice.class });
        Some((poison.host + slot * POISON_SLOT) as *mut u8)
    }

    /// Whether returns are waiting to be checked (the caller synchronizes the
    /// device's stream first).
    pub(super) fn poison_pending(&self) -> bool {
        self.poison.as_ref().is_some_and(|p| !p.records.is_empty())
    }

    /// After the device's stream has synchronized: every recorded tail must
    /// still hold the canary. Clears the records. `Err` names the first
    /// overrun.
    pub(super) fn check_poison(&mut self) -> Result<usize, String> {
        let Some(poison) = self.poison.as_mut() else { return Ok(0) };
        let records = std::mem::take(&mut poison.records);
        for r in &records {
            // SAFETY: slot r.slot lies inside the POISON_SLOTS * POISON_SLOT
            // host buffer and its copy has completed (caller synchronized).
            let tail = unsafe { std::slice::from_raw_parts((poison.host + r.slot * POISON_SLOT) as *const u8, r.bytes) };
            if let Some(at) = tail.iter().position(|&b| b != CANARY) {
                return Err(format!(
                    "device={} chunk={} offset={} class={:?} request_bytes={} tail_bytes={}: byte {} past the request is {:#04x}, not the canary {CANARY:#04x} (a kernel wrote past its buffer)",
                    self.device, r.chunk, r.offset, r.class, r.used, r.bytes, at, tail[at]
                ));
            }
        }
        POISON_CHECKED.fetch_add(records.len() as u64, Relaxed);
        Ok(records.len())
    }

    #[cfg(test)]
    pub(super) fn owned(&self) -> usize {
        self.owned
    }

    #[cfg(test)]
    pub(super) fn chunk_count(&self) -> usize {
        self.chunks.iter().flatten().count()
    }

    #[cfg(test)]
    pub(super) fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    fn footprint(&self) -> usize {
        self.chunks.iter().flatten().filter(|c| !c.retired).map(|c| c.top).sum()
    }

    /// Start of a decode step on the thread that issues it: the reset point.
    /// Every chunk without a live slice goes back to empty (coalescing has
    /// usually done that already); live slices that outlived the last step
    /// keep their ranges and are counted. Closes the previous step's sizing
    /// counters.
    ///
    /// Consolidation: if the last step sent a request to the pooled path
    /// because no chunk had a contiguous range for it, and nothing is live,
    /// every chunk is handed back (for a fenced free) and the next growth
    /// allocates one chunk of the bytes owned plus that request (capped).
    /// The largest chunk only grows, so this happens a few times at most.
    pub(super) fn begin_step(&mut self, owner: ThreadId) -> Begin {
        self.owner = Some(owner);
        let fallback = std::mem::take(&mut self.step_fallback);
        let mut survivors = 0;
        for chunk in self.chunks.iter_mut().flatten() {
            if chunk.live == 0 {
                debug_assert!(chunk.top == 0 && chunk.free.is_empty(), "an empty chunk coalesces to empty");
                chunk.top = 0;
                chunk.free.clear();
            } else {
                survivors += chunk.live;
            }
        }
        if self.enabled() {
            close_step(self.device, self.step_peak, self.step_peak_live, &self.step_classes, survivors);
        }
        let mut freed = Vec::new();
        if survivors == 0 && fallback != 0 && self.owned != 0 {
            let largest = self.chunks.iter().flatten().map(|c| c.bytes).max().unwrap_or(0);
            let want = (self.owned + fallback)
                .checked_next_multiple_of(CHUNK_GRANULE)
                .unwrap_or(usize::MAX)
                .min(self.limit / ALIGN * ALIGN);
            if want > largest && want >= fallback {
                freed = self.chunks.drain(..).flatten().map(|c| c.allocation).collect();
                eprintln!(
                    "decode arena v2: device={} consolidating {} chunks ({} bytes) into one of {want} bytes (largest fallback {fallback})",
                    self.device,
                    freed.len(),
                    self.owned
                );
                self.owned = 0;
                self.next_chunk = want;
                CONSOLIDATIONS.fetch_add(1, Relaxed);
                self.publish();
            }
        }
        self.step_peak = self.footprint();
        self.step_peak_live = self.live_bytes;
        for (step, total) in self.step_classes.iter_mut().zip(&self.classes) {
            *step = ClassCounters { live: total.live, step_peak_live: total.live, ..Default::default() };
        }
        Begin { survivors, freed }
    }

    /// End of the decode part of the step: no thread owns the arena until the
    /// next `begin_step`.
    pub(super) fn end_step(&mut self) {
        self.owner = None;
    }

    /// Serve `len` f32 elements from the arena if it has room, or say what
    /// to do instead.
    pub(super) fn allocate(&mut self, len: usize, class: Class, thread: ThreadId) -> (Fit, Option<Slice>) {
        if self.owner != Some(thread) {
            return (Fit::Foreign, None);
        }
        let Some(bytes) = slice_bytes(len).filter(|&b| b <= self.max_slice) else {
            return (Fit::Oversize, None);
        };
        // Best fit among freed ranges, then the bump pointer of the first
        // chunk with room.
        let reuse = self
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().and_then(|c| c.best_free(bytes)).map(|(o, l)| (l, i, o)))
            .min();
        let place = if let Some((len_free, chunk, offset)) = reuse {
            let c = self.chunks[chunk].as_mut().unwrap();
            c.free.remove(&offset);
            if len_free > bytes {
                c.free.insert(offset + bytes, len_free - bytes);
            }
            Some((chunk, offset))
        } else {
            self.chunks.iter_mut().enumerate().find_map(|(i, c)| {
                let c = c.as_mut()?;
                (c.bytes - c.top >= bytes).then(|| {
                    let offset = c.top;
                    c.top += bytes;
                    (i, offset)
                })
            })
        };
        let Some((chunk, offset)) = place else {
            return match self.grow_size(bytes) {
                Some(size) => (Fit::Grow(size), None),
                None => {
                    self.step_fallback = self.step_fallback.max(bytes);
                    (Fit::OverCap, None)
                }
            };
        };
        let c = self.chunks[chunk].as_mut().unwrap();
        c.live += 1;
        let ptr = (c.base() + offset) as *mut f32;
        self.live_bytes += bytes;
        self.step_peak = self.step_peak.max(self.footprint());
        self.step_peak_live = self.step_peak_live.max(self.live_bytes);
        for counters in [&mut self.classes[class.index()], &mut self.step_classes[class.index()]] {
            counters.allocs += 1;
            counters.bytes += bytes as u64;
            counters.live += bytes;
            counters.step_peak_live = counters.step_peak_live.max(counters.live);
        }
        let slice = Slice { chunk, offset, bytes, class, generation: self.generation };
        (Fit::Slice(ptr), Some(slice))
    }

    /// The chunk size to add for a `bytes` request, or `None` over the cap.
    fn grow_size(&self, bytes: usize) -> Option<usize> {
        let room = self.limit.checked_sub(self.owned)?;
        let want = bytes
            .checked_next_multiple_of(CHUNK_GRANULE)?
            .max(MIN_CHUNK)
            .max(self.owned)
            .max(self.next_chunk);
        let size = want.min(room / ALIGN * ALIGN);
        (size >= bytes).then_some(size)
    }

    /// A new chunk allocated for `Fit::Grow` (capacity in f32 elements).
    pub(super) fn add_chunk(&mut self, allocation: Allocation) {
        let bytes = allocation.capacity * size_of::<f32>();
        debug_assert!(self.owned + bytes <= self.limit);
        self.owned += bytes;
        self.next_chunk = 0;
        let chunk = Chunk { allocation, bytes, top: 0, free: BTreeMap::new(), live: 0, retired: false };
        match self.chunks.iter().position(Option::is_none) {
            Some(i) => self.chunks[i] = Some(chunk),
            None => self.chunks.push(Some(chunk)),
        }
        GROWS.fetch_add(1, Relaxed);
        self.publish();
    }

    /// A live slice comes back: its range is free for the next request.
    pub(super) fn give_back(&mut self, slice: Slice) {
        let class = &mut self.classes[slice.class.index()];
        class.live -= slice.bytes;
        let step = &mut self.step_classes[slice.class.index()];
        step.live = step.live.saturating_sub(slice.bytes);
        self.live_bytes -= slice.bytes;
        if slice.generation != self.generation {
            // Its chunk was released (last resort) while it was live; the
            // chunk stayed allocated until this, its last slice, came back.
            let c = self.chunks[slice.chunk].as_mut().expect("released chunk with a live slice");
            c.live -= 1;
            if c.live == 0 {
                let chunk = self.chunks[slice.chunk].take().unwrap();
                self.owned -= chunk.bytes;
                self.publish();
                drop(chunk.allocation);
            }
            return;
        }
        let c = self.chunks[slice.chunk].as_mut().expect("arena chunk");
        c.live -= 1;
        c.give_back(slice.offset, slice.bytes);
    }

    /// Last resort of the allocation recovery: free every chunk without a
    /// live slice (fenced `ds_free` when the caller drops the allocations).
    /// Chunks with live slices are freed when their last slice returns.
    pub(super) fn release_idle(&mut self) -> Vec<Allocation> {
        let mut freed = Vec::new();
        for entry in &mut self.chunks {
            if entry.as_ref().is_some_and(|c| c.live == 0) {
                let chunk = entry.take().unwrap();
                self.owned -= chunk.bytes;
                freed.push(chunk.allocation);
            }
        }
        if self.chunks.iter().flatten().next().is_some() {
            // Survivors' chunks: no new slices from them; freed on last return.
            self.generation += 1;
            let mut retired = 0;
            for c in self.chunks.iter_mut().flatten().filter(|c| !c.retired) {
                c.retired = true;
                c.top = c.bytes; // never bump into it again
                c.free.clear();
                retired += 1;
            }
            RETIRED_CHUNKS.fetch_add(retired, Relaxed);
        }
        if !freed.is_empty() {
            RELEASED.fetch_add(freed.len() as u64, Relaxed);
        }
        self.publish();
        freed
    }

    fn publish(&self) {
        if let Some(i) = usize::try_from(self.device).ok().filter(|&i| i < DEVICES) {
            BYTES[i].store(self.owned, Relaxed);
            LIMIT[i].store(self.limit, Relaxed);
        }
    }
}

/// Fold a finished step into the process-wide counters.
fn close_step(device: i32, peak: usize, peak_live: usize, classes: &[ClassCounters; CLASSES], survivors: usize) {
    let Some(d) = usize::try_from(device).ok().filter(|&i| i < DEVICES) else { return };
    let opened = STEP_OPEN[d].swap(true, Relaxed);
    if !opened {
        return; // nothing ran before the first step
    }
    STEPS[d].fetch_add(1, Relaxed);
    LAST_STEP_PEAK[d].store(peak, Relaxed);
    let previous = HIGH_WATER[d].fetch_max(peak, Relaxed);
    if peak > previous && peak >> 25 != previous >> 25 {
        eprintln!(
            "decode arena v2: device={device} step_high_water_bytes={peak} step_live_peak_bytes={peak_live} limit_bytes={}",
            LIMIT[d].load(Relaxed)
        );
    }
    LIVE_HIGH_WATER[d].fetch_max(peak_live, Relaxed);
    for (i, c) in classes.iter().enumerate() {
        LAST_CLASS_ALLOCS[d][i].store(c.allocs, Relaxed);
        LAST_CLASS_BYTES[d][i].store(c.bytes as usize, Relaxed);
        MAX_CLASS_STEP_LIVE[d][i].fetch_max(c.step_peak_live, Relaxed);
        CLASS_ALLOCS[i].fetch_add(c.allocs, Relaxed);
        CLASS_BYTES[i].fetch_add(c.bytes, Relaxed);
    }
    if survivors != 0 {
        let n = SURVIVORS.fetch_add(survivors as u64, Relaxed);
        if n < SURVIVOR_LOGS {
            eprintln!("decode arena v2: device={device} slices_live_at_step_reset={survivors} (kept, not reissued)");
        }
    }
}

// Process-wide counters for `/metrics` (the HTTP thread has no runtime).
static ENABLED: AtomicBool = AtomicBool::new(false);
static HITS: AtomicU64 = AtomicU64::new(0);
static GROWS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static FOREIGN: AtomicU64 = AtomicU64::new(0);
static OVERSIZE: AtomicU64 = AtomicU64::new(0);
static DISABLED_STEPS: AtomicU64 = AtomicU64::new(0);
static SURVIVORS: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
static RETIRED_CHUNKS: AtomicU64 = AtomicU64::new(0);
static CONSOLIDATIONS: AtomicU64 = AtomicU64::new(0);
static POISON_CHECKED: AtomicU64 = AtomicU64::new(0);
static POISON_UNCHECKED: AtomicU64 = AtomicU64::new(0);
static CLASS_ALLOCS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static CLASS_BYTES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static CLASS_FALLBACKS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static BYTES: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static LIMIT: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static HIGH_WATER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static LIVE_HIGH_WATER: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static LAST_STEP_PEAK: [AtomicUsize; DEVICES] = [const { AtomicUsize::new(0) }; DEVICES];
static STEPS: [AtomicU64; DEVICES] = [const { AtomicU64::new(0) }; DEVICES];
static STEP_OPEN: [AtomicBool; DEVICES] = [const { AtomicBool::new(false) }; DEVICES];
static LAST_CLASS_ALLOCS: [[AtomicU64; CLASSES]; DEVICES] = [const { [const { AtomicU64::new(0) }; CLASSES] }; DEVICES];
static LAST_CLASS_BYTES: [[AtomicUsize; CLASSES]; DEVICES] = [const { [const { AtomicUsize::new(0) }; CLASSES] }; DEVICES];
static MAX_CLASS_STEP_LIVE: [[AtomicUsize; CLASSES]; DEVICES] =
    [const { [const { AtomicUsize::new(0) }; CLASSES] }; DEVICES];

/// Recorded by `Runtime::open`.
pub(super) fn publish_enabled(on: bool) {
    ENABLED.store(on, Relaxed);
}
pub(super) fn hit() {
    HITS.fetch_add(1, Relaxed);
}
pub(super) fn fallback(class: Class) {
    FALLBACKS.fetch_add(1, Relaxed);
    CLASS_FALLBACKS[class.index()].fetch_add(1, Relaxed);
}
pub(super) fn foreign(class: Class) {
    FOREIGN.fetch_add(1, Relaxed);
    CLASS_FALLBACKS[class.index()].fetch_add(1, Relaxed);
}
pub(super) fn oversize(class: Class) {
    OVERSIZE.fetch_add(1, Relaxed);
    CLASS_FALLBACKS[class.index()].fetch_add(1, Relaxed);
}
/// A decode step that ran without the arena (two homes active).
pub(super) fn disabled_step() {
    DISABLED_STEPS.fetch_add(1, Relaxed);
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct ClassStats {
    class: &'static str,
    /// Cumulative slices and bytes served (all devices).
    allocs: u64,
    bytes: u64,
    fallbacks: u64,
    /// Last closed step, summed over devices.
    last_step_allocs: u64,
    last_step_bytes: usize,
    /// Largest live bytes of this class within one step (max over devices).
    max_step_live_bytes: usize,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct DeviceStats {
    device: usize,
    arena_v2_bytes: usize,
    arena_v2_high_water: usize,
    arena_v2_live_high_water: usize,
    arena_v2_last_step_high_water: usize,
    arena_v2_limit: usize,
    steps: u64,
}

#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct Stats {
    enabled: bool,
    /// Backing bytes over all devices.
    arena_v2_bytes: usize,
    /// Largest per-step bump extent, summed over devices' maxima.
    arena_v2_high_water: usize,
    arena_v2_hits: u64,
    arena_v2_grows: u64,
    arena_v2_fallbacks: u64,
    arena_v2_foreign_thread: u64,
    /// Requests above `WW_DECODE_ARENA_MAX_SLICE_MIB`, served pooled.
    arena_v2_oversize: u64,
    arena_v2_disabled_steps: u64,
    arena_v2_survivors: u64,
    arena_v2_released_chunks: u64,
    arena_v2_retired_chunks: u64,
    arena_v2_consolidations: u64,
    /// `WW_DECODE_ARENA_POISON=1`: returns whose canaries were checked, and
    /// returns past the per-step slot budget (not checked).
    arena_v2_poison_checked: u64,
    arena_v2_poison_unchecked: u64,
    classes: Vec<ClassStats>,
    devices: Vec<DeviceStats>,
}

pub(crate) fn stats() -> Stats {
    let active: Vec<usize> = (0..DEVICES).filter(|&i| LIMIT[i].load(Relaxed) != 0).collect();
    let devices: Vec<_> = active
        .iter()
        .map(|&i| DeviceStats {
            device: i,
            arena_v2_bytes: BYTES[i].load(Relaxed),
            arena_v2_high_water: HIGH_WATER[i].load(Relaxed),
            arena_v2_live_high_water: LIVE_HIGH_WATER[i].load(Relaxed),
            arena_v2_last_step_high_water: LAST_STEP_PEAK[i].load(Relaxed),
            arena_v2_limit: LIMIT[i].load(Relaxed),
            steps: STEPS[i].load(Relaxed),
        })
        .collect();
    let classes = (0..CLASSES)
        .map(|c| ClassStats {
            class: CLASS_NAMES[c],
            allocs: CLASS_ALLOCS[c].load(Relaxed),
            bytes: CLASS_BYTES[c].load(Relaxed),
            fallbacks: CLASS_FALLBACKS[c].load(Relaxed),
            last_step_allocs: active.iter().map(|&d| LAST_CLASS_ALLOCS[d][c].load(Relaxed)).sum(),
            last_step_bytes: active.iter().map(|&d| LAST_CLASS_BYTES[d][c].load(Relaxed)).sum(),
            max_step_live_bytes: active.iter().map(|&d| MAX_CLASS_STEP_LIVE[d][c].load(Relaxed)).max().unwrap_or(0),
        })
        .collect();
    Stats {
        enabled: ENABLED.load(Relaxed),
        arena_v2_bytes: devices.iter().map(|d| d.arena_v2_bytes).sum(),
        arena_v2_high_water: devices.iter().map(|d| d.arena_v2_high_water).sum(),
        arena_v2_hits: HITS.load(Relaxed),
        arena_v2_grows: GROWS.load(Relaxed),
        arena_v2_fallbacks: FALLBACKS.load(Relaxed),
        arena_v2_foreign_thread: FOREIGN.load(Relaxed),
        arena_v2_oversize: OVERSIZE.load(Relaxed),
        arena_v2_disabled_steps: DISABLED_STEPS.load(Relaxed),
        arena_v2_survivors: SURVIVORS.load(Relaxed),
        arena_v2_released_chunks: RELEASED.load(Relaxed),
        arena_v2_retired_chunks: RETIRED_CHUNKS.load(Relaxed),
        arena_v2_consolidations: CONSOLIDATIONS.load(Relaxed),
        arena_v2_poison_checked: POISON_CHECKED.load(Relaxed),
        arena_v2_poison_unchecked: POISON_UNCHECKED.load(Relaxed),
        classes,
        devices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError::NotPresent;
    use std::ptr;

    const MIB: usize = 1 << 20;

    fn me() -> ThreadId {
        std::thread::current().id()
    }

    fn other_thread() -> ThreadId {
        std::thread::spawn(|| std::thread::current().id()).join().unwrap()
    }

    /// A chunk at a null base (dropping it never reaches CUDA: `ds_free`
    /// ignores null), so slice pointers are offsets.
    fn chunk(bytes: usize) -> Allocation {
        Allocation { generation: 0, device: 0, ptr: ptr::null_mut(), capacity: bytes / size_of::<f32>() }
    }

    fn arena(device: i32, limit: usize) -> Arena {
        let mut a = Arena::new(device, Config { limit, max_slice: limit });
        a.begin_step(me());
        a
    }

    /// Allocate, growing by the requested chunk like `Runtime::arena2_buffer`.
    fn take(a: &mut Arena, len: usize, class: Class) -> Option<(usize, Slice)> {
        loop {
            match a.allocate(len, class, me()) {
                (Fit::Slice(p), Some(s)) => return Some((p as usize, s)),
                (Fit::Grow(bytes), None) => a.add_chunk(chunk(bytes)),
                (Fit::OverCap | Fit::Oversize | Fit::Foreign, None) => return None,
                other => panic!("inconsistent fit {other:?}"),
            }
        }
    }

    #[test]
    fn config_is_v2_only_with_a_256_mib_default() {
        let two = || Ok("2".to_string());
        let unset = || Err(NotPresent);
        assert_eq!(config(unset(), unset(), unset()).unwrap(), None);
        assert_eq!(config(Ok("0".into()), Ok("64".into()), Ok("x".into())).unwrap(), None);
        assert_eq!(config(Ok("1".into()), unset(), unset()).unwrap(), None, "v1 is not v2");
        assert_eq!(config(two(), unset(), unset()).unwrap(), Some(Config { limit: 256 * MIB, max_slice: 64 * MIB }));
        assert_eq!(
            config(two(), Ok("96".into()), Ok("16".into())).unwrap(),
            Some(Config { limit: 96 * MIB, max_slice: 16 * MIB })
        );
        for raw in ["0", "-1", "1.5", "", "256MiB"] {
            assert!(config(two(), Ok(raw.into()), unset()).is_err(), "{raw}");
            assert!(config(two(), unset(), Ok(raw.into())).is_err(), "{raw}");
        }
        assert!(config(two(), Ok(usize::MAX.to_string()), unset()).is_err());
        assert!(config(two(), unset(), Ok(usize::MAX.to_string())).is_err());
    }

    #[test]
    fn enabled_only_with_every_allow_listed_flag_at_its_audited_value() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        assert_eq!(effective(c, env(&[])), (c, None), "all unset");
        let production = [("WW_ASYNC_TRANSIENTS", "0"), ("WW_EXPERT_STAGED", "1"), ("WW_EXPERT_PARALLEL_DRAFT", "0")];
        assert_eq!(effective(c, env(&production)), (c, None));
        assert_eq!(effective(None, env(&[("WW_DECODE_TP", "1")])), (None, None));
        for &(flag, want, _) in ALLOW_LIST {
            let bad: &[&str] = match want {
                Audited::Off => &["1", "2", "yes"],
                Audited::On => &["0", "", "2"],
                Audited::Either => &["2", "yes"],
                Audited::HopStages => &["head", "staging,head", "1", "staging;tp", "staging,"],
                Audited::UploadStream => &["1", "route", "attn,", "attn;route", "yes"],
                Audited::SplitArgmax => &["2", "yes", "sampled", "Greedy"],
                Audited::Pdl => &["2", "yes", "Check", "dense"],
                Audited::DecodeFuse => &["1", "all", "prep;hop", "dense", "Prep"],
            };
            for value in bad {
                let (off, reason) = effective(c, env(&[(flag, value)]));
                assert!(off.is_none() && reason.as_deref().is_some_and(|r| r.starts_with(flag)), "{flag}={value}");
            }
        }
        for flag in ["WW_PREFETCH", "WW_DECODE_PIPELINE", "WW_HOMES_THREADS", "WW_SYNC_FREE"] {
            assert!(effective(c, env(&[(flag, "1")])).0.is_none(), "{flag}");
        }
        assert!(effective(c, env(&[("WW_EXPERT_STAGED", "0")])).0.is_none());
        for good in ["", "staging", "tp", "staging,tp", " tp , staging ", "staging,tp,collect", "staging,collect"] {
            assert_eq!(effective(c, env(&[("WW_HOP_FUSION", good)])), (c, None), "{good:?}");
        }
        for good in ["", "0", "attn", "attn,route", "route,attn"] {
            assert_eq!(effective(c, env(&[("WW_UPLOAD_STREAM", good)])), (c, None), "{good:?}");
        }
        for good in ["", "0", "1", "greedy"] {
            assert_eq!(effective(c, env(&[("WW_SPLIT_ARGMAX", good)])), (c, None), "split argmax {good:?}");
        }
        for good in ["", "0", "1", "check"] {
            assert_eq!(effective(c, env(&[("WW_PDL", good)])), (c, None), "pdl {good:?}");
        }
        for good in ["", "prep", "hop", "entry", "prep,hop,entry", " entry , prep "] {
            assert_eq!(effective(c, env(&[("WW_DECODE_FUSE", good)])), (c, None), "decode fuse {good:?}");
        }
    }

    #[test]
    fn cp_index_runs_with_the_arena() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        let production = [("WW_ASYNC_TRANSIENTS", "0"), ("WW_EXPERT_STAGED", "1"), ("WW_EXPERT_PARALLEL_DRAFT", "0")];
        for value in ["0", "1"] {
            let mut flags = production.to_vec();
            flags.push(("WW_CP_INDEX", value));
            assert_eq!(effective(c, env(&flags)), (c, None), "WW_CP_INDEX={value}");
            // The poison run that validates the audit keeps the arena on too.
            flags.push(("WW_DECODE_ARENA_POISON", "1"));
            assert_eq!(effective(c, env(&flags)), (c, None));
        }
        for value in ["2", "yes", "true"] {
            let (off, reason) = effective(c, env(&[("WW_CP_INDEX", value)]));
            assert!(off.is_none() && reason.as_deref().is_some_and(|r| r.starts_with("WW_CP_INDEX")), "{value}");
        }
    }

    #[test]
    fn fetch_split_runs_with_the_arena() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        let production = [
            ("WW_ASYNC_TRANSIENTS", "0"),
            ("WW_EXPERT_STAGED", "1"),
            ("WW_EXPERT_PARALLEL_DRAFT", "0"),
            ("WW_DECODE_ARENA_POISON", "1"),
        ];
        for value in ["1", "0", ""] {
            let mut flags = production.to_vec();
            flags.push(("WW_FETCH_SPLIT", value));
            assert_eq!(effective(c, env(&flags)), (c, None), "WW_FETCH_SPLIT={value:?}");
        }
        let (off, reason) = effective(c, env(&[("WW_FETCH_SPLIT", "yes")]));
        assert!(off.is_none() && reason.is_some_and(|r| r.starts_with("WW_FETCH_SPLIT")));
    }

    #[test]
    fn hc_side_stream_runs_with_the_arena() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        let production = [("WW_ASYNC_TRANSIENTS", "0"), ("WW_EXPERT_STAGED", "1"), ("WW_EXPERT_PARALLEL_DRAFT", "0")];
        for value in ["0", "1", ""] {
            let mut flags = production.to_vec();
            flags.push(("WW_HC_SIDE_STREAM", value));
            assert_eq!(effective(c, env(&flags)), (c, None), "WW_HC_SIDE_STREAM={value:?}");
            // With early staging (the lever it is meant to ride with) and the poison run.
            flags.push(("WW_EARLY_STAGING", "1"));
            flags.push(("WW_DECODE_ARENA_POISON", "1"));
            assert_eq!(effective(c, env(&flags)), (c, None));
        }
        for value in ["2", "yes", "true"] {
            let (off, reason) = effective(c, env(&[("WW_HC_SIDE_STREAM", value)]));
            assert!(off.is_none() && reason.as_deref().is_some_and(|r| r.starts_with("WW_HC_SIDE_STREAM")), "{value}");
        }
    }

    #[test]
    fn upload_stream_runs_with_the_arena() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        // Production r71 plus each arm of the A/B, and the poison run.
        let production = [
            ("WW_ASYNC_TRANSIENTS", "0"),
            ("WW_EXPERT_STAGED", "1"),
            ("WW_EXPERT_PARALLEL_DRAFT", "0"),
            ("WW_HOP_FUSION", "staging,tp,collect"),
            ("WW_HC_SIDE_STREAM", "1"),
            ("WW_EARLY_STAGING", "1"),
            ("WW_FETCH_SPLIT", "1"),
        ];
        for value in ["", "0", "attn", "attn,route"] {
            let mut flags = production.to_vec();
            flags.push(("WW_UPLOAD_STREAM", value));
            assert_eq!(effective(c, env(&flags)), (c, None), "WW_UPLOAD_STREAM={value:?}");
            flags.push(("WW_DECODE_ARENA_POISON", "1"));
            assert_eq!(effective(c, env(&flags)), (c, None));
        }
        for value in ["1", "route", "attn,attn", "all"] {
            let (off, reason) = effective(c, env(&[("WW_UPLOAD_STREAM", value)]));
            assert!(off.is_none() && reason.as_deref().is_some_and(|r| r.starts_with("WW_UPLOAD_STREAM")), "{value}");
        }
    }

    #[test]
    fn resident_nowait_runs_with_the_arena() {
        use std::collections::HashMap;
        let c = Some(Config { limit: MIB, max_slice: MIB });
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        // F2's arm X: production flags plus NOWAIT (and the poison run's flag).
        let production = [
            ("WW_ASYNC_TRANSIENTS", "0"),
            ("WW_EXPERT_STAGED", "1"),
            ("WW_EXPERT_PARALLEL_DRAFT", "0"),
            ("WW_DECODE_ARENA_POISON", "1"),
        ];
        for value in ["1", "0", ""] {
            let mut flags = production.to_vec();
            flags.push(("WW_RESIDENT_NOWAIT", value));
            assert_eq!(effective(c, env(&flags)), (c, None), "WW_RESIDENT_NOWAIT={value:?}");
        }
        // Values the engine would read as off are still outside the audit.
        let (off, reason) = effective(c, env(&[("WW_RESIDENT_NOWAIT", "yes")]));
        assert!(off.is_none() && reason.is_some_and(|r| r.starts_with("WW_RESIDENT_NOWAIT")));
        // The sync-free branch of the same function stays refused.
        let (off, reason) = effective(c, env(&[("WW_RESIDENT_NOWAIT", "1"), ("WW_SYNC_FREE", "1")]));
        assert!(off.is_none() && reason.is_some_and(|r| r.starts_with("WW_SYNC_FREE")));
    }

    #[test]
    fn slices_are_256_byte_aligned_and_disjoint() {
        assert_eq!(slice_bytes(1), Some(256 + TAIL_PAD));
        assert_eq!(slice_bytes(64), Some(256 + TAIL_PAD));
        assert_eq!(slice_bytes(65), Some(512 + TAIL_PAD));
        assert_eq!(slice_bytes(0), Some(256 + TAIL_PAD));
        assert_eq!(slice_bytes(usize::MAX), None);
        let mut a = arena(0, 256 * MIB);
        let mut spans = Vec::new();
        let mut held = Vec::new();
        for len in [1, 63, 64, 65, 1000, 4097, 100_000, 7] {
            let (p, s) = take(&mut a, len, Class::Other).unwrap();
            assert_eq!(p % ALIGN, 0, "{len}");
            spans.push((p, len * size_of::<f32>()));
            held.push(s);
        }
        spans.sort_unstable();
        // Disjoint, with at least TAIL_PAD unused bytes after every request.
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 + TAIL_PAD <= w[1].0), "{spans:?}");
        assert_eq!(a.chunk_count(), 1);
        assert_eq!(a.owned(), MIN_CHUNK, "one minimum chunk serves small requests");
        for s in held {
            a.give_back(s);
        }
        assert_eq!(a.live_bytes(), 0);
    }

    #[test]
    fn freed_ranges_are_reused_at_once_and_coalesce_back_to_empty() {
        let mut a = arena(0, 256 * MIB);
        let (p0, s0) = take(&mut a, 1000, Class::Other).unwrap();
        let (p1, s1) = take(&mut a, 1000, Class::Other).unwrap();
        let (p2, s2) = take(&mut a, 1000, Class::Other).unwrap();
        let step = slice_bytes(1000).unwrap();
        assert_eq!((p1 - p0, p2 - p1), (step, step));
        // A hole in the middle is reused by the next fitting request (no
        // fence: stream order covers it), best fit first.
        a.give_back(s1);
        let (q, t1) = take(&mut a, 800, Class::Other).unwrap();
        assert_eq!(q, p1);
        // The remainder of a split hole stays free for a smaller request.
        let (r, t2) = take(&mut a, 16, Class::Other).unwrap();
        assert_eq!(r, p1 + slice_bytes(800).unwrap());
        // Freeing the top lowers the bump pointer through adjacent holes.
        a.give_back(t2);
        a.give_back(s2);
        a.give_back(t1);
        let (top, s3) = take(&mut a, 10, Class::Other).unwrap();
        assert_eq!(top, p1, "holes at the top merged into the bump pointer");
        a.give_back(s3);
        a.give_back(s0);
        // Everything returned: the chunk is empty again before any reset.
        let (again, s) = take(&mut a, 2000, Class::Other).unwrap();
        assert_eq!(again, p0);
        a.give_back(s);
        assert_eq!(a.chunks[0].as_ref().unwrap().top, 0);
        assert!(a.chunks[0].as_ref().unwrap().free.is_empty());
    }

    #[test]
    fn step_reset_empties_idle_chunks_and_keeps_survivors_occupied() {
        let mut a = arena(0, 256 * MIB);
        let (p_keep, keep) = take(&mut a, 5000, Class::Drafter).unwrap();
        let (_, t) = take(&mut a, 5000, Class::Other).unwrap();
        a.give_back(t);
        // One slice outlives the step: counted, and its range is never
        // handed out again while it is live.
        assert_eq!(a.begin_step(me()).survivors, 1);
        let mut seen = Vec::new();
        let span = slice_bytes(5000).unwrap();
        for _ in 0..64 {
            let (p, s) = take(&mut a, 5000, Class::Other).unwrap();
            assert!(p + span <= p_keep || p >= p_keep + span, "survivor range reissued");
            seen.push(s);
        }
        for s in seen {
            a.give_back(s);
        }
        a.give_back(keep);
        assert_eq!(a.begin_step(me()).survivors, 0);
        let c = a.chunks[0].as_ref().unwrap();
        assert_eq!((c.top, c.free.len(), c.live), (0, 0, 0));
    }

    #[test]
    fn only_the_thread_that_opened_the_step_allocates() {
        let mut a = arena(0, 256 * MIB);
        assert_eq!(a.allocate(10, Class::Other, other_thread()).0, Fit::Foreign);
        let (_, s) = take(&mut a, 10, Class::Other).unwrap();
        a.give_back(s);
        a.end_step();
        assert_eq!(a.allocate(10, Class::Other, me()).0, Fit::Foreign, "no owner between steps");
        a.begin_step(me());
        assert!(take(&mut a, 10, Class::Other).is_some());
    }

    #[test]
    fn growth_is_capped_and_over_the_cap_falls_back() {
        // Chunks: at least 64 MiB, at least what is owned, at most the cap.
        let mut a = arena(0, 200 * MIB);
        assert_eq!(a.allocate(10, Class::Other, me()).0, Fit::Grow(64 * MIB));
        a.add_chunk(chunk(64 * MIB));
        let (_, big) = take(&mut a, 40 * MIB / 4, Class::Other).unwrap();
        // 40 MiB more does not fit the first chunk: grow by max(64, owned).
        assert_eq!(a.allocate(40 * MIB / 4, Class::Other, me()).0, Fit::Grow(64 * MIB));
        a.add_chunk(chunk(64 * MIB));
        let (_, second) = take(&mut a, 40 * MIB / 4, Class::Other).unwrap();
        // 128 owned, 72 left: the next chunk is clamped to the cap.
        assert_eq!(a.allocate(40 * MIB / 4, Class::Other, me()).0, Fit::Grow(72 * MIB));
        a.add_chunk(chunk(72 * MIB));
        assert_eq!(a.owned(), 200 * MIB);
        let (_, third) = take(&mut a, 40 * MIB / 4, Class::Other).unwrap();
        // Nothing fits and nothing can grow: the pooled path serves it.
        assert_eq!(a.allocate(40 * MIB / 4, Class::Other, me()).0, Fit::OverCap);
        // A request larger than the slice limit (here the cap) is oversize.
        assert_eq!(a.allocate(300 * MIB / 4, Class::Other, me()).0, Fit::Oversize);
        a.give_back(second);
        assert!(take(&mut a, 40 * MIB / 4, Class::Other).is_some(), "freed room is served again");
        drop((big, third));
        assert!(Arena::default().allocate(1, Class::Other, me()).0 == Fit::Foreign);
        let mut off = Arena::default();
        off.begin_step(me());
        assert_eq!(off.allocate(1, Class::Other, me()).0, Fit::Oversize, "an arena without a cap serves nothing");
    }

    #[test]
    fn a_request_no_chunk_can_hold_consolidates_the_chunks_at_the_reset() {
        let mut a = arena(0, 256 * MIB);
        let mb = |n: usize| n * MIB / 4;
        let (_, x) = take(&mut a, mb(40), Class::Other).unwrap();
        let (_, y) = take(&mut a, mb(40), Class::Other).unwrap();
        assert_eq!((a.chunk_count(), a.owned()), (2, 128 * MIB));
        // 25k-shaped step logits: 148 MiB contiguous does not fit 64 + 64
        // and the cap leaves 128.
        assert_eq!(a.allocate(mb(148), Class::Other, me()).0, Fit::OverCap);
        // A survivor blocks the consolidation (its chunk cannot be freed).
        let begin = a.begin_step(me());
        assert_eq!((begin.survivors, begin.freed.len()), (2, 0));
        assert_eq!(a.allocate(mb(148), Class::Other, me()).0, Fit::OverCap);
        a.give_back(x);
        a.give_back(y);
        let begin = a.begin_step(me());
        assert_eq!((begin.survivors, begin.freed.len()), (0, 2));
        assert_eq!(a.owned(), 0);
        // The next growth is one chunk of owned + the fallback, capped.
        assert_eq!(a.allocate(mb(40), Class::Other, me()).0, Fit::Grow(256 * MIB));
        let held: Vec<_> = [40, 40, 148].iter().map(|&n| take(&mut a, mb(n), Class::Other).unwrap().1).collect();
        assert_eq!((a.chunk_count(), a.owned()), (1, 256 * MIB));
        for s in held {
            a.give_back(s);
        }
        assert!(a.begin_step(me()).freed.is_empty(), "no fallback, no consolidation");
        // At the cap in one chunk a fallback cannot gain anything: kept.
        let (_, big) = take(&mut a, mb(200), Class::Other).unwrap();
        assert_eq!(a.allocate(mb(100), Class::Other, me()).0, Fit::OverCap);
        a.give_back(big);
        assert!(a.begin_step(me()).freed.is_empty());
        assert_eq!(a.chunk_count(), 1);
    }

    #[test]
    fn requests_above_the_slice_limit_never_grow_or_consolidate() {
        let mut a = Arena::new(0, Config { limit: 256 * MIB, max_slice: 64 * MIB });
        a.begin_step(me());
        let at_limit = 64 * MIB - 2 * TAIL_PAD; // rounds to the limit exactly
        assert_eq!(slice_bytes(at_limit / 4), Some(64 * MIB - TAIL_PAD));
        assert!(take(&mut a, at_limit / 4, Class::Other).is_some());
        assert_eq!(a.allocate(64 * MIB / 4, Class::Other, me()).0, Fit::Oversize);
        assert_eq!(a.allocate(150 * MIB / 4, Class::Other, me()).0, Fit::Oversize);
        assert_eq!(a.owned(), 64 * MIB, "only the served request grew the arena");
        assert!(a.begin_step(me()).freed.is_empty(), "oversize requests do not consolidate");
    }

    #[test]
    fn poison_records_tails_and_finds_an_overrun() {
        assert!(!poison_requested(Err(NotPresent)).unwrap());
        assert!(poison_requested(Ok("1".into())).unwrap());
        assert!(!poison_requested(Ok("0".into())).unwrap());
        assert!(poison_requested(Ok("yes".into())).is_err());
        let mut host = vec![0u8; POISON_SLOTS * POISON_SLOT];
        let mut a = arena(0, 256 * MIB);
        assert!(!a.poisoning() && !a.poison_pending());
        a.set_poison_host(host.as_mut_ptr());
        let (_, s) = take(&mut a, 1000, Class::Attention).unwrap();
        let (_, t) = take(&mut a, 7, Class::Moe).unwrap();
        assert_eq!(Arena::tail(&s, 1000), (4000, slice_bytes(1000).unwrap() - 4000));
        // Stand-in for the device copies: canaries intact for both returns.
        for (slice, len) in [(&s, 1000), (&t, 7)] {
            let dst = a.poison_slot(slice, len).unwrap();
            let (_, bytes) = Arena::tail(slice, len);
            unsafe { std::ptr::write_bytes(dst, CANARY, bytes) };
        }
        assert!(a.poison_pending());
        assert_eq!(a.check_poison(), Ok(2));
        assert!(!a.poison_pending(), "records clear after a check");
        // A kernel that wrote 4 bytes past its 1000 elements.
        let dst = a.poison_slot(&s, 1000).unwrap();
        let (_, bytes) = Arena::tail(&s, 1000);
        unsafe {
            std::ptr::write_bytes(dst, CANARY, bytes);
            *dst = 0x3f;
        }
        let err = a.check_poison().unwrap_err();
        assert!(err.contains("class=Attention") && err.contains("byte 0 past the request is 0x3f"), "{err}");
        a.give_back(s);
        a.give_back(t);
    }

    #[test]
    fn class_accounting_per_step_and_device() {
        // Device 12 is used by no other test.
        let mut a = arena(12, 256 * MIB);
        let (_, idx) = take(&mut a, 1 << 20, Class::Indexer).unwrap(); // 4 MiB
        let (_, att) = take(&mut a, 1000, Class::Attention).unwrap();
        a.give_back(idx);
        let (_, idx2) = take(&mut a, 1 << 19, Class::Indexer).unwrap(); // 2 MiB
        a.give_back(idx2);
        a.give_back(att);
        let (_, moe) = take(&mut a, 64, Class::Moe).unwrap();
        a.give_back(moe);
        a.begin_step(me()); // closes the step above
        let s = stats();
        let d = s.devices.iter().find(|d| d.device == 12).unwrap();
        assert_eq!(d.steps, 1);
        assert_eq!(d.arena_v2_bytes, MIN_CHUNK);
        let (four, two, att) = (slice_bytes(1 << 20).unwrap(), slice_bytes(1 << 19).unwrap(), slice_bytes(1000).unwrap());
        assert_eq!(d.arena_v2_last_step_high_water, four + att);
        assert!(d.arena_v2_high_water >= four + att);
        assert_eq!(d.arena_v2_live_high_water, four + att);
        let per_class = |c: Class| (LAST_CLASS_ALLOCS[12][c.index()].load(Relaxed), LAST_CLASS_BYTES[12][c.index()].load(Relaxed));
        assert_eq!(per_class(Class::Indexer), (2, four + two));
        assert_eq!(per_class(Class::Attention), (1, att));
        assert_eq!(per_class(Class::Moe), (1, slice_bytes(64).unwrap()));
        assert_eq!(per_class(Class::Drafter), (0, 0));
        assert_eq!(MAX_CLASS_STEP_LIVE[12][Class::Indexer.index()].load(Relaxed), four);
        let indexer = s.classes.iter().find(|c| c.class == "indexer").unwrap();
        assert!(indexer.allocs >= 2 && indexer.bytes >= (four + two) as u64);
        // An empty step closes with zeros for the last-step counters.
        a.begin_step(me());
        assert_eq!(per_class(Class::Indexer), (0, 0));
        assert_eq!(MAX_CLASS_STEP_LIVE[12][Class::Indexer.index()].load(Relaxed), four, "max kept");
    }

    #[test]
    fn last_resort_release_frees_idle_chunks_and_retires_live_ones() {
        let mut a = arena(0, 256 * MIB);
        let (_, s) = take(&mut a, 40 * MIB / 4, Class::Other).unwrap();
        let (_, t) = take(&mut a, 40 * MIB / 4, Class::Other).unwrap(); // second chunk
        assert_eq!(a.chunk_count(), 2);
        a.give_back(t);
        let freed = a.release_idle();
        assert_eq!(freed.iter().map(|c| c.capacity * 4).sum::<usize>(), 64 * MIB);
        assert_eq!((a.chunk_count(), a.owned()), (1, 64 * MIB), "the live slice's chunk stays allocated");
        // The retired chunk serves nothing new; a new request grows afresh.
        assert_eq!(a.allocate(10, Class::Other, me()).0, Fit::Grow(64 * MIB));
        a.add_chunk(chunk(64 * MIB));
        let (_, u) = take(&mut a, 10, Class::Other).unwrap();
        assert_eq!(a.chunk_count(), 2);
        // Its last slice frees the retired chunk.
        a.give_back(s);
        assert_eq!((a.chunk_count(), a.owned()), (1, 64 * MIB));
        a.give_back(u);
        assert_eq!(a.begin_step(me()).survivors, 0);
    }

    #[test]
    fn fake_steps_reset_at_the_scope_boundary_and_size_the_high_water() {
        // Device 13: a decode step is begin_step + layers of allocate/drop in
        // stack-ish and interleaved orders + the step's long-lived residual
        // `h` replaced every layer. The footprint must return to zero at every
        // reset and the per-step peak must be the same each step.
        let mut a = Arena::new(13, Config { limit: 256 * MIB, max_slice: 64 * MIB });
        let mut peaks = Vec::new();
        for step in 0..4 {
            assert_eq!(a.begin_step(me()).survivors, 0, "step {step}: nothing survives");
            assert_eq!(a.footprint(), 0);
            let (_, mut h) = take(&mut a, 41 * 5120, Class::Other).unwrap();
            for _layer in 0..40 {
                let (_, q) = take(&mut a, 41 * 32768, Class::Attention).unwrap();
                let mut work = Vec::new();
                for _session in 0..6 {
                    let (_, w) = take(&mut a, 2 << 20, Class::Indexer).unwrap();
                    work.push(w);
                    let w = work.pop().unwrap();
                    a.give_back(w); // dropped per session
                }
                let (_, o) = take(&mut a, 41 * 32768, Class::Attention).unwrap();
                let (_, weighted) = take(&mut a, 41 * 6 * 5120, Class::Moe).unwrap();
                let (_, next_h) = take(&mut a, 41 * 5120, Class::Other).unwrap();
                a.give_back(q);
                a.give_back(weighted);
                a.give_back(o);
                a.give_back(std::mem::replace(&mut h, next_h));
            }
            a.give_back(h);
            peaks.push(a.step_peak);
        }
        a.begin_step(me());
        assert!(peaks.windows(2).all(|w| w[0] == w[1]), "{peaks:?}");
        // The peak is the larger live set: {h, q, one indexer workspace} or
        // {h, q, o, weighted, next_h}; immediate reuse leaves no holes here,
        // so the bump extent equals the live peak.
        let live = |shapes: &[usize]| shapes.iter().map(|&n| slice_bytes(n).unwrap()).sum::<usize>();
        let expected = live(&[41 * 5120, 41 * 32768, 2 << 20])
            .max(live(&[41 * 5120, 41 * 32768, 41 * 32768, 41 * 6 * 5120, 41 * 5120]));
        assert_eq!(peaks[0], expected);
        assert_eq!(LAST_STEP_PEAK[13].load(Relaxed), peaks[3]);
        assert_eq!(a.chunk_count(), 1, "one 64 MiB chunk holds a 404k-shaped layer");
    }
}
