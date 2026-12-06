//! Context-parallel decode indexer (`DS4_CP_INDEX=1`, default off), stage 1a.
//!
//! The index keys of a compressed source are split into alternating blocks of
//! `DS4_CP_INDEX_BLOCK` token positions (default 8192, i.e. 8192 / ratio
//! rows): the first GPU of the pair owns the even blocks, the second the odd
//! ones. The layer owner still keeps (and appends) the full key history; the
//! other GPU holds a persistent compact shard of its blocks per session,
//! brought up to date by copying only rows it has not seen. Per layer, every
//! session that splits goes into one batch: each side scores its own blocks of
//! all those sessions with the unchanged scorer (score mode 2 only), keeps its
//! best 512 rank keys per row (and its best 2048 candidate blocks at layer
//! 20), and the owner selects the global winners from the union. Rank keys are
//! unique and encode the engine's tie rule, so the selection equals the
//! unsharded one bit for bit; attention, the window and the KV values are
//! untouched. See `docs/context-parallel-attention-2026-12-05.md`.
use super::{cuda_ok, device_select, request_local, GpuBuffer, Rows, CANDIDATE_LAYER, INDEX_BYTES};
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Result};
use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        OnceLock,
    },
};

const UNAVAILABLE: i32 = -1099;
/// Rows x local width scored per tile (the unsharded scan's bound).
const TILE_KEYS: usize = 2_097_152;

unsafe extern "C" {
    fn cudaSetDevice(dev: i32) -> i32;
    fn ds4_attn_scan_bytes(width: i32, rows: i32, score_mode: i32, out_blocks: i32, bytes: *mut usize) -> i32;
    fn ds4_cp_index_new(owner: i32, peer: i32, out: *mut *mut c_void) -> i32;
    fn ds4_cp_index_bytes(link: *const c_void, peer: *mut usize, owner: *mut usize);
    fn ds4_cp_index_stage_bytes(rows: i32) -> usize;
    fn ds4_cp_index_growth(
        link: *const c_void,
        peer_work: usize,
        rows: i32,
        blocks: i32,
        peer_growth: *mut usize,
        owner_growth: *mut usize,
    );
    fn ds4_cp_index_begin(link: *mut c_void, peer_work: usize, rows: i32, blocks: i32) -> i32;
    fn ds4_cp_index_sync(
        link: *mut c_void,
        syncs: *const c_void,
        count: i32,
        max_rows: i64,
        block_rows: i32,
        parity: i32,
    ) -> i32;
    fn ds4_cp_index_stage(link: *mut c_void, side: i32, owner_staging: *mut u8, rows: *const c_void, count: i32) -> i32;
    fn ds4_cp_index_tile(
        link: *mut c_void,
        side: i32,
        work: *mut u8,
        owner_staging: *mut u8,
        count: i32,
        row0: i32,
        rows: i32,
        width: i32,
        block_rows: i32,
        parity: i32,
        with_blocks: i32,
    ) -> i32;
    fn ds4_cp_index_end(link: *mut c_void) -> i32;
    fn ds4_cp_index_merge(link: *mut c_void, rows: *const c_void, count: i32, with_blocks: i32) -> i32;
    fn ds4_cp_index_free(link: *mut c_void);
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// `DS4_CP_INDEX=1`: decode index scans of long contexts run on both GPUs.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS4_CP_INDEX").as_deref() == Ok("1"))
}

/// `DS4_CP_INDEX_BLOCK`: token positions per shard block (default 8192). It
/// must keep every eight-row candidate block and every compressor pair inside
/// one shard block for both ratios, i.e. be a multiple of 16.
pub(crate) fn block_tokens() -> usize {
    static BLOCK: OnceLock<usize> = OnceLock::new();
    *BLOCK.get_or_init(|| {
        let v = env_usize("DS4_CP_INDEX_BLOCK", 8192);
        if valid_block_tokens(v) {
            v
        } else {
            eprintln!("DS4_CP_INDEX_BLOCK={v} is not a multiple of 16 in [1024, 1048576]; using 8192");
            8192
        }
    })
}
fn valid_block_tokens(v: usize) -> bool {
    v % 16 == 0 && (1024..=1 << 20).contains(&v)
}

/// `DS4_CP_INDEX_MIN_ROWS`: shortest visible key history (rows) that is split
/// (default 65536, at least 32768).
pub(crate) fn min_rows() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| env_usize("DS4_CP_INDEX_MIN_ROWS", 65536).max(2 * TOP_BLOCK_ROWS))
}
/// `DS4_CP_INDEX_BACKOFF`: selections a key history skips the split after its
/// shard could not be allocated (default 64, i.e. ~64 decode steps).
fn backoff_calls() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| env_usize("DS4_CP_INDEX_BACKOFF", 64).min(u32::MAX as usize) as u32)
}
/// Every side must hold at least one full candidate budget of eight-row blocks
/// before the split is worthwhile (2048 blocks x 8 rows).
const TOP_BLOCK_ROWS: usize = super::TOP_BLOCKS * super::BLOCK;

/// Only the BF16 MMA scorer (mode 2) gives one score per key independent of
/// the scanned width; the packed scorer picks its variant from the width.
pub(super) fn mode_supported(mode: i32) -> bool {
    mode == 2
}

/// Counters for `/metrics` (`cp_index`), present when `DS4_CP_INDEX` is set.
#[derive(serde::Serialize, Clone, Debug, Default)]
pub(crate) struct Stats {
    exchanges: u64,
    jobs: u64,
    rows: u64,
    peer_tiles: u64,
    owner_tiles: u64,
    /// Link or peer allocation unavailable: the batch ran unsharded.
    unavailable: u64,
    /// Score mode other than 2: unsharded.
    unsupported_mode: u64,
    shard_alloc_failures: u64,
    backoff_skips: u64,
    /// Shard (re)builds: first sync of a new shard (fresh session, restore,
    /// after a failure), and their bytes; then the per-step deltas.
    shard_rebuilds: u64,
    shard_rebuild_bytes: u64,
    shard_delta_bytes: u64,
    /// Bytes of live shards (peer GPUs, session-owned, not reclaimable).
    shard_bytes: u64,
    /// Bytes of the links' buffers (peer staging/workspace + owner candidates).
    link_bytes: u64,
}
static EXCHANGES: AtomicU64 = AtomicU64::new(0);
static JOBS: AtomicU64 = AtomicU64::new(0);
static ROWS: AtomicU64 = AtomicU64::new(0);
static PEER_TILES: AtomicU64 = AtomicU64::new(0);
static OWNER_TILES: AtomicU64 = AtomicU64::new(0);
static UNAVAILABLE_RUNS: AtomicU64 = AtomicU64::new(0);
static UNSUPPORTED: AtomicU64 = AtomicU64::new(0);
static ALLOC_FAILURES: AtomicU64 = AtomicU64::new(0);
static BACKOFF_SKIPS: AtomicU64 = AtomicU64::new(0);
static REBUILDS: AtomicU64 = AtomicU64::new(0);
static REBUILD_BYTES: AtomicU64 = AtomicU64::new(0);
static DELTA_BYTES: AtomicU64 = AtomicU64::new(0);
static SHARD_BYTES: AtomicU64 = AtomicU64::new(0);
static LINK_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn stats() -> Option<Stats> {
    std::env::var_os("DS4_CP_INDEX").map(|_| Stats {
        exchanges: EXCHANGES.load(Relaxed),
        jobs: JOBS.load(Relaxed),
        rows: ROWS.load(Relaxed),
        peer_tiles: PEER_TILES.load(Relaxed),
        owner_tiles: OWNER_TILES.load(Relaxed),
        unavailable: UNAVAILABLE_RUNS.load(Relaxed),
        unsupported_mode: UNSUPPORTED.load(Relaxed),
        shard_alloc_failures: ALLOC_FAILURES.load(Relaxed),
        backoff_skips: BACKOFF_SKIPS.load(Relaxed),
        shard_rebuilds: REBUILDS.load(Relaxed),
        shard_rebuild_bytes: REBUILD_BYTES.load(Relaxed),
        shard_delta_bytes: DELTA_BYTES.load(Relaxed),
        shard_bytes: SHARD_BYTES.load(Relaxed),
        link_bytes: LINK_BYTES.load(Relaxed),
    })
}

/// Block ownership of one compressed source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shards {
    pub block_rows: usize,
}

impl Shards {
    pub(crate) fn for_ratio(block_tokens: usize, ratio: usize) -> Self {
        Self {
            block_rows: block_tokens / ratio,
        }
    }
    /// Device slot (0 or 1) owning a global row.
    #[cfg(test)]
    pub(crate) fn owner_of(self, row: usize) -> usize {
        row / self.block_rows % 2
    }
    /// Rows of `parity` among the first `rows` global rows.
    pub(crate) fn local_count(self, rows: usize, parity: usize) -> usize {
        let (b, pair) = (self.block_rows, 2 * self.block_rows);
        rows / pair * b + (rows % pair).saturating_sub(parity * b).min(b)
    }
    /// Global row of the `local`-th row owned by `parity`.
    #[cfg(test)]
    pub(crate) fn global_of(self, local: usize, parity: usize) -> usize {
        let b = self.block_rows;
        local / b * 2 * b + parity * b + local % b
    }
    /// Local index of a global row on its owner.
    #[cfg(test)]
    pub(crate) fn local_of(self, global: usize) -> usize {
        let b = self.block_rows;
        global / (2 * b) * b + global % b
    }
}

/// The synchronisation state of a peer shard (host-side bookkeeping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShardState {
    shards: Shards,
    parity: usize,
    /// Local rows that match the owner's history.
    synced: usize,
}
impl ShardState {
    /// The owner's history shrank to `rows` (verification rollback).
    fn truncate(&mut self, rows: usize) {
        self.synced = self.synced.min(self.shards.local_count(rows, self.parity));
    }
    /// Local rows to copy for a history of `rows` global rows.
    fn pending(&self, rows: usize) -> (usize, usize) {
        let need = self.shards.local_count(rows, self.parity);
        (self.synced.min(need), need)
    }
}

/// The persistent compact copy of the peer's blocks of one key history. It
/// belongs to the session (like the history) and is not released under
/// memory pressure; a failed allocation drops it and backs off.
pub(super) struct Shard {
    buf: GpuBuffer,
    bytes: usize,
    state: ShardState,
}
impl Drop for Shard {
    fn drop(&mut self) {
        SHARD_BYTES.fetch_sub(self.bytes as u64, Relaxed);
    }
}

/// Per key history (`Rows`): the peer shard and the allocation back-off.
#[derive(Default)]
pub(super) struct CpRows {
    shard: Option<Shard>,
    backoff: u32,
}
impl CpRows {
    pub(super) fn truncate(&mut self, rows: usize) {
        if let Some(shard) = &mut self.shard {
            shard.state.truncate(rows);
        }
    }
    pub(super) fn mark_synced(&mut self, local_rows: usize) {
        if let Some(shard) = &mut self.shard {
            shard.state.synced = local_rows;
        }
    }
}

/// One owner/peer link per owner GPU: event pair, the peer's staging and
/// index workspace, and the owner's candidate buffer (written by the peer).
pub(crate) struct Link(NonNull<c_void>);
// Only the inference worker submits through a link; a checked-out link is
// outside the pool.
unsafe impl Send for Link {}
impl Link {
    fn open(owner: i32, peer: i32) -> Result<Option<Self>> {
        let mut raw = ptr::null_mut();
        let rc = unsafe { ds4_cp_index_new(owner, peer, &mut raw) };
        if rc == UNAVAILABLE {
            return Ok(None);
        }
        cuda_ok(rc, "opening the context-parallel index link")?;
        Ok(NonNull::new(raw).map(Self))
    }
    fn sizes(&self) -> (usize, usize) {
        let (mut peer, mut owner) = (0, 0);
        unsafe { ds4_cp_index_bytes(self.0.as_ptr(), &mut peer, &mut owner) };
        (peer, owner)
    }
    /// Bytes on the peer GPU: the link lives in the peer's pool, so this is
    /// what that device's reclaim gains (the small owner buffer goes too).
    pub(crate) fn peer_bytes(&self) -> usize {
        self.sizes().0
    }
    fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}
impl Drop for Link {
    fn drop(&mut self) {
        let (peer, owner) = self.sizes();
        LINK_BYTES.fetch_sub((peer + owner) as u64, Relaxed);
        unsafe { ds4_cp_index_free(self.0.as_ptr()) };
    }
}

/// `native/attention_cp_index.cuh::CpRow`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RowDesc {
    q: *const f32,
    w: *const f32,
    keys: *const u8,
    shard: *const u8,
    picks: *mut i32,
    blocks: *mut i32,
    visible: i32,
    pad: i32,
}
/// `native/attention_cp_index.cuh::CpSync`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SyncDesc {
    src: *const u8,
    dst: *mut u8,
    from: i64,
    rows: i64,
}

/// One session's split selection, queued until the layer's exchange.
pub(super) struct Job {
    pub(super) span: usize,
    pub(super) source: usize,
    keys_handle: *const c_void,
    keys: *const u8,
    shard: *mut u8,
    sync: (usize, usize),
    picks: *mut i32,
    blocks: *mut i32,
    // Owner arena buffers, read by the peer: kept alive until the join.
    q: Dev,
    w: Dev,
    pos: usize,
    n: usize,
    max_len: usize,
}

/// The split selections of one layer (all sessions) and the link they use.
/// The link is taken from the peer's pool at the first job, before any shard
/// growth can reserve memory on the peer (which may reclaim pooled links).
pub(super) struct Batch {
    layer: usize,
    ratio: usize,
    owner: i32,
    peer: i32,
    /// The caller's span whose selection is being queued.
    span: usize,
    link: Option<Link>,
    jobs: Vec<Job>,
}

pub(super) struct Done {
    pub(super) span: usize,
    pub(super) source: usize,
    pub(super) synced: usize,
}

impl Batch {
    pub(super) fn new(layer: usize, ratio: usize) -> Self {
        Self {
            layer,
            ratio,
            owner: -1,
            peer: -1,
            span: 0,
            link: None,
            jobs: Vec::new(),
        }
    }
    pub(super) fn set_span(&mut self, span: usize) {
        self.span = span;
    }
    /// A span failed after its job was queued; its state is about to be reset.
    pub(super) fn discard_span(&mut self, span: usize) {
        self.jobs.retain(|j| j.span != span);
    }
    fn put_back(&mut self, rt: &Runtime) {
        if let Some(link) = self.link.take() {
            rt.index_pool(self.peer).lock().unwrap_or_else(|e| e.into_inner()).cp_index = Some(link);
        }
    }
}

/// One scan tile of one side: batch rows [row0, row0 + rows), padded to the
/// widest local history among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tile {
    pub row0: usize,
    pub rows: usize,
    pub width: usize,
}

/// Greedy row tiles with rows x width <= `cap` (a single row may exceed it).
pub(super) fn plan_side_tiles(widths: &[usize], cap: usize) -> Vec<Tile> {
    let mut tiles: Vec<Tile> = Vec::new();
    for (r, &w) in widths.iter().enumerate() {
        match tiles.last_mut() {
            Some(t) if (t.rows + 1) * t.width.max(w) <= cap => {
                t.rows += 1;
                t.width = t.width.max(w);
            }
            _ => tiles.push(Tile {
                row0: r,
                rows: 1,
                width: w,
            }),
        }
    }
    tiles
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Side {
    Owner,
    Peer,
}

/// The protocol's submission points (the native backend, or a test model).
pub(super) trait Backend {
    /// Grow the link buffers and open the link: the peer's stream waits for
    /// the owner's (keys appended, queries projected, descriptors uploaded).
    /// `false`: unavailable, nothing was submitted.
    fn begin(&mut self) -> Result<bool>;
    /// Peer stream: copy the shard rows it has not seen from the owner (all
    /// sessions, one launch).
    fn sync_shards(&mut self) -> Result<()>;
    /// Stage the rows' queries, weights, key pointers and limits (the peer
    /// reads them from owner memory).
    fn stage(&mut self, side: Side) -> Result<()>;
    /// Score one row tile and keep its best keys in the candidate buffer (the
    /// peer pushes into owner memory).
    fn tile(&mut self, side: Side, tile: &Tile) -> Result<()>;
    /// The owner's stream waits for every peer operation since `begin`.
    fn end(&mut self) -> Result<()>;
    /// Owner stream: merge the candidates into every session's picks (and
    /// blocks).
    fn merge(&mut self) -> Result<()>;
}

/// Run one layer's exchange. Peer work is enqueued first so it overlaps the
/// owner's tiles. Any failure after `begin` still joins the peer before
/// returning, so no peer read of an owner buffer outlives the call.
pub(super) fn run<B: Backend>(b: &mut B, peer: &[Tile], owner: &[Tile]) -> Result<bool> {
    if !b.begin()? {
        return Ok(false);
    }
    let body = submit(b, peer, owner);
    let joined = b.end();
    body?;
    joined?;
    b.merge()?;
    Ok(true)
}
fn submit<B: Backend>(b: &mut B, peer: &[Tile], owner: &[Tile]) -> Result<()> {
    b.sync_shards()?;
    b.stage(Side::Peer)?;
    for tile in peer {
        b.tile(Side::Peer, tile)?;
    }
    b.stage(Side::Owner)?;
    for tile in owner {
        b.tile(Side::Owner, tile)?;
    }
    Ok(())
}

struct Native<'a> {
    link: &'a Link,
    shards: Shards,
    owner_parity: usize,
    peer_parity: usize,
    owner_staging: *mut u8,
    owner_work: *mut u8,
    peer_work: usize,
    rows: *const c_void,
    syncs: *const c_void,
    sync_count: usize,
    sync_max: usize,
    count: usize,
    with_blocks: bool,
}

impl Backend for Native<'_> {
    fn begin(&mut self) -> Result<bool> {
        let rc = unsafe {
            ds4_cp_index_begin(self.link.raw(), self.peer_work, self.count as i32, self.with_blocks.into())
        };
        if rc == UNAVAILABLE {
            return Ok(false);
        }
        cuda_ok(rc, "opening a context-parallel index exchange")?;
        Ok(true)
    }
    fn sync_shards(&mut self) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_cp_index_sync(
                    self.link.raw(),
                    self.syncs,
                    self.sync_count as i32,
                    self.sync_max as i64,
                    self.shards.block_rows as i32,
                    self.peer_parity as i32,
                )
            },
            "syncing peer index shards",
        )
    }
    fn stage(&mut self, side: Side) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_cp_index_stage(
                    self.link.raw(),
                    (side == Side::Peer).into(),
                    self.owner_staging,
                    self.rows,
                    self.count as i32,
                )
            },
            "staging context-parallel index rows",
        )
    }
    fn tile(&mut self, side: Side, tile: &Tile) -> Result<()> {
        let parity = if side == Side::Peer { self.peer_parity } else { self.owner_parity };
        cuda_ok(
            unsafe {
                ds4_cp_index_tile(
                    self.link.raw(),
                    (side == Side::Peer).into(),
                    self.owner_work,
                    self.owner_staging,
                    self.count as i32,
                    tile.row0 as i32,
                    tile.rows as i32,
                    tile.width as i32,
                    self.shards.block_rows as i32,
                    parity as i32,
                    self.with_blocks.into(),
                )
            },
            "scoring a context-parallel index tile",
        )
    }
    fn end(&mut self) -> Result<()> {
        cuda_ok(unsafe { ds4_cp_index_end(self.link.raw()) }, "joining the context-parallel index exchange")
    }
    fn merge(&mut self) -> Result<()> {
        cuda_ok(
            unsafe { ds4_cp_index_merge(self.link.raw(), self.rows, self.count as i32, self.with_blocks.into()) },
            "merging context-parallel index candidates",
        )
    }
}

fn scan_bytes(width: usize, rows: usize, blocks: bool) -> Result<usize> {
    let mut bytes = 0;
    cuda_ok(
        unsafe { ds4_attn_scan_bytes(width as i32, rows as i32, 2, blocks.into(), &mut bytes) },
        "sizing a context-parallel index tile",
    )?;
    Ok(bytes)
}

/// The decode selections that split: unfiltered scans (layers up to 20) of
/// long histories on a two-GPU runtime.
pub(super) fn eligible(rt: &Runtime, layer: usize, max_len: usize) -> bool {
    enabled() && !rt.target_prefill && layer <= CANDIDATE_LAYER && max_len >= min_rows() && rt.devices[0] != rt.devices[1]
}

/// Queue one session's split selection into `batch`. On `Err((q, w))` the
/// split is not available for it (mode, back-off, link or shard memory) and
/// the caller runs the unsharded scan with the returned projections.
#[allow(clippy::too_many_arguments)]
pub(super) fn queue(
    rt: &mut Runtime,
    batch: &mut Batch,
    keys: &mut Rows,
    source: usize,
    pos: usize,
    n: usize,
    max_len: usize,
    q: Dev,
    w: Dev,
    picks: *mut i32,
    blocks: *mut i32,
    score_mode: i32,
) -> Result<std::result::Result<(), (Dev, Dev)>> {
    if !mode_supported(score_mode) {
        UNSUPPORTED.fetch_add(1, Relaxed);
        return Ok(Err((q, w)));
    }
    if keys.cp.backoff > 0 {
        keys.cp.backoff -= 1;
        BACKOFF_SKIPS.fetch_add(1, Relaxed);
        return Ok(Err((q, w)));
    }
    let owner = rt.device;
    let peer = rt.peer_device();
    if batch.owner < 0 {
        batch.owner = owner;
        batch.peer = peer;
    }
    if batch.owner != owner || (batch.layer == CANDIDATE_LAYER) != !blocks.is_null() {
        return Ok(Err((q, w)));
    }
    // Take the link first: growing a shard reserves memory on the peer and
    // may reclaim a pooled link.
    if batch.link.is_none() {
        let cached = rt.index_pool(peer).lock().unwrap_or_else(|e| e.into_inner()).cp_index.take();
        batch.link = match cached {
            Some(link) => Some(link),
            None => Link::open(owner, peer)?,
        };
        if batch.link.is_none() {
            UNAVAILABLE_RUNS.fetch_add(1, Relaxed);
            return Ok(Err((q, w)));
        }
    }
    let peer_parity = usize::from(owner == rt.devices[0]);
    let shards = Shards::for_ratio(block_tokens(), batch.ratio);
    let handle: *mut c_void = keys.on(owner, Some(&mut rt.moe_cache))?;
    ensure!(
        keys.len() >= max_len * INDEX_BYTES,
        "short index key history for a context-parallel scan"
    );
    let keys_data = unsafe { super::ds4_attn_data(handle) } as *const u8;
    match shard_ready(rt, keys, peer, shards, peer_parity, max_len) {
        Ok(()) => {}
        Err(error) if request_local(&error) => {
            ALLOC_FAILURES.fetch_add(1, Relaxed);
            keys.cp.shard = None;
            keys.cp.backoff = backoff_calls();
            return Ok(Err((q, w)));
        }
        Err(error) => return Err(error),
    }
    restore_device(owner)?;
    let shard = keys.cp.shard.as_ref().unwrap();
    batch.jobs.push(Job {
        span: batch.span,
        source,
        keys_handle: handle,
        keys: keys_data,
        shard: shard.buf.data(),
        sync: shard.state.pending(max_len),
        picks,
        blocks,
        q,
        w,
        pos,
        n,
        max_len,
    });
    Ok(Ok(()))
}

/// Make sure the peer shard exists with room for `rows` global rows. The
/// first allocation and every growth take 1.5x the need (capped at the
/// session's planned limit), so the next peer block does not reallocate.
fn shard_ready(rt: &mut Runtime, keys: &mut Rows, peer: i32, shards: Shards, parity: usize, rows: usize) -> Result<()> {
    if keys
        .cp
        .shard
        .as_ref()
        .is_some_and(|s| s.buf.device != peer || s.state.shards != shards || s.state.parity != parity)
    {
        keys.cp.shard = None;
    }
    if keys.cp.shard.is_none() {
        keys.cp.shard = Some(Shard {
            buf: GpuBuffer::new(peer)?,
            bytes: 0,
            state: ShardState {
                shards,
                parity,
                synced: 0,
            },
        });
    }
    let limit = (keys.max_bytes > 0).then(|| shards.local_count(keys.max_bytes / INDEX_BYTES, parity));
    let shard = keys.cp.shard.as_mut().unwrap();
    let need = shards.local_count(rows, parity);
    if shard.bytes >= need * INDEX_BYTES {
        return Ok(());
    }
    let target = shard_capacity(need, shard.bytes / INDEX_BYTES, limit);
    let preserve = shard.state.synced.min(need) * INDEX_BYTES;
    let result = shard
        .buf
        .prepare(&mut rt.moe_cache, target * INDEX_BYTES, preserve, "growing the peer index shard");
    restore_device(rt.device)?;
    result?;
    SHARD_BYTES.fetch_add((target * INDEX_BYTES - shard.bytes) as u64, Relaxed);
    shard.bytes = target * INDEX_BYTES;
    Ok(())
}
fn shard_capacity(need: usize, current: usize, limit: Option<usize>) -> usize {
    let rows = need.max(current * 3 / 2).max(need * 3 / 2);
    limit.map_or(rows, |l| rows.min(l.max(need)))
}

/// Run the queued selections of one layer in one exchange. Returns the
/// shards that are now in sync. When the link is unavailable every job runs
/// the unsharded scan instead (the link goes back to the pool either way;
/// after a CUDA error it is dropped, which drains both GPUs).
pub(super) fn run_layer(rt: &mut Runtime, batch: &mut Batch) -> Result<Vec<Done>> {
    if batch.jobs.is_empty() {
        batch.put_back(rt);
        return Ok(Vec::new());
    }
    let result = exchange(rt, batch);
    restore_device(batch.owner)?;
    match result {
        Ok(true) => {
            batch.put_back(rt);
            let done = batch
                .jobs
                .drain(..)
                .map(|j| Done {
                    span: j.span,
                    source: j.source,
                    synced: j.sync.1,
                })
                .collect();
            Ok(done)
        }
        Ok(false) => {
            UNAVAILABLE_RUNS.fetch_add(1, Relaxed);
            batch.put_back(rt);
            for job in batch.jobs.drain(..) {
                device_select(
                    rt,
                    batch.layer,
                    job.pos,
                    job.n,
                    batch.ratio,
                    job.max_len,
                    job.keys_handle,
                    &job.q,
                    &job.w,
                    job.blocks,
                    job.picks,
                    0,
                )?;
            }
            Ok(Vec::new())
        }
        Err(error) => {
            batch.link = None;
            batch.jobs.clear();
            Err(error)
        }
    }
}

fn exchange(rt: &mut Runtime, batch: &mut Batch) -> Result<bool> {
    let owner = batch.owner;
    let owner_parity = usize::from(owner == rt.devices[1]);
    let peer_parity = 1 - owner_parity;
    let shards = Shards::for_ratio(block_tokens(), batch.ratio);
    let with_blocks = batch.layer == CANDIDATE_LAYER;
    let mut rows = Vec::new();
    let mut syncs = Vec::new();
    let mut sync_max = 0;
    for job in &batch.jobs {
        for t in 0..job.n {
            rows.push(RowDesc {
                q: unsafe { job.q.as_ptr().add(t * super::INDEX_HEADS * super::INDEX_DIM) },
                w: unsafe { job.w.as_ptr().add(t * super::INDEX_HEADS) },
                keys: job.keys,
                shard: job.shard,
                picks: unsafe { job.picks.add(t * super::TOP) },
                blocks: if with_blocks {
                    unsafe { job.blocks.add(t * super::TOP_BLOCKS) }
                } else {
                    ptr::null_mut()
                },
                visible: ((job.pos + t + 1) / batch.ratio) as i32,
                pad: 0,
            });
        }
        let (from, to) = job.sync;
        if to > from {
            if from == 0 {
                REBUILDS.fetch_add(1, Relaxed);
                REBUILD_BYTES.fetch_add((to * INDEX_BYTES) as u64, Relaxed);
            } else {
                DELTA_BYTES.fetch_add(((to - from) * INDEX_BYTES) as u64, Relaxed);
            }
            sync_max = sync_max.max(to - from);
            syncs.push(SyncDesc {
                src: job.keys,
                dst: job.shard,
                from: from as i64,
                rows: (to - from) as i64,
            });
        }
    }
    let count = rows.len();
    let widths = |parity| -> Vec<usize> {
        rows.iter().map(|r| shards.local_count(r.visible as usize, parity)).collect()
    };
    let peer_tiles = plan_side_tiles(&widths(peer_parity), TILE_KEYS);
    let owner_tiles = plan_side_tiles(&widths(owner_parity), TILE_KEYS);
    let workspace = |tiles: &[Tile]| -> Result<usize> {
        tiles.iter().try_fold(0, |m, t| Ok(m.max(scan_bytes(t.width, t.rows, with_blocks)?)))
    };
    let (peer_bytes, owner_bytes) = (workspace(&peer_tiles)?, workspace(&owner_tiles)?);
    let link = batch.link.as_ref().expect("queued jobs hold a link");
    let (mut peer_growth, mut owner_growth) = (0, 0);
    unsafe {
        ds4_cp_index_growth(
            link.raw(),
            peer_bytes,
            count as i32,
            with_blocks.into(),
            &mut peer_growth,
            &mut owner_growth,
        )
    };
    let reserved = (|| {
        if peer_growth > 0 {
            rt.moe_cache.reserve(batch.peer, peer_growth)?;
        }
        if owner_growth > 0 {
            rt.moe_cache.reserve(owner, owner_growth)?;
        }
        Ok::<_, anyhow::Error>(())
    })();
    restore_device(owner)?;
    reserved?;
    // Descriptors (rows, then syncs) travel through the f32 upload path.
    let mut bytes: Vec<u8> = Vec::with_capacity(count * size_of::<RowDesc>() + syncs.len() * size_of::<SyncDesc>());
    bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), count * size_of::<RowDesc>())
    });
    bytes.extend_from_slice(unsafe {
        std::slice::from_raw_parts(syncs.as_ptr().cast::<u8>(), syncs.len() * size_of::<SyncDesc>())
    });
    let words: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    let desc = rt.to_device(&words)?;
    let stage = unsafe { ds4_cp_index_stage_bytes(count as i32) };
    let mut work = rt.buffer((stage + owner_bytes).div_ceil(4).max(1))?;
    let staging = work.as_mut_ptr().cast::<u8>();
    let (before_peer, before_owner) = link.sizes();
    let mut backend = Native {
        link,
        shards,
        owner_parity,
        peer_parity,
        owner_staging: staging,
        owner_work: unsafe { staging.add(stage) },
        peer_work: peer_bytes,
        rows: desc.as_ptr().cast(),
        syncs: unsafe { desc.as_ptr().cast::<u8>().add(count * size_of::<RowDesc>()) }.cast(),
        sync_count: syncs.len(),
        sync_max,
        count,
        with_blocks,
    };
    let result = run(&mut backend, &peer_tiles, &owner_tiles);
    let (after_peer, after_owner) = link.sizes();
    LINK_BYTES.fetch_add(((after_peer + after_owner) - (before_peer + before_owner)) as u64, Relaxed);
    if matches!(result, Ok(true)) {
        EXCHANGES.fetch_add(1, Relaxed);
        JOBS.fetch_add(batch.jobs.len() as u64, Relaxed);
        ROWS.fetch_add(count as u64, Relaxed);
        PEER_TILES.fetch_add(peer_tiles.len() as u64, Relaxed);
        OWNER_TILES.fetch_add(owner_tiles.len() as u64, Relaxed);
        log_once(owner, batch.peer);
    }
    // `desc`, `work` and the jobs' q/w drop after the join (or the drain of
    // an error path) has been enqueued on the owner stream.
    result
}

fn restore_device(dev: i32) -> Result<()> {
    cuda_ok(unsafe { cudaSetDevice(dev) }, "restoring the owner GPU after a peer index call")
}

fn log_once(owner: i32, peer: i32) {
    static LOGGED: std::sync::Once = std::sync::Once::new();
    LOGGED.call_once(|| {
        eprintln!(
            "context-parallel decode index active (owner {owner}, peer {peer}, block {} tokens, min {} rows)",
            block_tokens(),
            min_rows()
        )
    });
}

#[cfg(test)]
#[path = "attention_cp_index_tests.rs"]
mod tests;
