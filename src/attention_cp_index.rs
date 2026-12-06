//! Context-parallel decode indexer, stage 1 (`DS4_CP_INDEX=1`, default off).
//!
//! The index keys of a compressed source are split into alternating blocks of
//! `DS4_CP_INDEX_BLOCK` token positions (default 8192, i.e. 8192 / ratio
//! rows): the first GPU of the pair owns the even blocks, the second the odd
//! ones. In stage 1 the layer owner still keeps (and appends) the full key
//! history; the other GPU holds a persistent compact shard of its blocks,
//! brought up to date by copying only rows it has not seen. Each side scores
//! its own blocks with the unchanged scorers, keeps its best 512 rank keys per
//! row (and its best 2048 candidate blocks at layer 20), and the owner selects
//! the global winners from the union. Rank keys are unique and encode the
//! engine's tie rule, so the selection equals the unsharded one bit for bit;
//! attention, the window and the KV values are untouched.
//! See `docs/context-parallel-attention-2026-12-05.md`.
use super::{cuda_ok, GpuBuffer, Rows, INDEX_BYTES, INDEX_DIM, INDEX_HEADS};
use crate::runtime::{Dev, Runtime};
use anyhow::{ensure, Result};
use std::{
    ffi::c_void,
    ptr::{self, NonNull},
    sync::OnceLock,
};

const UNAVAILABLE: i32 = -1099;

unsafe extern "C" {
    fn cudaSetDevice(dev: i32) -> i32;
    fn ds4_attn_scan_bytes(width: i32, rows: i32, score_mode: i32, out_blocks: i32, bytes: *mut usize) -> i32;
    fn ds4_cp_index_new(owner: i32, peer: i32, out: *mut *mut c_void) -> i32;
    fn ds4_cp_index_bytes(link: *const c_void) -> usize;
    fn ds4_cp_index_local_rows(rows: usize, block_rows: i32, parity: i32) -> usize;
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
        shard: *mut u8,
        owner_keys: *const c_void,
        from: usize,
        to: usize,
        block_rows: i32,
        parity: i32,
    ) -> i32;
    fn ds4_cp_index_owner_tile(
        link: *mut c_void,
        work: *mut u8,
        keys: *const c_void,
        queries: *const f32,
        weights: *const f32,
        global_width: i32,
        pos: i32,
        ratio: i32,
        rows: i32,
        block_rows: i32,
        parity: i32,
        total_rows: i32,
        row0: i32,
        with_blocks: i32,
        score_mode: i32,
    ) -> i32;
    fn ds4_cp_index_peer_tile(
        link: *mut c_void,
        shard: *const u8,
        queries: *const f32,
        weights: *const f32,
        global_width: i32,
        pos: i32,
        ratio: i32,
        rows: i32,
        block_rows: i32,
        parity: i32,
        total_rows: i32,
        row0: i32,
        with_blocks: i32,
        score_mode: i32,
    ) -> i32;
    fn ds4_cp_index_end(link: *mut c_void) -> i32;
    fn ds4_cp_index_merge(link: *mut c_void, rows: i32, picks: *mut i32, blocks: *mut i32) -> i32;
    fn ds4_cp_index_free(link: *mut c_void);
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
        let v = std::env::var("DS4_CP_INDEX_BLOCK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192);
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
/// (default 65536). Shorter scans stay on the owner: the exchange is a fixed
/// cost and the peer half would be a handful of blocks.
pub(crate) fn min_rows() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("DS4_CP_INDEX_MIN_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(65536)
            .max(2 * TOP_BLOCK_ROWS)
    })
}
/// Every side must hold at least one full candidate budget of eight-row blocks
/// before the split is worthwhile (2048 blocks x 8 rows).
const TOP_BLOCK_ROWS: usize = super::TOP_BLOCKS * super::BLOCK;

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
    #[cfg(test)]
    /// Device slot (0 or 1) owning a global row.
    pub(crate) fn owner_of(self, row: usize) -> usize {
        row / self.block_rows % 2
    }
    /// Rows of `parity` among the first `rows` global rows.
    pub(crate) fn local_count(self, rows: usize, parity: usize) -> usize {
        let (b, pair) = (self.block_rows, 2 * self.block_rows);
        rows / pair * b + (rows % pair).saturating_sub(parity * b).min(b)
    }
    #[cfg(test)]
    /// Global row of the `local`-th row owned by `parity`.
    pub(crate) fn global_of(self, local: usize, parity: usize) -> usize {
        let b = self.block_rows;
        local / b * 2 * b + parity * b + local % b
    }
    #[cfg(test)]
    /// Local index of a global row on its owner.
    pub(crate) fn local_of(self, global: usize) -> usize {
        let b = self.block_rows;
        global / (2 * b) * b + global % b
    }
    #[cfg(test)]
    /// Contiguous copies that bring a shard from `from` to `to` local rows:
    /// (first local row, first global row, rows), never crossing a block.
    pub(crate) fn segments(self, parity: usize, from: usize, to: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        let mut local = from;
        while local < to {
            let end = ((local / self.block_rows + 1) * self.block_rows).min(to);
            out.push((local, self.global_of(local, parity), end - local));
            local = end;
        }
        out
    }
}

#[cfg(test)]
/// The rank key of `attention_index.cuh::index_order`: score bits in
/// `f32::total_cmp` order, then the inverted position (earlier wins ties).
/// Zero is reserved for masked positions.
pub(crate) fn order_key(score: f32, id: usize) -> u64 {
    let mut bits = score.to_bits();
    bits ^= if bits >> 31 != 0 { 0xffff_ffff } else { 0x8000_0000 };
    (u64::from(bits) << 32) | u64::from(!(id as u32))
}

#[cfg(test)]
/// A side's candidates: its best `keep` keys, masked slots (0) after them.
pub(crate) fn local_best(keys: &[u64], keep: usize) -> Vec<u64> {
    let mut v = keys.to_vec();
    v.sort_unstable_by(|a, b| b.cmp(a));
    v.resize(keep, 0);
    v.truncate(keep);
    v
}

#[cfg(test)]
/// The owner's merge: the best `keep` of both candidate lists.
pub(crate) fn merge_best(a: &[u64], b: &[u64], keep: usize) -> Vec<u64> {
    let mut v = [a, b].concat();
    v.sort_unstable_by(|x, y| y.cmp(x));
    v.truncate(keep);
    v
}

#[cfg(test)]
/// `chronological_ids`: positions in ascending order, -1 for masked slots.
pub(crate) fn chronological(keys: &[u64]) -> Vec<i32> {
    let mut ids: Vec<u32> = keys
        .iter()
        .map(|&k| if k == 0 { u32::MAX } else { !(k as u32) })
        .collect();
    ids.sort_unstable();
    ids.into_iter().map(|v| v as i32).collect()
}

/// The persistent compact copy of the peer's blocks of one key history.
pub(super) struct Shard {
    buf: GpuBuffer,
    shards: Shards,
    parity: usize,
    /// Local rows that match the owner's history.
    synced: usize,
}

impl Shard {
    /// The owner's history shrank to `rows` (verification rollback).
    pub(super) fn truncate(&mut self, rows: usize) {
        self.synced = self.synced.min(self.shards.local_count(rows, self.parity));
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
    pub(crate) fn bytes(&self) -> usize {
        unsafe { ds4_cp_index_bytes(self.0.as_ptr()) }
    }
    fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}
impl Drop for Link {
    fn drop(&mut self) {
        unsafe { ds4_cp_index_free(self.0.as_ptr()) };
    }
}

/// One scan tile: rows [t, t + rows) of the call, `width` global key rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tile {
    pub t: usize,
    pub rows: usize,
    pub width: usize,
}

/// The unsharded decode tiling of `device_select` (rows per tile bounded by
/// 2M scored keys).
pub(super) fn plan_tiles(pos: usize, n: usize, ratio: usize, max_len: usize) -> Vec<Tile> {
    let mut tiles = Vec::new();
    let mut t = 0;
    while t < n {
        let rows = (2_097_152 / max_len).max(1).min(n - t);
        tiles.push(Tile {
            t,
            rows,
            width: (pos + t + rows) / ratio,
        });
        t += rows;
    }
    tiles
}

/// The protocol's submission points (the native backend, or a test model).
pub(super) trait Backend {
    /// Grow the link buffers and open the link: the peer's stream waits for
    /// the owner's (keys appended, queries projected). `false`: unavailable,
    /// nothing was submitted.
    fn begin(&mut self) -> Result<bool>;
    /// Peer stream: copy the shard rows it has not seen from the owner.
    fn sync_shard(&mut self) -> Result<()>;
    /// Peer stream: stage the tile's queries, score the shard, push its best
    /// keys into the owner's candidate buffer.
    fn peer_tile(&mut self, tile: &Tile) -> Result<()>;
    /// Owner stream: score the owner's blocks, keep its best keys.
    fn owner_tile(&mut self, tile: &Tile) -> Result<()>;
    /// The owner's stream waits for every peer operation since `begin`.
    fn end(&mut self) -> Result<()>;
    /// Owner stream: merge the candidates into picks (and blocks).
    fn merge(&mut self) -> Result<()>;
}

/// Run one context-parallel selection. Peer work is enqueued first so it
/// overlaps the owner's tiles. Any failure after `begin` still joins the peer
/// before returning, so no peer read of an owner buffer outlives the call.
pub(super) fn run<B: Backend>(b: &mut B, tiles: &[Tile]) -> Result<bool> {
    if !b.begin()? {
        return Ok(false);
    }
    let body = submit(b, tiles);
    let joined = b.end();
    body?;
    joined?;
    b.merge()?;
    Ok(true)
}
fn submit<B: Backend>(b: &mut B, tiles: &[Tile]) -> Result<()> {
    b.sync_shard()?;
    for tile in tiles {
        b.peer_tile(tile)?;
    }
    for tile in tiles {
        b.owner_tile(tile)?;
    }
    Ok(())
}

struct Native<'a> {
    link: &'a Link,
    shards: Shards,
    owner_parity: usize,
    peer_parity: usize,
    owner_work: *mut u8,
    peer_work: usize,
    keys: *const c_void,
    shard: *mut u8,
    sync: (usize, usize),
    q: *const f32,
    w: *const f32,
    pos: usize,
    ratio: usize,
    total_rows: usize,
    score_mode: i32,
    picks: *mut i32,
    blocks: *mut i32,
}

impl Native<'_> {
    fn with_blocks(&self) -> i32 {
        i32::from(!self.blocks.is_null())
    }
}

impl Backend for Native<'_> {
    fn begin(&mut self) -> Result<bool> {
        let rc = unsafe {
            ds4_cp_index_begin(self.link.raw(), self.peer_work, self.total_rows as i32, self.with_blocks())
        };
        if rc == UNAVAILABLE {
            return Ok(false);
        }
        cuda_ok(rc, "opening a context-parallel index scan")?;
        Ok(true)
    }
    fn sync_shard(&mut self) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_cp_index_sync(
                    self.link.raw(),
                    self.shard,
                    self.keys,
                    self.sync.0,
                    self.sync.1,
                    self.shards.block_rows as i32,
                    self.peer_parity as i32,
                )
            },
            "syncing the peer index shard",
        )
    }
    fn peer_tile(&mut self, tile: &Tile) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_cp_index_peer_tile(
                    self.link.raw(),
                    self.shard,
                    self.q.add(tile.t * INDEX_HEADS * INDEX_DIM),
                    self.w.add(tile.t * INDEX_HEADS),
                    tile.width as i32,
                    (self.pos + tile.t) as i32,
                    self.ratio as i32,
                    tile.rows as i32,
                    self.shards.block_rows as i32,
                    self.peer_parity as i32,
                    self.total_rows as i32,
                    tile.t as i32,
                    self.with_blocks(),
                    self.score_mode,
                )
            },
            "scoring the peer index shard",
        )
    }
    fn owner_tile(&mut self, tile: &Tile) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_cp_index_owner_tile(
                    self.link.raw(),
                    self.owner_work,
                    self.keys,
                    self.q.add(tile.t * INDEX_HEADS * INDEX_DIM),
                    self.w.add(tile.t * INDEX_HEADS),
                    tile.width as i32,
                    (self.pos + tile.t) as i32,
                    self.ratio as i32,
                    tile.rows as i32,
                    self.shards.block_rows as i32,
                    self.owner_parity as i32,
                    self.total_rows as i32,
                    tile.t as i32,
                    self.with_blocks(),
                    self.score_mode,
                )
            },
            "scoring the owner's index blocks",
        )
    }
    fn end(&mut self) -> Result<()> {
        cuda_ok(unsafe { ds4_cp_index_end(self.link.raw()) }, "joining the context-parallel index scan")
    }
    fn merge(&mut self) -> Result<()> {
        cuda_ok(
            unsafe { ds4_cp_index_merge(self.link.raw(), self.total_rows as i32, self.picks, self.blocks) },
            "merging context-parallel index candidates",
        )
    }
}

fn scan_bytes(width: usize, rows: usize, mode: i32, blocks: bool) -> Result<usize> {
    let mut bytes = 0;
    cuda_ok(
        unsafe { ds4_attn_scan_bytes(width as i32, rows as i32, mode, blocks.into(), &mut bytes) },
        "sizing a context-parallel index tile",
    )?;
    Ok(bytes)
}

/// The decode selections this stage splits: unfiltered scans (layers up to
/// 20) of long histories on a two-GPU runtime.
pub(super) fn eligible(rt: &Runtime, layer: usize, max_len: usize) -> bool {
    enabled()
        && !rt.target_prefill
        && layer <= super::CANDIDATE_LAYER
        && max_len >= min_rows()
        && rt.devices[0] != rt.devices[1]
}

/// Select the top-512 rows (and the layer-20 candidate blocks) of the owner's
/// key history `keys` with both GPUs. `Ok(false)`: the peer path is
/// unavailable (link or memory); nothing was submitted and the caller runs
/// the unsharded scan.
#[allow(clippy::too_many_arguments)]
pub(super) fn select(
    rt: &mut Runtime,
    keys: &mut Rows,
    pos: usize,
    n: usize,
    ratio: usize,
    max_len: usize,
    q: &Dev,
    w: &Dev,
    blocks: *mut i32,
    picks: *mut i32,
    score_mode: impl Fn(usize, usize) -> i32,
) -> Result<bool> {
    let owner = rt.device;
    let peer = rt.peer_device();
    let owner_parity = usize::from(owner == rt.devices[1]);
    let peer_parity = 1 - owner_parity;
    let shards = Shards::for_ratio(block_tokens(), ratio);
    let handle = keys.on(owner, Some(&mut rt.moe_cache))?;
    ensure!(
        keys.len() >= max_len * INDEX_BYTES,
        "short index key history for a context-parallel scan"
    );
    let with_blocks = !blocks.is_null();
    let tiles = plan_tiles(pos, n, ratio, max_len);
    let (mut owner_bytes, mut peer_bytes, mut mode) = (0, 0, None);
    for tile in &tiles {
        let m = score_mode(tile.width, tile.rows);
        ensure!(mode.is_none_or(|v| v == m), "mixed score modes in one context-parallel scan");
        mode = Some(m);
        owner_bytes = owner_bytes.max(scan_bytes(
            shards.local_count(tile.width, owner_parity),
            tile.rows,
            m,
            with_blocks,
        )?);
        peer_bytes = peer_bytes.max(scan_bytes(
            shards.local_count(tile.width, peer_parity),
            tile.rows,
            m,
            with_blocks,
        )?);
    }
    let Some(mode) = mode else { return Ok(true) };

    // The peer's persistent shard: grow geometrically, never past the
    // session's planned limit, and copy only rows it has not seen.
    let need = shards.local_count(max_len, peer_parity);
    debug_assert_eq!(
        need,
        unsafe { ds4_cp_index_local_rows(max_len, shards.block_rows as i32, peer_parity as i32) }
    );
    if keys
        .cp_shard
        .as_ref()
        .is_some_and(|s| s.buf.device != peer || s.shards != shards || s.parity != peer_parity)
    {
        keys.cp_shard = None;
    }
    if keys.cp_shard.is_none() {
        keys.cp_shard = Some(Shard {
            buf: GpuBuffer::new(peer)?,
            shards,
            parity: peer_parity,
            synced: 0,
        });
    }
    let limit = (keys.max_bytes > 0).then(|| shards.local_count(keys.max_bytes / INDEX_BYTES, peer_parity));
    let shard = keys.cp_shard.as_mut().unwrap();
    let capacity = unsafe { super::ds4_attn_capacity(shard.buf.ptr.as_ptr()) };
    let grown = if capacity < need * INDEX_BYTES {
        let rows = need.max(capacity / INDEX_BYTES * 3 / 2);
        let rows = limit.map_or(rows, |l| rows.min(l.max(need)));
        let preserve = shard.synced * INDEX_BYTES;
        let r = shard
            .buf
            .prepare(&mut rt.moe_cache, rows * INDEX_BYTES, preserve, "growing the peer index shard");
        restore_device(owner)?;
        r.map(|_| true)
    } else {
        Ok(false)
    };
    if let Err(error) = grown {
        if super::request_local(&error) {
            keys.cp_shard = None;
            return Ok(false);
        }
        return Err(error);
    }
    let shard_ptr = shard.buf.data::<u8>();
    let from = shard.synced;

    // The link lives in the peer's pool: most of its memory (staging and
    // workspace) is on the peer, so that device's reclaim can release it.
    let pool = rt.index_pool(peer);
    let cached = pool.lock().unwrap_or_else(|e| e.into_inner()).cp_index.take();
    let link = match cached {
        Some(link) => link,
        None => match Link::open(owner, peer)? {
            Some(link) => link,
            None => return Ok(false),
        },
    };
    let (mut peer_growth, mut owner_growth) = (0, 0);
    unsafe {
        ds4_cp_index_growth(
            link.raw(),
            peer_bytes,
            n as i32,
            i32::from(with_blocks),
            &mut peer_growth,
            &mut owner_growth,
        )
    };
    let reserved = (|| {
        if peer_growth > 0 {
            rt.moe_cache.reserve(peer, peer_growth)?;
        }
        if owner_growth > 0 {
            rt.moe_cache.reserve(owner, owner_growth)?;
        }
        Ok::<_, anyhow::Error>(())
    })();
    restore_device(owner)?;
    reserved?;
    let mut work = rt.buffer(owner_bytes.div_ceil(4).max(1))?;
    let mut backend = Native {
        link: &link,
        shards,
        owner_parity,
        peer_parity,
        owner_work: work.as_mut_ptr().cast(),
        peer_work: peer_bytes,
        keys: handle,
        shard: shard_ptr,
        sync: (from, need),
        q: q.as_ptr(),
        w: w.as_ptr(),
        pos,
        ratio,
        total_rows: n,
        score_mode: mode,
        picks,
        blocks,
    };
    let result = run(&mut backend, &tiles);
    restore_device(owner)?;
    match result {
        Ok(true) => {
            keys.cp_shard.as_mut().unwrap().synced = need;
            log_once(owner, peer);
            pool.lock().unwrap_or_else(|e| e.into_inner()).cp_index = Some(link);
            Ok(true)
        }
        // Unavailable at begin: no buffer was grown and nothing submitted.
        Ok(false) => Ok(false),
        // The peer was joined; the link may hold a failed event state.
        Err(error) => {
            keys.cp_shard = None;
            drop(link);
            Err(error)
        }
    }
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
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    #[test]
    fn block_ownership_partitions_every_history() {
        for block in [8, 24, 4096, 8192] {
            let s = Shards { block_rows: block };
            for rows in [0, 1, 7, block - 1, block, block + 1, 2 * block, 2 * block + 3, 5 * block + 11, 13 * block] {
                let mut seen = [Vec::new(), Vec::new()];
                for g in 0..rows {
                    let p = s.owner_of(g);
                    assert_eq!(s.local_of(g), seen[p].len(), "block {block} row {g}");
                    seen[p].push(g);
                }
                for p in 0..2 {
                    assert_eq!(s.local_count(rows, p), seen[p].len(), "block {block} rows {rows} parity {p}");
                    for (l, &g) in seen[p].iter().enumerate() {
                        assert_eq!(s.global_of(l, p), g);
                    }
                }
                assert_eq!(s.local_count(rows, 0) + s.local_count(rows, 1), rows);
                // Balanced within one block.
                assert!(s.local_count(rows, 0).abs_diff(s.local_count(rows, 1)) <= block);
            }
        }
    }

    #[test]
    fn shard_segments_cover_new_rows_without_crossing_blocks() {
        let s = Shards { block_rows: 16 };
        for p in 0..2 {
            for from in [0, 3, 16, 17, 40] {
                for to in [from, from + 1, from + 15, from + 33, 100] {
                    let segs = s.segments(p, from, to.max(from));
                    let mut next = from;
                    for &(local, global, len) in &segs {
                        assert_eq!(local, next);
                        assert!(len > 0 && local / 16 == (local + len - 1) / 16);
                        for i in 0..len {
                            assert_eq!(s.global_of(local + i, p), global + i);
                            assert_eq!(s.owner_of(global + i), p);
                        }
                        next += len;
                    }
                    assert_eq!(next, to.max(from));
                }
            }
        }
    }

    #[test]
    fn block_geometry_keeps_pairs_and_candidate_blocks_whole() {
        assert!(valid_block_tokens(8192) && valid_block_tokens(4096) && valid_block_tokens(16384));
        assert!(!valid_block_tokens(8200) && !valid_block_tokens(8) && !valid_block_tokens(8192 + 8));
        for ratio in [1, 2] {
            let s = Shards::for_ratio(8192, ratio);
            assert_eq!(s.block_rows % super::super::BLOCK, 0);
            // One shard block is 8192 token positions in every source.
            assert_eq!(s.block_rows * ratio, 8192);
        }
        assert!(min_rows() >= 2 * TOP_BLOCK_ROWS);
    }

    #[test]
    fn order_key_matches_total_cmp_then_earlier_position() {
        let scores = [f32::NEG_INFINITY, -3.5, -0.0, 0.0, 1e-30, 2.0, 2.0, f32::INFINITY, f32::NAN];
        for (i, &a) in scores.iter().enumerate() {
            for (j, &b) in scores.iter().enumerate() {
                for (ia, ib) in [(5usize, 9usize), (9, 5), (7, 7)] {
                    let want = a.total_cmp(&b).then(ib.cmp(&ia));
                    assert_eq!(order_key(a, ia).cmp(&order_key(b, ib)), want, "{i} {j} {ia} {ib}");
                }
            }
        }
        assert!(order_key(f32::NEG_INFINITY, 0) > 0);
    }

    /// The unsharded selection (`attention::best`) against two shards that
    /// each keep their best 512 and are merged by the owner.
    fn check_selection(scores: &[f32], visible: usize, shards: Shards, keep: usize) {
        let want: Vec<i32> = super::super::best(&scores[..visible], keep)
            .into_iter()
            .map(|v| v as i32)
            .collect();
        let mut sides = [Vec::new(), Vec::new()];
        for p in 0..2 {
            let keys: Vec<u64> = (0..shards.local_count(scores.len(), p))
                .map(|l| {
                    let g = shards.global_of(l, p);
                    if g < visible {
                        order_key(scores[g], g)
                    } else {
                        0
                    }
                })
                .collect();
            sides[p] = local_best(&keys, keep);
        }
        let merged = merge_best(&sides[0], &sides[1], keep);
        let got: Vec<i32> = chronological(&merged).into_iter().filter(|&v| v >= 0).collect();
        assert_eq!(got, want, "visible {visible} block {}", shards.block_rows);
    }

    #[test]
    fn candidate_merge_equals_unsharded_selection_with_ties() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for &(len, block, levels) in &[
            (5000usize, 64usize, 3u64),
            (5000, 64, 1_000_000),
            (3000, 512, 2),
            (2100, 1024, 1),
            (700, 128, 4),
        ] {
            let scores: Vec<f32> = (0..len)
                .map(|i| match rng(&mut seed) % 50 {
                    0 => f32::NEG_INFINITY,
                    1 => -0.0,
                    2 => 0.0,
                    _ => (rng(&mut seed) % levels) as f32 * if i % 3 == 0 { -1.0 } else { 0.5 },
                })
                .collect();
            for visible in [len, len - 1, len / 2 + 3, 600, 512, 100] {
                check_selection(&scores, visible.min(len), Shards { block_rows: block }, 512);
            }
        }
        // Every winner on one side: the other side contributes masked keys only.
        let scores: Vec<f32> = (0..4096).map(|i| if (i / 256) % 2 == 1 { 1.0 } else { 0.0 }).collect();
        check_selection(&scores, 4096, Shards { block_rows: 256 }, 512);
    }

    #[test]
    fn candidate_blocks_merge_equals_unsharded_block_ranking() {
        // Layer 20: block peaks with +inf for the block holding the causal
        // limit; each side ranks only its own eight-row blocks.
        let mut seed = 7u64;
        let len = 40_000;
        let scores: Vec<f32> = (0..len).map(|_| (rng(&mut seed) % 97) as f32).collect();
        for visible in [len, len - 5, 33_333] {
            let mut peaks: Vec<f32> = scores[..visible]
                .chunks(8)
                .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                .collect();
            *peaks.last_mut().unwrap() = f32::INFINITY;
            let want: Vec<i32> = super::super::best(&peaks, 2048).into_iter().map(|v| v as i32).collect();
            let shards = Shards { block_rows: 1024 };
            let mut sides = [Vec::new(), Vec::new()];
            for p in 0..2 {
                let local = shards.local_count(len, p);
                let keys: Vec<u64> = (0..local.div_ceil(8))
                    .map(|lb| {
                        let first = shards.global_of(lb * 8, p);
                        if first >= visible {
                            return 0;
                        }
                        let block = first / 8;
                        order_key(peaks[block], block)
                    })
                    .collect();
                sides[p] = local_best(&keys, 2048);
            }
            let got: Vec<i32> = chronological(&merge_best(&sides[0], &sides[1], 2048))
                .into_iter()
                .filter(|&v| v >= 0)
                .collect();
            assert_eq!(got, want, "visible {visible}");
        }
    }

    #[test]
    fn tiles_match_the_unsharded_decode_tiling() {
        let tiles = plan_tiles(404_151, 7, 1, 404_158);
        assert_eq!(tiles.iter().map(|t| t.rows).collect::<Vec<_>>(), [5, 2]);
        assert_eq!(tiles[1].t, 5);
        assert_eq!(tiles[1].width, 404_158);
        let tiles = plan_tiles(404_151, 7, 2, 202_079);
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0].width, 202_079);
    }

    // A two-stream model of the protocol: vector clocks per stream, events
    // as clock snapshots, and a hazard check on every buffer access.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Stream {
        Owner,
        Peer,
    }
    #[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
    enum Buf {
        Keys,
        Query,
        Shard,
        PeerWork,
        OwnerWork,
        Candidates,
        Picks,
    }
    #[derive(Default)]
    struct Model {
        clocks: [[u64; 2]; 2],
        ready: Option<[u64; 2]>,
        done: Option<[u64; 2]>,
        last_write: std::collections::HashMap<Buf, (usize, [u64; 2])>,
        reads: std::collections::HashMap<Buf, Vec<(usize, [u64; 2])>>,
        log: Vec<String>,
        fail_at: Option<&'static str>,
        opened: bool,
    }
    fn idx(s: Stream) -> usize {
        match s {
            Stream::Owner => 0,
            Stream::Peer => 1,
        }
    }
    impl Model {
        fn tick(&mut self, s: Stream) -> [u64; 2] {
            let i = idx(s);
            self.clocks[i][i] += 1;
            self.clocks[i]
        }
        fn ordered(before: (usize, [u64; 2]), after: [u64; 2]) -> bool {
            after[before.0] >= before.1[before.0]
        }
        fn access(&mut self, s: Stream, reads: &[Buf], writes: &[Buf], what: &str) {
            let now = self.tick(s);
            let i = idx(s);
            for b in reads {
                if let Some(&w) = self.last_write.get(b) {
                    assert!(Model::ordered(w, now), "{what}: read of {b:?} races its write");
                }
                self.reads.entry(*b).or_default().push((i, now));
            }
            for b in writes {
                if let Some(&w) = self.last_write.get(b) {
                    assert!(Model::ordered(w, now), "{what}: write of {b:?} races a write");
                }
                for &r in self.reads.get(b).into_iter().flatten() {
                    assert!(Model::ordered(r, now), "{what}: write of {b:?} races a read");
                }
                self.reads.remove(b);
                self.last_write.insert(*b, (i, now));
            }
            self.log.push(format!("{what}@{s:?}"));
        }
        fn wait(&mut self, s: Stream, e: [u64; 2]) {
            let c = &mut self.clocks[idx(s)];
            for k in 0..2 {
                c[k] = c[k].max(e[k]);
            }
        }
        fn fail(&self, what: &str) -> Result<()> {
            ensure!(self.fail_at != Some(what), "injected failure at {what}");
            Ok(())
        }
        /// The owner produced keys/queries before the call (append + projection).
        fn produce_inputs(&mut self) {
            self.access(Stream::Owner, &[], &[Buf::Keys, Buf::Query], "inputs");
        }
        /// The caller's next arena user: the query buffer is reused by the owner.
        fn reuse_query(&mut self) {
            self.access(Stream::Owner, &[], &[Buf::Query], "arena-reuse");
        }
    }
    impl Backend for Model {
        fn begin(&mut self) -> Result<bool> {
            self.fail("begin")?;
            self.tick(Stream::Owner);
            let e = self.clocks[0];
            self.ready = Some(e);
            self.wait(Stream::Peer, e);
            self.opened = true;
            Ok(true)
        }
        fn sync_shard(&mut self) -> Result<()> {
            self.access(Stream::Peer, &[Buf::Keys], &[Buf::Shard], "sync");
            self.fail("sync")
        }
        fn peer_tile(&mut self, _: &Tile) -> Result<()> {
            self.access(Stream::Peer, &[Buf::Query, Buf::Shard], &[Buf::PeerWork], "peer-score");
            self.access(Stream::Peer, &[Buf::PeerWork], &[Buf::Candidates], "peer-push");
            self.fail("peer")
        }
        fn owner_tile(&mut self, _: &Tile) -> Result<()> {
            self.access(Stream::Owner, &[Buf::Keys, Buf::Query], &[Buf::OwnerWork], "owner-score");
            // The owner writes its own half of the candidate rows; the peer's
            // half is a disjoint range, modelled as a read-free append.
            self.log.push("owner-push@Owner".into());
            self.fail("owner")
        }
        fn end(&mut self) -> Result<()> {
            assert!(self.opened, "end without begin");
            self.opened = false;
            self.tick(Stream::Peer);
            let e = self.clocks[1];
            self.done = Some(e);
            self.wait(Stream::Owner, e);
            Ok(())
        }
        fn merge(&mut self) -> Result<()> {
            self.access(Stream::Owner, &[Buf::Candidates, Buf::OwnerWork], &[Buf::Picks], "merge");
            Ok(())
        }
    }

    #[test]
    fn protocol_orders_peer_reads_and_candidate_writes() {
        let tiles = plan_tiles(404_151, 7, 1, 404_158);
        let mut m = Model::default();
        for _ in 0..3 {
            m.produce_inputs();
            assert!(run(&mut m, &tiles).unwrap());
            // Arena reuse of the query buffer after return must not race the
            // peer's staging reads, and the next call's peer push must not
            // race this call's merge (both checked by the model).
            m.reuse_query();
            m.access(Stream::Owner, &[Buf::Picks], &[], "attention");
        }
        assert!(m.log.iter().position(|v| v == "sync@Peer") < m.log.iter().position(|v| v == "owner-score@Owner"));
    }

    #[test]
    fn protocol_joins_the_peer_on_every_failure() {
        let tiles = plan_tiles(404_151, 7, 1, 404_158);
        for at in ["sync", "peer", "owner"] {
            let mut m = Model {
                fail_at: Some(at),
                ..Default::default()
            };
            m.produce_inputs();
            assert!(run(&mut m, &tiles).is_err());
            assert!(!m.opened, "{at}: returned with the peer still reading owner buffers");
            assert!(!m.log.iter().any(|v| v.starts_with("merge")));
            // The caller drops the query buffer and the arena reuses it: safe
            // only because end() joined the peer.
            m.reuse_query();
        }
        let mut m = Model {
            fail_at: Some("begin"),
            ..Default::default()
        };
        assert!(run(&mut m, &tiles).is_err());
        assert!(m.log.is_empty());
    }

    fn device_bytes<T: Copy>(device: i32, host: &[T]) -> Result<GpuBuffer> {
        let buf = GpuBuffer::new(device)?;
        buf.write(host)?;
        Ok(buf)
    }
    fn read_back<T: Copy + Default>(buf: &GpuBuffer, len: usize) -> Result<Vec<T>> {
        let mut host = vec![T::default(); len];
        cuda_ok(
            unsafe {
                super::super::ds4_attn_read(
                    buf.device,
                    buf.data(),
                    host.as_mut_ptr().cast(),
                    std::mem::size_of_val(host.as_slice()),
                )
            },
            "reading a test buffer",
        )?;
        Ok(host)
    }

    /// Model-free: random packed keys (with duplicated rows, so equal scores
    /// exercise the tie rule), the unsharded scan on GPU 0 against the
    /// context-parallel scan with GPU 1 as the peer. Picks and layer-20
    /// candidate blocks must be identical. Run with the production selector
    /// flags (`DS4_PREFILL_SAMPLED_TOPK=1 DS4_BATCH_TOPK=1`) and without them.
    #[test]
    #[ignore = "needs two peer-accessible GPUs (CUDA devices 0 and 1)"]
    fn cuda_cp_index_matches_the_unsharded_scan() -> Result<()> {
        use super::super::{ds4_attn_index_select, TOP, TOP_BLOCKS};
        let (owner, peer) = (0, 1);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        for &(ratio, pos, n, blocks, block_tokens) in &[
            (2usize, 404_151usize, 7usize, false, 8192usize),
            (1, 404_151, 7, true, 8192),
            (1, 131_000, 3, true, 4096),
            (2, 300_001, 14, false, 16384),
            (1, 70_000, 1, true, 8192),
        ] {
            let max_len = (pos + n) / ratio;
            let shards = Shards::for_ratio(block_tokens, ratio);
            let mut keys = vec![0u8; max_len * INDEX_BYTES];
            for row in keys.chunks_exact_mut(INDEX_BYTES) {
                for b in &mut row[..INDEX_DIM] {
                    let mut v = (rng(&mut seed) & 0xff) as u8;
                    if v & 0x7f == 0x7f {
                        v &= 0xf0;
                    }
                    *b = v;
                }
                let scale = 0.001 + (rng(&mut seed) % 1000) as f32 / 1000.0;
                row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
            }
            for _ in 0..max_len / 50 {
                let (a, b) = (
                    (rng(&mut seed) as usize) % max_len,
                    (rng(&mut seed) as usize) % max_len,
                );
                let src: Vec<u8> = keys[a * INDEX_BYTES..(a + 1) * INDEX_BYTES].to_vec();
                keys[b * INDEX_BYTES..(b + 1) * INDEX_BYTES].copy_from_slice(&src);
            }
            let q: Vec<f32> = (0..n * INDEX_HEADS * INDEX_DIM)
                .map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0)
                .collect();
            let w: Vec<f32> = (0..n * INDEX_HEADS)
                .map(|_| (rng(&mut seed) % 1001) as f32 / 1000.0)
                .collect();
            let keys_dev = device_bytes(owner, &keys)?;
            let q_dev = device_bytes(owner, &q)?;
            let w_dev = device_bytes(owner, &w)?;
            let tiles = plan_tiles(pos, n, ratio, max_len);
            for mode in [1, 2] {
                // Unsharded reference, tile by tile as `device_select` runs it.
                let picks_ref = device_bytes(owner, &vec![-7i32; n * TOP])?;
                let blocks_ref = device_bytes(owner, &vec![-7i32; n * TOP_BLOCKS])?;
                for tile in &tiles {
                    let bytes = scan_bytes(tile.width, tile.rows, mode, blocks)?;
                    let work = device_bytes(owner, &vec![0u8; bytes])?;
                    cuda_ok(
                        unsafe {
                            ds4_attn_index_select(
                                owner,
                                work.data(),
                                keys_dev.ptr.as_ptr(),
                                q_dev.data::<f32>().add(tile.t * INDEX_HEADS * INDEX_DIM),
                                w_dev.data::<f32>().add(tile.t * INDEX_HEADS),
                                ptr::null(),
                                tile.width as i32,
                                (pos + tile.t) as i32,
                                ratio as i32,
                                tile.rows as i32,
                                picks_ref.data::<i32>().add(tile.t * TOP),
                                if blocks {
                                    blocks_ref.data::<i32>().add(tile.t * TOP_BLOCKS)
                                } else {
                                    ptr::null_mut()
                                },
                                mode,
                            )
                        },
                        "unsharded reference scan",
                    )?;
                }
                // Context-parallel: owner slot 0, peer slot 1, a fresh shard
                // synced in two steps (an earlier history, then the rest).
                let link = Link::open(owner, peer)?.expect("peer access between devices 0 and 1");
                let need = shards.local_count(max_len, 1);
                let shard = device_bytes(peer, &vec![0u8; need * INDEX_BYTES])?;
                let picks = device_bytes(owner, &vec![-9i32; n * TOP])?;
                let out_blocks = device_bytes(owner, &vec![-9i32; n * TOP_BLOCKS])?;
                let (mut owner_bytes, mut peer_bytes) = (0, 0);
                for tile in &tiles {
                    owner_bytes = owner_bytes.max(scan_bytes(shards.local_count(tile.width, 0), tile.rows, mode, blocks)?);
                    peer_bytes = peer_bytes.max(scan_bytes(shards.local_count(tile.width, 1), tile.rows, mode, blocks)?);
                }
                let owner_work = device_bytes(owner, &vec![0u8; owner_bytes.max(4)])?;
                for (from, to) in [(0, need / 3), (need / 3, need)] {
                    let mut backend = Native {
                        link: &link,
                        shards,
                        owner_parity: 0,
                        peer_parity: 1,
                        owner_work: owner_work.data(),
                        peer_work: peer_bytes,
                        keys: keys_dev.ptr.as_ptr(),
                        shard: shard.data(),
                        sync: (from, to),
                        q: q_dev.data(),
                        w: w_dev.data(),
                        pos,
                        ratio,
                        total_rows: n,
                        score_mode: mode,
                        picks: picks.data(),
                        blocks: if blocks { out_blocks.data() } else { ptr::null_mut() },
                    };
                    if to < need {
                        // Only the shard sync for the partial history.
                        assert!(backend.begin()?);
                        backend.sync_shard()?;
                        backend.end()?;
                        continue;
                    }
                    assert!(run(&mut backend, &tiles)?);
                }
                let want: Vec<i32> = read_back(&picks_ref, n * TOP)?;
                let got: Vec<i32> = read_back(&picks, n * TOP)?;
                assert_eq!(got, want, "picks ratio {ratio} pos {pos} rows {n} mode {mode}");
                if blocks {
                    let want: Vec<i32> = read_back(&blocks_ref, n * TOP_BLOCKS)?;
                    let got: Vec<i32> = read_back(&out_blocks, n * TOP_BLOCKS)?;
                    assert_eq!(got, want, "blocks ratio {ratio} pos {pos} rows {n} mode {mode}");
                }
                // The shard holds exactly the peer's rows of the history.
                let host: Vec<u8> = read_back(&shard, need * INDEX_BYTES)?;
                for l in (0..need).step_by(997) {
                    let g = shards.global_of(l, 1);
                    assert_eq!(
                        &host[l * INDEX_BYTES..(l + 1) * INDEX_BYTES],
                        &keys[g * INDEX_BYTES..(g + 1) * INDEX_BYTES]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[should_panic(expected = "races")]
    fn protocol_model_detects_a_missing_join() {
        // Without end() the owner's reuse of the query buffer races the
        // peer's staging read: the model must catch it.
        let tiles = plan_tiles(404_151, 7, 1, 404_158);
        let mut m = Model::default();
        m.produce_inputs();
        m.begin().unwrap();
        submit(&mut m, &tiles).unwrap();
        m.reuse_query();
    }
}
