//! DeepSeek V4.1 Flash latent attention. The checkpoint shares compressed KV and
//! index keys at layers 2/8/14/20, while every backbone layer owns its window.
#[path = "attention_peer_index.rs"]
pub(crate) mod peer_index;
#[path = "attention_cp_index.rs"]
pub(crate) mod cp_index;
#[path = "attention_index_batch.rs"]
pub(crate) mod index_batch;
#[path = "attention_prompt_index.rs"]
pub(crate) mod prompt_index;
#[path = "attention_snapshot.rs"]
mod snapshot;
#[cfg(test)]
pub(crate) use snapshot::{parent_image as snapshot_parent_image, synthetic_image as snapshot_synthetic_image};

use crate::restore_timing::Probe;
use crate::runtime::{Dev, GroupedProjection, Runtime};
use anyhow::{ensure, Context, Result};
use bytes::Bytes;
use half::bf16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::{self, NonNull};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const HIDDEN: usize = 5120;
const HEADS: usize = 64;
const DIM: usize = 512;
const ROPE: usize = 64;
const WINDOW: usize = 128;
/// Bytes of one BF16 window row (`WW_PREFIX_STORE_ASYNC` image parts).
pub(crate) const WINDOW_ROW_BYTES: usize = DIM * 2;
const INDEX_HEADS: usize = 32;
const INDEX_DIM: usize = 128;
const TOP: usize = 512;
const CANDIDATE_LAYER: usize = 20;
const BLOCK: usize = 8;
const TOP_BLOCKS: usize = 2048;
/// Positions (rows x width) one index scoring call may cover.
const INDEX_CALL_POSITIONS: usize = 2_097_152;
/// Internal score mode of the multi-row decode scorer (`WW_DECODE_INDEX_MMA=3`):
/// mode 2's bits, with one key load shared by all rows of a dense scan.
const INDEX_MODE_MULTIROW: i32 = 5;
/// Mode 5 with the quad-relay epilogue (`WW_INDEX_SCORE_EPILOGUE=2`): the
/// same score bits with 6 instead of 64 shuffles per key tile and row.
const INDEX_MODE_MULTIROW_RELAY: i32 = 6;
/// The relay without mode 6's B column permutation (`WW_INDEX_SCORE_EPILOGUE=3`,
/// 30 shuffles): the fallback if mode 6's column assumption fails on a GPU.
const INDEX_MODE_MULTIROW_INPLACE: i32 = 7;
/// Shorter scans keep mode 2: they are cheap and fill the GPU with one block
/// row per query row.
const MULTIROW_MIN_WIDTH: usize = 16_384;
const MAX_POS: usize = 1 << 20;
// SM120's fp8_ds_mla record: 448 E4M3 values, 64 BF16 rotary
// dimensions, seven exponent bytes and one byte of padding.
const KV_BYTES: usize = 584;
const NOPE: usize = DIM - ROPE;
const INDEX_BYTES: usize = INDEX_DIM + 4;

unsafe extern "C" {
    fn ds4_attn_zero(dev: i32, dst: *mut f32, len: usize) -> i32;
    /// `WW_TREE_LOWCONF`: stream-ordered device copy on `dev`.
    fn ds4_attn_tree_copy(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    /// `WW_TREE_LOWCONF`: picks in `[first, first + count)` become `to[i]`.
    fn ds4_attn_tree_remap_picks(dev: i32, picks: *mut i32, n: i32, first: i32, count: i32, to0: i32, to1: i32) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_bytes_heads(pos: i32, batch: i32, compressed_rows: i32, width: i32, heads: i32) -> usize;
    #[cfg(all(test, feature = "flashinfer-prefill"))]
    fn ds4_attn_flash_bytes(pos: i32, batch: i32, compressed_rows: i32, width: i32) -> usize;
    #[cfg(feature = "flashinfer-prefill")]
    #[cfg(test)]
    fn ds4_attn_flash(
        dev: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        batch: i32,
        cache: *const c_void,
        compressed_rows: i32,
        ids: *const i32,
        width: i32,
        sink: *const f32,
        out: *mut f32,
    ) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_pages(
        dev: i32,
        scratch: *mut c_void,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        batch: i32,
        cache: *const c_void,
        compressed_rows: i32,
        width: i32,
        heads: i32,
    ) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_drain_pair(owner: i32, peer: i32);
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_heads_rot(
        dev: i32,
        scratch: *mut c_void,
        q: *const f32,
        pos: i32,
        batch: i32,
        compressed_rows: i32,
        ids: *const i32,
        width: i32,
        sink: *const f32,
        out: *mut f32,
        heads: i32,
        freqs: *const f32,
        q_b16: bool,
        o_b16: bool,
        store: *mut c_void,
    ) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_page_bytes(rows: i32) -> usize;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_peer_rot(
        dev: i32,
        scratch: *mut c_void,
        peer: i32,
        peer_scratch: *mut c_void,
        pos: i32,
        batch: i32,
        compressed_rows: i32,
        ids: *const i32,
        peer_ids: *mut i32,
        width: i32,
        q: *const f32,
        sink: *const f32,
        out: *mut f32,
        heads: i32,
        freqs: *const f32,
        q_b16: bool,
        o_b16: bool,
        store: *mut c_void,
        mirrored: i32,
    ) -> i32;
    /// `WW_PREFILL_COPY_HIDE=1`: `ds4_attn_flash_peer_rot` with the mirror
    /// copies on the owner's copy stream; `copy_picks` 0 skips the picks copy
    /// (`crate::copy_hide::PeerPicks`). Join with `ds4_attn_flash_peer_join`.
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_peer_rot_hidden(
        dev: i32,
        scratch: *mut c_void,
        peer: i32,
        peer_scratch: *mut c_void,
        pos: i32,
        batch: i32,
        compressed_rows: i32,
        ids: *const i32,
        peer_ids: *mut i32,
        width: i32,
        q: *const f32,
        sink: *const f32,
        out: *mut f32,
        heads: i32,
        freqs: *const f32,
        q_b16: bool,
        o_b16: bool,
        store: *mut c_void,
        mirrored: i32,
        copy_picks: i32,
    ) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_peer_join(dev: i32, scratch: *mut c_void) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    fn ds4_attn_flash_rot(
        device: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        batch: i32,
        cache: *const c_void,
        compressed_rows: i32,
        ids: *const i32,
        width: i32,
        sink: *const f32,
        out: *mut f32,
        freqs: *const f32,
    ) -> i32;
    #[cfg(feature = "flashinfer-prefill")]
    #[cfg(test)]
    fn ds4_attn_flash_heads(
        dev: i32,
        scratch: *mut c_void,
        q: *const f32,
        pos: i32,
        batch: i32,
        compressed_rows: i32,
        ids: *const i32,
        width: i32,
        sink: *const f32,
        out: *mut f32,
        heads: i32,
    ) -> i32;
    fn ds4_attn_sparse_bytes(fast: i32, span: i32, width: i32, batch: i32) -> usize;
    fn ds4_attn_capacity(buf: *mut c_void) -> usize;
    fn ds4_attn_growth(buf: *mut c_void, bytes: usize) -> usize;
    fn ds4_attn_prepare_buffer(dev: i32, cache: *mut c_void, capacity: usize, preserve: usize, malloc_oom: *mut i32) -> i32;
    fn ds4_attn_prepare_tail(dev: i32, cache: *mut c_void, old: usize, bytes: usize) -> i32;
    fn ds4_attn_pool_pairs(
        dev: i32,
        kv: *const f32,
        gates: *const f32,
        carry: *const f32,
        pairs: i32,
        out: *mut f32,
    ) -> i32;
    fn ds4_attn_pool_pairs_split(
        dev: i32,
        kv: *const f32,
        gates: *const f32,
        carry_kv: *const f32,
        carry_gate: *const f32,
        pairs: i32,
        out: *mut f32,
    ) -> i32;
    fn ds4_attn_normalize_raw(dev: i32, x: *mut f32, g: *const f32, n: i32) -> i32;
    fn ds4_attn_pack_compressed(
        dev: i32,
        values: *const f32,
        keys: *const f32,
        vdst: *mut u8,
        kdst: *mut u8,
        n: i32,
    ) -> i32;
    fn ds4_attn_scan_bytes(
        width: i32,
        rows: i32,
        score_mode: i32,
        out_blocks: i32,
        bytes: *mut usize,
    ) -> i32;
    #[cfg(test)]
    fn ds4_attn_index_bytes(width: i32, rows: i32, bytes: *mut usize) -> i32;
    fn ds4_attn_index_ids(
        dev: i32,
        out: *mut i32,
        width: i32,
        pos: i32,
        ratio: i32,
        rows: i32,
    ) -> i32;
    fn ds4_attn_index_select(
        dev: i32,
        work: *mut u8,
        cache: *const c_void,
        q: *const f32,
        weights: *const f32,
        blocks: *const i32,
        width: i32,
        pos: i32,
        ratio: i32,
        rows: i32,
        picks: *mut i32,
        out_blocks: *mut i32,
        score_mode: i32,
    ) -> i32;
    fn ds4_attn_buffer_new() -> *mut c_void;
    fn ds4_attn_buffer_free(device: i32, buf: *mut c_void);
    fn ds4_attn_upload(
        device: i32,
        buf: *mut c_void,
        src: *const u8,
        old: usize,
        len: usize,
    ) -> i32;
    fn ds4_attn_data(buf: *mut c_void) -> *mut c_void;
    fn ds4_peer_copy(src_dev: i32, dst: *mut c_void, dst_dev: i32, src: *const c_void, bytes: usize) -> i32;
    fn ds4_peer_fork(src_dev: i32, dst_dev: i32) -> i32;
    fn ds4_attn_sparse_fast_group_heads(
        dev: i32,
        scratch: *mut c_void,
        tok: *const c_void,
        total: i32,
        cols: i32,
        nheads: i32,
    ) -> i32;
    fn ds4_attn_read(device: i32, src: *const c_void, dst: *mut c_void, bytes: usize) -> i32;
    fn ds4_attn_window(
        device: i32,
        buf: *mut c_void,
        start: i32,
        rows: i32,
        data: *mut c_void,
        kind: i32,
    ) -> i32;
    fn ds4_attn_normalize(
        device: i32,
        x: *mut f32,
        gamma: *const f32,
        width: i32,
        batch: i32,
    ) -> i32;
    fn ds4_attn_normalize_to(
        device: i32,
        x: *mut f32,
        gamma: *const f32,
        width: i32,
        batch: i32,
        remote: *mut f32,
    ) -> i32;
    fn ds4_attn_transform(
        device: i32,
        x: *mut f32,
        window: *mut u16,
        freqs: *const f32,
        heads: i32,
        cols: i32,
        group: i32,
        inverse: i32,
        batch: i32,
    ) -> i32;
    // `WW_QKV_PREP_FUSE=1` (docs/qkv-prep-fuse-2026-12-07.md).
    #[cfg(test)]
    fn ds4_attn_qkv_prep_plan(rows: i32, nheads: i32, npairs: i32, grids: *mut i32) -> i32;
    fn ds4_attn_normalize_to_v2(
        device: i32,
        x: *mut f32,
        gamma: *const f32,
        width: i32,
        batch: i32,
        remote: *mut f32,
    ) -> i32;
    // `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): the q norm as the tail of
    // the coming `wq_a` split sum; 1 = registered.
    fn ds4_attn_qnorm_tail(device: i32, gamma: *const f32, remote: *mut f32, batch: i32) -> i32;
    fn ds4_attn_qkv_prep(
        device: i32,
        q: *mut f32,
        nheads: i32,
        kv: *mut f32,
        gamma: *const f32,
        window: *mut u16,
        freqs: *const f32,
        rows: i32,
    ) -> i32;
    fn ds4_attn_window_out_rot(
        device: i32,
        pairs: *const c_void,
        npairs: i32,
        o: *mut f32,
        freqs: *const f32,
        nheads: i32,
        rows: i32,
    ) -> i32;
    fn ds4_attn_sparse(
        device: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        tile: i32,
        span: i32,
        decode: i32,
        kv: *const c_void,
        selected: *const i32,
        width: i32,
        sink: *const f32,
        batch: i32,
        out: *mut f32,
    ) -> i32;
    fn ds4_attn_sparse_group_bytes(cols: i32, total: i32) -> usize;
    fn ds4_attn_window_rows(device: i32, pairs: *const c_void, rows: i32) -> i32;
    fn ds4_attn_sparse_fast_group(
        device: i32,
        scratch: *mut c_void,
        tok: *const c_void,
        total: i32,
        cols: i32,
    ) -> i32;
    fn ds4_attn_sparse_fast(
        device: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        tile: i32,
        span: i32,
        decode: i32,
        kv: *const c_void,
        selected: *const i32,
        width: i32,
        sink: *const f32,
        batch: i32,
        out: *mut f32,
    ) -> i32;
    #[cfg(test)]
    fn ds4_attn_sparse_fast_tree(
        device: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        span: i32,
        n_tent: i32,
        depth: *const i32,
        anc: *const u32,
        kv: *const c_void,
        selected: *const i32,
        width: i32,
        sink: *const f32,
        batch: i32,
        out: *mut f32,
    ) -> i32;
    #[cfg(test)]
    fn ds4_attn_sparse_fast_partial(
        device: i32,
        scratch: *mut c_void,
        q: *const f32,
        prior: *const u16,
        current: *const u16,
        pos: i32,
        tile: i32,
        span: i32,
        decode: i32,
        kv: *const c_void,
        selected: *const i32,
        width: i32,
        sink: *const f32,
        batch: i32,
        maxes: *mut f32,
        divisors: *mut f32,
        out: *mut f32,
    ) -> i32;
    #[cfg(test)]
    fn ds4_attn_merge(
        device: i32,
        m0: *const f32,
        l0: *const f32,
        o0: *const f32,
        m1: *const f32,
        l1: *const f32,
        o1: *const f32,
        entries: i32,
        out: *mut f32,
    ) -> i32;
    fn ds4_attn_fp8_query_bytes(rows: i32) -> usize;
    #[cfg(test)]
    fn ds4_attn_index_score_rows(
        device: i32,
        keys: *const c_void,
        q: *const f32,
        weights: *const f32,
        ids: *mut i32,
        width: i32,
        pos: i32,
        ratio: i32,
        rows: i32,
        scores: *mut f32,
        score_mode: i32,
    ) -> i32;
    fn ds4_attn_scores(
        device: i32,
        scratch: *mut c_void,
        keys: *const c_void,
        q: *const f32,
        weights: *const f32,
        ids: *const i32,
        width: i32,
        batch: i32,
        out: *mut f32,
        score_mode: i32,
    ) -> i32;
}

struct GpuBuffer {
    device: i32,
    ptr: NonNull<c_void>,
}

// Buffers are owned by a session, accessed exclusively, and explicitly select
// their CUDA device in every native entry point, including destruction.
unsafe impl Send for GpuBuffer {}
impl GpuBuffer {
    fn new(device: i32) -> Result<Self> {
        Ok(Self {
            device,
            ptr: NonNull::new(unsafe { ds4_attn_buffer_new() })
                .context("creating CUDA attention buffer")?,
        })
    }
    fn data<T>(&self) -> *mut T {
        unsafe { ds4_attn_data(self.ptr.as_ptr()).cast() }
    }

    fn prepare(&self, cache: &mut crate::moe::MoeCache, capacity: usize, preserve: usize, op: &'static str) -> Result<()> {
        cache.reserve(self.device, capacity)?;
        prepare_buffer(
            |oom| unsafe {
                ds4_attn_prepare_buffer(self.device, self.ptr.as_ptr(), capacity, preserve, oom)
            },
            || {
                let target = crate::moe::transient_floor::target(capacity, 0, crate::moe::transient_floor::bytes());
                cache.recover_scratch(self.device, target, op)
            },
            op,
            self.device,
            capacity,
        )
    }
    fn writable(&self, cache: &mut crate::moe::MoeCache, bytes: usize, op: &'static str) -> Result<()> {
        let capacity = unsafe { ds4_attn_growth(self.ptr.as_ptr(), bytes) };
        if capacity != 0 {
            self.prepare(cache, capacity, 0, op)?;
        }
        Ok(())
    }
    fn write<T: Copy>(&self, data: &[T]) -> Result<()> {
        if !data.is_empty() {
            state_allocation(
                unsafe {
                    ds4_attn_upload(
                        self.device,
                        self.ptr.as_ptr(),
                        data.as_ptr().cast(),
                        0,
                        std::mem::size_of_val(data),
                    )
                },
                "uploading attention buffer",
            )?;
        }
        Ok(())
    }
}
// Only a failed cudaMalloc leaves all work unsubmitted. A copy failure may
// report the same CUDA status; propagate it without replaying the copy.
// `recover` (the expert cache's pressure pass toward `capacity` free bytes,
// `MoeCache::recover_scratch` with no margin, the pass it always was) returns the slots it evicted; each
// recovery is logged and counted (src/scratch_recovery.rs).
fn prepare_buffer(
    mut allocate: impl FnMut(&mut i32) -> i32,
    recover: impl FnOnce() -> Result<usize>,
    op: &'static str,
    device: i32,
    capacity: usize,
) -> Result<()> {
    let mut malloc_oom = 0;
    let mut rc = allocate(&mut malloc_oom);
    if malloc_oom != 0 {
        let evicted = match recover() {
            Ok(n) => n,
            Err(e) => {
                crate::scratch_recovery::note(op, device, capacity, 0, false);
                return Err(e);
            }
        };
        rc = allocate(&mut malloc_oom);
        crate::scratch_recovery::note(op, device, capacity, evicted, rc == 0);
    }
    state_allocation(rc, op)
}

#[cfg(feature = "flashinfer-prefill")]
fn checked_flash_pair(
    pages: impl FnOnce() -> Result<()>,
    peer_heads: impl FnOnce() -> Result<()>,
    local_heads: impl FnOnce() -> Result<()>,
    retire: impl FnOnce(),
    mirrored: Option<&mut usize>,
    rows: usize,
) -> Result<()> {
    if let Err(error) = pages().and_then(|_| peer_heads()).and_then(|_| local_heads()) {
        retire();
        return Err(error);
    }
    if let Some(mirrored) = mirrored {
        *mirrored = rows;
    }
    Ok(())
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe { ds4_attn_buffer_free(self.device, self.ptr.as_ptr()) }
    }
}

#[derive(Debug)]
struct StateError(String);
impl std::fmt::Display for StateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for StateError {}
fn state_error(message: impl Into<String>) -> anyhow::Error {
    StateError(message.into()).into()
}
pub(crate) fn request_local(error: &anyhow::Error) -> bool {
    error.is::<StateError>()
}
macro_rules! require_state {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {return Err(state_error(format!($($message)+)));}
    };
}
// Physical KV, window and index-pick allocations belong to one session. The
// runtime's activation pool, model projections and execution scratch are shared.
fn state_allocation(code: i32, op: &str) -> Result<()> {
    if code == 2 {
        return Err(state_error(format!("CUDA {op} failed with error {code}")));
    }
    cuda_ok(code, op)
}
fn cuda_ok(code: i32, op: &str) -> Result<()> {
    ensure!(code == 0, "CUDA {op} failed with error {code}");
    Ok(())
}

// Each tag describes only bytes present in the saved image. A CPU compressor
// can append fresh host rows before the same allocation and upload take place.
struct RestoredPart {
    probe: Probe,
    bytes: usize,
}
impl RestoredPart {
    fn attach(probe: &Probe, bytes: usize, count: &mut usize, total: &mut usize) -> Option<Self> {
        if bytes == 0 {
            return None;
        }
        *count += 1;
        *total += bytes;
        Some(Self {
            probe: probe.clone(),
            bytes,
        })
    }

    fn installed(self, device: i32, transferred: usize, start: Instant) {
        self.probe
            .installed(device, self.bytes, transferred, start.elapsed());
    }
}

/// GPU uploads can read a range of the immutable prefix image directly.
enum PackedRows {
    Owned(Vec<u8>),
    Prefix(Bytes),
}

impl Default for PackedRows {
    fn default() -> Self {
        Self::Owned(Vec::new())
    }
}

impl std::ops::Deref for PackedRows {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(rows) => rows,
            Self::Prefix(rows) => rows,
        }
    }
}

impl PackedRows {
    fn for_append(&mut self) -> &mut Vec<u8> {
        if let Self::Prefix(rows) = self {
            *self = Self::Owned(rows.to_vec());
        }
        match self {
            Self::Owned(rows) => rows,
            Self::Prefix(_) => unreachable!(),
        }
    }

    fn truncate(&mut self, len: usize) {
        match self {
            Self::Owned(rows) => rows.truncate(len),
            Self::Prefix(_) if len == 0 => *self = Self::default(),
            Self::Prefix(rows) => rows.truncate(len),
        }
    }
}

/// `Rows::move_row`'s precondition: a later row onto an earlier one, both
/// inside the `len` bytes written.
fn move_row_ok(dst: usize, src: usize, stride: usize, len: usize) -> bool {
    stride > 0 && dst < src && src.checked_add(1).and_then(|n| n.checked_mul(stride)).is_some_and(|end| end <= len)
}

#[derive(Default)]
struct Rows {
    /// `WW_DECODE_TP`: copy of the written bytes on the peer GPU and how
    /// many of them are current.
    tp_mirror: Option<(GpuBuffer, usize)>,
    peer_epoch: u64,
    restored: Option<RestoredPart>,
    initial_bytes: usize,
    max_bytes: usize,
    writer: Option<i32>,
    packed: PackedRows,
    devices: HashMap<i32, (GpuBuffer, usize)>,
    /// `WW_CP_INDEX=1` (index keys only): the peer GPU's persistent compact
    /// copy of the blocks it scores, and its allocation back-off.
    cp: cp_index::CpRows,
}
impl Rows {
    fn peer_identity(&mut self) -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        if self.peer_epoch == 0 {
            self.peer_epoch = NEXT.fetch_add(1, Ordering::Relaxed);
        }
        self.peer_epoch
    }
    // Reserve the known prefill once, including at most one verification block
    // beyond it. Long generation still grows on demand up to the request limit.
    fn plan(&mut self, prompt: usize, limit: usize, ratio: usize, stride: usize) {
        self.initial_bytes = prompt.saturating_add(WINDOW).min(limit) / ratio * stride;
        self.max_bytes = limit / ratio * stride;
    }
    fn next_capacity(&self, current: usize, requested: usize) -> usize {
        if current >= requested {
            return current;
        }
        let geometric = current + current / 2;
        let cap = if self.max_bytes > 0 {
            geometric.min(self.max_bytes)
        } else {
            geometric
        };
        requested.max(self.initial_bytes).max(cap)
    }
    fn len(&self) -> usize {
        self.writer
            .map_or_else(|| self.packed.len(), |d| self.devices[&d].1)
    }

    fn append_snapshot(&self, out: &mut Vec<u8>) -> Result<()> {
        if let Some(dev) = self.writer {
            let (buffer, bytes) = &self.devices[&dev];
            let old = out.len();
            out.try_reserve(*bytes)?;
            out.resize(old + bytes, 0);
            if *bytes > 0 {
                cuda_ok(
                    unsafe {
                        ds4_attn_read(dev, buffer.data(), out[old..].as_mut_ptr().cast(), *bytes)
                    },
                    "reading compressed snapshot rows",
                )?;
            }
        } else {
            out.extend_from_slice(&self.packed);
        }
        Ok(())
    }

    /// `append_snapshot` from byte `start` on (`encode_snapshot_from`): only
    /// the rows above a parent snapshot cross the bus.
    fn append_snapshot_from(&self, out: &mut Vec<u8>, start: usize) -> Result<()> {
        let total = self.len();
        ensure!(start <= total, "delta start {start} beyond {total} row bytes");
        let n = total - start;
        if let Some(dev) = self.writer {
            let (buffer, _) = &self.devices[&dev];
            let old = out.len();
            out.try_reserve(n)?;
            out.resize(old + n, 0);
            if n > 0 {
                cuda_ok(
                    unsafe {
                        ds4_attn_read(
                            dev,
                            buffer.data::<u8>().add(start).cast::<c_void>(),
                            out[old..].as_mut_ptr().cast(),
                            n,
                        )
                    },
                    "reading compressed delta rows",
                )?;
            }
        } else {
            out.extend_from_slice(&self.packed[start..]);
        }
        Ok(())
    }

    /// The `append_snapshot` bytes as an image part: the writer device's
    /// range, or the host-resident rows (`WW_PREFIX_STORE_ASYNC`).
    fn snapshot_part(&self) -> crate::prefix_store::CopyPart {
        match self.writer {
            Some(dev) => {
                let (buffer, bytes) = &self.devices[&dev];
                crate::prefix_store::CopyPart::Device { dev, src: buffer.data::<c_void>(), bytes: *bytes }
            }
            None => crate::prefix_store::CopyPart::Host(self.packed.to_vec()),
        }
    }

    fn prepare_tail(&mut self, rt: &mut Runtime, bytes: usize) -> Result<*mut u8> {
        let device = rt.device;
        let old = self.len();
        let handle = self.with_tail(device, Some(&mut rt.moe_cache), bytes)?;
        Ok(unsafe { ds4_attn_data(handle).cast::<u8>().add(old) })
    }

    fn finish_append(&mut self, dev: i32, bytes: usize) {
        self.devices.get_mut(&dev).unwrap().1 += bytes;
        self.writer = Some(dev);
        self.packed = PackedRows::default();
    }
    fn truncate(&mut self, bytes: usize) {
        if bytes < self.len() {
            self.peer_epoch = 0;
        }
        if let Some((_, synced)) = &mut self.tp_mirror {
            *synced = (*synced).min(bytes);
        }
        self.cp.truncate(bytes / INDEX_BYTES);
        self.packed.truncate(bytes);
        for (_, uploaded) in self.devices.values_mut() {
            *uploaded = (*uploaded).min(bytes);
        }
    }

    fn on(&mut self, dev: i32, cache: Option<&mut crate::moe::MoeCache>) -> Result<*mut c_void> {
        self.with_tail(dev, cache, 0)
    }

    /// `WW_TREE_LOWCONF` commit: row `src` overwrites row `dst < src` on the
    /// writer device (stream-ordered). Copies that may hold the old `dst`
    /// (the TP mirror, the CP rows, other devices' uploads, the peer
    /// identity) are invalidated from `dst`; the length is unchanged.
    fn move_row(&mut self, dst: usize, src: usize, stride: usize) -> Result<()> {
        let writer = self.writer.ok_or_else(|| state_error("tree commit on host compressed rows"))?;
        let (buffer, len) = &self.devices[&writer];
        require_state!(move_row_ok(dst, src, stride, *len), "invalid tree compressed row move");
        let data = buffer.data::<u8>();
        cuda_ok(
            unsafe {
                ds4_attn_tree_copy(writer, data.add(dst * stride).cast(), data.add(src * stride).cast(), stride)
            },
            "moving committed tree compressed rows",
        )?;
        let from = dst * stride;
        self.peer_epoch = 0;
        if let Some((_, synced)) = &mut self.tp_mirror {
            *synced = (*synced).min(from);
        }
        // `cp` counts index-key rows (only key `Rows` have any); the same
        // `bytes / INDEX_BYTES` convention as `truncate`.
        self.cp.truncate(from / INDEX_BYTES);
        for (&dev, (_, uploaded)) in self.devices.iter_mut() {
            if dev != writer {
                *uploaded = (*uploaded).min(from);
            }
        }
        Ok(())
    }

    /// Bring the peer copy up to date (only the bytes written since the last
    /// call cross the link) and return its data pointer. `None` when the rows
    /// have no device writer yet (restored host rows).
    fn tp_mirror(&mut self, peer: i32, cache: &mut crate::moe::MoeCache) -> Result<Option<*const c_void>> {
        let Some(writer) = self.writer else {
            return Ok(None);
        };
        let len = self.len();
        let src = unsafe { ds4_attn_data(self.devices[&writer].0.ptr.as_ptr()) } as *const c_void;
        if self.tp_mirror.as_ref().is_some_and(|(b, _)| b.device != peer) {
            self.tp_mirror = None;
        }
        if self.tp_mirror.is_none() {
            self.tp_mirror = Some((GpuBuffer::new(peer)?, 0));
        }
        let (buf, synced) = self.tp_mirror.as_mut().unwrap();
        let capacity = unsafe { ds4_attn_capacity(buf.ptr.as_ptr()) };
        if capacity < len {
            let target = len.max(self.max_bytes.min(len + len / 2)).max(len);
            buf.prepare(cache, target, *synced, "growing peer compressed rows")?;
        }
        if *synced < len {
            let dst = unsafe { ds4_attn_data(buf.ptr.as_ptr()).cast::<u8>().add(*synced) };
            cuda_ok(
                unsafe {
                    ds4_peer_copy(writer, dst.cast(), peer, src.cast::<u8>().add(*synced).cast(), len - *synced)
                },
                "mirroring compressed rows to the peer",
            )?;
            *synced = len;
        }
        Ok(Some(unsafe { ds4_attn_data(buf.ptr.as_ptr()) } as *const c_void))
    }

    fn with_tail(
        &mut self,
        dev: i32,
        cache: Option<&mut crate::moe::MoeCache>,
        tail: usize,
    ) -> Result<*mut c_void> {
        use std::collections::hash_map::Entry;
        if let Some(writer) = self.writer {
            require_state!(writer == dev, "compressed source device changed");
        }
        let started = self.restored.as_ref().map(|_| Instant::now());
        let requested = self.len() + tail;
        let current = self
            .devices
            .get(&dev)
            .map_or(0, |(b, _)| unsafe { ds4_attn_capacity(b.ptr.as_ptr()) });
        let capacity = self.next_capacity(current, requested);
        let (buf, old) = match self.devices.entry(dev) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert((GpuBuffer::new(dev)?, 0)),
        };
        // A restored host prefix and its first appended rows share one fresh
        // allocation. Reserve the complete new buffer while the old one lives.
        if capacity > current {
            if let Some(cache) = cache {
                buf.prepare(cache, capacity, *old, "growing compressed GPU rows")?;
            } else {
                state_allocation(
                    unsafe { ds4_attn_prepare_tail(dev, buf.ptr.as_ptr(), *old, capacity - *old) },
                    "growing compressed GPU rows",
                )?;
            }
        }
        if self.writer.is_none() && *old < self.packed.len() {
            let extra = &self.packed[*old..];
            cuda_ok(
                unsafe {
                    ds4_attn_upload(dev, buf.ptr.as_ptr(), extra.as_ptr(), *old, extra.len())
                },
                "uploading compressed attention rows",
            )?;
            *old = self.packed.len();
            if let Some(start) = started {
                self.restored
                    .take()
                    .unwrap()
                    .installed(dev, extra.len(), start);
            }
        }
        Ok(buf.ptr.as_ptr())
    }
}

#[derive(Default)]
struct Source {
    values: Rows,
    keys: Rows,
    pending_kv: Vec<f32>,
    pending_gate: Vec<f32>,
    /// `WW_DECODE_DEVICE_PAIRS`: the unpaired compressor row kept on the
    /// device (a row of a retained projection) instead of `pending_*`.
    pending_dev: Option<PendingRow>,
}

/// A projection kept alive for its rows (shared between the pending row and
/// a verification's rollback rows).
struct SharedDev(Dev);
// The device pointer is only read by kernels on the owner's stream.
unsafe impl Sync for SharedDev {}

#[derive(Clone)]
struct PendingRow {
    kv: Arc<SharedDev>,
    gates: Arc<SharedDev>,
    row: usize,
}

impl PendingRow {
    fn pointers(&self) -> (*const f32, *const f32) {
        unsafe {
            (
                self.kv.0.as_ptr().add(self.row * DIM),
                self.gates.0.as_ptr().add(self.row * DIM),
            )
        }
    }
}

impl Source {
    /// Rows of the logical pending pair state (0 or 1).
    fn pending_rows(&self) -> usize {
        if self.pending_dev.is_some() {
            1
        } else {
            self.pending_kv.len() / DIM
        }
    }
    /// The pending row on the host (reads the device row if it lives there).
    fn pending_host(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        match &self.pending_dev {
            Some(p) => Ok((
                crate::runtime::read_dev(&p.kv.0, p.row * DIM, DIM)?,
                crate::runtime::read_dev(&p.gates.0, p.row * DIM, DIM)?,
            )),
            None => Ok((self.pending_kv.clone(), self.pending_gate.clone())),
        }
    }
    /// Move a device pending row back into `pending_*` (host paths).
    fn materialize_pending(&mut self) -> Result<()> {
        if self.pending_dev.is_some() {
            let (kv, gates) = self.pending_host()?;
            self.pending_dev = None;
            self.pending_kv = kv;
            self.pending_gate = gates;
        }
        Ok(())
    }
}

fn decode_device_pairs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_DECODE_DEVICE_PAIRS").is_some_and(|v| v == "1"))
}

/// Layer 20 produces the last shared compressed KV source. Subsequent layers
/// can affect later rows only through their own 128-token sliding windows.
/// Keep a full 128-row DSpark feature history after the last dependency expires.
pub(crate) const FIRST_LOCAL_DECODER: usize = 21;
pub(crate) fn can_defer_decoder(end: usize, next_snapshot_or_output: usize, chunk: usize) -> bool {
    // One altered router assignment can change the split-K plan for other
    // tokens in that chunk. Require entirely clean chunks at every layer.
    let history = (40 - FIRST_LOCAL_DECODER) * (WINDOW - 1).next_multiple_of(chunk)
        + WINDOW.next_multiple_of(chunk);
    next_snapshot_or_output.saturating_sub(end) >= history
}

#[derive(Default)]
struct Window {
    restored: Option<RestoredPart>,
    rows: Vec<u16>, // Chronological history in a host snapshot.
    ring: Option<GpuBuffer>,
    next_pos: usize,
    /// Bumped on every write to `ring`; `tp_ring` holds the peer copy and
    /// the epoch it matches (`WW_DECODE_TP`).
    epoch: u64,
    tp_ring: Option<(GpuBuffer, u64)>,
}

// Copies select a CUDA memcpy direction. The native helper splits wraparound.
const HOST_TO_DEVICE: i32 = 1;
const DEVICE_TO_HOST: i32 = 2;
const DEVICE_TO_DEVICE: i32 = 3;
impl Window {
    fn on(&mut self, dev: i32, cache: Option<&mut crate::moe::MoeCache>) -> Result<&GpuBuffer> {
        if self.ring.is_none() {
            self.epoch += 1;
            let started = self.restored.as_ref().map(|_| Instant::now());
            if crate::runtime::Runtime::home_trace() {
                eprintln!("home-trace: window ring created on {dev} at next_pos {}", self.next_pos);
            }
            let ring = GpuBuffer::new(dev)?;
            if let Some(cache) = cache {
                ring.writable(cache, 2 * WINDOW * DIM * size_of::<u16>(), "attention-window")?;
            }
            let rows = self.next_pos.min(WINDOW - 1);
            require_state!(
                self.rows.len() == rows * DIM,
                "invalid restored attention window"
            );
            state_allocation(
                unsafe {
                    ds4_attn_window(
                        dev,
                        ring.ptr.as_ptr(),
                        (self.next_pos - rows) as i32,
                        rows as i32,
                        self.rows.as_mut_ptr().cast(),
                        HOST_TO_DEVICE,
                    )
                },
                "restoring attention window",
            )?;
            self.ring = Some(ring);
            if let Some(start) = started {
                self.restored.take().unwrap().installed(
                    dev,
                    self.rows.len() * size_of::<u16>(),
                    start,
                );
            }
            self.rows = Vec::new();
        }
        let ring = self.ring.as_ref().unwrap();
        require_state!(
            ring.device == dev,
            "attention window device changed (ring on {}, asked for {}, next_pos {})",
            ring.device,
            dev,
            self.next_pos
        );
        Ok(ring)
    }

    fn host_snapshot(&self) -> Result<Self> {
        let rows = if let Some(ring) = &self.ring {
            let n = self.next_pos.min(WINDOW - 1);
            let mut rows = vec![0u16; n * DIM];
            cuda_ok(
                unsafe {
                    ds4_attn_window(
                        ring.device,
                        ring.ptr.as_ptr(),
                        (self.next_pos - n) as i32,
                        n as i32,
                        rows.as_mut_ptr().cast(),
                        DEVICE_TO_HOST,
                    )
                },
                "saving attention window",
            )?;
            rows
        } else {
            self.rows.clone()
        };
        Ok(Self {
            restored: None,
            rows,
            ring: None,
            epoch: 0,
                    tp_ring: None,
                    next_pos: self.next_pos,
        })
    }
}

// A verification block may commit any prefix. Each even-position row can
// become the unpaired half for the next decode at one of the ratio-two sources.
#[derive(Default)]
struct PendingPairs {
    kv: Vec<f32>,
    gates: Vec<f32>,
}

impl PendingPairs {
    fn capture(pos: usize, src: &Source, kv: &[f32], gates: &[f32]) -> Self {
        let mut rows = Self {
            kv: src.pending_kv.clone(),
            gates: src.pending_gate.clone(),
        };
        for (k, g) in kv
            .as_chunks::<DIM>()
            .0
            .iter()
            .zip(gates.as_chunks::<DIM>().0)
            .skip(pos % 2)
            .step_by(2)
        {
            rows.kv.extend_from_slice(k);
            rows.gates.extend_from_slice(g);
        }
        rows
    }
}

struct Verification {
    pos: usize,
    batch: usize,
    pending: HashMap<usize, PendingPairs>,
    /// Device-pooled sources: the pending row before the block and the
    /// block's projections (rollback picks the unpaired row from them).
    pending_dev: HashMap<usize, (Option<PendingRow>, Arc<SharedDev>, Arc<SharedDev>)>,
    /// `WW_TREE_LOWCONF`: the block is a tree (`begin_verify_tree`); `None`
    /// = a chain, every path below unchanged.
    tree: Option<TreeLayout>,
    /// The tree branch being committed (`finish_verify_tree`).
    tree_branch: Option<usize>,
}

use crate::model::spec_tree::Layout as TreeLayout;

#[derive(Default)]
pub struct AttentionState {
    pub(crate) replay_fresh_window: bool,
    replay_window: Option<Dev>,
    prompt_len: usize,
    capacity_limit: usize,
    verify: Option<Verification>,
    windows: HashMap<usize, Window>,
    sources: HashMap<usize, Source>,
    selected: Vec<Vec<i32>>,
    picks: HashMap<i32, GpuBuffer>,
    device_blocks: Option<GpuBuffer>,
    width: usize,
    freqs: HashMap<(i32, bool), (usize, usize, GpuBuffer)>,
    blocks: Vec<Vec<usize>>,
    /// `WW_PEER_PAGES=1`: per compressed source, the peer's copy of its flash
    /// pages and how many rows it holds; lives for one prompt's prefill.
    peer_pages: HashMap<usize, PeerPages>,
}

/// A peer page store and the rows it holds; its bytes count against the
/// global `WW_PEER_PAGES_MIB` budget (concurrent prompts each hold their own).
struct PeerPages {
    dev: Dev,
    rows: usize,
    bytes: usize,
}
static PEER_PAGES_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
fn peer_pages_budget() -> usize {
    static B: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        (crate::env::int_or("WW_PEER_PAGES_MIB", 4096) as usize) << 20
    })
}
impl Drop for PeerPages {
    fn drop(&mut self) {
        PEER_PAGES_BYTES.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

impl AttentionState {
    /// Start a speculative target forward. The device ring retains the prior
    /// window and every tentative row until the caller commits an accepted prefix.
    pub fn begin_verify(&mut self, pos: usize, batch: usize) -> Result<()> {
        require_state!(
            self.verify.is_none(),
            "attention verification already active"
        );
        require_state!(
            (1..=WINDOW + 1).contains(&batch)
                && pos.checked_add(batch).is_some_and(|n| n <= MAX_POS),
            "invalid attention verification block"
        );
        require_state!(
            self.windows.values().all(|w| w.next_pos == pos),
            "discontinuous verification start"
        );
        self.verify = Some(Verification {
            pos,
            batch,
            pending: HashMap::new(),
            pending_dev: HashMap::new(),
            tree: None,
            tree_branch: None,
        });
        Ok(())
    }

    /// `WW_TREE_LOWCONF`: start a tree verification (`spec_tree::Layout`):
    /// `layout.rows()` rows at `pos`, branch k's nodes at rows `1 + k * depth
    /// ..`. Every row attends to the committed history, the anchor and its own
    /// branch's earlier nodes only; positions, compressed rows and window
    /// columns follow the row's level (`tree_decode_eligible` lists the path
    /// this runs on). Commit with `finish_verify_tree`.
    pub(crate) fn begin_verify_tree(&mut self, pos: usize, layout: TreeLayout) -> Result<()> {
        require_state!(!self.replay_fresh_window, "tree verification on a replay window");
        require_state!(
            layout.fits(pos, &SOURCE_RATIOS),
            "tree verification at {pos} would pool a compressed row across branches"
        );
        self.begin_verify(pos, layout.rows())?;
        self.verify.as_mut().unwrap().tree = Some(layout);
        Ok(())
    }

    /// The active tree verification's layout (`None` for a chain).
    pub(crate) fn tree(&self) -> Option<&TreeLayout> {
        self.verify.as_ref().and_then(|v| v.tree.as_ref())
    }

    /// Whether this state may verify a tree at its next step (no replay
    /// window pending, no verification in flight).
    pub(crate) fn tree_ready(&self) -> bool {
        !self.replay_fresh_window && self.verify.is_none() && self.replay_window.is_none()
    }

    /// The rotary position of verification row `r` of a block at `pos`:
    /// `pos + r` for a chain, `pos + level` for a tree row.
    fn row_position(&self, pos: usize, r: usize) -> usize {
        match self.tree() {
            Some(t) => pos + t.level_of(r),
            None => pos + r,
        }
    }

    /// Commit the first `accepted` inputs from the target forward, including
    /// its input anchor when present. Subsequent proposals overwrite the suffix.
    pub fn finish_verify(&mut self, accepted: usize) -> Result<()> {
        let mark = self
            .verify
            .as_ref()
            .ok_or_else(|| state_error("no active attention verification"))?;
        require_state!(
            accepted <= mark.batch,
            "accepted prefix exceeds verified block"
        );
        let verified = mark.pos + mark.batch;
        require_state!(
            self.windows.len() == 40 && self.windows.values().all(|w| w.next_pos == verified),
            "incomplete verification forward"
        );
        if accepted < mark.batch {
            let next = mark.pos + accepted;
            for (&owner, src) in &mut self.sources {
                let (_, ratio) =
                    source(owner).ok_or_else(|| state_error("unknown compressed source"))?;
                if let Some((prior, kv, gates)) = mark.pending_dev.get(&owner) {
                    src.pending_kv.clear();
                    src.pending_gate.clear();
                    src.pending_dev = if ratio == 2 && next % 2 == 1 {
                        // The unpaired row is position next - 1 (a tree:
                        // the committed branch's node at that level).
                        if next - 1 >= mark.pos {
                            let row = tree_pending_row(mark.tree.as_ref(), mark.tree_branch, next - 1 - mark.pos);
                            Some(PendingRow {
                                kv: kv.clone(),
                                gates: gates.clone(),
                                row,
                            })
                        } else {
                            require_state!(prior.is_some(), "missing verified compressor rows");
                            prior.clone()
                        }
                    } else {
                        None
                    };
                } else if ratio == 2 && next % 2 == 1 {
                    let pairs = mark
                        .pending
                        .get(&owner)
                        .ok_or_else(|| state_error("missing verified compressor rows"))?;
                    let start = ((next - 1) / 2 - mark.pos / 2) * DIM;
                    src.pending_kv.clear();
                    src.pending_gate.clear();
                    src.pending_kv
                        .extend_from_slice(&pairs.kv[start..start + DIM]);
                    src.pending_gate
                        .extend_from_slice(&pairs.gates[start..start + DIM]);
                } else {
                    src.pending_kv.clear();
                    src.pending_gate.clear();
                    src.pending_dev = None;
                }
                let rows = next / ratio;
                src.keys.truncate(rows * INDEX_BYTES);
                src.values.truncate(rows * KV_BYTES);
            }
            for w in self.windows.values_mut() {
                w.next_pos = next;
            }
            self.selected.clear();
            self.blocks.clear();
            self.width = 0;
        }
        self.verify = None;
        Ok(())
    }

    /// `WW_TREE_LOWCONF`: commit a tree verification: the anchor plus
    /// `committed - 1` nodes of `branch` (`spec_tree::Walk`). Branch 0 sits
    /// at the chain's rows, so it (and a root miss) commits as a chain. For
    /// a later branch its rows are first moved to the committed positions:
    /// the window-ring slots of every layer, the compressed rows its nodes
    /// completed (index keys and values) and the unpaired compressor row
    /// (`finish_verify` picks it through the layout). Everything after
    /// `pos + committed`, including the other branches' rows, is then
    /// discarded by the ordinary rollback (`finish_verify`): window
    /// `next_pos`, compressed rows truncated to `next / ratio`, picks cleared.
    pub(crate) fn finish_verify_tree(
        &mut self,
        rt: &mut Runtime,
        committed: usize,
        branch: Option<usize>,
    ) -> Result<()> {
        let mark = self
            .verify
            .as_mut()
            .ok_or_else(|| state_error("no active attention verification"))?;
        let tree = mark.tree.clone().ok_or_else(|| state_error("not a tree verification"))?;
        let accepted = committed.saturating_sub(1);
        require_state!(
            committed >= 1 && accepted <= tree.depth() && (accepted == 0 || branch.is_some_and(|k| k < tree.width())),
            "invalid tree commit ({committed} rows, branch {branch:?})"
        );
        mark.tree_branch = branch.filter(|_| accepted > 0);
        let pos = mark.pos;
        if let Some(k) = branch.filter(|&k| k > 0 && accepted > 0) {
            self.compact_tree_branch(rt, &tree, pos, k, accepted)?;
        }
        self.finish_verify(committed)
    }

    /// Move branch `k`'s first `accepted` nodes to positions `pos + 1 ..`:
    /// window-ring slots (one copy launch per device) and the compressed rows
    /// those nodes completed (logical index <- physical index, keys and values,
    /// on the rows' writer device; peer mirrors and copies are invalidated
    /// from the first rewritten row).
    fn compact_tree_branch(
        &mut self,
        rt: &mut Runtime,
        tree: &TreeLayout,
        pos: usize,
        k: usize,
        accepted: usize,
    ) -> Result<()> {
        let plan = tree_commit_plan(tree, pos, k, accepted)
            .ok_or_else(|| state_error("tree branch straddles a compressed row"))?;
        let row_bytes = (DIM * size_of::<u16>()) as u64;
        let mut pairs: std::collections::BTreeMap<i32, Vec<u64>> = std::collections::BTreeMap::new();
        for w in self.windows.values_mut() {
            let ring = w
                .ring
                .as_ref()
                .ok_or_else(|| state_error("tree commit without a device window"))?;
            let base = ring.data::<u8>() as u64;
            let table = pairs.entry(ring.device).or_default();
            for &(dst, src) in &plan.slots {
                table.push(base + dst as u64 * row_bytes);
                table.push(base + src as u64 * row_bytes);
            }
            w.epoch += 1;
        }
        for (device, table) in pairs {
            let words: Vec<f32> = table
                .iter()
                .flat_map(|&v| [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)])
                .collect();
            let rows = (table.len() / 2) as i32;
            rt.on_device(device, |rt| {
                let table = rt.to_device(&words)?;
                cuda_ok(
                    unsafe { ds4_attn_window_rows(device, table.as_ptr().cast(), rows) },
                    "moving committed tree window rows",
                )
            })?;
        }
        for (&owner, src) in &mut self.sources {
            let (_, ratio) = source(owner).ok_or_else(|| state_error("unknown compressed source"))?;
            for &(_, logical, physical) in plan.rows.iter().filter(|m| m.0 == ratio) {
                src.keys.move_row(logical, physical, INDEX_BYTES)?;
                src.values.move_row(logical, physical, KV_BYTES)?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn has_deferred_decoder_window(&self) -> bool {
        self.windows
            .get(&39)
            .is_some_and(|w| w.next_pos > 0 && w.ring.is_none())
    }

    pub(crate) fn decoder_restore_pending(&self) -> bool {
        self.windows
            .iter()
            .any(|(&layer, w)| layer >= FIRST_LOCAL_DECODER && w.restored.is_some())
    }

    pub(crate) fn advance_deferred_windows(&mut self, pos: usize, count: usize) -> Result<()> {
        require_state!(
            self.verify.is_none(),
            "deferred attention during verification"
        );
        for layer in FIRST_LOCAL_DECODER..40 {
            let w = self.windows.entry(layer).or_default();
            require_state!(w.next_pos == pos, "deferred window position changed");
            w.ring = None;
            w.restored = None;
            w.next_pos = pos + count;
            // A live request may rotate at this point. Its placeholder rows are
            // serializable, and expire before its next reusable prefix or output.
            w.rows.resize(w.next_pos.min(WINDOW - 1) * DIM, 0);
            w.rows.fill(0);
        }
        Ok(())
    }

    /// Set the original prompt length once, including when restoring a prefix.
    /// All prefill chunks then share the reference's window-column layout.
    #[cfg(test)]
    fn begin_prefill(&mut self, prompt_len: usize) {
        self.begin_prefill_with_limit(prompt_len, MAX_POS);
    }
    pub fn begin_prefill_with_limit(&mut self, prompt_len: usize, available_positions: usize) {
        self.prompt_len = prompt_len;
        self.capacity_limit = available_positions.clamp(prompt_len, MAX_POS);
    }

    fn window_layout(&self, pos: usize, batch: usize) -> (usize, bool) {
        if pos < self.prompt_len {
            (self.prompt_len.min(WINDOW), false)
        } else if pos == 0 {
            // A standalone first forward also supports single-chunk prefill.
            (batch.min(WINDOW), false)
        } else {
            (WINDOW, true)
        }
    }

    /// Branch at a completed backbone forward. Each resumed request uploads its
    /// own device rows lazily. Top-k selections and candidate blocks belong to
    /// the past chunk and are rebuilt by their source layers on the next call.
    #[cfg(test)]
    pub fn host_snapshot(&self) -> Result<Self> {
        ensure!(self.verify.is_none(), "cannot snapshot active verification");
        fn host_rows(rows: &Rows) -> Result<Rows> {
            let mut copy = Rows::default();
            rows.append_snapshot(copy.packed.for_append())?;
            Ok(copy)
        }
        let sources = self
            .sources
            .iter()
            .map(|(&layer, source)| {
                Ok((
                    layer,
                    Source {
                        values: host_rows(&source.values)?,
                        keys: host_rows(&source.keys)?,
                        pending_kv: source.pending_host()?.0,
                        pending_gate: source.pending_host()?.1,
                        pending_dev: None,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        let windows = self
            .windows
            .iter()
            .map(|(&layer, w)| Ok((layer, w.host_snapshot()?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            sources,
            windows,
            ..Self::default()
        })
    }
}

fn b16(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn normalize(x: &mut [f32], gamma: &[f32]) {
    for row in x.chunks_exact_mut(gamma.len()) {
        let sum: f32 = row.iter().map(|v| v * v).sum();
        let inv = (sum / row.len() as f32 + 1e-20).sqrt().recip();
        for (v, &g) in row.iter_mut().zip(gamma) {
            *v = b16((*v * inv) * g);
        }
    }
}

pub(crate) type Freq = [[f32; 2]; ROPE / 2];
pub(crate) fn rotary_freqs(pos: usize, compressed: bool) -> Freq {
    static BASE: OnceLock<[f32; ROPE / 2]> = OnceLock::new();
    static YARN: OnceLock<[f32; ROPE / 2]> = OnceLock::new();
    let cache = if compressed { &YARN } else { &BASE };
    let rates = cache.get_or_init(|| {
        let base: f64 = if compressed { 160000.0 } else { 10000.0 };
        let corrected =
            |r: f64| ROPE as f64 * (65536.0 / (r * std::f64::consts::TAU)).ln() / (2. * base.ln());
        let low = corrected(32.).floor().max(0.) as f32;
        let high = corrected(1.).ceil().min((ROPE - 1) as f64) as f32;
        std::array::from_fn(|i| {
            let raw = (base as f32).powf((2 * i) as f32 / ROPE as f32).recip();
            if !compressed {
                return raw;
            }
            let smooth = 1. - ((i as f32 - low) / (high - low).max(1e-3)).clamp(0., 1.);
            raw / 16. * (1. - smooth) + raw * smooth
        })
    });
    std::array::from_fn(|i| {
        let (s, c) = (pos as f32 * rates[i]).sin_cos();
        [s, c]
    })
}

fn rotate(row: &mut [f32], freq: &Freq, inverse: bool) {
    let tail = row.len() - ROPE;
    for (pair, &[s, c]) in row[tail..].as_chunks_mut::<2>().0.iter_mut().zip(freq) {
        let (a, b) = (pair[0], pair[1]);
        let s = if inverse { -s } else { s };
        pair[0] = b16(a * c - b * s);
        pair[1] = b16(a * s + b * c);
    }
}

fn pow2(exp: i32) -> f32 {
    f32::from_bits(((exp + 127) as u32) << 23)
}

fn ceil_scale(x: f32) -> f32 {
    // Callers clamp x to a positive normal before scale rounding.
    f32::from_bits(x.to_bits().saturating_add(0x7f_ffff) & 0x7f80_0000)
}

fn e4m3_code(x: f32) -> u8 {
    let a = x.abs().min(448.);
    let mag = if a < 1. / 64. {
        (a * 512.).round_ties_even() as u8
    } else {
        let exp = ((a.to_bits() >> 23) & 255) as i32 - 127;
        let mant = (a * pow2(3 - exp)).round_ties_even() as i32;
        ((exp + 6) * 8 + mant) as u8
    };
    mag | ((x.to_bits() >> 24) as u8 & 128)
}

#[cfg(test)]
fn e4m3(code: u8) -> f32 {
    static VALUES: OnceLock<[f32; 256]> = OnceLock::new();
    VALUES.get_or_init(|| {
        std::array::from_fn(|i| {
            let exp = (i as i32 >> 3) & 15;
            let m = (i & 7) as f32;
            let a = if exp == 0 {
                m / 512.
            } else {
                (1. + m / 8.) * pow2(exp - 7)
            };
            if i & 128 != 0 {
                -a
            } else {
                a
            }
        })
    })[code as usize]
}

fn fp8_scale(group: &[f32]) -> f32 {
    let peak = group.iter().fold(1e-4f32, |m, x| m.max(x.abs()));
    ceil_scale(peak * (1. / 448.))
}

#[cfg(test)]
fn fp8_qdq(row: &mut [f32], block: usize) {
    for group in row.chunks_exact_mut(block) {
        let scale = fp8_scale(group);
        for x in group {
            *x = e4m3(e4m3_code(*x / scale)) * scale;
        }
    }
}

fn pack_values(rows: &[f32], dst: &mut Vec<u8>) {
    dst.reserve(rows.len() / DIM * KV_BYTES);
    for row in rows.as_chunks::<DIM>().0 {
        let mut scales = [0u8; 8];
        for (j, g) in row[..NOPE].as_chunks::<64>().0.iter().enumerate() {
            let scale = fp8_scale(g);
            scales[j] = (scale.to_bits() >> 23) as u8;
            dst.extend(g.iter().map(|&x| e4m3_code(x / scale)));
        }
        for &v in &row[NOPE..] {
            dst.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        dst.extend_from_slice(&scales);
    }
}

fn pack_index_keys(rows: &[f32], dst: &mut Vec<u8>) {
    dst.reserve(rows.len() / INDEX_DIM * INDEX_BYTES);
    for row in rows.as_chunks::<INDEX_DIM>().0 {
        let scale = fp8_scale(row);
        dst.extend(row.iter().map(|&x| e4m3_code(x / scale)));
        dst.extend_from_slice(&scale.to_le_bytes());
    }
}

fn weights(rt: &Runtime, prefix: &str, name: &str, width: usize) -> Result<Vec<f32>> {
    let k = format!("{prefix}.{name}");
    let v = rt.weights.vector(&k)?;
    ensure!(v.len() == width, "{k} must contain {width} values");
    Ok(v)
}

fn linear(
    rt: &mut Runtime,
    prefix: &str,
    name: &str,
    x: &[f32],
    n: usize,
    out: usize,
) -> Result<Vec<f32>> {
    let k = format!("{prefix}.{name}.weight");
    let v = rt.linear(&k, x, n)?;
    ensure!(v.len() == n * out, "{k} output shape mismatch");
    Ok(v)
}

pub(crate) fn project(
    rt: &mut Runtime,
    prefix: &str,
    name: &str,
    x: &Dev,
    batch: usize,
    out: usize,
    groups: usize,
) -> Result<Dev> {
    let k = format!("{prefix}.{name}.weight");
    let result = rt.linear_dev(&k, x, batch, groups)?;
    ensure!(result.len() == batch * out, "{k} output shape mismatch");
    Ok(result)
}

// A frame of angles is shared by every layer on a device with the same RoPE base.
fn device_freqs(
    rt: &mut Runtime,
    state: &mut AttentionState,
    pos: usize,
    n: usize,
    compressed: bool,
) -> Result<*const f32> {
    let key = (rt.device, compressed);
    // `WW_TREE_LOWCONF`: a tree block's rows sit at their levels; its table
    // is cached under a marker no chain block can match (bit 63 + depth).
    let tree = state
        .verify
        .as_ref()
        .filter(|v| v.pos == pos && v.batch == n)
        .and_then(|v| v.tree.as_ref());
    let levels: Option<Vec<usize>> = tree.map(|t| (0..n).map(|r| t.level_of(r)).collect());
    let mark = tree.map_or(pos, |t| pos | 1 << 63 | t.depth() << 56);
    use std::collections::hash_map::Entry;
    let (p, len, freqs) = match state.freqs.entry(key) {
        Entry::Occupied(e) => e.into_mut(),
        Entry::Vacant(e) => e.insert((0, 0, GpuBuffer::new(rt.device)?)),
    };
    if (*p, *len) != (mark, n) {
        let host: Vec<_> = (0..n)
            .map(|r| rotary_freqs(pos + levels.as_ref().map_or(r, |l| l[r]), compressed))
            .collect();
        freqs.writable(&mut rt.moe_cache, std::mem::size_of_val(host.as_slice()), "rotary-frequencies")?;
        freqs.write(&host)?;
        (*p, *len) = (mark, n);
    }
    Ok(freqs.data())
}

fn pool_pairs(
    kv: &[f32],
    gates: &[f32],
    pending_kv: &mut Vec<f32>,
    pending_gate: &mut Vec<f32>,
) -> Vec<f32> {
    let mut pooled = Vec::with_capacity((kv.len() + pending_kv.len()) / (2 * DIM) * DIM);
    for (k, g) in kv
        .as_chunks::<DIM>()
        .0
        .iter()
        .zip(gates.as_chunks::<DIM>().0)
    {
        if pending_kv.is_empty() {
            pending_kv.extend_from_slice(k);
            pending_gate.extend_from_slice(g);
        } else {
            for j in 0..DIM {
                let m = pending_gate[j].max(g[j]);
                let a = (pending_gate[j] - m).exp();
                let b = (g[j] - m).exp();
                pooled.push((pending_kv[j] * a + k[j] * b) / (a + b));
            }
            pending_kv.clear();
            pending_gate.clear();
        }
    }
    pooled
}

pub(crate) fn prefill_gpu_pool_pairs() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| crate::env::var_os("WW_PREFILL_GPU_POOL_PAIRS").is_some_and(|v| v == "1"))
}

fn pair_span(src: &Source, pos: usize, batch: usize) -> Result<(usize, bool)> {
    let carry = pos % 2;
    require_state!(
        batch > 0
            && src.pending_rows() == carry
            && (src.pending_dev.is_some() || src.pending_gate.len() == carry * DIM),
        "inconsistent pending compressor row at {pos}"
    );
    Ok(((carry + batch) / 2, (carry + batch) % 2 != 0))
}

fn device_pool_pairs(
    rt: &mut Runtime,
    src: &Source,
    kv: &Dev,
    gates: &Dev,
    pos: usize,
    batch: usize,
) -> Result<(Option<Dev>, PendingPairs)> {
    let (pairs, has_tail) = pair_span(src, pos, batch)?;
    let pooled = if pairs != 0 {
        let carry = if src.pending_kv.is_empty() {
            None
        } else {
            Some(rt.to_device(&[src.pending_kv.as_slice(), src.pending_gate.as_slice()].concat())?)
        };
        let mut pooled = rt.buffer(pairs * DIM)?;
        cuda_ok(
            unsafe {
                ds4_attn_pool_pairs(
                    rt.device,
                    kv.as_ptr(),
                    gates.as_ptr(),
                    carry.as_ref().map_or(ptr::null(), Dev::as_ptr),
                    pairs as i32,
                    pooled.as_mut_ptr(),
                )
            },
            "pooling resident compressor pairs",
        )?;
        Some(pooled)
    } else {
        None
    };
    let pending = if has_tail {
        let last = (batch - 1) * DIM;
        PendingPairs {
            kv: rt.to_host_range(kv, last, DIM)?,
            gates: rt.to_host_range(gates, last, DIM)?,
        }
    } else {
        PendingPairs::default()
    };
    Ok((pooled, pending))
}

#[allow(clippy::too_many_arguments)]
fn append_source(
    rt: &mut Runtime,
    src: &mut Source,
    prefix: &str,
    x: &Dev,
    pos: usize,
    batch: usize,
    ratio: usize,
    owner: usize,
    verify: Option<&mut Verification>,
    resident: bool,
) -> Result<()> {
    require_state!(
        src.keys.len() == pos / ratio * INDEX_BYTES && src.values.len() == pos / ratio * KV_BYTES,
        "discontinuous compressed cache at {pos}"
    );
    // Device-pair decode keeps both projections as pending rows across steps:
    // they stay off the per-step arena (`WW_DECODE_ARENA=2`).
    let pair_decode = ratio == 2 && resident && rt.gpu_pair_pool && decode_device_pairs() && !rt.target_prefill;
    require_state!(
        verify.as_ref().is_none_or(|v| v.tree.is_none()) || (resident && (ratio == 1 || pair_decode)),
        "tree verification needs GPU compression and device pairs"
    );
    // `WW_DENSE_GROUPED=1` (decode): when `wgate` follows (ratio != 1), it
    // and `wkv` read the same `x` and run in one grouped launch, with the same
    // allocation lifetime as below.
    let mut grouped_gates = None;
    let grouped = if ratio != 1 && rt.dense_grouped_on() && !rt.target_prefill {
        let names = [format!("{prefix}.compressor.wkv.weight"), format!("{prefix}.compressor.wgate.weight")];
        let jobs = [
            GroupedProjection { name: &names[0], row: 0, batch },
            GroupedProjection { name: &names[1], row: 0, batch },
        ];
        if pair_decode {
            rt.step_outliving(|rt| rt.linear_dev_grouped(x, &jobs))?
        } else {
            rt.linear_dev_grouped(x, &jobs)?
        }
    } else {
        None
    };
    let kv = if let Some(mut pair) = grouped {
        grouped_gates = pair.pop();
        let kv = pair.pop().context("grouped compressor.wkv output")?;
        ensure!(
            kv.len() == batch * DIM && grouped_gates.as_ref().is_some_and(|g| g.len() == batch * DIM),
            "grouped compressor output shape mismatch"
        );
        kv
    } else if pair_decode {
        rt.step_outliving(|rt| project(rt, prefix, "compressor.wkv", x, batch, DIM, 1))?
    } else {
        project(rt, prefix, "compressor.wkv", x, batch, DIM, 1)?
    };
    if ratio == 1 && resident {
        // `WW_TREE_LOWCONF`: a tree row's compressed row is rotated at its level.
        if let Some(tree) = verify.as_ref().and_then(|v| v.tree.as_ref()) {
            let rotary = (0..batch).map(|r| pos + tree.level_of(r)).collect();
            return append_resident_at(rt, src, prefix, kv, pos, batch, ratio, Some(rotary));
        }
        return append_resident(rt, src, prefix, kv, pos, batch, ratio);
    }
    let mut latent = if ratio == 1 {
        rt.to_host(&kv)?
    } else {
        // Directly after `compressor.wkv` on the same `x` (quantized input reused on prompts).
        let gates = if let Some(g) = grouped_gates.take() {
            g
        } else {
            let k = format!("{prefix}.compressor.wgate.weight");
            let g = if pair_decode {
                rt.step_outliving(|rt| rt.linear_dev_reuse(&k, x, batch, 1))?
            } else {
                rt.linear_dev_reuse(&k, x, batch, 1)?
            };
            ensure!(g.len() == batch * DIM, "{k} output shape mismatch");
            g
        };
        if pair_decode {
            return device_pairs_decode(rt, src, prefix, kv, gates, pos, batch, owner, verify);
        }
        src.materialize_pending()?;
        if ratio == 2
            && resident
            && rt.target_prefill
            && !rt.verification
            && verify.is_none()
            && rt.gpu_pair_pool
        {
            let (pooled, pending) = device_pool_pairs(rt, src, &kv, &gates, pos, batch)?;
            drop((gates, kv));
            if let Some(latent) = pooled {
                let n = latent.len() / DIM;
                append_resident(rt, src, prefix, latent, pos, n, ratio)?;
            }
            // A snapshot or verification can reuse the original projected
            // orphan. Publish it only after the complete pair append succeeds.
            src.pending_kv = pending.kv;
            src.pending_gate = pending.gates;
            return Ok(());
        }
        let kv = rt.to_host(&kv)?;
        let gates = rt.to_host(&gates)?;
        if let Some(mark) = verify {
            mark.pending
                .insert(owner, PendingPairs::capture(pos, src, &kv, &gates));
        }
        pool_pairs(&kv, &gates, &mut src.pending_kv, &mut src.pending_gate)
    };
    if latent.is_empty() {
        return Ok(());
    }
    if resident {
        let n = latent.len() / DIM;
        let latent = rt.to_device(&latent)?;
        return append_resident(rt, src, prefix, latent, pos, n, ratio);
    }
    normalize(
        &mut latent,
        &weights(rt, prefix, "compressor.norm.weight", DIM)?,
    );
    let n = latent.len() / DIM;
    let mut keys = linear(rt, prefix, "indexer.wk", &latent, n, INDEX_DIM)?;
    keys.iter_mut().for_each(|v| *v = b16(*v));
    normalize(
        &mut keys,
        &weights(rt, prefix, "indexer.k_norm.weight", INDEX_DIM)?,
    );
    for (i, (key, value)) in keys
        .as_chunks_mut::<INDEX_DIM>()
        .0
        .iter_mut()
        .zip(latent.as_chunks_mut::<DIM>().0)
        .enumerate()
    {
        let freq = rotary_freqs((pos / ratio + i) * ratio, true);
        rotate(key, &freq, false);
        rotate(value, &freq, false);
    }
    pack_index_keys(&keys, src.keys.packed.for_append());
    pack_values(&latent, src.values.packed.for_append());
    Ok(())
}

/// Decode-side pair pooling on the device (`WW_DECODE_DEVICE_PAIRS=1`): no
/// host copies of the projections. The unpaired row stays a row of the
/// retained projection; a verification keeps the block's projections so a
/// rollback can point the pending row at the right one.
#[allow(clippy::too_many_arguments)]
fn device_pairs_decode(
    rt: &mut Runtime,
    src: &mut Source,
    prefix: &str,
    kv: Dev,
    gates: Dev,
    pos: usize,
    batch: usize,
    owner: usize,
    verify: Option<&mut Verification>,
) -> Result<()> {
    let (pairs, has_tail) = pair_span(src, pos, batch)?;
    let tree = verify.as_ref().and_then(|v| v.tree.clone());
    let tree = tree.as_ref();
    let kv = Arc::new(SharedDev(kv));
    let gates = Arc::new(SharedDev(gates));
    // Host pending rows (a prompt ended on an odd position) move to the device.
    let uploaded;
    let carry: (*const f32, *const f32) = match &src.pending_dev {
        Some(p) => p.pointers(),
        None if !src.pending_kv.is_empty() => {
            uploaded = rt.to_device(&[src.pending_kv.as_slice(), src.pending_gate.as_slice()].concat())?;
            unsafe { (uploaded.as_ptr(), uploaded.as_ptr().add(DIM)) }
        }
        None => (ptr::null(), ptr::null()),
    };
    let pooled = if pairs != 0 {
        let mut pooled = rt.buffer(pairs * DIM)?;
        cuda_ok(
            unsafe {
                ds4_attn_pool_pairs_split(
                    rt.device,
                    kv.0.as_ptr(),
                    gates.0.as_ptr(),
                    carry.0,
                    carry.1,
                    pairs as i32,
                    pooled.as_mut_ptr(),
                )
            },
            "pooling decode compressor pairs",
        )?;
        Some(pooled)
    } else {
        None
    };
    if let Some(mark) = verify {
        let prior = match &src.pending_dev {
            Some(p) => Some(p.clone()),
            // Rollback copies live until the verification finishes or longer.
            None if !src.pending_kv.is_empty() => Some(PendingRow {
                kv: Arc::new(SharedDev(rt.step_outliving(|rt| rt.to_device(&src.pending_kv))?)),
                gates: Arc::new(SharedDev(rt.step_outliving(|rt| rt.to_device(&src.pending_gate))?)),
                row: 0,
            }),
            None => None,
        };
        mark.pending_dev.insert(owner, (prior, kv.clone(), gates.clone()));
    }
    // `WW_TREE_LOWCONF`: pair j ends at row `2j + 1 - pos % 2`; a tree pair
    // is rotated at the level of that row (its logical index).
    let rotary = tree.map(|t| {
        (0..pairs)
            .map(|j| {
                let logical = pos + t.level_of(2 * j + 1 - pos % 2);
                ((logical + 1) / 2 - 1) * 2
            })
            .collect()
    });
    src.pending_kv.clear();
    src.pending_gate.clear();
    src.pending_dev = has_tail.then(|| PendingRow {
        kv: kv.clone(),
        gates: gates.clone(),
        row: batch - 1,
    });
    if let Some(latent) = pooled {
        append_resident_at(rt, src, prefix, latent, pos, pairs, 2, rotary)?;
    }
    Ok(())
}

fn gpu_compress() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_GPU_COMPRESS").is_some_and(|v| v == "1"))
}

fn append_resident(
    rt: &mut Runtime,
    src: &mut Source,
    prefix: &str,
    latent: Dev,
    pos: usize,
    n: usize,
    ratio: usize,
) -> Result<()> {
    append_resident_at(rt, src, prefix, latent, pos, n, ratio, None)
}

/// `append_resident` with explicit rotary positions per appended row
/// (`WW_TREE_LOWCONF` tree rows: their levels); `None` = the row index's.
#[allow(clippy::too_many_arguments)]
fn append_resident_at(
    rt: &mut Runtime,
    src: &mut Source,
    prefix: &str,
    mut latent: Dev,
    pos: usize,
    n: usize,
    ratio: usize,
    rotary: Option<Vec<usize>>,
) -> Result<()> {
    if let Some(r) = &rotary {
        require_state!(r.len() == n, "tree rotary positions for {} of {n} compressed rows", r.len());
    }
    let g = rt.vector_ptr(&format!("{prefix}.compressor.norm.weight"), DIM)?;
    cuda_ok(
        unsafe { ds4_attn_normalize_raw(rt.device, latent.as_mut_ptr(), g, n as i32) },
        "normalizing compressed values",
    )?;
    let mut keys = project(rt, prefix, "indexer.wk", &latent, n, INDEX_DIM, 1)?;
    let g = rt.vector_ptr(&format!("{prefix}.indexer.k_norm.weight"), INDEX_DIM)?;
    cuda_ok(
        unsafe { ds4_attn_normalize(rt.device, keys.as_mut_ptr(), g, INDEX_DIM as i32, n as i32) },
        "normalizing compressed index keys",
    )?;
    let host: Vec<_> = (0..n)
        .map(|i| rotary_freqs(rotary.as_ref().map_or((pos / ratio + i) * ratio, |r| r[i]), true))
        .collect();
    let freqs = rt.to_device(host.as_flattened().as_flattened())?;
    for (x, width) in [(&mut keys, INDEX_DIM), (&mut latent, DIM)] {
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    rt.device,
                    x.as_mut_ptr(),
                    ptr::null_mut(),
                    freqs.as_ptr(),
                    1,
                    width as i32,
                    0,
                    0,
                    n as i32,
                )
            },
            "rotating compressed source rows",
        )?;
    }
    let values = src.values.prepare_tail(rt, n * KV_BYTES)?;
    let target = src.keys.prepare_tail(rt, n * INDEX_BYTES)?;
    cuda_ok(
        unsafe {
            ds4_attn_pack_compressed(
                rt.device,
                latent.as_ptr(),
                keys.as_ptr(),
                values,
                target,
                n as i32,
            )
        },
        "packing compressed source rows",
    )?;
    src.values.finish_append(rt.device, n * KV_BYTES);
    src.keys.finish_append(rt.device, n * INDEX_BYTES);
    Ok(())
}

// Rank only when the visible prefix exceeds the budget. Keep position order for
// attention's accumulation, with earlier positions first on equal scores.
fn best(scores: &[f32], limit: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..scores.len()).collect();
    if ids.len() > limit {
        ids.select_nth_unstable_by(limit, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        ids.truncate(limit);
        ids.sort_unstable();
    }
    ids
}

fn candidate_blocks(scores: &[f32]) -> Vec<usize> {
    if scores.len() <= TOP_BLOCKS * BLOCK {
        return Vec::new();
    }
    let mut peaks: Vec<_> = scores
        .chunks(BLOCK)
        .map(|g| g.iter().copied().fold(f32::NEG_INFINITY, f32::max))
        .collect();
    *peaks.last_mut().unwrap() = f32::INFINITY;
    best(&peaks, TOP_BLOCKS)
}

fn source(layer: usize) -> Option<(usize, usize)> {
    match layer {
        2..=7 => Some((2, 2)),
        8..=13 => Some((8, 2)),
        14..=19 => Some((14, 2)),
        20..=39 => Some((20, 1)),
        _ => None,
    }
}

/// The compression ratios of the sources above (`spec_tree::Layout::fits`);
/// `source_ratios_cover_every_source` checks it against `source`.
const SOURCE_RATIOS: [usize; 2] = [2, 1];

/// `WW_TREE_LOWCONF` commit of branch `k`'s first `accepted` nodes (pure;
/// `compact_tree_branch` executes it on every layer's ring and every source).
#[derive(Debug, PartialEq)]
struct TreeCommitPlan {
    /// Window-ring slot moves (dst, src), the same in every layer.
    slots: Vec<(usize, usize)>,
    /// Compressed-row moves (ratio, logical index, physical index) kept by the
    /// commit (logical index below `(pos + 1 + accepted) / ratio`).
    rows: Vec<(usize, usize, usize)>,
}

/// The moves of `TreeCommitPlan`; `None` if a branch would straddle a
/// compressed row (never at a position `begin_verify_tree` accepted).
fn tree_commit_plan(tree: &TreeLayout, pos: usize, k: usize, accepted: usize) -> Option<TreeCommitPlan> {
    let next = pos + 1 + accepted;
    let slots = (1..=accepted)
        .map(|level| ((pos + level) % (2 * WINDOW), (pos + tree.row(k, level)) % (2 * WINDOW)))
        .collect();
    let mut rows = Vec::new();
    for ratio in SOURCE_RATIOS {
        for (logical, physical) in tree.compressed_rows(k, pos, ratio)? {
            if logical < next / ratio {
                rows.push((ratio, logical, physical));
            }
        }
    }
    Some(TreeCommitPlan { slots, rows })
}

/// The verification row holding the unpaired compressor row at `level`
/// (offset from the block start) after a commit: a tree's committed branch's
/// node, else the chain row `level`.
fn tree_pending_row(tree: Option<&TreeLayout>, branch: Option<usize>, level: usize) -> usize {
    match (tree, branch) {
        (Some(t), Some(k)) if level > 0 => t.row(k, level),
        _ => level,
    }
}

/// A runtime submits all attention operations to each card's default stream.
/// Scratch can be reused immediately by the next chunk or another session.
#[derive(Default)]
pub(crate) struct Workspace(HashMap<i32, GpuBuffer>);
impl Workspace {
    /// Device bytes of this workspace's buffer on `device` (the
    /// `WW_PROMPT_LANES` accounting; both lanes own one workspace each).
    pub(crate) fn device_bytes(&self, device: i32) -> usize {
        self.0
            .get(&device)
            .map_or(0, |b| unsafe { ds4_attn_capacity(b.ptr.as_ptr()) })
    }
}
fn scratch(rt: &mut Runtime, bytes: usize) -> Result<*mut c_void> {
    use std::collections::hash_map::Entry;
    let buf = match rt.attention_scratch.0.entry(rt.device) {
        Entry::Occupied(e) => e.into_mut(),
        Entry::Vacant(e) => e.insert(GpuBuffer::new(rt.device)?),
    };
    buf.writable(&mut rt.moe_cache, bytes, "attention-workspace")?;
    Ok(buf.ptr.as_ptr())
}

#[allow(clippy::too_many_arguments)]
fn select(
    rt: &mut Runtime,
    state: &mut AttentionState,
    owner: usize,
    ratio: usize,
    prefix: &str,
    layer: usize,
    x: &Dev,
    qr: &Dev,
    pos: usize,
    n: usize,
    freqs: *const f32,
    cp: Option<&mut cp_index::Batch>,
    sel: Option<&mut index_batch::Batch>,
    pre: Option<PreIndex>,
) -> Result<()> {
    // `WW_PREFILL_COPY_HIDE`: every picks writer goes through here.
    crate::copy_hide::picks_written();
    let max_len = (pos + n) / ratio;
    state.selected.clear();
    let gpu = gpu_index();
    if gpu {
        state.width = max_len.min(TOP);
        if state.width != 0 {
            use std::collections::hash_map::Entry;
            let ids = match state.picks.entry(rt.device) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(GpuBuffer::new(rt.device)?),
            };
            ids.writable(&mut rt.moe_cache, n * state.width * size_of::<i32>(), "index-candidates")?;
        }
    }
    if layer == CANDIDATE_LAYER {
        if gpu && max_len > TOP_BLOCKS * BLOCK {
            if state.device_blocks.is_none() {
                state.device_blocks = Some(GpuBuffer::new(rt.device)?);
            }
            state
                .device_blocks
                .as_ref()
                .unwrap()
                .writable(&mut rt.moe_cache, n * TOP_BLOCKS * size_of::<i32>(), "index-blocks")?;
        } else {
            state.device_blocks = None;
        }
        state.blocks.clear();
    }
    if max_len <= TOP {
        if gpu {
            if state.width != 0 {
                let ids = &state.picks[&rt.device];
                cuda_ok(
                    unsafe {
                        ds4_attn_index_ids(
                            rt.device,
                            ids.data(),
                            state.width as i32,
                            pos as i32,
                            ratio as i32,
                            n as i32,
                        )
                    },
                    "building causal index rows",
                )?;
            }
            return Ok(());
        }
        state.selected = (0..n)
            .map(|t| (0..((pos + t + 1) / ratio) as i32).collect())
            .collect();
        if layer == CANDIDATE_LAYER {
            state.blocks.resize_with(n, Vec::new);
        }
        return Ok(());
    }
    let PreIndex { q: pre_q, w: pre_w } = pre.unwrap_or_default();
    let mut q = match pre_q {
        Some(q) => q,
        None => project(
            rt,
            prefix,
            "indexer.wq_b",
            qr,
            n,
            INDEX_HEADS * INDEX_DIM,
            1,
        )?,
    };
    let mut w = match pre_w {
        Some(w) => w,
        None => project(rt, prefix, "indexer.weights_proj", x, n, INDEX_HEADS, 1)?,
    };
    require_state!(
        q.len() == n * INDEX_HEADS * INDEX_DIM && w.len() == n * INDEX_HEADS,
        "index projection shape mismatch"
    );
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                q.as_mut_ptr(),
                ptr::null_mut(),
                freqs,
                INDEX_HEADS as i32,
                INDEX_DIM as i32,
                INDEX_DIM as i32,
                0,
                n as i32,
            )
        },
        "rotating and quantizing index queries",
    )?;
    let keys = &mut state
        .sources
        .get_mut(&owner)
        .ok_or_else(|| state_error("missing index key source"))?
        .keys;
    let peer_id = if gpu
        && rt.tp_index
        && rt.target_prefill
        && layer < CANDIDATE_LAYER
        && n >= 128
        && max_len >= 16384
    {
        keys.peer_identity()
    } else {
        0
    };
    // `WW_CP_INDEX=1`: long decode scans split by key block across both GPUs
    // (exact). Grouped decode queues the session into the layer's batch (one
    // exchange per layer); otherwise it runs at once. Unavailable splits fall
    // back to the owner-only scan below.
    if gpu && peer_id == 0 && cp_index::eligible(rt, layer, max_len) {
        let picks = state
            .picks
            .get(&rt.device)
            .ok_or_else(|| state_error("missing GPU index output"))?
            .data::<i32>();
        let blocks = state
            .device_blocks
            .as_mut()
            .filter(|_| layer == CANDIDATE_LAYER)
            .map_or(ptr::null_mut(), |v| v.data::<i32>());
        let mode = cp_score_mode(index_score_mode(false, max_len, n, false));
        let deferred = cp.is_some();
        let mut local = None;
        let batch = match cp {
            Some(batch) => batch,
            None => local.insert(cp_index::Batch::new(layer, ratio)),
        };
        let queued = cp_index::queue(rt, batch, keys, owner, pos, n, max_len, q, w, picks, blocks, mode)?;
        if !deferred {
            for done in cp_index::run_layer(rt, batch)? {
                keys.cp.mark_synced(done.synced);
            }
        }
        match queued {
            Ok(()) => return Ok(()),
            Err((q_back, w_back)) => (q, w) = (q_back, w_back),
        }
    }
    let keys = keys.on(rt.device, Some(&mut rt.moe_cache))?;
    if gpu {
        let picks = state
            .picks
            .get(&rt.device)
            .ok_or_else(|| state_error("missing GPU index output"))?
            .data::<i32>();
        let blocks = state
            .device_blocks
            .as_mut()
            .map_or(ptr::null_mut(), |v| v.data::<i32>());
        // `WW_INDEX_SELECT_BATCH=1`: grouped decode queues the session's
        // tiles; the layer's sessions are selected together after the span
        // loop, before the grouped attention launch reads the picks.
        if let Some(batch) = sel.filter(|_| peer_id == 0 && !rt.target_prefill) {
            let tiles = index_tiles(rt.target_prefill, layer, pos, n, ratio, max_len);
            if index_batch::batchable(&tiles) {
                require_state!(
                    tiles.iter().all(|t| !t.filtered) || !blocks.is_null(),
                    "missing GPU candidate blocks"
                );
                let jobs = index_batch::session_jobs(
                    &tiles,
                    layer,
                    pos,
                    ratio,
                    keys,
                    q.as_ptr(),
                    w.as_ptr(),
                    blocks,
                    picks,
                );
                index_batch::queue(batch, jobs, q, w);
                return Ok(());
            }
            index_batch::count_unbatched();
        }
        return device_select(
            rt, layer, pos, n, ratio, max_len, keys, &q, &w, blocks, picks, peer_id,
        );
    }
    // Tile host scores to keep long-context prefill scratch bounded. After layer
    // 20, only the 2048 winning eight-token blocks need scoring.
    let filtered_width = TOP_BLOCKS * BLOCK;
    require_state!(
        layer <= CANDIDATE_LAYER || state.blocks.len() == n,
        "missing causal index candidates"
    );
    let mut t = 0;
    while t < n {
        let filtering = layer > CANDIDATE_LAYER && !state.blocks[t].is_empty();
        let bound = if filtering { filtered_width } else { max_len };
        let mut rows = (INDEX_CALL_POSITIONS / bound).max(1).min(n - t);
        if layer > CANDIDATE_LAYER {
            rows = (0..rows)
                .take_while(|&j| (!state.blocks[t + j].is_empty()) == filtering)
                .count();
        }
        let width = if filtering {
            filtered_width
        } else {
            (pos + t + rows) / ratio
        };
        let mut ids = Vec::new();
        if filtering {
            ids.reserve(rows * width);
            for (j, blocks) in state.blocks[t..t + rows].iter().enumerate() {
                let visible = (pos + t + j + 1) / ratio;
                for &block in blocks {
                    for id in block * BLOCK..(block + 1) * BLOCK {
                        ids.push(if id < visible { id as i32 } else { -1 });
                    }
                }
            }
        }
        let mode = index_score_mode(rt.target_prefill, width, rows, filtering);
        let mut bytes =
            (rows * width * size_of::<f32>()).next_multiple_of(256) * (1 + usize::from(filtering));
        if matches!(mode, 3 | 4) {
            bytes += unsafe { ds4_attn_fp8_query_bytes(rows as i32) };
        }
        let work = scratch(rt, bytes)?;
        let mut scores = vec![0.; rows * width];
        cuda_ok(
            unsafe {
                ds4_attn_scores(
                    rt.device,
                    work,
                    keys,
                    q.as_ptr().add(t * INDEX_HEADS * INDEX_DIM),
                    w.as_ptr().add(t * INDEX_HEADS),
                    if filtering { ids.as_ptr() } else { ptr::null() },
                    width as i32,
                    rows as i32,
                    scores.as_mut_ptr(),
                    mode,
                )
            },
            "scoring compressed index keys",
        )?;
        for (j, row) in scores.chunks_exact(width).enumerate() {
            let visible = (pos + t + j + 1) / ratio;
            let row = if filtering { row } else { &row[..visible] };
            if layer == CANDIDATE_LAYER {
                state.blocks.push(candidate_blocks(row));
            }
            let selected = best(row, TOP)
                .into_iter()
                .map(|p| {
                    if filtering {
                        ids[j * width + p]
                    } else {
                        p as i32
                    }
                })
                .collect();
            state.selected.push(selected);
        }
        t += rows;
    }
    Ok(())
}

/// `WW_TREE_LOWCONF`: `select` for a tree block (`begin_verify_tree`).
///
/// Every group of rows is selected as the chain it is: group 0 = the anchor
/// and branch 0 (rows `0..=depth` at `pos`, physically a chain), group k =
/// branch k's nodes (`depth` rows at `pos + 1`, exactly the shape a decode
/// step anchored at branch k's candidate would select). The selection
/// kernels are today's (`device_select_ptr`, never queued into the batched
/// selection); what changes is the data they see:
///
/// - Logical compressed indices a branch's nodes complete
///   (`Layout::compressed_rows`) hold that branch's index keys while the
///   branch is selected: the keys are copied in from their physical rows
///   (`append_source` numbers rows by physical position) and branch 0's are
///   restored afterwards. Branch 0 needs no copy (physical = logical).
/// - The branch's picks of those logical indices are rewritten to the
///   physical rows (`ds4_attn_tree_remap_picks`), so the attention gather
///   reads the branch's own compressed values. Order is kept: tentative rows
///   sort after every committed row in both numberings.
///
/// Requires the long-context regime (more than `TOP` visible rows, checked):
/// the short path (`index_ids`) is never taken for a tree.
#[allow(clippy::too_many_arguments)]
fn select_tree(
    rt: &mut Runtime,
    state: &mut AttentionState,
    owner: usize,
    ratio: usize,
    prefix: &str,
    layer: usize,
    x: &Dev,
    qr: &Dev,
    pos: usize,
    n: usize,
    freqs: *const f32,
    pre: Option<PreIndex>,
    tree: &TreeLayout,
) -> Result<()> {
    crate::copy_hide::picks_written();
    // Every group spans the anchor plus `depth` levels.
    let logical_len = (pos + 1 + tree.depth()) / ratio;
    require_state!(
        gpu_index() && n == tree.rows() && logical_len > TOP,
        "tree index selection needs GPU selection past the top-k budget"
    );
    state.selected.clear();
    state.width = TOP;
    {
        use std::collections::hash_map::Entry;
        let ids = match state.picks.entry(rt.device) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(GpuBuffer::new(rt.device)?),
        };
        ids.writable(&mut rt.moe_cache, n * TOP * size_of::<i32>(), "index-candidates")?;
    }
    if layer == CANDIDATE_LAYER {
        if logical_len > TOP_BLOCKS * BLOCK {
            if state.device_blocks.is_none() {
                state.device_blocks = Some(GpuBuffer::new(rt.device)?);
            }
            state
                .device_blocks
                .as_ref()
                .unwrap()
                .writable(&mut rt.moe_cache, n * TOP_BLOCKS * size_of::<i32>(), "index-blocks")?;
        } else {
            state.device_blocks = None;
        }
        state.blocks.clear();
    }
    let PreIndex { q: pre_q, w: pre_w } = pre.unwrap_or_default();
    let mut q = match pre_q {
        Some(q) => q,
        None => project(rt, prefix, "indexer.wq_b", qr, n, INDEX_HEADS * INDEX_DIM, 1)?,
    };
    let w = match pre_w {
        Some(w) => w,
        None => project(rt, prefix, "indexer.weights_proj", x, n, INDEX_HEADS, 1)?,
    };
    require_state!(
        q.len() == n * INDEX_HEADS * INDEX_DIM && w.len() == n * INDEX_HEADS,
        "index projection shape mismatch"
    );
    // `freqs` holds each row's level (`device_freqs`).
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                q.as_mut_ptr(),
                ptr::null_mut(),
                freqs,
                INDEX_HEADS as i32,
                INDEX_DIM as i32,
                INDEX_DIM as i32,
                0,
                n as i32,
            )
        },
        "rotating and quantizing index queries",
    )?;
    let keys = state
        .sources
        .get_mut(&owner)
        .ok_or_else(|| state_error("missing index key source"))?
        .keys
        .on(rt.device, Some(&mut rt.moe_cache))?;
    let data = unsafe { ds4_attn_data(keys) }.cast::<u8>();
    let picks = state
        .picks
        .get(&rt.device)
        .ok_or_else(|| state_error("missing GPU index output"))?
        .data::<i32>();
    let blocks = state
        .device_blocks
        .as_mut()
        .map_or(ptr::null_mut(), |v| v.data::<i32>());
    let device = rt.device;
    let copy = |dst: usize, src: usize, rows: usize| {
        cuda_ok(
            unsafe {
                ds4_attn_tree_copy(
                    device,
                    data.add(dst * INDEX_BYTES).cast(),
                    data.add(src * INDEX_BYTES).cast(),
                    rows * INDEX_BYTES,
                )
            },
            "moving tree index keys",
        )
    };
    // Branch 0's keys at the logical indices, saved once per layer.
    let mut saved: Option<(usize, usize, Dev)> = None;
    let mut result = Ok(());
    for k in 0..tree.width() {
        let (gpos, start, rows) = if k == 0 {
            (pos, 0, 1 + tree.depth())
        } else {
            let (start, rows) = tree.group(k);
            (pos + 1, start, rows)
        };
        let map = if k == 0 {
            Vec::new()
        } else {
            tree.compressed_rows(k, pos, ratio)
                .ok_or_else(|| state_error("tree branch straddles a compressed row"))?
        };
        if let Some(&(first, _)) = map.first() {
            require_state!(
                map.iter().enumerate().all(|(i, &(l, _))| l == first + i),
                "non-contiguous tree compressed rows"
            );
            if saved.is_none() {
                let mut keep = rt.buffer(map.len() * INDEX_BYTES / 4)?;
                cuda_ok(
                    unsafe {
                        ds4_attn_tree_copy(
                            device,
                            keep.as_mut_ptr().cast(),
                            data.add(first * INDEX_BYTES).cast(),
                            map.len() * INDEX_BYTES,
                        )
                    },
                    "saving tree index keys",
                )?;
                saved = Some((first, map.len(), keep));
            }
            for &(l, p) in &map {
                copy(l, p, 1)?;
            }
        }
        result = device_select_ptr(
            rt,
            layer,
            gpos,
            rows,
            ratio,
            (gpos + rows) / ratio,
            keys,
            unsafe { q.as_ptr().add(start * INDEX_HEADS * INDEX_DIM) },
            unsafe { w.as_ptr().add(start * INDEX_HEADS) },
            if blocks.is_null() { blocks } else { unsafe { blocks.add(start * TOP_BLOCKS) } },
            unsafe { picks.add(start * TOP) },
            0,
        );
        if result.is_err() {
            break;
        }
        if let Some(&(first, _)) = map.first() {
            // At most `MAX_DEPTH` (2) rows per branch and source.
            require_state!(map.len() <= 2, "tree branch completes {} compressed rows", map.len());
            let to = |i: usize| map.get(i).map_or(-1, |&(_, p)| p as i32);
            cuda_ok(
                unsafe {
                    ds4_attn_tree_remap_picks(
                        device,
                        picks.add(start * TOP),
                        (rows * TOP) as i32,
                        first as i32,
                        map.len() as i32,
                        to(0),
                        to(1),
                    )
                },
                "remapping tree index picks",
            )?;
        }
    }
    if let Some((first, rows, keep)) = saved {
        cuda_ok(
            unsafe {
                ds4_attn_tree_copy(
                    device,
                    data.add(first * INDEX_BYTES).cast(),
                    keep.as_ptr().cast(),
                    rows * INDEX_BYTES,
                )
            },
            "restoring tree index keys",
        )?;
    }
    result
}

pub(crate) fn prefill_index_mma() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_PREFILL_INDEX_MMA").is_some_and(|v| v == "1"))
}

/// `WW_DECODE_INDEX_MMA`: 1 = tensor-core scorer (mode 2), 3 = mode 2 plus the
/// multi-row scorer on dense multi-row scans; anything else is off.
fn decode_index_mma_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    if let Some(v) = crate::runtime_flags::DECODE_INDEX_MMA.get() {
        return v as u8;
    }
    *LEVEL.get_or_init(|| parse_decode_index_mma(crate::env::var_os("WW_DECODE_INDEX_MMA").as_deref()))
}

pub(crate) fn parse_decode_index_mma(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()) {
        Some("1") => 1,
        Some("3") => 3,
        _ => 0,
    }
}

pub(crate) fn decode_index_mma() -> bool {
    decode_index_mma_level() != 0
}

/// `WW_INDEX_SCORE_EPILOGUE`: 2 = the multi-row scorer (mode 5) runs the
/// quad-relay epilogue (mode 6, same bits), 3 = the relay without the column
/// permutation (mode 7, same bits); anything else keeps mode 5's.
fn index_score_epilogue() -> u8 {
    static VALUE: OnceLock<u8> = OnceLock::new();
    if let Some(v) = crate::runtime_flags::INDEX_SCORE_EPILOGUE.get() {
        return v as u8;
    }
    *VALUE.get_or_init(|| parse_index_score_epilogue(crate::env::var_os("WW_INDEX_SCORE_EPILOGUE").as_deref()))
}

pub(crate) fn parse_index_score_epilogue(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()) {
        Some("2") => 2,
        Some("3") => 3,
        _ => 1,
    }
}

/// The multi-row scorer's epilogue: only mode 5 has a second one.
fn with_score_epilogue(mode: i32, epilogue: u8) -> i32 {
    match (mode, epilogue) {
        (INDEX_MODE_MULTIROW, 2) => INDEX_MODE_MULTIROW_RELAY,
        (INDEX_MODE_MULTIROW, 3) => INDEX_MODE_MULTIROW_INPLACE,
        _ => mode,
    }
}

/// Decode score mode for one call. The multi-row scorer needs a dense key
/// stream shared by at least two rows (gathered candidate rows differ per
/// row) within the per-call position cap; everything else runs mode 2.
fn decode_score_mode(level: u8, width: usize, rows: usize, filtered: bool) -> i32 {
    if level == 3
        && !filtered
        && rows >= 2
        && width >= MULTIROW_MIN_WIDTH
        && width.saturating_mul(rows) <= INDEX_CALL_POSITIONS
    {
        INDEX_MODE_MULTIROW
    } else {
        2
    }
}

/// Context-parallel scans give every row its own key stream and use mode 2's
/// kernel, which the multi-row mode reproduces bit for bit.
fn cp_score_mode(mode: i32) -> i32 {
    if matches!(mode, INDEX_MODE_MULTIROW | INDEX_MODE_MULTIROW_RELAY | INDEX_MODE_MULTIROW_INPLACE) { 2 } else { mode }
}

pub(crate) fn prefill_index_fp8() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_PREFILL_INDEX_FP8").is_some_and(|v| v == "1"))
}

pub(crate) fn prefill_batched_mqa() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_PREFILL_BATCHED_MQA").is_some_and(|v| v == "1"))
}

fn batched_mqa_tile(width: usize, rows: usize, filtered: bool) -> bool {
    // The single-query kernel wins small scans. Four-query tiles amortize query
    // setup and share keys on long, dense scans with at least 1M query/key pairs.
    !filtered && rows >= 4 && width >= 16_384 && width.saturating_mul(rows) >= 1_048_576
}

fn index_score_mode(target_prefill: bool, width: usize, rows: usize, filtered: bool) -> i32 {
    static PACKED: OnceLock<bool> = OnceLock::new();
    if target_prefill && prefill_batched_mqa() {
        if batched_mqa_tile(width, rows, filtered) {
            4
        } else {
            3
        }
    } else if target_prefill && prefill_index_fp8() {
        3
    } else if target_prefill && prefill_index_mma() {
        2
    } else if !target_prefill && decode_index_mma() {
        // `WW_DECODE_INDEX_MMA=1`: decode scores keys with the same tensor-core
        // scorer as prompts (the scalar FP32 scorer grows with context length).
        // `=3` shares each key tile between a session's rows (same bits).
        with_score_epilogue(decode_score_mode(decode_index_mma_level(), width, rows, filtered), index_score_epilogue())
    } else {
        i32::from(
            *PACKED.get_or_init(|| crate::env::var_os("WW_PACKED_INDEX").is_none_or(|v| v != "0")),
        )
    }
}

/// `WW_TREE_LOWCONF`: whether a `width` x `depth` tree may verify at block
/// start `pos` on this boot's decode path. Trees run only on the production
/// grouped decode attention (grouped launches, rotations and window writes,
/// tensor-core cores, GPU index selection, GPU compression with device
/// pairs), never on the TP decode attention, the CP index split or captured
/// decode graphs; only past the top-k budget of every source (each branch is
/// then selected over more than `TOP` rows, `select_tree`); and only where
/// every branch's compressed rows pool its own nodes (`Layout::fits`:
/// `pos` odd, else `Skip::Parity`).
pub(crate) fn tree_decode_eligible(
    rt: &Runtime,
    pos: usize,
    width: usize,
    depth: usize,
) -> std::result::Result<(), crate::model::spec_tree::Skip> {
    use crate::model::spec_tree::Skip;
    let device_pairs = rt.gpu_pair_pool && decode_device_pairs();
    let path = group_attn()
        && group_rot()
        && group_win()
        && fast_attention()
        && gpu_index()
        && gpu_compress()
        && device_pairs
        && !decode_tp()
        && !cp_index::enabled()
        && !crate::decode_graph::enabled();
    if !path {
        return Err(Skip::Other);
    }
    tree_position_ok(pos, width, depth)
}

/// The position part of `tree_decode_eligible` (pure): past the top-k budget
/// of every source (ratio 2: more than `TOP` + 16 compressed rows before the
/// block, i.e. `pos >= 1,057`), and every branch's compressed rows pooled from
/// its own nodes (`Layout::fits`: the anchor at an odd position, else
/// `Skip::Parity`).
fn tree_position_ok(pos: usize, width: usize, depth: usize) -> std::result::Result<(), crate::model::spec_tree::Skip> {
    use crate::model::spec_tree::{Layout, Skip};
    if pos < 2 * (TOP + 16) + 1 {
        return Err(Skip::Other);
    }
    let shape = Layout::new(depth, (0..width as u32).map(|k| vec![k; depth]).collect()).map_err(|_| Skip::Other)?;
    if shape.fits(pos, &SOURCE_RATIOS) {
        Ok(())
    } else {
        Err(Skip::Parity)
    }
}

fn gpu_index() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_GPU_INDEX").is_some_and(|v| v == "1"))
}

/// One `ds4_attn_index_select` call of `device_select`: rows [t, t + rows)
/// of the span, scanned at `width` keys (candidate positions when filtered).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct IndexTile {
    pub t: usize,
    pub rows: usize,
    pub width: usize,
    pub filtered: bool,
    pub score_mode: i32,
}

/// The scan tiles of one span's selection. Each tile scores at most
/// `INDEX_CALL_POSITIONS` positions, except prompt v2 tiles
/// (`WW_PROMPT_INDEX_V2`), which fill their workspace budget instead.
fn index_tiles(target_prefill: bool, layer: usize, pos: usize, n: usize, ratio: usize, max_len: usize) -> Vec<IndexTile> {
    plan_index_tiles(
        layer,
        pos,
        n,
        ratio,
        max_len,
        |width, rows, filtered| index_score_mode(target_prefill, width, rows, filtered),
        prompt_index::config().filter(|_| target_prefill),
    )
}

/// `index_tiles` with the score mode policy and the prompt v2 configuration
/// as inputs. A dense tile (not candidate-filtered, not layer 20, which also
/// writes the candidate blocks) whose mode would be 3 becomes a v2 tile with
/// as many rows as `v2.budget` holds at `max_len` keys.
fn plan_index_tiles(
    layer: usize,
    pos: usize,
    n: usize,
    ratio: usize,
    max_len: usize,
    score_mode: impl Fn(usize, usize, bool) -> i32,
    v2: Option<prompt_index::Config>,
) -> Vec<IndexTile> {
    let block_span = TOP_BLOCKS * BLOCK;
    // Layers after 20 use its candidate blocks only when the individual row
    // exceeds the block budget. A tile may straddle that boundary in prefill.
    let start_filtered = ((block_span + 1) * ratio - 1).saturating_sub(pos).min(n);
    let mut tiles = Vec::new();
    let mut t = 0;
    while t < n {
        let filtered = layer > CANDIDATE_LAYER && t >= start_filtered;
        let end = if layer > CANDIDATE_LAYER && !filtered {
            start_filtered
        } else {
            n
        };
        let bound = if filtered { block_span } else { max_len };
        let mut rows = (INDEX_CALL_POSITIONS / bound).max(1).min(end - t);
        let mut width = if filtered {
            block_span
        } else {
            (pos + t + rows) / ratio
        };
        let mut score_mode = score_mode(width, rows, filtered);
        if let Some(v2) = v2.filter(|_| !filtered && layer != CANDIDATE_LAYER && score_mode == 3) {
            rows = prompt_index::rows(max_len, v2.budget).min(end - t);
            width = (pos + t + rows) / ratio;
            score_mode = v2.mode;
        }
        tiles.push(IndexTile { t, rows, width, filtered, score_mode });
        t += rows;
    }
    tiles
}

#[allow(clippy::too_many_arguments)]
fn device_select(
    rt: &mut Runtime,
    layer: usize,
    pos: usize,
    n: usize,
    ratio: usize,
    max_len: usize,
    keys: *const c_void,
    q: &Dev,
    w: &Dev,
    blocks: *mut i32,
    picks: *mut i32,
    peer_id: u64,
) -> Result<()> {
    device_select_ptr(rt, layer, pos, n, ratio, max_len, keys, q.as_ptr(), w.as_ptr(), blocks, picks, peer_id)
}

/// `device_select` over raw query / weight rows (the tree groups' row
/// ranges, `select_tree`). Same launches as before the split.
#[allow(clippy::too_many_arguments)]
fn device_select_ptr(
    rt: &mut Runtime,
    layer: usize,
    pos: usize,
    n: usize,
    ratio: usize,
    max_len: usize,
    keys: *const c_void,
    q: *const f32,
    w: *const f32,
    blocks: *mut i32,
    picks: *mut i32,
    peer_id: u64,
) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let tiles: Vec<_> = index_tiles(rt.target_prefill, layer, pos, n, ratio, max_len)
        .into_iter()
        .map(|v| (v.t, v.rows, v.width, v.filtered, v.score_mode))
        .collect();
    let mut workspace_bytes = 0;
    for &(_, rows, width, filtered, score_mode) in &tiles {
        let mut bytes = 0;
        cuda_ok(
            unsafe {
                ds4_attn_scan_bytes(
                    width as i32,
                    rows as i32,
                    score_mode,
                    (layer == CANDIDATE_LAYER && !blocks.is_null()).into(),
                    &mut bytes,
                )
            },
            "sizing index sort scratch",
        )?;
        workspace_bytes = workspace_bytes.max(bytes);
        require_state!(
            !filtered || !blocks.is_null(),
            "missing GPU candidate blocks"
        );
    }
    // Every tile is submitted to this device's default stream. The workspace
    // belongs to this call until the last launch and is then recyclable by
    // the next operation on that stream.
    let mut work = rt.buffer(workspace_bytes.div_ceil(4))?;
    let mut remote = if peer_id != 0 && tiles.len() >= 2 {
        peer_index::Scan::begin(
            rt,
            peer_id,
            keys,
            max_len,
            workspace_bytes,
            tiles.iter().map(|v| v.1).max().unwrap(),
        )?
    } else {
        None
    };
    for (i, (t, rows, width, filtered, score_mode)) in tiles.into_iter().enumerate() {
        if let Some(peer) = remote.as_ref().filter(|_| i % 2 == 1) {
            if unsafe {
                peer.tile(
                    q.add(t * INDEX_HEADS * INDEX_DIM),
                    w.add(t * INDEX_HEADS),
                    width,
                    pos + t,
                    ratio,
                    rows,
                    picks.add(t * TOP),
                    score_mode,
                )?
            } {
                continue;
            }
            remote.take().unwrap().abandon()?;
        }
        cuda_ok(
            unsafe {
                let b = if blocks.is_null() || !(filtered || layer == CANDIDATE_LAYER) {
                    blocks
                } else {
                    blocks.add(t * TOP_BLOCKS)
                };
                ds4_attn_index_select(
                    rt.device,
                    work.as_mut_ptr().cast(),
                    keys,
                    q.add(t * INDEX_HEADS * INDEX_DIM),
                    w.add(t * INDEX_HEADS),
                    if filtered { b } else { ptr::null() },
                    width as i32,
                    (pos + t) as i32,
                    ratio as i32,
                    rows as i32,
                    picks.add(t * TOP),
                    if layer == CANDIDATE_LAYER {
                        b
                    } else {
                        ptr::null_mut()
                    },
                    score_mode,
                )
            },
            "ranking index keys on GPU",
        )?;
    }
    if let Some(peer) = remote {
        peer.finish()?;
    }
    Ok(())
}

pub(crate) fn flash_prefill() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::env::var_os("WW_FLASHINFER_PREFILL").is_some_and(|v| v == "1"))
}

pub(crate) fn fast_attention() -> bool {
    static FAST: OnceLock<bool> = OnceLock::new();
    *FAST.get_or_init(|| crate::env::var_os("WW_FAST_ATTN").is_some_and(|v| v == "1"))
}

/// Each span owns its causal state. The projections operate on concatenated
/// rows, keeping every sequence's rotary positions and KV selections local.
pub(crate) struct Span<'a> {
    pub state: &'a mut AttentionState,
    pub pos: usize,
    pub rows: usize,
    pub error: &'a mut Option<anyhow::Error>,
}
/// The last KV source owns both compressed KV and a full sliding window.
pub(crate) fn write_last_source(
    rt: &mut Runtime,
    state: &mut AttentionState,
    pos: usize,
    batch: usize,
    x: &Dev,
    retain: usize,
) -> Result<()> {
    let owner = FIRST_LOCAL_DECODER - 1;
    let prefix = format!("layers.{owner}.attn");
    require_state!(
        state.verify.is_none() && state.windows.get(&owner).map_or(0, |w| w.next_pos) == pos,
        "discontinuous replay KV write"
    );
    let src = state.sources.entry(owner).or_default();
    if state.capacity_limit > 0 {
        src.values
            .plan(state.prompt_len, state.capacity_limit, 1, KV_BYTES);
        src.keys
            .plan(state.prompt_len, state.capacity_limit, 1, INDEX_BYTES);
    }
    append_source(
        rt,
        src,
        &prefix,
        x,
        pos,
        batch,
        1,
        owner,
        None,
        gpu_compress(),
    )?;
    let mut kv = project(rt, &prefix, "wkv", x, batch, DIM, 1)?;
    let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
    cuda_ok(
        unsafe { ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, batch as i32) },
        "normalizing replay window",
    )?;
    let kept = batch.min(2 * WINDOW);
    let start = pos + batch - kept;
    let freqs = device_freqs(rt, state, start, kept, true)?;
    let mut packed = rt.buffer(kept * DIM / 2)?;
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                kv.as_mut_ptr().add((batch - kept) * DIM),
                packed.as_mut_ptr().cast(),
                freqs,
                1,
                DIM as i32,
                64,
                0,
                kept as i32,
            )
        },
        "packing replay window",
    )?;
    let window = state.windows.entry(owner).or_default();
    window.epoch += 1;
    let ring = window.on(rt.device, Some(&mut rt.moe_cache))?;
    cuda_ok(
        unsafe {
            ds4_attn_window(
                rt.device,
                ring.ptr.as_ptr(),
                start as i32,
                kept as i32,
                packed.as_mut_ptr().cast(),
                DEVICE_TO_DEVICE,
            )
        },
        "writing replay window",
    )?;
    let skipped = batch - retain;
    window.next_pos = pos + skipped;
    // A live rotation may have installed a timing marker for a discarded
    // window. Materialize it once so its recorded transfer can finish.
    for w in state
        .windows
        .iter_mut()
        .filter(|(l, w)| **l >= FIRST_LOCAL_DECODER && w.restored.is_some())
        .map(|(_, w)| w)
    {
        w.on(rt.device, Some(&mut rt.moe_cache))?;
    }
    state.advance_deferred_windows(pos, skipped)?;
    if retain != 0 {
        state.replay_window =
            Some(rt.slice(&packed, (kept - retain) * DIM / 2, retain * DIM / 2)?);
        state.replay_fresh_window = true;
    }
    Ok(())
}

/// A small read-only kernel input of the grouped decode attention: today's
/// legacy-stream upload into a fresh buffer, or (`WW_UPLOAD_STREAM=attn`) a
/// ring slot written on the copy stream that the legacy stream has already
/// been made to wait for. Either way the same bytes; hold it until every
/// consumer is enqueued (the slot's drop marks it reusable after them).
enum Staged {
    Legacy(Dev),
    Stream(crate::upload_stream::Slot),
}

impl Staged {
    fn as_ptr(&self) -> *const f32 {
        match self {
            Staged::Legacy(d) => d.as_ptr(),
            Staged::Stream(s) => s.as_ptr(),
        }
    }
}

/// Every caller is on `forward_group`'s grouped decode path (`grouping`
/// requires `!target_prefill`); the check here keeps prompt chunks on the
/// legacy upload even if a future caller is not.
fn stage_upload(rt: &mut Runtime, words: &[f32]) -> Result<Staged> {
    if crate::upload_stream::attn() && !rt.target_prefill {
        if let Some(slot) = crate::upload_stream::stage(rt.device, words)? {
            return Ok(Staged::Stream(slot));
        }
    }
    Ok(Staged::Legacy(rt.to_device(words)?))
}

/// Floats per row of a rotary angle table (`rotary_freqs`, ROPE / 2 pairs).
#[cfg(test)]
pub(crate) fn rotary_row_floats() -> usize {
    size_of::<Freq>() / size_of::<f32>()
}

/// Bytes of one grouped sparse-attention descriptor.
#[cfg(test)]
pub(crate) fn fast_tok_bytes() -> usize {
    size_of::<FastTok>()
}

pub fn forward_dev(
    rt: &mut Runtime,
    state: &mut AttentionState,
    layer: usize,
    pos: usize,
    x: &Dev,
    batch: usize,
) -> Result<Dev> {
    let mut error = None;
    let out = forward_group(
        rt,
        layer,
        x,
        &mut [Span {
            state,
            pos,
            rows: batch,
            error: &mut error,
        }],
    )?;
    if let Some(error) = error {
        return Err(error);
    }
    Ok(out)
}
/// `WW_DENSE_GROUPED=1`: one span's index projections, computed for all
/// spans of a decode layer at once (`grouped_index_projections`); `None`
/// fields run in `select` as before.
#[derive(Default)]
pub(crate) struct PreIndex {
    q: Option<Dev>,
    w: Option<Dev>,
}

#[cfg(test)]
/// The per-layer launch inventory of the decode attention path that matters
/// for grouping its dense projections: every projection with its input and
/// output, plus the non-dense steps that produce a projection's input
/// (docs/notes/dense-grouped-launches-2026-12-07.md §1–2 has file:line for each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tensor {
    /// The layer input `x` (all rows, or one span's rows), final at layer entry.
    X,
    /// `wq_a`'s output before the query norm.
    QueryLatent,
    /// The same buffer after `q_norm` (in place).
    QueryLatentNormed,
    /// `wq_b`'s output (the attention queries, split across the GPUs).
    Query,
    /// `wkv`'s output (window keys).
    WindowKeys,
    /// The compressor projections (`compressor.wkv` / `wgate`).
    CompressorRows,
    /// The pooled, normalized compressed latent (`append_resident`).
    CompressedLatent,
    /// The index projections (queries, weights, keys).
    IndexRows,
    /// The rotated attention output.
    AttentionOut,
    /// `wo_a`'s output.
    DownLatent,
    /// `wo_b`'s output (the layer's attention result).
    LayerOut,
}
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LaunchKind {
    /// Packed MXFP8 `ds_project` on this device (`prepare` + `mx_project` + `mx_sum`).
    Packed,
    /// BF16 / FP32 `ds_project` on this device (`stable_dot` + `mx_sum`).
    Dot,
    /// Row-split across both GPUs (`ds_tp_project*`): never grouped.
    TensorParallel,
    /// Not a dense projection (norms, pooling, the attention core).
    Other,
}
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    /// Once per layer over all rows of the step.
    Layer,
    /// Once per session (span) over its rows; groups across spans.
    Span,
}
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Launch {
    pub(crate) name: &'static str,
    pub(crate) input: Tensor,
    pub(crate) output: Tensor,
    pub(crate) kind: LaunchKind,
    pub(crate) scope: Scope,
}
#[cfg(test)]
/// In issue order for a compressed, indexed decode layer under the
/// production flags (`WW_TP_DENSE=1`, grouped attention, GPU compression).
pub(crate) const DECODE_LAUNCHES: [Launch; 14] = {
    use LaunchKind::*;
    use Scope::*;
    use Tensor::*;
    [
        Launch { name: "wq_a", input: X, output: QueryLatent, kind: Packed, scope: Layer },
        Launch { name: "q_norm", input: QueryLatent, output: QueryLatentNormed, kind: Other, scope: Layer },
        Launch { name: "wq_b", input: QueryLatentNormed, output: Query, kind: TensorParallel, scope: Layer },
        Launch { name: "wkv", input: X, output: WindowKeys, kind: Packed, scope: Layer },
        Launch { name: "kv_norm/qkv_prep", input: WindowKeys, output: WindowKeys, kind: Other, scope: Layer },
        Launch { name: "compressor.wkv", input: X, output: CompressorRows, kind: Dot, scope: Span },
        Launch { name: "compressor.wgate", input: X, output: CompressorRows, kind: Dot, scope: Span },
        Launch { name: "compressor pool", input: CompressorRows, output: CompressedLatent, kind: Other, scope: Span },
        Launch { name: "indexer.wk", input: CompressedLatent, output: IndexRows, kind: Dot, scope: Span },
        Launch { name: "indexer.wq_b", input: QueryLatentNormed, output: IndexRows, kind: Packed, scope: Span },
        Launch { name: "indexer.weights_proj", input: X, output: IndexRows, kind: Dot, scope: Span },
        Launch { name: "attention core", input: IndexRows, output: AttentionOut, kind: Other, scope: Layer },
        Launch { name: "wo_a", input: AttentionOut, output: DownLatent, kind: TensorParallel, scope: Layer },
        Launch { name: "wo_b", input: DownLatent, output: LayerOut, kind: TensorParallel, scope: Layer },
    ]
};
#[cfg(test)]
/// The largest groups an inventory allows. Launch `b` may join the group led
/// by the earlier launch `a` when both are local projections of the same
/// kernel family and scope that read the same tensor, and the last writer of
/// that tensor comes before `a` (so every member's input is final at `a`'s
/// issue point and no member reads another member's output). Span-scoped
/// projections group across the layer's spans, so a span-scoped launch is a
/// group on its own. Names in issue order; layer-scoped singletons dropped.
pub(crate) fn dense_groups(launches: &[Launch]) -> Vec<Vec<&'static str>> {
    let last_writer = |t: Tensor, before: usize| launches[..before].iter().rposition(|l| l.output == t);
    let mut groups: Vec<Vec<&'static str>> = Vec::new();
    let mut taken = vec![false; launches.len()];
    for (i, a) in launches.iter().enumerate() {
        if taken[i] || !matches!(a.kind, LaunchKind::Packed | LaunchKind::Dot) {
            continue;
        }
        taken[i] = true;
        let mut group = vec![a.name];
        for (j, b) in launches.iter().enumerate().skip(i + 1) {
            let same = b.kind == a.kind && b.input == a.input && b.scope == a.scope;
            // The input's last writer before `b` is also before `a`.
            if !taken[j] && same && last_writer(b.input, j) == last_writer(a.input, i) {
                group.push(b.name);
                taken[j] = true;
            }
        }
        if group.len() > 1 || a.scope == Scope::Span {
            groups.push(group);
        }
    }
    groups
}
#[cfg(test)]
/// The groups `WW_DENSE_GROUPED=1` launches (each must lie inside one of
/// `dense_groups(&DECODE_LAUNCHES)`), with the scope of one launch: per layer,
/// across the layer's spans, or within one span.
pub(crate) const IMPLEMENTED_GROUPS: [(&[&str], &str); 4] = [
    (&["wq_a", "wkv"], "layer"),
    (&["indexer.wq_b"], "across spans"),
    (&["indexer.weights_proj"], "across spans"),
    (&["compressor.wkv", "compressor.wgate"], "per span"),
];

/// `WW_DENSE_GROUPED=1` (decode): `wq_a` and `wkv` on `x` in one grouped
/// launch. `None`: the caller runs `wq_a` (and later `wkv`) as before.
fn grouped_wq_a_wkv(rt: &mut Runtime, prefix: &str, x: &Dev, batch: usize, has_kv: bool) -> Result<Option<(Dev, Dev)>> {
    if !rt.dense_grouped_on() || rt.target_prefill || !has_kv {
        return Ok(None);
    }
    let (wq_a, wkv) = (format!("{prefix}.wq_a.weight"), format!("{prefix}.wkv.weight"));
    let jobs = [
        GroupedProjection { name: &wq_a, row: 0, batch },
        GroupedProjection { name: &wkv, row: 0, batch },
    ];
    let Some(mut out) = rt.linear_dev_grouped(x, &jobs)? else {
        return Ok(None);
    };
    let kv = out.pop().context("grouped wkv output")?;
    let qr = out.pop().context("grouped wq_a output")?;
    ensure!(qr.len() == batch * 1280 && kv.len() == batch * DIM, "grouped wq_a/wkv output shape mismatch");
    Ok(Some((qr, kv)))
}

/// `WW_DENSE_GROUPED=1` (decode, two or more spans): every span's index
/// query (`indexer.wq_b` on its rows of the normalized `qr`) in one grouped
/// launch and every span's index weights (`indexer.weights_proj` on its rows
/// of `x`) in another, for the spans whose `select` will project (the same
/// `layer` and `(pos + rows) / ratio > TOP` test). Both inputs are final here:
/// `q_norm` ran before the TP `wq_b` launch, and nothing in the span loop
/// writes `x` or `qr`. Indexed like `spans`; all `None` when not applicable.
fn grouped_index_projections(
    rt: &mut Runtime,
    layer: usize,
    prefix: &str,
    x: &Dev,
    qr: &Dev,
    spans: &[Span<'_>],
) -> Result<Vec<Option<PreIndex>>> {
    let mut out: Vec<Option<PreIndex>> = spans.iter().map(|_| None).collect();
    if !rt.dense_grouped_on() || rt.target_prefill || spans.len() < 2 {
        return Ok(out);
    }
    let Some((owner, ratio)) = source(layer) else {
        return Ok(out);
    };
    if !(layer == owner || [24, 28, 32, 36].contains(&layer)) {
        return Ok(out);
    }
    let rows: usize = spans.iter().map(|s| s.rows).sum();
    if x.len() != rows * HIDDEN || qr.len() != rows * 1280 {
        return Ok(out);
    }
    let mut members = Vec::new();
    let mut start = 0;
    for (i, s) in spans.iter().enumerate() {
        if s.error.is_none() && (s.pos + s.rows) / ratio > TOP {
            members.push((i, start, s.rows));
        }
        start += s.rows;
    }
    if members.len() < 2 {
        return Ok(out);
    }
    let (wq_b, weights) = (format!("{prefix}.indexer.wq_b.weight"), format!("{prefix}.indexer.weights_proj.weight"));
    let q_jobs: Vec<_> = members.iter().map(|&(_, row, batch)| GroupedProjection { name: &wq_b, row, batch }).collect();
    let w_jobs: Vec<_> = members.iter().map(|&(_, row, batch)| GroupedProjection { name: &weights, row, batch }).collect();
    let (q, w) = rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Indexer, |rt| -> Result<_> {
        Ok((rt.linear_dev_grouped(qr, &q_jobs)?, rt.linear_dev_grouped(x, &w_jobs)?))
    })?;
    let mut q = q.map(Vec::into_iter);
    let mut w = w.map(Vec::into_iter);
    for &(i, _, _) in &members {
        out[i] = Some(PreIndex {
            q: q.as_mut().and_then(Iterator::next),
            w: w.as_mut().and_then(Iterator::next),
        });
    }
    Ok(out)
}

pub(crate) fn forward_group(
    rt: &mut Runtime,
    layer: usize,
    x: &Dev,
    spans: &mut [Span<'_>],
) -> Result<Dev> {
    let batch: usize = spans.iter().map(|s| s.rows).sum();
    ensure!(
        layer < 40 && batch > 0 && x.len() == batch * HIDDEN,
        "invalid grouped attention shape"
    );
    let prefix = format!("layers.{layer}.attn");
    let _q_range = crate::runtime::phase::range(c"attn_q");
    // `WW_DENSE_GROUPED=1` (decode): `wkv` reads the same `x` as `wq_a` and
    // nothing before its old launch point writes `x`, so both run in one
    // grouped launch here. The raw window keys are normalized where `wkv`
    // used to run (`grouped_kv` takes its place below and in the TP path).
    let has_kv = !(spans.len() == 1 && spans[0].state.replay_window.is_some());
    let gamma = rt.vector_ptr(&format!("{prefix}.q_norm.weight"), 1280)?;
    // `WW_HOP_FUSION_TP_INPUT=direct` (R4-9 §10.13): when the `wq_b` call
    // below takes the fused TP path, the q norm (the last writer of `qr`)
    // also stores it into the peer's TP-input landing and the fused call
    // signals instead of pushing. Null (no store) otherwise.
    let q_remote = if !rt.target_prefill {
        rt.tp_input_target(&format!("{prefix}.wq_b.weight"), batch)
    } else {
        ptr::null_mut()
    };
    // `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): the q norm runs in the
    // last CTA of the `wq_a` projection's split sum (same rows, gamma,
    // remote); `q_normed` then skips its own launch below.
    let mut q_normed = false;
    let (mut qr, mut grouped_kv) = match grouped_wq_a_wkv(rt, &prefix, x, batch, has_kv)? {
        Some((qr, kv)) => (qr, Some(kv)),
        None => {
            let tail = (qkv_prep_fuse() && !rt.target_prefill).then(|| {
                crate::decode_fuse::Tail::new(unsafe { ds4_attn_qnorm_tail(rt.device, gamma, q_remote, batch as i32) })
            });
            let qr = project(rt, &prefix, "wq_a", x, batch, 1280, 1)?;
            q_normed = tail.is_some_and(crate::decode_fuse::Tail::finish);
            (qr, None)
        }
    };
    // `WW_REUSE_QUANT=1`: on prompts the window-key projection follows the
    // query projection directly and reuses its quantized copy of `x` (the two
    // are independent; the wq_b projection in between used to overwrite it).
    let mut early_kv = if crate::runtime::Runtime::reuse_quant()
        && rt.target_prefill
        && batch > 128
        && !(spans.len() == 1 && spans[0].state.replay_window.is_some())
    {
        let k = format!("{prefix}.wkv.weight");
        let mut kv = rt.linear_dev_reuse(&k, x, batch, 1)?;
        ensure!(kv.len() == batch * DIM, "{k} output shape mismatch");
        let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
        cuda_ok(
            unsafe { ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, batch as i32) },
            "normalizing window keys",
        )?;
        Some(kv)
    } else {
        None
    };
    if !q_normed {
        cuda_ok(
            unsafe { normalize_q(qkv_prep_fuse(), rt.device, qr.as_mut_ptr(), gamma, batch, q_remote) },
            "normalizing attention query projection",
        )?;
    }
    if crate::hop::tp_input_direct() {
        crate::hop::note_direct(
            crate::hop::DIRECT_TP_INPUT,
            (!q_remote.is_null()).then_some(crate::hop::DirectRecord {
                device: rt.device,
                key: 1280,
                ptr: qr.as_ptr() as usize,
                rows: batch,
            }),
        );
    }
    // Review m1: the record must not outlive the `wq_b` call it was made for
    // (a `?` inside `linear_dev` before `ParallelDense::project` would leave
    // it for a later TP call, e.g. a drafter's): cleared when this guard
    // drops, right after the call below and on every early return.
    let tp_record = crate::hop::tp_input_direct().then(|| crate::hop::DirectSlotGuard(crate::hop::DIRECT_TP_INPUT));
    #[cfg(feature = "flashinfer-prefill")]
    // Round 7 (2026-11-28) turned the split off in steps that also decode
    // ("the peer is busy with the decoders' layers"; one mixed run, TTFT
    // +5-7 %). A performance choice, not a correctness one: the prompt chunk
    // runs to completion before the step's decode group is issued, on the
    // same per-device streams. `WW_HEAD_PARALLEL_MIXED` (on with
    // `WW_PROMPT_ORDER=arrival`) keeps it on in those steps
    // (docs/notes/prompt-arrival-order-2026-12-08.md).
    if crate::runtime::head_parallel_prefill()
        && rt.target_prefill
        && (!rt.moe_cache.decoders_active() || crate::model::prompt_order::head_parallel_mixed())
        && flash_prefill()
        && batch > 128
        && spans.len() == 1
        && spans[0].error.is_none()
        && spans[0].state.replay_window.is_none()
        && rt.head_parallel_ready(&prefix)
    {
        if let Some((q_home, q_peer)) =
            rt.linear_dev_split(&format!("{prefix}.wq_b.weight"), &qr, batch, q_bf16())?
        {
            crate::runtime::phase::count(crate::runtime::phase::HEAD_PARALLEL_LAYERS);
            return forward_head_parallel(
                rt,
                layer,
                &prefix,
                x,
                &qr,
                q_home,
                q_peer,
                &mut spans[0],
                early_kv.take(),
            );
        }
    }
    if decode_tp()
        && !rt.target_prefill
        && rt.tp_decode_ready(&prefix)
        && group_attn()
        && group_rot()
        && group_win()
        && fast_attention()
        && spans
            .iter()
            .all(|s| s.error.is_none() && s.pos >= 64 && s.state.replay_window.is_none() && s.state.tree().is_none())
    {
        rt.decode_tp_active = true;
        let split = rt.linear_dev_split(&format!("{prefix}.wq_b.weight"), &qr, batch, false);
        rt.decode_tp_active = false;
        if let Some((q_home, q_peer)) = split? {
            return forward_group_tp(rt, layer, &prefix, x, &qr, q_home, q_peer, spans, early_kv.take(), grouped_kv.take());
        }
    }
    let q = project(rt, &prefix, "wq_b", &qr, batch, HEADS * DIM, 1);
    drop(tp_record);
    let mut q = q?;
    // Decode: the sessions' attention cores are collected into one grouped
    // launch per kernel; each span's window update and output rotation
    // follow it.
    let grouping = group_attn() && !rt.target_prefill;
    // Grouped rotations: every span on the tensor-core decode path (no
    // replay window, past the scalar-kernel prefix) has its queries rotated,
    // its window rows packed and its outputs rotated in one launch each.
    let rotations = grouping
        && group_rot()
        && has_kv
        && fast_attention()
        && spans
            .iter()
            .all(|s| s.error.is_none() && s.pos >= 64 && s.state.replay_window.is_none());
    let fuse = qkv_prep_fuse();
    // `WW_QKV_PREP_FUSE=1`: the key norm runs inside `qkv_prep` below.
    let deferred_kv_norm = defer_kv_norm(fuse, rotations, early_kv.is_some());
    let mut kv = if !has_kv {
        None
    } else if let Some(kv) = early_kv.take() {
        Some(kv)
    } else {
        let mut kv = match grouped_kv.take() {
            Some(kv) => kv,
            None => project(rt, &prefix, "wkv", x, batch, DIM, 1)?,
        };
        if !deferred_kv_norm {
            let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
            cuda_ok(
                unsafe {
                    ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, batch as i32)
                },
                "normalizing window keys",
            )?;
        }
        Some(kv)
    };
    let mut o = rt.buffer(q.len())?;
    let mut start = 0;
    let mut packed_all = None;
    let mut step_freqs = None;
    if rotations {
        let compressed = source(layer).is_some();
        let mut host: Vec<f32> = Vec::with_capacity(batch * ROPE);
        for s in spans.iter() {
            for r in 0..s.rows {
                for pair in rotary_freqs(s.state.row_position(s.pos, r), compressed) {
                    host.extend_from_slice(&pair);
                }
            }
        }
        let freqs = stage_upload(rt, &host)?;
        let mut packed = rt.buffer(batch * DIM / 2)?;
        if deferred_kv_norm {
            let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
            cuda_ok(
                unsafe {
                    ds4_attn_qkv_prep(
                        rt.device,
                        q.as_mut_ptr(),
                        HEADS as i32,
                        kv.as_mut().unwrap().as_mut_ptr(),
                        gamma,
                        packed.as_mut_ptr().cast(),
                        freqs.as_ptr(),
                        batch as i32,
                    )
                },
                "normalizing window keys, rotating queries and packing windows (grouped)",
            )?;
        } else {
            cuda_ok(
                unsafe {
                    ds4_attn_transform(
                        rt.device,
                        q.as_mut_ptr(),
                        ptr::null_mut(),
                        freqs.as_ptr(),
                        HEADS as i32,
                        DIM as i32,
                        0,
                        0,
                        batch as i32,
                    )
                },
                "rotating attention queries (grouped)",
            )?;
            cuda_ok(
                unsafe {
                    ds4_attn_transform(
                        rt.device,
                        kv.as_mut().unwrap().as_mut_ptr(),
                        packed.as_mut_ptr().cast(),
                        freqs.as_ptr(),
                        1,
                        DIM as i32,
                        64,
                        0,
                        batch as i32,
                    )
                },
                "packing attention windows (grouped)",
            )?;
        }
        packed_all = Some(packed);
        step_freqs = Some(freqs);
    }
    let mut toks: Vec<FastTok> = Vec::new();
    let mut pending: Vec<(usize, Deferred)> = Vec::new();
    let mut out_rotated = false;
    // `WW_CP_INDEX=1`: grouped decode queues the sessions' split index scans
    // and runs them as one exchange before the grouped attention launch.
    let mut cp_batch = match source(layer) {
        Some((_, ratio)) if grouping && cp_index::enabled() && !rt.target_prefill && layer <= CANDIDATE_LAYER => {
            Some(cp_index::Batch::new(layer, ratio))
        }
        _ => None,
    };
    // `WW_INDEX_SELECT_BATCH=1`: grouped decode queues the sessions' index
    // selections and runs them in one launch sequence after the span loop.
    let mut sel_batch = (grouping
        && fast_attention()
        && gpu_index()
        && index_batch::enabled()
        && source(layer).is_some())
    .then(index_batch::Batch::new);
    let mut pre_index = grouped_index_projections(rt, layer, &prefix, x, &qr, spans)?;
    for (i, s) in spans.iter_mut().enumerate() {
        if let Some(batch) = cp_batch.as_mut() {
            batch.set_span(i);
        }
        if let Some(batch) = sel_batch.as_mut() {
            batch.set_span(i);
        }
        let count = s.rows * HEADS * DIM;
        let out_ptr = unsafe { o.as_mut_ptr().add(start * HEADS * DIM) };
        let pre = packed_all
            .as_mut()
            .map(|p: &mut Dev| unsafe { p.as_mut_ptr().add(start * DIM / 2) });
        if s.error.is_none() {
            let result = apply_span(
                rt,
                s.state,
                layer,
                &prefix,
                s.pos,
                s.rows,
                x,
                &qr,
                start,
                unsafe { q.as_mut_ptr().add(start * HEADS * DIM) },
                kv.as_mut().map_or(ptr::null_mut(), |v| unsafe {
                    v.as_mut_ptr().add(start * DIM)
                }),
                out_ptr,
                None,
                if grouping { Some(&mut toks) } else { None },
                pre,
                cp_batch.as_mut(),
                sel_batch.as_mut(),
                pre_index.get_mut(i).and_then(Option::take),
            );
            match result {
                Ok(Some(d)) => pending.push((i, d)),
                Ok(None) => {}
                Err(err) => {
                    if !request_local(&err) {
                        return Err(err);
                    }
                    // Its queued selection points into the state reset below.
                    if let Some(batch) = cp_batch.as_mut() {
                        batch.discard_span(i);
                    }
                    if let Some(batch) = sel_batch.as_mut() {
                        batch.discard_span(i);
                    }
                    *s.error = Some(err);
                    *s.state = AttentionState::default();
                }
            }
        }
        if s.error.is_some() {
            cuda_ok(
                unsafe { ds4_attn_zero(rt.device, out_ptr, count) },
                "clearing failed attention rows",
            )?;
        }
        start += s.rows;
    }
    if let Some(mut batch) = cp_batch.take() {
        let done = rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Indexer, |rt| {
            cp_index::run_layer(rt, &mut batch)
        })?;
        for d in done {
            if let Some(src) = spans[d.span].state.sources.get_mut(&d.source) {
                src.keys.cp.mark_synced(d.synced);
            }
        }
    }
    if let Some(mut batch) = sel_batch.take() {
        rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Indexer, |rt| {
            index_batch::run_layer(rt, &mut batch)
        })?;
    }
    if !toks.is_empty() {
        let cols = toks
            .iter()
            .map(|t| ((t.span + t.width) as usize).next_multiple_of(64))
            .max()
            .unwrap_or(64);
        // The descriptors travel through the f32 upload path as raw words.
        let words: Vec<f32> = {
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    toks.as_ptr().cast::<u8>(),
                    toks.len() * size_of::<FastTok>(),
                )
            };
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        };
        let tok_dev = stage_upload(rt, &words)?;
        let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, toks.len() as i32) };
        let work = scratch(rt, needed)?;
        cuda_ok(
            unsafe {
                ds4_attn_sparse_fast_group(
                    rt.device,
                    work,
                    tok_dev.as_ptr().cast(),
                    toks.len() as i32,
                    cols as i32,
                )
            },
            "grouped sparse attention",
        )?;
        let grouped_rows = packed_all.is_some() && group_win();
        let mut pairs: Vec<u64> = Vec::new();
        for (i, d) in pending {
            let s = &mut spans[i];
            finish_span(
                rt,
                s.state,
                layer,
                s.pos,
                s.rows,
                d,
                if grouped_rows { Some(&mut pairs) } else { None },
            )?;
        }
        if !pairs.is_empty() {
            let words: Vec<f32> = pairs
                .iter()
                .flat_map(|&v| [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)])
                .collect();
            let table = stage_upload(rt, &words)?;
            match &step_freqs {
                // `WW_QKV_PREP_FUSE=1`: the copies and the output rotation
                // (the next launch either way) share one launch.
                Some(freqs) if fused_tail(fuse, rotations, pairs.len() / 2) => {
                    cuda_ok(
                        unsafe {
                            ds4_attn_window_out_rot(
                                rt.device,
                                table.as_ptr().cast(),
                                (pairs.len() / 2) as i32,
                                o.as_mut_ptr(),
                                freqs.as_ptr(),
                                HEADS as i32,
                                batch as i32,
                            )
                        },
                        "updating attention windows, rotating and quantizing outputs (grouped)",
                    )?;
                    out_rotated = true;
                }
                _ => cuda_ok(
                    unsafe {
                        ds4_attn_window_rows(rt.device, table.as_ptr().cast(), (pairs.len() / 2) as i32)
                    },
                    "updating attention windows (grouped)",
                )?,
            }
        }
    }
    if let (Some(freqs), false) = (&step_freqs, out_rotated) {
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    rt.device,
                    o.as_mut_ptr(),
                    ptr::null_mut(),
                    freqs.as_ptr(),
                    HEADS as i32,
                    DIM as i32,
                    32,
                    1,
                    batch as i32,
                )
            },
            "rotating and quantizing attention outputs (grouped)",
        )?;
    }
    drop(packed_all);
    drop((q, kv, qr));
    let down = project(rt, &prefix, "wo_a", &o, batch, 8 * 1024, 8)?;
    drop(o);
    project(rt, &prefix, "wo_b", &down, batch, HIDDEN, 1)
}
// ---------------------------------------------------------------------------
// `WW_DECODE_GRAPH=2` (see `decode_graph` and
// docs/notes/decode-graph-stage-bc-2026-12-06.md): the decode branch of
// `forward_group` split into a routing- and position-free head (recorded as a
// graph), the per-session body (eager: compressor, indexer, descriptors) and
// a tail whose geometry is fixed by the row bucket and the descriptor column
// count (recorded as a graph that reads its per-step descriptors and window
// pairs from a fixed device table). The kernels, their order and their
// arguments for the real rows are exactly `forward_group`'s grouped decode
// path; padded rows only add work on rows nobody reads.

/// Whether `layer`'s rotary tables use the compressed RoPE base (layers with
/// a compressed source), as `forward_group` selects for its grouped rotations.
pub(crate) fn rotary_compressed(layer: usize) -> bool {
    source(layer).is_some()
}

/// Decode-step attention eligibility for the stage B/C graphs: the grouped
/// tensor-core decode path with grouped rotations and window writes, GPU
/// index selection, no tensor-parallel decode attention, and every session
/// past the scalar-kernel prefix without a replay window (the conditions under
/// which `forward_group` takes the `rotations` + `collect` route for every
/// span).
pub(crate) fn graph_eligible<'a>(sessions: impl IntoIterator<Item = (&'a AttentionState, usize)>) -> bool {
    group_attn()
        && group_rot()
        && group_win()
        && fast_attention()
        && gpu_index()
        && !decode_tp()
        && sessions
            .into_iter()
            .all(|(state, pos)| pos >= 64 && state.replay_window.is_none() && state.tree().is_none())
}

/// Elements per row of each head-segment allocation, in allocation order:
/// `wq_a` output, `wq_b` output, window keys, attention output, packed
/// window rows.
pub(crate) const GRAPH_HEAD_ROWS: [usize; 5] = [1280, HEADS * DIM, DIM, HEADS * DIM, DIM / 2];
/// Elements per row of the attention part of the tail segment: `wo_a` and
/// `wo_b` outputs.
pub(crate) const GRAPH_TAIL_ROWS: [usize; 2] = [8 * 1024, HIDDEN];
/// Rotary table elements per row (`Freq` flattened).
pub(crate) const GRAPH_FREQ_ROW: usize = ROPE;
/// Descriptor table words per row: one `FastTok` and one window pair.
pub(crate) const GRAPH_TOK_WORDS: usize = size_of::<FastTok>() / 4;
pub(crate) const GRAPH_PAIR_WORDS: usize = 4;
/// One BF16 ring row: the sink for padded rows' window writes.
pub(crate) const GRAPH_DUMMY_ROW: usize = DIM / 2;

/// Head outputs (bucket rows each).
#[derive(Clone, Copy)]
pub(crate) struct GraphHead {
    pub qr: *mut f32,
    pub q: *mut f32,
    pub kv: *mut f32,
    pub packed: *mut f32,
    pub o: *mut f32,
}

/// Head segment: `forward_group`'s decode prologue over `bucket` rows of `x`
/// (`wq_a`, `q_norm`, `wq_b`, `wkv`, `kv_norm`, the attention output buffer,
/// grouped query rotation and window packing). `freqs` is the step's rotary
/// table for this layer's base, `bucket` rows.
pub(crate) fn graph_head(
    rt: &mut Runtime,
    layer: usize,
    x: &Dev,
    bucket: usize,
    freqs: *const f32,
) -> Result<GraphHead> {
    ensure!(
        layer < 40 && bucket > 0 && x.len() == bucket * HIDDEN,
        "invalid graph head shape"
    );
    let prefix = format!("layers.{layer}.attn");
    let mut qr = project(rt, &prefix, "wq_a", x, bucket, 1280, 1)?;
    let gamma = rt.vector_ptr(&format!("{prefix}.q_norm.weight"), 1280)?;
    let fuse = qkv_prep_fuse();
    cuda_ok(
        unsafe { normalize_q(fuse, rt.device, qr.as_mut_ptr(), gamma, bucket, ptr::null_mut()) },
        "normalizing attention query projection",
    )?;
    let mut q = project(rt, &prefix, "wq_b", &qr, bucket, HEADS * DIM, 1)?;
    crate::decode_graph::inject_fail_point()?;
    let mut kv = project(rt, &prefix, "wkv", x, bucket, DIM, 1)?;
    let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
    let mut o = rt.buffer(q.len())?;
    if defer_kv_norm(fuse, true, false) {
        let mut packed = rt.buffer(bucket * DIM / 2)?;
        cuda_ok(
            unsafe {
                ds4_attn_qkv_prep(
                    rt.device,
                    q.as_mut_ptr(),
                    HEADS as i32,
                    kv.as_mut_ptr(),
                    gamma,
                    packed.as_mut_ptr().cast(),
                    freqs,
                    bucket as i32,
                )
            },
            "normalizing window keys, rotating queries and packing windows (grouped)",
        )?;
        return Ok(GraphHead {
            qr: qr.as_mut_ptr(),
            q: q.as_mut_ptr(),
            kv: kv.as_mut_ptr(),
            packed: packed.as_mut_ptr(),
            o: o.as_mut_ptr(),
        });
    }
    cuda_ok(
        unsafe { ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, bucket as i32) },
        "normalizing window keys",
    )?;
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                q.as_mut_ptr(),
                ptr::null_mut(),
                freqs,
                HEADS as i32,
                DIM as i32,
                0,
                0,
                bucket as i32,
            )
        },
        "rotating attention queries (grouped)",
    )?;
    let mut packed = rt.buffer(bucket * DIM / 2)?;
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                kv.as_mut_ptr(),
                packed.as_mut_ptr().cast(),
                freqs,
                1,
                DIM as i32,
                64,
                0,
                bucket as i32,
            )
        },
        "packing attention windows (grouped)",
    )?;
    Ok(GraphHead {
        qr: qr.as_mut_ptr(),
        q: q.as_mut_ptr(),
        kv: kv.as_mut_ptr(),
        packed: packed.as_mut_ptr(),
        o: o.as_mut_ptr(),
    })
}

/// What the eager body leaves for the tail.
pub(crate) struct GraphBody {
    /// `[FastTok; table_rows]` then, at word `table_rows * GRAPH_TOK_WORDS`,
    /// `[(ring slot, packed row); table_rows]` (raw words for the f32 upload).
    pub table: Vec<f32>,
    /// Descriptors and window pairs to launch: `bucket` when padded (the tail
    /// can replay), else the real counts (a failed span: eager tail).
    pub toks: usize,
    pub pairs: usize,
    pub cols: usize,
    /// Every session's rows are present and the table is padded to the bucket.
    pub padded: bool,
    /// The grouped-attention workspace handle, sized for `bucket`
    /// descriptors, and its device address (which the kernels capture; a
    /// regrown workspace keeps the handle but moves the address).
    pub work: *mut c_void,
    pub work_data: usize,
}

/// Body: `forward_group`'s per-session loop for the decode path (compressor,
/// index selection, descriptor collection, window bookkeeping), over the
/// head's fixed buffers, plus the descriptor/pair table for the tail.
/// `table_rows` is the fixed table capacity (the largest bucket). Returns
/// `None` when every session failed (the caller returns their errors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn graph_body(
    rt: &mut Runtime,
    layer: usize,
    spans: &mut [Span<'_>],
    x: *mut f32,
    head: &GraphHead,
    bucket: usize,
    table_rows: usize,
    dummy: *mut f32,
) -> Result<Option<GraphBody>> {
    let batch: usize = spans.iter().map(|s| s.rows).sum();
    ensure!(
        batch > 0 && batch <= bucket && bucket <= table_rows,
        "invalid graph body shape"
    );
    let prefix = format!("layers.{layer}.attn");
    let device = rt.device;
    let mut toks: Vec<FastTok> = Vec::new();
    let mut pending: Vec<(usize, Deferred)> = Vec::new();
    let mut start = 0;
    for (i, s) in spans.iter_mut().enumerate() {
        let count = s.rows * HEADS * DIM;
        let out_ptr = unsafe { head.o.add(start * HEADS * DIM) };
        if s.error.is_none() {
            // Views of this span's rows: the same data `forward_group`'s
            // `rt.slice` copies for the compressor and the indexer.
            let xv = rt.borrow_dev(device, unsafe { x.add(start * HIDDEN) }, s.rows * HIDDEN);
            let qrv = rt.borrow_dev(device, unsafe { head.qr.add(start * 1280) }, s.rows * 1280);
            let result = apply_span(
                rt,
                s.state,
                layer,
                &prefix,
                s.pos,
                s.rows,
                &xv,
                &qrv,
                0,
                unsafe { head.q.add(start * HEADS * DIM) },
                unsafe { head.kv.add(start * DIM) },
                out_ptr,
                None,
                Some(&mut toks),
                Some(unsafe { head.packed.add(start * DIM / 2) }),
                // The graph body runs eagerly (outside capture); with
                // WW_CP_INDEX=1 each span takes the batch-of-one exchange.
                None,
                // Selections run per span (no batched index selection).
                None,
                // Index projections run per span.
                None,
            );
            match result {
                Ok(Some(d)) => pending.push((i, d)),
                Ok(None) => {}
                Err(err) => {
                    if !request_local(&err) {
                        return Err(err);
                    }
                    *s.error = Some(err);
                    *s.state = AttentionState::default();
                }
            }
        }
        if s.error.is_some() {
            cuda_ok(
                unsafe { ds4_attn_zero(rt.device, out_ptr, count) },
                "clearing failed attention rows",
            )?;
        }
        start += s.rows;
    }
    if toks.is_empty() {
        return Ok(None);
    }
    let cols = toks
        .iter()
        .map(|t| ((t.span + t.width) as usize).next_multiple_of(64))
        .max()
        .unwrap_or(64);
    let mut pairs: Vec<u64> = Vec::new();
    for (i, d) in pending {
        let s = &mut spans[i];
        finish_span(rt, s.state, layer, s.pos, s.rows, d, Some(&mut pairs))?;
    }
    let padded = toks.len() == batch && pairs.len() == 2 * batch;
    if padded {
        // Padded rows repeat the last real descriptor with their own query and
        // output rows (finite reads, writes only to padded rows), and write
        // their window row into the dummy ring row.
        let last = *toks.last().unwrap();
        for r in batch..bucket {
            let mut t = last;
            t.q = unsafe { head.q.add(r * HEADS * DIM) };
            t.out = unsafe { head.o.add(r * HEADS * DIM) };
            toks.push(t);
            pairs.push(dummy as u64);
            pairs.push(unsafe { head.packed.cast::<u16>().add(r * DIM) } as u64);
        }
    }
    let n = if padded { bucket } else { toks.len() };
    let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, n as i32) };
    let work = scratch(rt, needed)?;
    let table = graph_table(&toks, &pairs, table_rows);
    Ok(Some(GraphBody {
        table,
        toks: toks.len(),
        pairs: pairs.len() / 2,
        cols,
        padded,
        work,
        work_data: unsafe { ds4_attn_data(work) } as usize,
    }))
}

/// The tail table as raw f32 words: descriptors, then the window pairs at
/// word `table_rows * GRAPH_TOK_WORDS`.
fn graph_table(toks: &[FastTok], pairs: &[u64], table_rows: usize) -> Vec<f32> {
    let mut words = vec![0f32; table_rows * (GRAPH_TOK_WORDS + GRAPH_PAIR_WORDS)];
    let bytes = unsafe {
        std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), std::mem::size_of_val(toks))
    };
    for (w, c) in words.iter_mut().zip(bytes.chunks_exact(4)) {
        *w = f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]));
    }
    let base = table_rows * GRAPH_TOK_WORDS;
    for (i, &v) in pairs.iter().enumerate() {
        words[base + 2 * i] = f32::from_bits(v as u32);
        words[base + 2 * i + 1] = f32::from_bits((v >> 32) as u32);
    }
    words
}

/// Tail, attention part: grouped sparse attention over `toks` descriptors at
/// `table`, the window-ring writes of `pairs` pairs, the grouped output
/// rotation over `bucket` rows, `wo_a` and `wo_b`. Returns the attention
/// branch output (`bucket` rows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn graph_tail(
    rt: &mut Runtime,
    layer: usize,
    bucket: usize,
    table: *const f32,
    table_rows: usize,
    toks: usize,
    pairs: usize,
    cols: usize,
    work: *mut c_void,
    o: *mut f32,
    freqs: *const f32,
) -> Result<Dev> {
    ensure!(toks > 0 && toks <= table_rows && pairs <= table_rows, "invalid graph tail shape");
    let prefix = format!("layers.{layer}.attn");
    cuda_ok(
        unsafe {
            ds4_attn_sparse_fast_group(rt.device, work, table.cast(), toks as i32, cols as i32)
        },
        "grouped sparse attention",
    )?;
    if fused_tail(qkv_prep_fuse(), true, pairs) {
        cuda_ok(
            unsafe {
                ds4_attn_window_out_rot(
                    rt.device,
                    table.add(table_rows * GRAPH_TOK_WORDS).cast(),
                    pairs as i32,
                    o,
                    freqs,
                    HEADS as i32,
                    bucket as i32,
                )
            },
            "updating attention windows, rotating and quantizing outputs (grouped)",
        )?;
    } else {
        if pairs > 0 {
            cuda_ok(
                unsafe {
                    ds4_attn_window_rows(
                        rt.device,
                        table.add(table_rows * GRAPH_TOK_WORDS).cast(),
                        pairs as i32,
                    )
                },
                "updating attention windows (grouped)",
            )?;
        }
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    rt.device,
                    o,
                    ptr::null_mut(),
                    freqs,
                    HEADS as i32,
                    DIM as i32,
                    32,
                    1,
                    bucket as i32,
                )
            },
            "rotating and quantizing attention outputs (grouped)",
        )?;
    }
    let o = rt.borrow_dev(rt.device, o, bucket * HEADS * DIM);
    let down = project(rt, &prefix, "wo_a", &o, bucket, 8 * 1024, 8)?;
    project(rt, &prefix, "wo_b", &down, bucket, HIDDEN, 1)
}

/// The step's rotary rows for the grouped rotations, `rows` real rows (one
/// per (session position, row)) padded to `table_rows` with the last row.
pub(crate) fn graph_freqs(positions: &[(usize, usize)], compressed: bool, table_rows: usize) -> Vec<f32> {
    if positions.iter().all(|&(_, rows)| rows == 0) {
        return vec![0.; table_rows * ROPE];
    }
    let mut host: Vec<f32> = Vec::with_capacity(table_rows * ROPE);
    for &(pos, rows) in positions {
        for r in 0..rows {
            for pair in rotary_freqs(pos + r, compressed) {
                host.extend_from_slice(&pair);
            }
        }
    }
    let last: Vec<f32> = host[host.len().saturating_sub(ROPE)..].to_vec();
    while host.len() < table_rows * ROPE {
        host.extend_from_slice(&last);
    }
    host
}

/// `WW_DECODE_TP=1`: decode attention with the query heads split across
/// both GPUs (heads [0, 32) on the layer owner, [32, 64) on the peer, as the
/// tensor-parallel `wq_b` already computes them). KV, compressed sources and
/// the index selection stay on the owner; the peer reads mirrors kept in step
/// (window rings receive the same row writes, compressed rows append-only
/// copies, picks one small copy per layer). `wo_a` groups 4-7 run on the
/// peer and `wo_b` assembles the halves, as in head-parallel prefill.
pub(crate) fn decode_tp() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_TP").as_deref() == Ok("1"))
}

#[allow(clippy::too_many_arguments)]
fn forward_group_tp(
    rt: &mut Runtime,
    layer: usize,
    prefix: &str,
    x: &Dev,
    qr: &Dev,
    mut q_home: Dev,
    mut q_peer: Dev,
    spans: &mut [Span<'_>],
    early_kv: Option<Dev>,
    grouped_kv: Option<Dev>,
) -> Result<Dev> {
    const LOCAL: usize = HEADS / 2;
    let owner = rt.device;
    let peer = rt.peer_device();
    let batch: usize = spans.iter().map(|s| s.rows).sum();
    // Every span here is on the grouped-rotation route (`forward_group`'s gate).
    let fuse = qkv_prep_fuse();
    let deferred_kv_norm = defer_kv_norm(fuse, true, early_kv.is_some());
    let mut kv = match early_kv {
        Some(kv) => kv,
        None => {
            let mut kv = match grouped_kv {
                Some(kv) => kv,
                None => project(rt, prefix, "wkv", x, batch, DIM, 1)?,
            };
            if !deferred_kv_norm {
                let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
                cuda_ok(
                    unsafe { ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, batch as i32) },
                    "normalizing window keys",
                )?;
            }
            kv
        }
    };
    let compressed = source(layer).is_some();
    let mut host: Vec<f32> = Vec::with_capacity(batch * ROPE);
    for s in spans.iter() {
        for r in 0..s.rows {
            for pair in rotary_freqs(s.pos + r, compressed) {
                host.extend_from_slice(&pair);
            }
        }
    }
    let freqs = rt.to_device(&host)?;
    let peer_freqs = rt.on_device(peer, |rt| rt.to_device(&host))?;
    let mut packed = rt.buffer(batch * DIM / 2)?;
    if deferred_kv_norm {
        let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
        cuda_ok(
            unsafe {
                ds4_attn_qkv_prep(
                    owner,
                    q_home.as_mut_ptr(),
                    LOCAL as i32,
                    kv.as_mut_ptr(),
                    gamma,
                    packed.as_mut_ptr().cast(),
                    freqs.as_ptr(),
                    batch as i32,
                )
            },
            "normalizing window keys, rotating queries and packing windows (tp home)",
        )?;
    } else {
        cuda_ok(
            unsafe {
                ds4_attn_transform(owner, q_home.as_mut_ptr(), ptr::null_mut(), freqs.as_ptr(), LOCAL as i32, DIM as i32, 0, 0, batch as i32)
            },
            "rotating attention queries (tp home)",
        )?;
    }
    cuda_ok(
        unsafe {
            ds4_attn_transform(peer, q_peer.as_mut_ptr(), ptr::null_mut(), peer_freqs.as_ptr(), LOCAL as i32, DIM as i32, 0, 0, batch as i32)
        },
        "rotating attention queries (tp peer)",
    )?;
    if !deferred_kv_norm {
        cuda_ok(
            unsafe {
                ds4_attn_transform(owner, kv.as_mut_ptr(), packed.as_mut_ptr().cast(), freqs.as_ptr(), 1, DIM as i32, 64, 0, batch as i32)
            },
            "packing attention windows (tp)",
        )?;
    }
    // Full-width scratch for apply_span (it addresses rows at HEADS * DIM);
    // the real queries/outputs are the halves, patched into the descriptors.
    let mut o_home = rt.buffer(batch * LOCAL * DIM)?;
    let mut o_peer = rt.buffer_on(peer, batch * LOCAL * DIM)?;
    let mut scratch_q = rt.buffer(batch * HEADS * DIM)?;
    let mut scratch_o = rt.buffer(batch * HEADS * DIM)?;
    let mut toks: Vec<FastTok> = Vec::new();
    let mut pending: Vec<(usize, Deferred)> = Vec::new();
    let mut start = 0;
    let mut pre_index = grouped_index_projections(rt, layer, prefix, x, qr, spans)?;
    for (i, s) in spans.iter_mut().enumerate() {
        let pre = unsafe { packed.as_mut_ptr().add(start * DIM / 2) };
        let d = apply_span(
            rt,
            s.state,
            layer,
            prefix,
            s.pos,
            s.rows,
            x,
            qr,
            start,
            unsafe { scratch_q.as_mut_ptr().add(start * HEADS * DIM) },
            unsafe { kv.as_mut_ptr().add(start * DIM) },
            unsafe { scratch_o.as_mut_ptr().add(start * HEADS * DIM) },
            None,
            Some(&mut toks),
            Some(pre),
            None,
            None,
            pre_index.get_mut(i).and_then(Option::take),
        )?;
        if let Some(d) = d {
            pending.push((i, d));
        }
        start += s.rows;
    }
    require_state!(toks.len() == batch, "tensor-parallel decode expects one descriptor per row");
    // Peer mirrors and copies, all issued on the owner's stream.
    let packed_peer = rt.buffer_on(peer, batch * DIM / 2)?;
    cuda_ok(
        unsafe {
            ds4_peer_copy(owner, packed_peer.as_ptr() as *mut c_void, peer, packed.as_ptr().cast(), batch * DIM * 2)
        },
        "copying packed window rows to the peer",
    )?;
    let sink_name = format!("{prefix}.attn_sink");
    let peer_sink = rt.on_device(peer, |rt| rt.vector_ptr(&sink_name, HEADS))?;
    let mut ring_map: Vec<(usize, usize)> = Vec::new(); // (owner ring data, peer ring data)
    let mut picks_peer: Vec<Dev> = Vec::new();
    let mut toks_peer = toks.clone();
    let mut row0 = 0;
    for s in spans.iter_mut() {
        let rows = s.rows;
        let state = &mut *s.state;
        // Window ring mirror: identical writes keep it current; anything
        // else (prompt chunks, restores, non-TP steps) forces a full copy.
        let window = state
            .windows
            .get_mut(&layer)
            .ok_or_else(|| state_error("missing attention window"))?;
        let ring = window.on(owner, Some(&mut rt.moe_cache))?;
        let ring_data = ring.data::<u8>();
        let ring_bytes = 2 * WINDOW * DIM * size_of::<u16>();
        let epoch = window.epoch;
        let stale = window
            .tp_ring
            .as_ref()
            .is_none_or(|(b, e)| *e != epoch || b.device != peer);
        if stale {
            if window.tp_ring.as_ref().is_none_or(|(b, _)| b.device != peer) {
                let buf = GpuBuffer::new(peer)?;
                buf.writable(&mut rt.moe_cache, ring_bytes, "peer-window")?;
                cuda_ok(
                    unsafe { ds4_attn_window(peer, buf.ptr.as_ptr(), 0, 0, ptr::null_mut(), DEVICE_TO_DEVICE) },
                    "sizing peer attention window",
                )?;
                window.tp_ring = Some((buf, 0));
            }
            let (buf, e) = window.tp_ring.as_mut().unwrap();
            cuda_ok(
                unsafe { ds4_peer_copy(owner, buf.data::<c_void>(), peer, ring_data.cast(), ring_bytes) },
                "mirroring the attention window to the peer",
            )?;
            *e = epoch;
        }
        let peer_ring = window.tp_ring.as_ref().unwrap().0.data::<u8>();
        ring_map.push((ring_data as usize, peer_ring as usize));
        // Compressed source mirror.
        let mut cache_peer: Option<*const c_void> = None;
        if let Some((src_layer, _)) = source(layer) {
            if let Some(src) = state.sources.get_mut(&src_layer) {
                cache_peer = src.values.tp_mirror(peer, &mut rt.moe_cache)?;
            }
        }
        // Picks: copy this span's rows of the selection.
        let first = &toks[row0];
        let width = first.width as usize;
        let mut picks_base_peer: *const i32 = ptr::null();
        let picks_base = if first.picks.is_null() || width == 0 {
            ptr::null()
        } else {
            first.picks.wrapping_sub(first.tile as usize * width)
        };
        if !picks_base.is_null() {
            let max_tile = toks[row0..row0 + rows].iter().map(|t| t.tile as usize).max().unwrap_or(0);
            let n = (max_tile + 1) * width;
            let dev = rt.buffer_on(peer, n)?;
            cuda_ok(
                unsafe { ds4_peer_copy(owner, dev.as_ptr() as *mut c_void, peer, picks_base.cast(), n * size_of::<i32>()) },
                "copying index picks to the peer",
            )?;
            picks_base_peer = dev.as_ptr().cast();
            picks_peer.push(dev);
        }
        for r in row0..row0 + rows {
            let t = &mut toks_peer[r];
            require_state!(t.prior as usize == ring_data as usize, "unexpected window ring in descriptor");
            t.prior = peer_ring as *const u16;
            let off = t.current as usize - packed.as_ptr() as usize;
            t.current = (packed_peer.as_ptr() as usize + off) as *const u16;
            if !t.cache.is_null() {
                t.cache = cache_peer.ok_or_else(|| state_error("compressed rows without a device writer"))?;
            }
            if !t.picks.is_null() {
                let off = t.picks as usize - picks_base as usize;
                t.picks = (picks_base_peer as usize + off) as *const i32;
            }
            t.sink = unsafe { peer_sink.add(LOCAL) };
            t.q = unsafe { q_peer.as_ptr().add(r * LOCAL * DIM) };
            t.out = unsafe { o_peer.as_mut_ptr().add(r * LOCAL * DIM) };
            let h = &mut toks[r];
            h.q = unsafe { q_home.as_ptr().add(r * LOCAL * DIM) };
            h.out = unsafe { o_home.as_mut_ptr().add(r * LOCAL * DIM) };
        }
        row0 += rows;
    }
    let cols = toks
        .iter()
        .map(|t| ((t.span + t.width) as usize).next_multiple_of(64))
        .max()
        .unwrap_or(64);
    let words = |toks: &[FastTok]| -> Vec<f32> {
        let bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), toks.len() * size_of::<FastTok>()) };
        bytes.chunks_exact(4).map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))).collect()
    };
    let tok_home = rt.to_device(&words(&toks))?;
    let tok_peer = rt.on_device(peer, |rt| rt.to_device(&words(&toks_peer)))?;
    let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, batch as i32) };
    let work = scratch(rt, needed)?;
    let peer_work = rt.on_device(peer, |rt| scratch(rt, needed))?;
    cuda_ok(unsafe { ds4_peer_fork(owner, peer) }, "ordering the peer after the owner's copies")?;
    cuda_ok(
        unsafe { ds4_attn_sparse_fast_group_heads(peer, peer_work, tok_peer.as_ptr().cast(), batch as i32, cols as i32, LOCAL as i32) },
        "grouped sparse attention (tp peer)",
    )?;
    cuda_ok(
        unsafe { ds4_attn_sparse_fast_group_heads(owner, work, tok_home.as_ptr().cast(), batch as i32, cols as i32, LOCAL as i32) },
        "grouped sparse attention (tp home)",
    )?;
    // Window updates on the owner, then the same rows into the peer ring.
    let mut out_rotated = false;
    let mut pairs: Vec<u64> = Vec::new();
    for (i, d) in pending {
        let s = &mut spans[i];
        finish_span(rt, s.state, layer, s.pos, s.rows, d, Some(&mut pairs))?;
    }
    if !pairs.is_empty() {
        let mut peer_pairs = Vec::with_capacity(pairs.len());
        for pair in pairs.chunks_exact(2) {
            let (dst, src) = (pair[0] as usize, pair[1] as usize);
            let ring_bytes = 2 * WINDOW * DIM * size_of::<u16>();
            let (o, p) = *ring_map
                .iter()
                .find(|(o, _)| dst >= *o && dst < *o + ring_bytes)
                .ok_or_else(|| state_error("window row outside the mirrored rings"))?;
            peer_pairs.push((p + (dst - o)) as u64);
            peer_pairs.push((packed_peer.as_ptr() as usize + (src - packed.as_ptr() as usize)) as u64);
        }
        let to_words = |v: &[u64]| -> Vec<f32> {
            v.iter().flat_map(|&v| [f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32)]).collect()
        };
        let table = rt.to_device(&to_words(&pairs))?;
        let peer_table = rt.on_device(peer, |rt| rt.to_device(&to_words(&peer_pairs)))?;
        if fused_tail(fuse, true, pairs.len() / 2) {
            // Each device: its copies and its output rotation in one launch
            // (in stream order the same work as the two launches below).
            cuda_ok(
                unsafe {
                    ds4_attn_window_out_rot(owner, table.as_ptr().cast(), (pairs.len() / 2) as i32, o_home.as_mut_ptr(), freqs.as_ptr(), LOCAL as i32, batch as i32)
                },
                "updating attention windows, rotating outputs (tp home)",
            )?;
            cuda_ok(
                unsafe {
                    ds4_attn_window_out_rot(peer, peer_table.as_ptr().cast(), (peer_pairs.len() / 2) as i32, o_peer.as_mut_ptr(), peer_freqs.as_ptr(), LOCAL as i32, batch as i32)
                },
                "updating attention windows, rotating outputs (tp peer)",
            )?;
            out_rotated = true;
        } else {
            cuda_ok(
                unsafe { ds4_attn_window_rows(owner, table.as_ptr().cast(), (pairs.len() / 2) as i32) },
                "updating attention windows (tp home)",
            )?;
            cuda_ok(
                unsafe { ds4_attn_window_rows(peer, peer_table.as_ptr().cast(), (peer_pairs.len() / 2) as i32) },
                "updating attention windows (tp peer)",
            )?;
        }
        drop((table, peer_table));
    }
    for s in spans.iter_mut() {
        if let Some(w) = s.state.windows.get_mut(&layer) {
            let epoch = w.epoch;
            if let Some((_, e)) = w.tp_ring.as_mut() {
                *e = epoch;
            }
        }
    }
    if !out_rotated {
        cuda_ok(
            unsafe { ds4_attn_transform(owner, o_home.as_mut_ptr(), ptr::null_mut(), freqs.as_ptr(), LOCAL as i32, DIM as i32, 32, 1, batch as i32) },
            "rotating attention outputs (tp home)",
        )?;
        cuda_ok(
            unsafe { ds4_attn_transform(peer, o_peer.as_mut_ptr(), ptr::null_mut(), peer_freqs.as_ptr(), LOCAL as i32, DIM as i32, 32, 1, batch as i32) },
            "rotating attention outputs (tp peer)",
        )?;
    }
    drop((q_home, q_peer, kv, packed, scratch_q, scratch_o, tok_home, tok_peer, picks_peer, packed_peer, freqs, peer_freqs));
    let wo_a = format!("{prefix}.wo_a.weight");
    rt.decode_tp_active = true;
    let result = (|| -> Result<Dev> {
        let (down_home, down_peer) = rt.tp_grouped_halves(&wo_a, &o_home, &o_peer, batch, 8)?;
        rt.linear_dev_halves(&format!("{prefix}.wo_b.weight"), &down_home, &down_peer, batch)?
            .context("tp decode wo_b unavailable")
    })();
    rt.decode_tp_active = false;
    result
}

/// One prompt chunk of a single request with the query heads split across
/// both GPUs: heads [0, 32) here, [32, 64) on the peer, where the
/// tensor-parallel query projection already computed them. KV, compressed
/// sources and index selection stay on this device; the peer reads mirrored
/// pages. `wo_a` groups 0-3 run here and 4-7 on the peer, and `wo_b`
/// assembles its input halves. Every value matches the gathered path.
#[cfg(feature = "flashinfer-prefill")]
#[allow(clippy::too_many_arguments)]
fn forward_head_parallel(
    rt: &mut Runtime,
    layer: usize,
    prefix: &str,
    x: &Dev,
    qr: &Dev,
    mut q_home: Dev,
    mut q_peer: Dev,
    span: &mut Span<'_>,
    early_kv: Option<Dev>,
) -> Result<Dev> {
    let batch = span.rows;
    let peer = rt.peer_device();
    let _kv_range = crate::runtime::phase::range(c"attn_kv");
    let mut kv = match early_kv {
        Some(kv) => kv,
        None => {
            let mut kv = project(rt, prefix, "wkv", x, batch, DIM, 1)?;
            let gamma = rt.vector_ptr(&format!("{prefix}.kv_norm.weight"), DIM)?;
            cuda_ok(
                unsafe { ds4_attn_normalize(rt.device, kv.as_mut_ptr(), gamma, DIM as i32, batch as i32) },
                "normalizing window keys",
            )?;
            kv
        }
    };
    let half = if o_bf16() {
        (batch * (HEADS / 2) * DIM).div_ceil(2)
    } else {
        batch * (HEADS / 2) * DIM
    };
    let mut o_home = rt.buffer(half)?;
    let mut o_peer = rt.buffer_on(peer, half)?;
    drop(_kv_range);
    let core_range = crate::runtime::phase::range(c"attn_core");
    let result = apply_span(
        rt,
        span.state,
        layer,
        prefix,
        span.pos,
        batch,
        x,
        qr,
        0,
        q_home.as_mut_ptr(),
        kv.as_mut_ptr(),
        o_home.as_mut_ptr(),
        Some(PeerHeads {
            device: peer,
            q: q_peer.as_mut_ptr(),
            out: o_peer.as_mut_ptr(),
            q_b16: q_bf16(),
            o_b16: o_bf16(),
        }),
        None,
        None,
        None,
        None,
        None,
    )
    .map(|_| ());
    if let Err(err) = result {
        if !request_local(&err) {
            return Err(err);
        }
        *span.error = Some(err);
        *span.state = AttentionState::default();
        cuda_ok(
            unsafe { ds4_attn_zero(rt.device, o_home.as_mut_ptr(), half) },
            "clearing failed attention rows",
        )?;
        cuda_ok(
            unsafe { ds4_attn_zero(peer, o_peer.as_mut_ptr(), half) },
            "clearing failed peer attention rows",
        )?;
    }
    drop((q_home, q_peer, kv));
    drop(core_range);
    let _out_range = crate::runtime::phase::range(c"attn_out");
    let wo_a = format!("{prefix}.wo_a.weight");
    let down_home = rt
        .linear_dev_group_range(&wo_a, &o_home, batch, 8, 0, 4)?
        .context("head-parallel wo_a lower groups unavailable")?;
    let down_peer = rt
        .linear_dev_upper_groups_on_peer(&wo_a, &o_peer, batch, 8)?
        .context("head-parallel wo_a upper groups unavailable")?;
    drop((o_home, o_peer));
    rt.linear_dev_halves(
        &format!("{prefix}.wo_b.weight"),
        &down_home,
        &down_peer,
        batch,
    )?
    .context("head-parallel wo_b unavailable")
}

/// One decode token row of the grouped attention launch (mirrors `FastTok`
/// in `attention_fast.cuh`).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FastTok {
    prior: *const u16,
    current: *const u16,
    cache: *const c_void,
    picks: *const i32,
    sink: *const f32,
    q: *const f32,
    out: *mut f32,
    width: i32,
    pos: i32,
    tile: i32,
    span: i32,
    decode: i32,
    pad: i32,
}

/// `WW_GROUP_ATTN` (default 0): decode steps run one grouped launch per
/// attention kernel for all sessions instead of four launches per session.
pub(crate) fn group_attn() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GROUP_ATTN").as_deref() == Ok("1"))
}

/// `WW_FLASH_ROT` (default 0): prompt attention rotates the queries inside
/// the BF16 cast before the flash kernel and rotates/quantizes the outputs
/// inside the cast after it (no separate transform_heads passes).
pub(crate) fn flash_rot() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FLASH_ROT").as_deref() == Ok("1"))
}

/// `WW_GROUP_WIN` (default 0): with grouped rotations, the spans' window-ring
/// writes run as one row-copy kernel.
pub(crate) fn group_win() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GROUP_WIN").as_deref() == Ok("1"))
}

/// `WW_QKV_PREP_FUSE` (default 0; docs/notes/qkv-prep-fuse-2026-12-07.md): on
/// the grouped decode path with grouped rotations, the window-key norm, the
/// query rotation and the window packing run as one launch (`qkv_prep`), the
/// window-row copies and the output rotation as another (`window_out_rot`),
/// and the query norm uses `normalize_rows_v2` (same arithmetic, inputs kept
/// in registers, same `remote` store). Only the exact value `1` enables it.
pub(crate) fn qkv_prep_fuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if let Some(on) = crate::runtime_flags::QKV_PREP_FUSE.flag() {
        return on;
    }
    *ON.get_or_init(|| qkv_prep_fuse_value(crate::env::var("WW_QKV_PREP_FUSE").ok().as_deref()))
}
fn qkv_prep_fuse_value(v: Option<&str>) -> bool {
    v == Some("1")
}

/// One q/kv preparation launch of a grouped decode layer (per device).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrepLaunch {
    QNorm,
    QNormV2,
    KvNorm,
    QRot,
    KvPack,
    QkvPrep,
    WindowRows,
    OutRot,
    WindowOutRot,
}

/// The window-key norm moves into `qkv_prep` only when that launch will run:
/// grouped rotations and a key row that is not already normalized (the
/// prompt-only `WW_REUSE_QUANT` early projection normalizes its own).
fn defer_kv_norm(fuse: bool, rotations: bool, early_kv: bool) -> bool {
    fuse && rotations && !early_kv
}

/// The window-row copies and the output rotation share a launch when both run.
fn fused_tail(fuse: bool, rotations: bool, pairs: usize) -> bool {
    fuse && rotations && pairs > 0
}

/// The launches `forward_group`'s grouped decode prologue/epilogue issues
/// between `wq_a` and `wo_a` for the q/kv preparation family, in order
/// (the attention core and per-span work in between omitted). Mirrors the
/// dispatch through `defer_kv_norm` / `fused_tail`, which both use.
#[cfg(test)]
pub(crate) fn prep_launches(fuse: bool, rotations: bool, pairs: usize) -> Vec<PrepLaunch> {
    use PrepLaunch::*;
    let mut v = vec![if fuse { QNormV2 } else { QNorm }];
    if !defer_kv_norm(fuse, rotations, false) {
        v.push(KvNorm);
    }
    if rotations {
        if defer_kv_norm(fuse, rotations, false) {
            v.push(QkvPrep);
        } else {
            v.extend([QRot, KvPack]);
        }
    }
    if fused_tail(fuse, rotations, pairs) {
        v.push(WindowOutRot);
    } else {
        if pairs > 0 {
            v.push(WindowRows);
        }
        if rotations {
            v.push(OutRot);
        }
    }
    v
}

/// The query norm (`remote`: the TP-input landing, null for none).
unsafe fn normalize_q(fuse: bool, device: i32, x: *mut f32, gamma: *const f32, batch: usize, remote: *mut f32) -> i32 {
    unsafe {
        if fuse {
            ds4_attn_normalize_to_v2(device, x, gamma, 1280, batch as i32, remote)
        } else {
            ds4_attn_normalize_to(device, x, gamma, 1280, batch as i32, remote)
        }
    }
}

/// `WW_GROUP_ROT` (default 0): with grouped attention, the query rotation,
/// window packing and output rotation also run once for all spans.
pub(crate) fn group_rot() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GROUP_ROT").as_deref() == Ok("1"))
}

/// A span whose attention core was deferred to the grouped launch: its
/// window update and output rotation run after it (`finish_span`).
struct Deferred {
    /// The span's own packed window rows (None when they live in the step's
    /// grouped buffer at `cur_ptr`).
    current: Option<Dev>,
    cur_ptr: *mut f32,
    freqs: *const f32,
    local_heads: usize,
    out_ptr: *mut f32,
    /// False when the grouped path rotates all spans' outputs in one launch.
    rotate_out: bool,
}

fn finish_span(
    rt: &mut Runtime,
    state: &mut AttentionState,
    layer: usize,
    pos: usize,
    batch: usize,
    d: Deferred,
    rows_out: Option<&mut Vec<u64>>,
) -> Result<()> {
    let Deferred {
        current,
        cur_ptr,
        freqs,
        local_heads,
        out_ptr,
        rotate_out,
    } = d;
    let window = state
        .windows
        .get_mut(&layer)
        .ok_or_else(|| state_error("missing attention window"))?;
    window.epoch += 1;
    let ring = window.on(rt.device, Some(&mut rt.moe_cache))?;
    let kept = batch.min(2 * WINDOW);
    if let Some(pairs) = rows_out {
        // Grouped: record (ring slot, packed row) pairs for one copy kernel.
        // A zero-row call only makes sure the ring has its full size.
        cuda_ok(
            unsafe {
                ds4_attn_window(
                    rt.device,
                    ring.ptr.as_ptr(),
                    pos as i32,
                    0,
                    cur_ptr.cast(),
                    DEVICE_TO_DEVICE,
                )
            },
            "sizing attention window",
        )?;
        let base = ring.data::<u8>() as u64;
        let row_bytes = (DIM * size_of::<u16>()) as u64;
        for r in 0..kept {
            let token = pos + batch - kept + r;
            let slot = (token % (2 * WINDOW)) as u64;
            pairs.push(base + slot * row_bytes);
            pairs.push(unsafe { cur_ptr.cast::<u16>().add((batch - kept + r) * DIM) } as u64);
        }
    } else {
    cuda_ok(
        unsafe {
            ds4_attn_window(
                rt.device,
                ring.ptr.as_ptr(),
                (pos + batch - kept) as i32,
                kept as i32,
                cur_ptr.cast::<u16>().add((batch - kept) * DIM).cast(),
                DEVICE_TO_DEVICE,
            )
        },
        "updating attention window",
    )?;
    }
    // In the grouped case `current` is None (rows live in the step buffer).
    drop(current);
    if rotate_out {
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    rt.device,
                    out_ptr,
                    ptr::null_mut(),
                    freqs,
                    local_heads as i32,
                    DIM as i32,
                    32,
                    1,
                    batch as i32,
                )
            },
            "rotating and quantizing attention output",
        )?;
    }
    window.next_pos = pos + batch;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_span(
    rt: &mut Runtime,
    state: &mut AttentionState,
    layer: usize,
    prefix: &str,
    pos: usize,
    batch: usize,
    x: &Dev,
    qr: &Dev,
    start: usize,
    q_ptr: *mut f32,
    kv_ptr: *mut f32,
    out_ptr: *mut f32,
    peer: Option<PeerHeads>,
    mut collect: Option<&mut Vec<FastTok>>,
    pre: Option<*mut f32>,
    mut cp: Option<&mut cp_index::Batch>,
    mut sel: Option<&mut index_batch::Batch>,
    pre_index: Option<PreIndex>,
) -> Result<Option<Deferred>> {
    // Head-parallel prefill: this device owns heads [0, 32) at q_ptr/out_ptr
    // and the peer heads [32, 64); KV-side work stays here.
    let local_heads = if peer.is_some() { HEADS / 2 } else { HEADS };
    // `WW_PREFILL_COPY_HIDE`: this state's identity in the peer picks key.
    #[cfg_attr(not(feature = "flashinfer-prefill"), allow(unused_variables))]
    let state_key = &*state as *const AttentionState as usize;
    // A queued (batched) index selection writes the picks after the span
    // loop: only spans whose every row reaches the grouped attention launch
    // (collected, tensor-core path from the first row) may defer it.
    let deferred_picks = collect.is_some()
        && peer.is_none()
        && !rt.target_prefill
        && fast_attention()
        && pos >= 64;
    require_state!(
        batch > 0 && pos.checked_add(batch).is_some_and(|v| v <= MAX_POS),
        "invalid attention position {pos} and span {batch}"
    );
    if let Some(mark) = &state.verify {
        require_state!(
            mark.pos == pos && mark.batch == batch,
            "attention verification block changed"
        );
    }
    let prior = state.windows.get(&layer);
    require_state!(
        prior.map_or(0, |w| w.next_pos) == pos,
        "non-contiguous attention window at layer {layer}, position {pos}"
    );
    // `WW_TREE_LOWCONF`: each row's (level, shift) for the grouped
    // descriptors (`FastTok::tile` / `pad`); `None` = a chain.
    let tree_rows: Option<Vec<(usize, usize)>> =
        state.tree().map(|t| (0..batch).map(|r| (t.level_of(r), t.shift_of(r))).collect());
    let group = source(layer);
    let freqs = device_freqs(rt, state, pos, batch, group.is_some())?;
    if pos >= state.prompt_len && !state.peer_pages.is_empty() {
        state.peer_pages.clear();
    }
    // Only the four compressors and the learned indexers read input rows
    // after the shared projections. Slicing those smaller operands avoids
    // copying the 32K query/output features per token between sessions.
    let owner = group.is_some_and(|(owner, _)| owner == layer);
    let index = group.is_some_and(|(s, ratio)| {
        (layer == s || [24, 28, 32, 36].contains(&layer)) && (pos + batch) / ratio > TOP
    });
    // `WW_DENSE_GROUPED=1`: index projections already computed for this
    // span (`grouped_index_projections`) need no copy of its input rows.
    let pre_q = pre_index.as_ref().is_some_and(|p| p.q.is_some());
    let pre_w = pre_index.as_ref().is_some_and(|p| p.w.is_some());
    let x_slice;
    let local_x = if (owner || (index && !pre_w)) && x.len() != batch * HIDDEN {
        x_slice = rt.slice(x, start * HIDDEN, batch * HIDDEN)?;
        &x_slice
    } else {
        x
    };
    let qr_slice;
    let local_qr = if index && !pre_q && qr.len() != batch * 1280 {
        qr_slice = rt.slice(qr, start * 1280, batch * 1280)?;
        &qr_slice
    } else {
        qr
    };
    // `pre`: the grouped decode path already rotated the queries and packed
    // this span's window rows (at the returned pointer) for all spans at once.
    let fused_rot = cfg!(feature = "flashinfer-prefill")
        && rt.target_prefill
        && flash_prefill()
        && flash_rot();
    if pre.is_none() && !fused_rot {
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                q_ptr,
                ptr::null_mut(),
                freqs,
                local_heads as i32,
                DIM as i32,
                0,
                0,
                batch as i32,
            )
        },
        "rotating attention queries",
    )?;
    }
    let peer_freqs = match &peer {
        Some(half) => Some(rt.on_device(half.device, |rt| {
            let freqs = device_freqs(rt, state, pos, batch, group.is_some())?;
            if fused_rot {
                return Ok(freqs);
            }
            cuda_ok(
                unsafe {
                    ds4_attn_transform(
                        rt.device,
                        half.q,
                        ptr::null_mut(),
                        freqs,
                        (HEADS / 2) as i32,
                        DIM as i32,
                        0,
                        0,
                        batch as i32,
                    )
                },
                "rotating peer attention queries",
            )?;
            Ok(freqs)
        })?),
        None => None,
    };
    // Storage is packed BF16, with two values in each pooled four-byte element.
    let prepared = state.replay_window.take();
    let source_written = prepared.is_some();
    let mut current = if pre.is_some() {
        None
    } else if let Some(window) = prepared {
        require_state!(
            layer + 1 == FIRST_LOCAL_DECODER && window.len() == batch * DIM / 2,
            "invalid replay window"
        );
        Some(window)
    } else {
        let mut current = rt.buffer(batch * DIM / 2)?;
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    rt.device,
                    kv_ptr,
                    current.as_mut_ptr().cast(),
                    freqs,
                    1,
                    DIM as i32,
                    64,
                    0,
                    batch as i32,
                )
            },
            "packing attention window",
        )?;

        Some(current)
    };
    let cur_ptr: *mut f32 = match (&mut current, pre) {
        (Some(c), _) => c.as_mut_ptr(),
        (None, Some(p)) => p,
        (None, None) => unreachable!(),
    };
    let mut width = 0;
    let mut ids: *const i32 = ptr::null();
    let mut values = ptr::null_mut();
    if let Some((owner, ratio)) = group {
        if layer == owner && !source_written {
            let src = state.sources.entry(owner).or_default();
            if state.capacity_limit > 0 {
                src.values
                    .plan(state.prompt_len, state.capacity_limit, ratio, KV_BYTES);
                src.keys
                    .plan(state.prompt_len, state.capacity_limit, ratio, INDEX_BYTES);
            }
            append_source(
                rt,
                src,
                prefix,
                local_x,
                pos,
                batch,
                ratio,
                owner,
                state.verify.as_mut(),
                gpu_compress(),
            )?;
        }
        if layer == owner || [24, 28, 32, 36].contains(&layer) {
            // `WW_PREFILL_COPY_HIDE`: a peer copy of the old picks is stale.
            crate::copy_hide::picks_written();
            if let Some(tree) = state.tree().cloned() {
                // `WW_TREE_LOWCONF`: per branch, at once (never queued).
                rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Indexer, |rt| {
                    select_tree(rt, state, owner, ratio, prefix, layer, local_x, local_qr, pos, batch, freqs, pre_index, &tree)
                })?;
            } else {
            rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Indexer, |rt| {
                select(rt, state, owner, ratio, prefix, layer, local_x, local_qr, pos, batch, freqs, cp.as_deref_mut(), sel.as_deref_mut().filter(|_| deferred_picks), pre_index)
            })?;
            }
            if !gpu_index() {
                require_state!(
                    state.selected.len() == batch,
                    "missing shared top-k index rows"
                );
                state.width = state.selected.iter().map(Vec::len).max().unwrap_or(0);
                if state.width > 0 {
                    let mut flat = Vec::with_capacity(batch * state.width);
                    for row in &state.selected {
                        flat.extend_from_slice(row);
                        flat.resize(flat.len() + state.width - row.len(), -1);
                    }
                    use std::collections::hash_map::Entry;
                    let picks = match state.picks.entry(rt.device) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => e.insert(GpuBuffer::new(rt.device)?),
                    };
                    picks.writable(&mut rt.moe_cache, flat.len() * size_of::<i32>(), "attention-picks")?;
                    picks.write(&flat)?;
                }
            }
        }
        width = state.width;
        if width != 0 {
            ids = state
                .picks
                .get(&rt.device)
                .ok_or_else(|| state_error("missing selected attention indices"))?
                .data();
            values = state
                .sources
                .get_mut(&owner)
                .ok_or_else(|| state_error("missing compressed attention source"))?
                .values
                .on(rt.device, Some(&mut rt.moe_cache))?;
        }
    }

    let sink = rt.vector_ptr(&format!("{prefix}.attn_sink"), HEADS)?;
    // A retained replay tail starts its own local decoder window. Absolute
    // positions still drive rotary encoding, compressed selection and ring writes.
    let window_pos = if state.replay_fresh_window && layer >= FIRST_LOCAL_DECODER {
        0
    } else {
        pos
    };
    let (span, decode) = state.window_layout(pos, batch);
    let window = state.windows.entry(layer).or_default();
    let ring = window.on(rt.device, Some(&mut rt.moe_cache))?;

    // Bound temporary expanded compressed values to 16 MiB per call.
    let fast = fast_attention();
    #[cfg(feature = "flashinfer-prefill")]
    let used_flash = rt.target_prefill && flash_prefill();
    #[cfg(not(feature = "flashinfer-prefill"))]
    let used_flash = false;
    #[cfg(feature = "flashinfer-prefill")]
    if used_flash {
        // A replay may have materialized more source rows than this causal
        // span sees. Only pack the visible prefix, once for all query tiles.
        let compressed = group
            .filter(|_| width != 0)
            .map_or(0, |(_, ratio)| (pos + batch) / ratio);
        if let Some((owner, _)) = group.filter(|_| width != 0) {
            require_state!(
                state.sources[&owner].values.len() >= compressed * KV_BYTES,
                "short compressed MLA source"
            );
        }
        let needed = unsafe {
            ds4_attn_flash_bytes_heads(
                window_pos as i32,
                batch as i32,
                compressed as i32,
                width as i32,
                local_heads as i32,
            )
        };
        let ring_data = ring.data();
        let work = scratch(rt, needed)?;
        if let Some(half) = &peer {
            // Queue the peer's copy and heads before the local heads so the
            // two halves run concurrently.
            // `WW_PREFILL_COPY_HIDE=1`: the mirror runs on the owner's copy
            // stream, and the peer's picks live in the runtime's persistent
            // buffer, copied only when they changed (a selection layer, or
            // any other picks buffer, state, span or device).
            let hide = crate::copy_hide::enabled();
            let mut picks_plan: Option<(crate::copy_hide::PicksKey, bool)> = None;
            let mut peer_ids = if hide && width != 0 && !ids.is_null() {
                let len = batch * width;
                if rt.peer_picks.buffer(half.device, len).is_none() {
                    let buffer = rt.buffer_on(half.device, len)?;
                    rt.peer_picks.replace(buffer);
                }
                let key = crate::copy_hide::PicksKey {
                    epoch: crate::copy_hide::picks_epoch(),
                    state: state_key,
                    src: ids as usize,
                    src_dev: rt.device,
                    dst_dev: half.device,
                    pos,
                    batch,
                    width,
                };
                let select_layer = group
                    .is_some_and(|(owner, _)| layer == owner || [24, 28, 32, 36].contains(&layer));
                let copy = crate::copy_hide::picks_copy_needed(rt.peer_picks.key(), key, select_layer);
                // Not valid again until this layer's mirror is queued.
                rt.peer_picks.invalidate();
                picks_plan = Some((key, copy));
                None
            } else {
                Some(rt.buffer_on(half.device, (batch * width).max(1))?)
            };
            let peer_ids_ptr: *mut i32 = match &mut peer_ids {
                Some(buffer) => buffer.as_mut_ptr().cast(),
                None => rt
                    .peer_picks
                    .buffer(half.device, batch * width)
                    .context("persistent peer picks buffer")?,
            };
            let copy_picks = picks_plan.map_or(1, |(_, copy)| i32::from(copy));
            let (peer_work, peer_sink) = rt.on_device(half.device, |rt| {
                let sink = rt.vector_ptr(&format!("{prefix}.attn_sink"), HEADS)?;
                Ok((scratch(rt, needed)?, unsafe { sink.add(HEADS / 2) }))
            })?;
            if half.q_b16 || half.o_b16 {
                require_state!(fused_rot, "BF16 queries/outputs need the fused flash rotation");
            }
            // Persistent peer pages: send only the pages with new rows.
            let store_owner = group.filter(|_| peer_pages() && width != 0 && compressed > 0);
            let mut store = ptr::null_mut();
            let mut mirrored_rows = 0;
            if let Some((owner, ratio)) = store_owner {
                use std::sync::atomic::Ordering::Relaxed;
                let need = unsafe { ds4_attn_flash_page_bytes(compressed as i32) };
                let mirrored = match state.peer_pages.get(&owner) {
                    Some(p) if p.dev.len() * 4 >= need && p.rows <= compressed => Some(p.rows),
                    _ => {
                        state.peer_pages.remove(&owner);
                        let rows_final = (state.prompt_len / ratio).max(compressed);
                        let bytes = unsafe { ds4_attn_flash_page_bytes(rows_final as i32) };
                        if PEER_PAGES_BYTES.fetch_add(bytes, Relaxed) + bytes <= peer_pages_budget() {
                            match rt.buffer_on(half.device, bytes.div_ceil(4)) {
                                Ok(dev) => {
                                    state.peer_pages.insert(owner, PeerPages { dev, rows: 0, bytes });
                                    Some(0)
                                }
                                Err(error) => {
                                    PEER_PAGES_BYTES.fetch_sub(bytes, Relaxed);
                                    return Err(error);
                                }
                            }
                        } else {
                            // Over budget: this source keeps the full per-chunk copy.
                            PEER_PAGES_BYTES.fetch_sub(bytes, Relaxed);
                            None
                        }
                    }
                };
                if let Some(mirrored) = mirrored {
                    let p = state.peer_pages.get_mut(&owner).unwrap();
                    store = p.dev.as_mut_ptr().cast();
                    mirrored_rows = mirrored as i32;
                }
            }
            checked_flash_pair(
                || cuda_ok(
                    unsafe {
                        ds4_attn_flash_pages(
                            rt.device,
                            work,
                            ring_data,
                            cur_ptr.cast_const().cast(),
                            window_pos as i32,
                            batch as i32,
                            values,
                            compressed as i32,
                            width as i32,
                            local_heads as i32,
                        )
                    },
                    "FlashInfer prompt attention pages",
                ),
                || cuda_ok(
                    unsafe {
                        let peer_freqs = if fused_rot {
                            peer_freqs.unwrap_or(ptr::null())
                        } else {
                            ptr::null()
                        };
                        if hide {
                            ds4_attn_flash_peer_rot_hidden(
                                rt.device,
                                work,
                                half.device,
                                peer_work,
                                window_pos as i32,
                                batch as i32,
                                compressed as i32,
                                ids,
                                peer_ids_ptr,
                                width as i32,
                                half.q,
                                peer_sink,
                                half.out,
                                (HEADS / 2) as i32,
                                peer_freqs,
                                half.q_b16, half.o_b16, store, mirrored_rows,
                                copy_picks,
                            )
                        } else {
                            ds4_attn_flash_peer_rot(
                                rt.device,
                                work,
                                half.device,
                                peer_work,
                                window_pos as i32,
                                batch as i32,
                                compressed as i32,
                                ids,
                                peer_ids_ptr,
                                width as i32,
                                half.q,
                                peer_sink,
                                half.out,
                                (HEADS / 2) as i32,
                                peer_freqs,
                                half.q_b16, half.o_b16, store, mirrored_rows,
                            )
                        }
                    },
                    "FlashInfer sparse MLA prompt attention (peer heads)",
                ),
                || cuda_ok(
                    unsafe {
                        ds4_attn_flash_heads_rot(
                            rt.device,
                            work,
                            q_ptr,
                            window_pos as i32,
                            batch as i32,
                            compressed as i32,
                            ids,
                            width as i32,
                            sink,
                            out_ptr,
                            local_heads as i32,
                            if fused_rot { freqs } else { ptr::null() },
                            half.q_b16, half.o_b16, ptr::null_mut(),
                        )
                    },
                    "FlashInfer sparse MLA prompt attention (local heads)",
                ),
                || unsafe { ds4_attn_drain_pair(rt.device, half.device) },
                store_owner.and_then(|(owner, _)| state.peer_pages.get_mut(&owner)).map(|p| &mut p.rows),
                compressed,
            )?;
            if hide {
                // Owner writers after this point (the next layer's pages, the
                // next selection) wait for the mirror; the local heads above
                // already overlap it.
                if let Err(error) = cuda_ok(
                    unsafe { ds4_attn_flash_peer_join(rt.device, work) },
                    "joining the hidden attention mirror",
                ) {
                    unsafe { ds4_attn_drain_pair(rt.device, half.device) };
                    return Err(error);
                }
                if let Some((key, _)) = picks_plan {
                    rt.peer_picks.hold(key);
                }
            }
            drop(peer_ids);
            if pos + batch >= state.prompt_len {
                if let Some((owner, _)) = store_owner {
                    state.peer_pages.remove(&owner);
                }
            }
        } else {
            cuda_ok(
                unsafe {
                    ds4_attn_flash_rot(
                        rt.device,
                        work,
                        q_ptr,
                        ring_data,
                        cur_ptr.cast_const().cast(),
                        window_pos as i32,
                        batch as i32,
                        values,
                        compressed as i32,
                        ids,
                        width as i32,
                        sink,
                        out_ptr,
                        if fused_rot { freqs } else { ptr::null() },
                    )
                },
                "FlashInfer sparse MLA prompt attention",
            )?;
        }
    }
    require_state!(
        peer.is_none() || used_flash,
        "head-parallel attention requires the FlashInfer prompt path"
    );
    let mut t = if used_flash { batch } else { 0 };
    let mut collected = false;
    require_state!(
        tree_rows.is_none() || (!used_flash && fast && pos >= 64 && collect.is_some() && peer.is_none()),
        "tree verification needs the grouped tensor-core decode attention"
    );
    while t < batch {
        // Short contexts fit the original single CTA per head. Choose by
        // absolute position so a verification block uses the same kernel as
        // decoding each of its tokens separately.
        let use_tensor = fast && pos + t >= 64;
        if use_tensor && peer.is_none() {
            if let Some(c) = collect.as_deref_mut() {
                // The compressed source arrives as a buffer handle; the
                // kernels need its device data.
                let cache_data: *const c_void = if values.is_null() {
                    ptr::null()
                } else {
                    unsafe { ds4_attn_data(values) }
                };
                for r in t..batch {
                    // A tree row's window ends at its level; its tentative
                    // ancestors are `shift` rows further into `current`.
                    let (tile, shift) = tree_rows.as_ref().map_or((r, 0), |rows| rows[r]);
                    c.push(FastTok {
                        prior: ring.data::<u16>(),
                        current: cur_ptr.cast_const().cast(),
                        cache: cache_data,
                        picks: ids.wrapping_add(r * width),
                        sink,
                        q: unsafe { q_ptr.add(r * HEADS * DIM) },
                        out: unsafe { out_ptr.add(r * HEADS * DIM) },
                        width: width as i32,
                        pos: window_pos as i32,
                        tile: tile as i32,
                        span: span as i32,
                        decode: i32::from(decode),
                        pad: shift as i32,
                    });
                }
                collected = true;
                break;
            }
        }
        let sparse = if use_tensor {
            ds4_attn_sparse_fast
        } else {
            ds4_attn_sparse
        };
        let bytes_per_token = if use_tensor {
            let cols = (span + width).next_multiple_of(64);
            cols * (DIM * 2 + HEADS * 6) + HEADS * (cols / 64 + 1) * 4
        } else {
            width.max(1) * DIM * 2
        };
        let mut n = (16 * 1024 * 1024 / bytes_per_token).max(1).min(batch - t);
        if fast && !use_tensor {
            n = n.min(64 - (pos + t));
        }
        let needed = unsafe {
            ds4_attn_sparse_bytes(use_tensor.into(), span as i32, width as i32, n as i32)
        };
        let work = scratch(rt, needed)?;
        cuda_ok(
            unsafe {
                sparse(
                    rt.device,
                    work,
                    q_ptr.add(t * HEADS * DIM),
                    ring.data(),
                    cur_ptr.cast_const().cast(),
                    window_pos as i32,
                    t as i32,
                    span as i32,
                    i32::from(decode),
                    values,
                    ids.wrapping_add(t * width),
                    width as i32,
                    sink,
                    n as i32,
                    out_ptr.add(t * HEADS * DIM),
                )
            },
            "sparse attention",
        )?;
        t += n;
    }

    if collected {
        return Ok(Some(Deferred {
            current,
            cur_ptr,
            freqs,
            local_heads,
            out_ptr,
            rotate_out: pre.is_none(),
        }));
    }
    let kept = batch.min(2 * WINDOW);
    cuda_ok(
        unsafe {
            ds4_attn_window(
                rt.device,
                ring.ptr.as_ptr(),
                (pos + batch - kept) as i32,
                kept as i32,
                cur_ptr.cast::<u16>().add((batch - kept) * DIM).cast(),
                DEVICE_TO_DEVICE,
            )
        },
        "updating attention window",
    )?;
    drop(current);
    // With fused rotations the flash path already rotated and quantized the
    // outputs of the spans it handled (it handles the whole span).
    let out_done = fused_rot && used_flash;
    if !out_done {
    cuda_ok(
        unsafe {
            ds4_attn_transform(
                rt.device,
                out_ptr,
                ptr::null_mut(),
                freqs,
                local_heads as i32,
                DIM as i32,
                32,
                1,
                batch as i32,
            )
        },
        "rotating and quantizing attention output",
    )?;
    }
    if let (Some(half), Some(peer_freqs), false) = (&peer, peer_freqs, out_done) {
        cuda_ok(
            unsafe {
                ds4_attn_transform(
                    half.device,
                    half.out,
                    ptr::null_mut(),
                    peer_freqs,
                    (HEADS / 2) as i32,
                    DIM as i32,
                    32,
                    1,
                    batch as i32,
                )
            },
            "rotating and quantizing peer attention output",
        )?;
    }
    window.next_pos = pos + batch;
    Ok(None)
}

/// The peer device's half of the query heads in a head-parallel prompt chunk.
struct PeerHeads {
    device: i32,
    q: *mut f32,
    out: *mut f32,
    /// Both query halves are BF16 (`WW_Q_BF16`, fused-rotation flash path).
    q_b16: bool,
    /// Both output halves are BF16 (`WW_O_BF16`).
    o_b16: bool,
}

/// `WW_O_BF16=1` (with `WW_FLASH_ROT`): the head-parallel attention output
/// halves are stored BF16 (exact: FP8-quantized values) and `wo_a` reads them.
pub(crate) fn o_bf16() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_O_BF16").as_deref() == Ok("1")) && flash_rot()
}

/// `WW_Q_BF16=1` (with `WW_FLASH_ROT`): the head-parallel query projection
/// writes its two halves as BF16; the fused flash cast reads them directly.
/// `WW_PEER_PAGES=1`: keep the peer's compressed flash pages across a
/// prompt's chunks and send only the pages with new rows (the full set grew
/// with the context: ~150 MB per layer per chunk at 505k).
pub(crate) fn peer_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_PEER_PAGES").as_deref() == Ok("1"))
}
pub(crate) fn q_bf16() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_Q_BF16").as_deref() == Ok("1")) && flash_rot()
}

#[cfg(test)]
mod tests {
    /// The stage B/C tail table: descriptors in order, then the window pairs
    /// at the fixed pair offset, as raw words (`WW_DECODE_GRAPH=2`).
    #[test]
    fn graph_table_layout() {
        let tok = |i: usize| FastTok {
            prior: ptr::null(),
            current: ptr::null(),
            cache: ptr::null(),
            picks: ptr::null(),
            sink: ptr::null(),
            q: (0x1000 + i) as *const f32,
            out: (0x2000 + i) as *mut f32,
            width: 512,
            pos: 400_000 + i as i32,
            tile: i as i32,
            span: 128,
            decode: 1,
            pad: 0,
        };
        let toks: Vec<_> = (0..3).map(tok).collect();
        let pairs = [0x1_0000_0001u64, 0x2_0000_0002, 0x3_0000_0003, 0x4_0000_0004, 5, 6];
        let rows = 8;
        let words = graph_table(&toks, &pairs, rows);
        assert_eq!(words.len(), rows * (GRAPH_TOK_WORDS + GRAPH_PAIR_WORDS));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_bits().to_ne_bytes()).collect();
        let raw = unsafe {
            std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), std::mem::size_of_val(toks.as_slice()))
        };
        assert_eq!(&bytes[..raw.len()], raw);
        assert!(bytes[raw.len()..rows * GRAPH_TOK_WORDS * 4].iter().all(|&b| b == 0));
        let base = rows * GRAPH_TOK_WORDS;
        for (i, &v) in pairs.iter().enumerate() {
            let lo = words[base + 2 * i].to_bits() as u64;
            let hi = words[base + 2 * i + 1].to_bits() as u64;
            assert_eq!(lo | hi << 32, v);
        }
    }

    /// Rotary rows follow the sessions in row order, then repeat the last
    /// row up to the table capacity.
    #[test]
    fn graph_freqs_rows_and_padding() {
        let positions = [(1000, 2), (5000, 1)];
        let t = graph_freqs(&positions, true, 4);
        assert_eq!(t.len(), 4 * ROPE);
        let row = |pos: usize| -> Vec<f32> { rotary_freqs(pos, true).iter().flatten().copied().collect() };
        assert_eq!(&t[..ROPE], row(1000).as_slice());
        assert_eq!(&t[ROPE..2 * ROPE], row(1001).as_slice());
        assert_eq!(&t[2 * ROPE..3 * ROPE], row(5000).as_slice());
        assert_eq!(&t[3 * ROPE..], row(5000).as_slice());
        assert_ne!(graph_freqs(&positions, false, 4), t);
        assert_eq!(graph_freqs(&[], false, 2), vec![0.; 2 * ROPE]);
        assert!(rotary_compressed(2) && rotary_compressed(39));
        assert!(!rotary_compressed(0) && !rotary_compressed(1));
    }

    #[cfg(feature = "flashinfer-prefill")]
    include!("attention_flash_tests.rs");
    include!("attention_fast_v2_tests.rs");
    include!("attention_tree_tests.rs");
    include!("attention_fast_v3_tests.rs");
    include!("attention_qkv_prep_tests.rs");
    use super::*;

    #[test]
    fn attention_growth_retries_only_failed_malloc() {
        for (first, malloc_oom, second, attempts, success) in [
            (0, 0, 0, 1, true), (2, 0, 0, 1, false),
            (2, 1, 0, 2, true), (2, 1, 2, 2, false),
        ] {
            let mut calls = 0;
            let mut drains = 0;
            let result = prepare_buffer(|oom| {
                calls += 1;
                *oom = malloc_oom;
                if calls == 1 { first } else { second }
            }, || { drains += 1; Ok(0) }, "test", 0, 1);
            assert_eq!((calls, drains, result.is_ok()), (attempts, attempts - 1, success));
        }
    }

    #[test]
    fn only_state_continuity_and_session_memory_errors_are_request_local() {
        let mut state = AttentionState::default();
        state.windows.insert(
            0,
            Window {
                epoch: 0,
                    tp_ring: None,
                    next_pos: 4,
                ..Window::default()
            },
        );
        let e = state
            .begin_verify(3, 1)
            .unwrap_err()
            .context("prepare target verification");
        assert!(request_local(&e));
        assert!(request_local(
            &state_allocation(2, "allocating one request's KV").unwrap_err()
        ));
        let picks = state_allocation(2, "uploading index picks")
            .unwrap_err()
            .context("preparing source rows");
        assert!(request_local(&picks));
        assert!(!request_local(
            &state_allocation(700, "restoring KV").unwrap_err()
        ));
        assert!(!request_local(
            &cuda_ok(2, "allocating shared workspace").unwrap_err()
        ));
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs"]
    fn cuda_grouped_attention_matches_live_spans_and_retires_only_failed_state() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask to both inference GPUs"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        rt.verification = true;
        fn values(rows: usize, seed: usize) -> Vec<f32> {
            (0..rows * HIDDEN)
                .map(|i| b16((((i * 13 + seed) % 257) as f32 - 129.) / 97.))
                .collect()
        }
        for layer in [0, 2, 20] {
            rt.layer(layer)?;
            let (mut left, mut right) = (AttentionState::default(), AttentionState::default());
            for (cache, rows, seed) in [(&mut left, 3, 17), (&mut right, 7, 57)] {
                cache.begin_prefill_with_limit(rows, 640);
                let input = rt.to_device(&values(rows, seed))?;
                forward_dev(&mut rt, cache, layer, 0, &input, rows)?;
            }
            let mut bad = left.host_snapshot()?;
            let runs = [(3, 4, 55), (7, 2, 99)];
            let mut expected = Vec::new();
            for (s, (pos, rows, seed)) in [left.host_snapshot()?, right.host_snapshot()?]
                .into_iter()
                .zip(runs)
            {
                let mut s = s;
                s.begin_prefill_with_limit(pos, 640);
                let input = rt.to_device(&values(rows, seed))?;
                let y = forward_dev(&mut rt, &mut s, layer, pos, &input, rows)?;
                expected.push(rt.to_host(&y)?);
            }
            let mut all = values(4, 55);
            all.extend(values(3, 71));
            all.extend(values(2, 99));
            let input = rt.to_device(&all)?;
            let (mut l, mut b, mut r) = (None, None, None);
            let combined = forward_group(
                &mut rt,
                layer,
                &input,
                &mut [
                    Span {
                        state: &mut left,
                        pos: 3,
                        rows: 4,
                        error: &mut l,
                    },
                    Span {
                        state: &mut bad,
                        pos: 9,
                        rows: 3,
                        error: &mut b,
                    },
                    Span {
                        state: &mut right,
                        pos: 7,
                        rows: 2,
                        error: &mut r,
                    },
                ],
            )?;
            assert!(l.is_none() && r.is_none());
            assert!(request_local(&b.unwrap()));
            assert!(bad.windows.is_empty() && bad.sources.is_empty());
            let out = rt.to_host(&combined)?;
            assert!(out[4 * HIDDEN..7 * HIDDEN].iter().all(|&x| x == 0.));
            for (actual, reference) in [
                (&out[..4 * HIDDEN], &expected[0]),
                (&out[7 * HIDDEN..], &expected[1]),
            ] {
                if crate::runtime::packed_dense() {
                    assert_eq!(actual, reference);
                } else {
                    let sq = actual
                        .iter()
                        .zip(reference)
                        .map(|(&a, &b)| (a - b).powi(2))
                        .sum::<f32>();
                    let norm = reference.iter().map(|x| x * x).sum::<f32>();
                    assert!((sq / norm.max(1e-20)).sqrt() < 0.01);
                }
            }
            assert_eq!(left.windows[&layer].next_pos, 7);
            assert_eq!(right.windows[&layer].next_pos, 9);
        }
        Ok(())
    }

    #[test]
    fn six_full_sessions_reserve_only_their_live_compressed_bytes() {
        let limit = 524_288;
        let mut six = [0; 2];
        for (device, ratio, sources) in [(0, 2, 3), (1, 1, 1)] {
            let mut cache = 0;
            for stride in [INDEX_BYTES, KV_BYTES] {
                let mut rows = Rows::default();
                rows.plan(520_362, limit, ratio, stride);
                let initial = rows.next_capacity(0, stride);
                assert_eq!(initial, (520_362 + WINDOW) / ratio * stride);
                let full = rows.next_capacity(initial, limit / ratio * stride);
                assert_eq!(full, limit / ratio * stride);
                cache += sources * full;
            }
            six[device] = 6 * (cache + 20 * 2 * WINDOW * DIM * size_of::<u16>());
        }
        assert_eq!(six, [3252 << 20, 2178 << 20]);
        // A short request asking for a large output allocates incrementally.
        let mut short = Rows::default();
        short.plan(48, limit, 1, KV_BYTES);
        assert_eq!(short.next_capacity(0, KV_BYTES), (48 + WINDOW) * KV_BYTES);
        assert!(short.next_capacity(0, KV_BYTES) < limit * KV_BYTES);
    }

    #[test]
    fn fp_quant_rounding_and_packed_scales() {
        for mag in 0..127 {
            for sign in [0, 128] {
                let code = mag | sign;
                assert_eq!(e4m3_code(e4m3(code)), code);
            }
        }
        // Golden row uses the pinned SM120 record layout, independently packed
        // with PyTorch E4M3 round-to-nearest-even and identity RoPE.
        let row: Vec<_> = (0..DIM)
            .map(|i| b16((i * 8191 % 3323) as f32 / 1024. - 1.))
            .collect();
        let mut packed = Vec::new();
        pack_values(&row, &mut packed);
        assert_eq!(packed.len(), 584);
        let hash = packed.iter().fold(0xcbf29ce484222325u64, |h, b| {
            (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
        });
        assert_eq!(hash, 0xe41b5c3a87eb5c6c);
        let mut keys = Vec::new();
        pack_index_keys(&row[..INDEX_DIM], &mut keys);
        assert_eq!(keys.len(), 132);
        let scale = f32::from_le_bytes(keys[128..].try_into().unwrap());
        assert_eq!(scale, 1. / 128.);
        let mut expected = row[..128].to_vec();
        fp8_qdq(&mut expected, 128);
        for (x, &c) in expected.iter().zip(&keys[..128]) {
            assert_eq!(*x, e4m3(c) * scale);
        }
    }

    #[test]
    fn pair_plan_honors_the_saved_orphan() -> Result<()> {
        let mut src = Source::default();
        assert_eq!(pair_span(&src, 0, 1)?, (0, true));
        assert_eq!(pair_span(&src, 12, 4)?, (2, false));
        assert!(pair_span(&src, 13, 4).is_err());
        src.pending_kv.resize(DIM, 1.);
        assert!(pair_span(&src, 13, 4).is_err());
        src.pending_gate.resize(DIM, 0.);
        assert_eq!(pair_span(&src, 13, 4)?, (2, true));
        assert_eq!(pair_span(&src, 13, 1)?, (1, false));
        assert!(pair_span(&src, 14, 2).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_pool_pairs_matches_cpu_weighted_values_and_packed_bytes() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut kv: Vec<_> = (0..37 * DIM)
            .map(|j| ((j * 1117 % 4991) as f32 - 2451.) / 117.)
            .collect();
        let mut gates: Vec<_> = (0..kv.len())
            .map(|j| match j % 6 {
                0 => 0.,
                1 => -170.,
                2 => 80.,
                _ => ((j * 313 % 619) as f32 - 311.) / 43.,
            })
            .collect();
        // Exact cancellation across the first odd chunk boundary. An FMA
        // combining 3*exp(-1) with the other product would leave a residual.
        gates[0] = 0.;
        gates[DIM] = -1.;
        kv[DIM] = 3.;
        kv[0] = -(3. * (-1f32).exp());
        assert_ne!(kv[DIM].mul_add((-1f32).exp(), kv[0]), 0.);
        let kd = upload(dev, &kv)?;
        let gd = upload(dev, &gates)?;
        let mut src = Source::default();
        let mut actual_all = Vec::new();
        let mut expected_all = Vec::new();
        let mut pos = 0;
        let mut max_error = 0f32;
        for n in [1, 4, 3, 9, 2, 5, 13] {
            let (pairs, tail) = pair_span(&src, pos, n)?;
            let carry = if src.pending_kv.is_empty() {
                None
            } else {
                Some(upload(
                    dev,
                    &[src.pending_kv.as_slice(), src.pending_gate.as_slice()].concat(),
                )?)
            };
            let expected = pool_pairs(
                &kv[pos * DIM..(pos + n) * DIM],
                &gates[pos * DIM..(pos + n) * DIM],
                &mut src.pending_kv,
                &mut src.pending_gate,
            );
            assert_eq!(expected.len(), pairs * DIM);
            if pairs != 0 {
                let out = upload(dev, &vec![f32::NAN; pairs * DIM])?;
                cuda_ok(
                    unsafe {
                        ds4_attn_pool_pairs(
                            dev,
                            kd.data::<f32>().add(pos * DIM),
                            gd.data::<f32>().add(pos * DIM),
                            carry.as_ref().map_or(ptr::null(), |b| b.data()),
                            pairs as i32,
                            out.data(),
                        )
                    },
                    "GPU pooling fixture",
                )?;
                let mut got = vec![0f32; pairs * DIM];
                read(&out, &mut got)?;
                for (&actual, &reference) in got.iter().zip(&expected) {
                    let error = (actual - reference).abs();
                    assert!(error <= 1e-5, "pooled value {actual} vs {reference}");
                    max_error = max_error.max(error);
                }
                actual_all.extend(got);
                expected_all.extend(expected);
            }
            pos += n;
            if tail {
                assert_eq!(src.pending_kv, kv[(pos - 1) * DIM..pos * DIM]);
                assert_eq!(src.pending_gate, gates[(pos - 1) * DIM..pos * DIM]);
            } else {
                assert!(src.pending_kv.is_empty() && src.pending_gate.is_empty());
            }
        }
        assert_eq!(actual_all[0].to_bits(), 0f32.to_bits());
        let (mut bytes, mut expected) = (vec![], vec![]);
        pack_values(&actual_all, &mut bytes);
        pack_values(&expected_all, &mut expected);
        assert_eq!(bytes, expected);
        eprintln!(
            "{} CPU/GPU pooled features, max absolute error {max_error:e}, {} packed bytes",
            actual_all.len(),
            bytes.len()
        );
        Ok(())
    }

    #[test]
    fn pooling_across_unaligned_chunks_is_identical_to_prefill() {
        let x: Vec<_> = (0..DIM * 9)
            .map(|i| ((i * 711 % 881) as f32) / 97. - 4.)
            .collect();
        let g: Vec<_> = (0..DIM * 9)
            .map(|i| ((i * 303 % 933) as f32) / 77. - 5.)
            .collect();
        let (mut k, mut gate) = (Vec::new(), Vec::new());
        let expected = pool_pairs(&x, &g, &mut k, &mut gate);
        for chunks in [vec![1; 9], vec![3, 4, 2], vec![2, 1, 5, 1]] {
            let (mut ck, mut cg) = (vec![], vec![]);
            let mut actual = vec![];
            let mut offset = 0;
            for n in chunks {
                let end = offset + n * DIM;
                actual.extend(pool_pairs(
                    &x[offset..end],
                    &g[offset..end],
                    &mut ck,
                    &mut cg,
                ));
                offset = end;
            }
            assert_eq!(actual, expected);
            assert_eq!(ck, k);
            assert_eq!(cg, gate);
        }
    }

    #[test]
    fn prefill_column_layout_is_independent_of_chunk_size() {
        let mut state = AttentionState::default();
        for full in [65, 128, 200] {
            state.begin_prefill(full);
            let layout = state.window_layout(0, full);
            assert_eq!(layout, (full.min(WINDOW), false));
            for pos in (0..full).step_by(32) {
                assert_eq!(state.window_layout(pos, 32.min(full - pos)), layout);
            }
            assert_eq!(state.window_layout(full, 1), (WINDOW, true));
        }
    }

    #[test]
    fn host_snapshot_branches_from_an_unfinished_pair() {
        let mut original = AttentionState::default();
        let source = original.sources.entry(2).or_default();
        source.keys.packed = PackedRows::Owned(vec![1; INDEX_BYTES]);
        source.values.packed = PackedRows::Owned(vec![2; KV_BYTES]);
        source.pending_kv = vec![1.0; DIM];
        source.pending_gate = vec![0.0; DIM];
        original.windows.insert(
            2,
            Window {
                restored: None,
                rows: vec![17; DIM * 3],
                ring: None,
                epoch: 0,
                    tp_ring: None,
                    next_pos: 3,
            },
        );
        original.selected = vec![vec![0]];
        original.blocks = vec![vec![0]];
        let mut branch = original.host_snapshot().unwrap();
        assert!(branch.blocks.is_empty() && branch.selected.is_empty());
        assert_eq!(branch.windows[&2].next_pos, 3);
        assert_eq!(branch.windows[&2].rows, original.windows[&2].rows);
        let copied = branch.sources.get_mut(&2).unwrap();
        assert!(copied.keys.devices.is_empty() && copied.values.devices.is_empty());
        assert_eq!(&*copied.keys.packed, &*original.sources[&2].keys.packed);
        assert_eq!(&*copied.values.packed, &*original.sources[&2].values.packed);
        let output = pool_pairs(
            &[3.; DIM],
            &[0.; DIM],
            &mut copied.pending_kv,
            &mut copied.pending_gate,
        );
        assert_eq!(output, [2.; DIM]);
        assert_eq!(original.sources[&2].pending_kv, [1.; DIM]);
    }

    #[test]
    fn two_stage_index_keeps_newest_partial_block() {
        let mut scores = vec![0.; TOP_BLOCKS * BLOCK + 3];
        scores[..BLOCK].fill(-3.);
        scores[TOP_BLOCKS * BLOCK..].fill(-10.);
        let keep = candidate_blocks(&scores);
        assert_eq!(keep.len(), TOP_BLOCKS);
        assert_eq!(keep[0], 1);
        assert_eq!(keep.last(), Some(&TOP_BLOCKS));
        assert_eq!(best(&[1., 3., 2., 3.], 2), [1, 3]);
    }

    #[test]
    fn verification_restores_compressed_bytes_and_each_possible_pending_pair() -> Result<()> {
        for pos in [3, 4] {
            let n = 7;
            let raw: Vec<_> = (0..(pos + n) * DIM).map(|i| (i % 3741) as f32).collect();
            let gate: Vec<_> = raw.iter().map(|v| -v).collect();
            for accepted in 0..=n {
                let mut state = AttentionState::default();
                let mut src = Source::default();
                let base = pos * DIM;
                pool_pairs(
                    &raw[..base],
                    &gate[..base],
                    &mut src.pending_kv,
                    &mut src.pending_gate,
                );
                state.begin_verify(pos, n)?;
                let pending = PendingPairs::capture(pos, &src, &raw[base..], &gate[base..]);
                state.verify.as_mut().unwrap().pending.insert(2, pending);
                pool_pairs(
                    &raw[base..],
                    &gate[base..],
                    &mut src.pending_kv,
                    &mut src.pending_gate,
                );
                src.keys
                    .packed
                    .for_append()
                    .resize((pos + n) / 2 * INDEX_BYTES, 1);
                src.values
                    .packed
                    .for_append()
                    .resize((pos + n) / 2 * KV_BYTES, 2);
                state.sources.insert(2, src);
                for layer in 0..40 {
                    state.windows.insert(
                        layer,
                        Window {
                            epoch: 0,
                    tp_ring: None,
                    next_pos: pos + n,
                            ..Default::default()
                        },
                    );
                }
                state.finish_verify(accepted)?;
                let next = pos + accepted;
                assert!(state.windows.values().all(|w| w.next_pos == next));
                let src = &state.sources[&2];
                assert_eq!(src.values.packed.len(), next / 2 * KV_BYTES);
                assert_eq!(src.keys.packed.len(), next / 2 * INDEX_BYTES);
                let mut kv = Vec::new();
                let mut gates = Vec::new();
                pool_pairs(&raw[..next * DIM], &gate[..next * DIM], &mut kv, &mut gates);
                assert_eq!(src.pending_kv, kv);
                assert_eq!(src.pending_gate, gates);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to a visible CUDA sm_120 inference GPU ordinal"]
    fn cuda_window_wrap_snapshot_and_speculative_rewind() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let pos = 291;
        let batch = WINDOW + 1;
        let mut state = AttentionState::default();
        state.begin_verify(pos, batch)?;
        let rows: Vec<_> = (0..(pos + batch) * DIM)
            .map(|i| (i * 613 % 65521) as u16)
            .collect();
        let mut window = Window {
            restored: None,
            rows: rows[(pos - WINDOW + 1) * DIM..pos * DIM].to_vec(),
            ring: None,
            epoch: 0,
                    tp_ring: None,
                    next_pos: pos,
        };
        let new = upload(device, &rows[pos * DIM..])?;
        let ring = window.on(device, None)?;
        cuda_ok(
            unsafe {
                ds4_attn_window(
                    device,
                    ring.ptr.as_ptr(),
                    pos as i32,
                    batch as i32,
                    new.data(),
                    DEVICE_TO_DEVICE,
                )
            },
            "writing tentative window",
        )?;
        for keep in 0..=batch {
            let end = pos + keep;
            window.next_pos = end;
            let snapshot = window.host_snapshot()?;
            assert_eq!(snapshot.rows, rows[(end - WINDOW + 1) * DIM..end * DIM]);
        }
        Ok(())
    }

    fn upload<T: Copy>(device: i32, host: &[T]) -> Result<GpuBuffer> {
        let buf = GpuBuffer::new(device)?;
        buf.write(host)?;
        Ok(buf)
    }

    /// The grouped multi-session decode launch reproduces the per-session
    /// kernels bit for bit: two sessions with different row counts and pick
    /// widths, real windows (span 128, decode), and a shared compressed cache.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn cuda_grouped_sparse_fast_matches_per_session() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let sample = |i: usize| {
            let z = (i as u32).wrapping_mul(0x9e3779b9);
            let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
            b16(((z >> 16) as f32 - 32768.) / 24491.)
        };
        let mut compressed: Vec<f32> = (0..(512 + 5) * DIM).map(|j| sample(j + 341)).collect();
        for row in compressed.chunks_exact_mut(DIM) {
            fp8_qdq(&mut row[..NOPE], 64);
        }
        let mut source = Rows::default();
        pack_values(&compressed, source.packed.for_append());
        let cache = source.on(dev, None)?;
        let sinks: Vec<f32> = (0..HEADS).map(|h| sample(h + 119) * 4.).collect();
        let sink = upload(dev, &sinks)?;
        let scratch = GpuBuffer::new(dev)?;
        let span = WINDOW;
        struct Sess {
            rows: usize,
            width: usize,
            pos: usize,
            q: GpuBuffer,
            prior: GpuBuffer,
            current: GpuBuffer,
            ids: GpuBuffer,
            out_ref: GpuBuffer,
            out_grp: GpuBuffer,
        }
        let mut sess = Vec::new();
        for (k, (rows, width, pos)) in [(5usize, 512usize, 1000usize), (9, 448, 2300), (1, 64, 777)]
            .into_iter()
            .enumerate()
        {
            let seed = 1000 * k;
            let to_bf16 = |w: &[f32]| upload(dev, &w.iter().map(|&x| bf16::from_f32(x).to_bits()).collect::<Vec<_>>());
            let prior: Vec<f32> = (0..2 * WINDOW * DIM).map(|j| sample(j + seed + 3)).collect();
            let current: Vec<f32> = (0..rows * DIM).map(|j| sample(j + seed + 11)).collect();
            let queries: Vec<f32> = (0..rows * HEADS * DIM).map(|j| sample(j + seed + 97)).collect();
            let ids: Vec<i32> = (0..rows * width)
                .map(|i| {
                    let (t, j) = (i / width, i % width);
                    if (t + j + k) % 13 == 0 {
                        -1
                    } else {
                        ((j * 57 + t + k) % (width + 5)) as i32
                    }
                })
                .collect();
            sess.push(Sess {
                rows,
                width,
                pos,
                q: upload(dev, &queries)?,
                prior: to_bf16(&prior)?,
                current: to_bf16(&current)?,
                ids: upload(dev, &ids)?,
                out_ref: upload(dev, &vec![f32::NAN; queries.len()])?,
                out_grp: upload(dev, &vec![f32::NAN; queries.len()])?,
            });
        }
        for s in &sess {
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast(
                        dev,
                        scratch.ptr.as_ptr(),
                        s.q.data(),
                        s.prior.data(),
                        s.current.data(),
                        s.pos as i32,
                        0,
                        span as i32,
                        1,
                        cache,
                        s.ids.data(),
                        s.width as i32,
                        sink.data(),
                        s.rows as i32,
                        s.out_ref.data(),
                    )
                },
                "per-session sparse attention",
            )?;
        }
        let mut toks = Vec::new();
        let cache_data: *const c_void = unsafe { ds4_attn_data(cache) };
        for s in &sess {
            for r in 0..s.rows {
                toks.push(FastTok {
                    prior: s.prior.data::<u16>(),
                    current: s.current.data::<u16>(),
                    cache: cache_data,
                    picks: unsafe { s.ids.data::<i32>().add(r * s.width) },
                    sink: sink.data(),
                    q: unsafe { s.q.data::<f32>().add(r * HEADS * DIM) },
                    out: unsafe { s.out_grp.data::<f32>().add(r * HEADS * DIM) },
                    width: s.width as i32,
                    pos: s.pos as i32,
                    tile: r as i32,
                    span: span as i32,
                    decode: 1,
                    pad: 0,
                });
            }
        }
        let cols = toks
            .iter()
            .map(|t| ((t.span + t.width) as usize).next_multiple_of(64))
            .max()
            .unwrap();
        let words: Vec<f32> = {
            let bytes = unsafe {
                std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), toks.len() * size_of::<FastTok>())
            };
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]])))
                .collect()
        };
        let tok_dev = upload(dev, &words)?;
        let scratch2 = GpuBuffer::new(dev)?;
        let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, toks.len() as i32) };
        unsafe { ds4_attn_prepare_tail(dev, scratch2.ptr.as_ptr(), 0, needed) };
        cuda_ok(
            unsafe {
                ds4_attn_sparse_fast_group(
                    dev,
                    scratch2.ptr.as_ptr(),
                    tok_dev.data(),
                    toks.len() as i32,
                    cols as i32,
                )
            },
            "grouped sparse attention",
        )?;
        for (k, s) in sess.iter().enumerate() {
            let n = s.rows * HEADS * DIM;
            let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
            read(&s.out_ref, &mut a)?;
            read(&s.out_grp, &mut b)?;
            let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(diff, 0, "session {k}: {diff} of {n} outputs differ");
            assert!(a.iter().all(|v| v.is_finite()), "session {k}: non-finite reference");
        }
        Ok(())
    }

    /// Model-free identity test for decode tensor-parallel attention
    /// (`WW_DECODE_TP=1`, `forward_group_tp`): query rotation, grouped sparse
    /// attention and output rotation + FP8 QDQ run as two 32-head halves
    /// (heads 0-31 on WW_TEST_DEVICE, heads 32-63 on WW_TEST_PEER, default
    /// the same device, reading byte copies of the window ring, packed rows,
    /// compressed rows and picks, with the sink offset by 32) must equal the
    /// single 64-head path bit for bit. Context is 404k-like: 202,076 ratio-2
    /// compressed rows, picks spread over all of them, positions near 404,151.
    /// Cases: one session at 1, 8, 10 and 16 rows, and two sessions (10 + 6
    /// rows, different pick widths). Each half's output buffer carries a
    /// canary tail that must survive (32-head stride check).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE (and optionally WW_TEST_PEER) on inference GPUs"]
    fn cuda_tp_head_split_attention_matches_single_gpu() -> Result<()> {
        const LOCAL: usize = HEADS / 2;
        const CANARY: usize = 4096;
        let canary = f32::from_bits(0x7fa5_5a5a);
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = match crate::env::var("WW_TEST_PEER") {
            Ok(v) => v.parse()?,
            Err(_) => dev,
        };
        let sample = |i: usize| {
            let z = (i as u32).wrapping_mul(0x9e3779b9);
            let z = (z ^ (z >> 15)).wrapping_mul(0x735a2d97);
            b16(((z >> 16) as f32 - 32768.) / 24491.)
        };
        // 404,151 tokens at ratio 2, plus slack for the rows of this step.
        let n_rows = 202_076usize;
        let mut source = Rows::default();
        {
            let packed = source.packed.for_append();
            let mut row = vec![0f32; DIM];
            for r in 0..n_rows {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = sample(r * DIM + j + 341);
                }
                pack_values(&row, packed);
            }
        }
        let mut peer_source = Rows::default();
        peer_source.packed.for_append().extend_from_slice(&source.packed);
        let cache = source.on(dev, None)?;
        let peer_cache = peer_source.on(peer, None)?;
        let cache_data: *const c_void = unsafe { ds4_attn_data(cache) };
        let peer_cache_data: *const c_void = unsafe { ds4_attn_data(peer_cache) };
        let sinks: Vec<f32> = (0..HEADS).map(|h| sample(h + 119) * 4.).collect();
        let sink = upload(dev, &sinks)?;
        let peer_sink = upload(peer, &sinks)?;
        let span = WINDOW;
        let words = |toks: &[FastTok]| -> Vec<f32> {
            let bytes = unsafe { std::slice::from_raw_parts(toks.as_ptr().cast::<u8>(), toks.len() * size_of::<FastTok>()) };
            bytes.chunks_exact(4).map(|c| f32::from_bits(u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))).collect()
        };
        let cases: [&[(usize, usize, usize)]; 5] = [
            &[(1, 512, 404_150)],
            &[(8, 512, 404_143)],
            &[(10, 512, 404_141)],
            &[(16, 512, 404_135)],
            &[(10, 512, 404_141), (6, 448, 377_002)],
        ];
        let mut compared = 0usize;
        for (case, sessions) in cases.iter().enumerate() {
            let total: usize = sessions.iter().map(|s| s.0).sum();
            struct Side {
                prior: GpuBuffer,
                current: GpuBuffer,
                ids: GpuBuffer,
            }
            let mut home_sides = Vec::new();
            let mut peer_sides = Vec::new();
            let mut freqs_host: Vec<f32> = Vec::with_capacity(total * ROPE);
            for (k, &(rows, width, pos)) in sessions.iter().enumerate() {
                let seed = 7919 * (case * 4 + k + 1);
                let prior: Vec<u16> = (0..2 * WINDOW * DIM).map(|j| bf16::from_f32(sample(j + seed + 3)).to_bits()).collect();
                let current: Vec<u16> = (0..rows * DIM).map(|j| bf16::from_f32(sample(j + seed + 11)).to_bits()).collect();
                let ids: Vec<i32> = (0..rows * width)
                    .map(|i| {
                        let (t, j) = (i / width, i % width);
                        if (t + j + k) % 13 == 0 {
                            -1
                        } else {
                            ((j as u64 * 2_654_435_761 + t as u64 * 40_503 + seed as u64) % n_rows as u64) as i32
                        }
                    })
                    .collect();
                for r in 0..rows {
                    for pair in rotary_freqs(pos + r, true) {
                        freqs_host.extend_from_slice(&pair);
                    }
                }
                home_sides.push(Side { prior: upload(dev, &prior)?, current: upload(dev, &current)?, ids: upload(dev, &ids)? });
                peer_sides.push(Side { prior: upload(peer, &prior)?, current: upload(peer, &current)?, ids: upload(peer, &ids)? });
            }
            let queries: Vec<f32> = (0..total * HEADS * DIM).map(|j| sample(j + 97 + case * 1_000_003)).collect();
            let (q_lo, q_hi): (Vec<f32>, Vec<f32>) = {
                let (mut lo, mut hi) = (Vec::new(), Vec::new());
                for row in queries.chunks_exact(HEADS * DIM) {
                    lo.extend_from_slice(&row[..LOCAL * DIM]);
                    hi.extend_from_slice(&row[LOCAL * DIM..]);
                }
                (lo, hi)
            };
            let q_full = upload(dev, &queries)?;
            let q_home = upload(dev, &q_lo)?;
            let q_peer = upload(peer, &q_hi)?;
            let out_full = upload(dev, &vec![f32::NAN; total * HEADS * DIM])?;
            let mut canaried = vec![f32::NAN; total * LOCAL * DIM];
            canaried.extend(std::iter::repeat_n(canary, CANARY));
            let o_home = upload(dev, &canaried)?;
            let o_peer = upload(peer, &canaried)?;
            let freqs = upload(dev, &freqs_host)?;
            let peer_freqs = upload(peer, &freqs_host)?;
            // Query rotation: 64 heads in one launch against 32 + 32.
            for (d, q, f, n) in [
                (dev, &q_full, &freqs, HEADS),
                (dev, &q_home, &freqs, LOCAL),
                (peer, &q_peer, &peer_freqs, LOCAL),
            ] {
                cuda_ok(
                    unsafe { ds4_attn_transform(d, q.data(), ptr::null_mut(), f.data(), n as i32, DIM as i32, 0, 0, total as i32) },
                    "rotating test queries",
                )?;
            }
            let (mut full_toks, mut home_toks, mut peer_toks) = (Vec::new(), Vec::new(), Vec::new());
            let mut row0 = 0;
            for (k, &(rows, width, pos)) in sessions.iter().enumerate() {
                for r in 0..rows {
                    let g = row0 + r;
                    let tok = |side: &Side, cache: *const c_void, sink: *const f32, q: *const f32, out: *mut f32| FastTok {
                        prior: side.prior.data::<u16>(),
                        current: side.current.data::<u16>(),
                        cache,
                        picks: unsafe { side.ids.data::<i32>().add(r * width) },
                        sink,
                        q,
                        out,
                        width: width as i32,
                        pos: pos as i32,
                        tile: r as i32,
                        span: span as i32,
                        decode: 1,
                        pad: 0,
                    };
                    full_toks.push(tok(
                        &home_sides[k],
                        cache_data,
                        sink.data(),
                        unsafe { q_full.data::<f32>().add(g * HEADS * DIM) },
                        unsafe { out_full.data::<f32>().add(g * HEADS * DIM) },
                    ));
                    home_toks.push(tok(
                        &home_sides[k],
                        cache_data,
                        sink.data(),
                        unsafe { q_home.data::<f32>().add(g * LOCAL * DIM) },
                        unsafe { o_home.data::<f32>().add(g * LOCAL * DIM) },
                    ));
                    peer_toks.push(tok(
                        &peer_sides[k],
                        peer_cache_data,
                        unsafe { peer_sink.data::<f32>().add(LOCAL) },
                        unsafe { q_peer.data::<f32>().add(g * LOCAL * DIM) },
                        unsafe { o_peer.data::<f32>().add(g * LOCAL * DIM) },
                    ));
                }
                row0 += rows;
            }
            let cols = full_toks
                .iter()
                .map(|t| ((t.span + t.width) as usize).next_multiple_of(64))
                .max()
                .unwrap();
            let needed = unsafe { ds4_attn_sparse_group_bytes(cols as i32, total as i32) };
            let full_dev = upload(dev, &words(&full_toks))?;
            let home_dev = upload(dev, &words(&home_toks))?;
            let peer_dev = upload(peer, &words(&peer_toks))?;
            let (work_full, work_home, work_peer) = (GpuBuffer::new(dev)?, GpuBuffer::new(dev)?, GpuBuffer::new(peer)?);
            for (d, w) in [(dev, &work_full), (dev, &work_home), (peer, &work_peer)] {
                unsafe { ds4_attn_prepare_tail(d, w.ptr.as_ptr(), 0, needed) };
            }
            cuda_ok(
                unsafe { ds4_attn_sparse_fast_group(dev, work_full.ptr.as_ptr(), full_dev.data(), total as i32, cols as i32) },
                "single-GPU grouped attention",
            )?;
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast_group_heads(peer, work_peer.ptr.as_ptr(), peer_dev.data(), total as i32, cols as i32, LOCAL as i32)
                },
                "head-split attention (peer)",
            )?;
            cuda_ok(
                unsafe {
                    ds4_attn_sparse_fast_group_heads(dev, work_home.ptr.as_ptr(), home_dev.data(), total as i32, cols as i32, LOCAL as i32)
                },
                "head-split attention (home)",
            )?;
            // Output inverse rotation + 32-column FP8 QDQ: 64 heads against 32 + 32.
            for (d, o, f, n) in [
                (dev, &out_full, &freqs, HEADS),
                (dev, &o_home, &freqs, LOCAL),
                (peer, &o_peer, &peer_freqs, LOCAL),
            ] {
                cuda_ok(
                    unsafe { ds4_attn_transform(d, o.data(), ptr::null_mut(), f.data(), n as i32, DIM as i32, 32, 1, total as i32) },
                    "rotating test outputs",
                )?;
            }
            let mut want = vec![0f32; total * HEADS * DIM];
            let mut lo = vec![0f32; total * LOCAL * DIM + CANARY];
            let mut hi = vec![0f32; total * LOCAL * DIM + CANARY];
            read(&out_full, &mut want)?;
            read(&o_home, &mut lo)?;
            read(&o_peer, &mut hi)?;
            assert!(want.iter().all(|v| v.is_finite()), "case {case}: non-finite reference");
            for (side, buf) in [("home", &lo), ("peer", &hi)] {
                assert!(
                    buf[total * LOCAL * DIM..].iter().all(|v| v.to_bits() == canary.to_bits()),
                    "case {case}: {side} wrote past its {LOCAL}-head rows"
                );
            }
            let mut diff = 0usize;
            for t in 0..total {
                for h in 0..HEADS {
                    let got = if h < LOCAL {
                        &lo[(t * LOCAL + h) * DIM..][..DIM]
                    } else {
                        &hi[(t * LOCAL + h - LOCAL) * DIM..][..DIM]
                    };
                    let reference = &want[(t * HEADS + h) * DIM..][..DIM];
                    diff += got.iter().zip(reference).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                }
            }
            assert_eq!(diff, 0, "case {case}: {diff} of {} head-split outputs differ", want.len());
            compared += want.len();
        }
        eprintln!("tp head-split attention: {compared} outputs bit-identical (devices {dev}/{peer})");
        Ok(())
    }

    fn read<T: Copy>(buf: &GpuBuffer, host: &mut [T]) -> Result<()> {
        cuda_ok(
            unsafe {
                ds4_attn_read(
                    buf.device,
                    buf.data(),
                    host.as_mut_ptr().cast(),
                    std::mem::size_of_val(host),
                )
            },
            "reading test output",
        )
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to a visible CUDA sm_120 inference GPU ordinal"]
    fn cuda_normalization_rope_and_quantization_match_reference() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let n = 3;
        let sample = |i: usize| ((i * 7057 % 19009) as f32 - 9000.) / 307.;
        for width in [512, 1280, 5120] {
            let x: Vec<_> = (0..n * width).map(sample).collect();
            let gamma: Vec<_> = (0..width).map(|i| b16(sample(i + 302) / 19.)).collect();
            let values = upload(device, &x)?;
            let g = upload(device, &gamma)?;
            let mut expected: Vec<_> = x.iter().copied().map(b16).collect();
            normalize(&mut expected, &gamma);
            cuda_ok(
                unsafe {
                    ds4_attn_normalize(device, values.data(), g.data(), width as i32, n as i32)
                },
                "normalization regression",
            )?;
            let mut actual = vec![0.; x.len()];
            read(&values, &mut actual)?;
            assert_eq!(actual, expected);
        }
        let angles: Vec<_> = (524284..524284 + n)
            .map(|pos| rotary_freqs(pos, true))
            .collect();
        let freqs = upload(device, &angles)?;
        for (heads, cols, group, inverse, window) in [
            (HEADS, DIM, 0, false, false),
            (HEADS, DIM, 32, true, false),
            (1, DIM, 64, false, true),
            (INDEX_HEADS, INDEX_DIM, INDEX_DIM, false, false),
        ] {
            let x: Vec<_> = (0..n * heads * cols).map(sample).collect();
            let mut expected: Vec<_> = x.iter().copied().map(b16).collect();
            for (i, row) in expected.chunks_exact_mut(cols).enumerate() {
                rotate(row, &angles[i / heads], inverse);
                if group > 0 {
                    fp8_qdq(&mut row[..if window { NOPE } else { cols }], group);
                }
            }
            let values = upload(device, &x)?;
            let packed = upload(device, &vec![0u16; x.len()])?;
            cuda_ok(
                unsafe {
                    ds4_attn_transform(
                        device,
                        values.data(),
                        if window {
                            packed.data()
                        } else {
                            ptr::null_mut()
                        },
                        freqs.data(),
                        heads as i32,
                        cols as i32,
                        group as i32,
                        i32::from(inverse),
                        n as i32,
                    )
                },
                "rotation regression",
            )?;
            if window {
                let mut actual = vec![0u16; x.len()];
                read(&packed, &mut actual)?;
                assert_eq!(
                    actual,
                    expected
                        .iter()
                        .map(|x| bf16::from_f32(*x).to_bits())
                        .collect::<Vec<_>>()
                );
            } else {
                let mut actual = vec![0.; x.len()];
                read(&values, &mut actual)?;
                assert_eq!(actual, expected);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_packed_scores_match_scalar_bits() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let rows = 8;
        let keys = 65_551;
        let mut packed = vec![0u8; keys * INDEX_BYTES];
        for (i, key) in packed
            .as_chunks_mut::<INDEX_BYTES>()
            .0
            .iter_mut()
            .enumerate()
        {
            for (j, v) in key[..INDEX_DIM].iter_mut().enumerate() {
                let code = (i * 41 + j * 137 + 3 * i * j) % 253;
                *v = (code % 127) as u8 | if code >= 127 { 0x80 } else { 0 };
            }
            let scale = 2f32.powi((i % 19) as i32 - 9);
            key[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
        }
        let packed = upload(device, &packed)?;
        let q: Vec<_> = (0..rows * INDEX_HEADS * INDEX_DIM)
            .map(|i| ((i * 503 % 1093) as f32 - 546.) / 77.)
            .collect();
        let w: Vec<_> = (0..rows * INDEX_HEADS)
            .map(|i| ((i * 571 % 1597) as f32 - 798.) / 109.)
            .collect();
        let q = upload(device, &q)?;
        let w = upload(device, &w)?;
        let scratch = GpuBuffer::new(device)?;
        for width in [1, 7, 8, 9, 31, 32, 33, 607, 65_537] {
            let ids: Vec<i32> = (0..rows * width)
                .map(|i| {
                    let (r, c) = (i / width, i % width);
                    if r == 0 || c % 5 == r % 5 || c >= width.saturating_sub(r) {
                        -1
                    } else {
                        ((c / 2 * 17 + r * 47) % keys) as i32
                    }
                })
                .collect();
            for candidates in [ptr::null(), ids.as_ptr()] {
                let score = |mode| -> Result<Vec<u32>> {
                    let mut out = vec![0f32; rows * width];
                    cuda_ok(
                        unsafe {
                            ds4_attn_scores(
                                device,
                                scratch.ptr.as_ptr(),
                                packed.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                candidates,
                                width as i32,
                                rows as i32,
                                out.as_mut_ptr(),
                                mode,
                            )
                        },
                        "checking packed index score bits",
                    )?;
                    Ok(out.into_iter().map(f32::to_bits).collect())
                };
                assert_eq!(score(0)?, score(1)?, "index scores width={width}");
                // These FP32 queries do not round-trip through one E4M3
                // group scale per head. Every fallback bit must match BF16 MMA.
                assert_eq!(score(2)?, score(3)?, "FP8 fallback width={width}");
                assert_eq!(score(2)?, score(4)?, "batched MQA fallback width={width}");
            }
        }
        Ok(())
    }

    #[test]
    fn batched_mqa_selects_large_contiguous_scans() {
        assert!(batched_mqa_tile(524288, 4, false));
        assert!(batched_mqa_tile(16384, 64, false));
        assert!(!batched_mqa_tile(16384, 64, true));
        assert!(!batched_mqa_tile(65536, 8, false));
        assert!(!batched_mqa_tile(600, 8192, false));
        assert!(!batched_mqa_tile(524288, 3, false));
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_mma_matches_quantized_scores() -> Result<()> {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut rng = StdRng::seed_from_u64(0x8e39);
        let rows = 9;
        let count = 16407;
        let mut packed = Vec::new();
        for i in 0..count {
            let gain = 2f32.powi((i % 5) - 2);
            let row: [f32; INDEX_DIM] = std::array::from_fn(|_| rng.gen_range(-gain..gain));
            pack_index_keys(&row, &mut packed);
        }
        // Masked lanes and partially filled warps must tolerate stale NaN
        // data in the cache row used to pad the MMA.
        packed[..INDEX_DIM].fill(0x7f);
        let keys = upload(device, &packed)?;
        let mut q: Vec<f32> = (0..rows * INDEX_HEADS * INDEX_DIM)
            .map(|_| rng.gen_range(-2.0..2.0))
            .collect();
        fp8_qdq(&mut q, INDEX_DIM);
        let q = upload(device, &q)?;
        let w: Vec<f32> = (0..rows * INDEX_HEADS)
            .map(|_| rng.gen_range(-3.0..3.0))
            .collect();
        let w = upload(device, &w)?;
        for width in [1usize, 15, 16, 17, 255, 256, 257, 613, 16_391] {
            let ids: Vec<i32> = (0..rows * width)
                .map(|i| {
                    let (r, c) = (i / width, i % width);
                    if r == 1 || c % 7 == r % 7 || c >= width.saturating_sub(r) {
                        -1
                    } else {
                        ((c / 2 * 157 + r * 13) % count as usize) as i32
                    }
                })
                .collect();
            for filtered in [false, true] {
                let score = |mode| -> Result<Vec<f32>> {
                    let scratch = upload(device, &vec![0xffu8; rows * width * 8 + 512])?;
                    let mut out = vec![f32::NAN; rows * width];
                    cuda_ok(
                        unsafe {
                            ds4_attn_scores(
                                device,
                                scratch.ptr.as_ptr(),
                                keys.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                if filtered { ids.as_ptr() } else { ptr::null() },
                                width as i32,
                                rows as i32,
                                out.as_mut_ptr(),
                                mode,
                            )
                        },
                        "checking prompt index scores",
                    )?;
                    Ok(out)
                };
                let reference = score(0)?;
                let fp8 = score(3)?;
                let batched = score(4)?;
                for (i, (single, grouped)) in fp8.iter().zip(&batched).enumerate() {
                    assert_eq!(
                        single.to_bits(),
                        grouped.to_bits(),
                        "batched MQA width={width} slot={i}"
                    );
                }
                for mode in [2, 3] {
                    let actual = score(mode)?;
                    for (i, (&a, &b)) in actual.iter().zip(&reference).enumerate() {
                        if filtered && ids[i] < 0 {
                            assert_eq!(a, f32::NEG_INFINITY);
                        } else {
                            assert!(
                            (a - b).abs() <= 1e-5 + 3e-6 * b.abs(),
                            "width={width} filtered={filtered} slot={i} expected={b} actual={a}"
                        );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_fp8_preserves_query_exponent_and_mixed_fallback_rows() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let rows = 2;
        let mut keys = [0u8; INDEX_BYTES];
        keys[0] = e4m3_code(448.);
        keys[INDEX_DIM..].copy_from_slice(&2f32.powi(118).to_le_bytes());
        let keys = upload(dev, &keys)?;
        let mut q = vec![0f32; rows * INDEX_HEADS * INDEX_DIM];
        q[0] = 1. / 64.; // E4M3 encoded as 256 with scale 2^-14.
        q[INDEX_HEADS * INDEX_DIM] = 0.014111; // Must use the BF16 fallback.
        let q = upload(dev, &q)?;
        let mut w = vec![0f32; rows * INDEX_HEADS];
        w[0] = 64.;
        w[INDEX_HEADS] = 64.;
        let w = upload(dev, &w)?;
        let scratch = GpuBuffer::new(dev)?;
        let score = |mode| -> Result<[f32; 2]> {
            let mut out = [f32::NAN; 2];
            cuda_ok(
                unsafe {
                    ds4_attn_scores(
                        dev,
                        scratch.ptr.as_ptr(),
                        keys.ptr.as_ptr(),
                        q.data(),
                        w.data(),
                        ptr::null(),
                        1,
                        rows as i32,
                        out.as_mut_ptr(),
                        mode,
                    )
                },
                "checking mixed FP8 and BF16 index rows",
            )?;
            Ok(out)
        };
        let result = score(3)?;
        assert_eq!(result, score(4)?);
        assert!(result.iter().all(|s| s.is_finite()));
        assert_eq!(result[0], 7. * 2f32.powi(118));
        assert_eq!(result, score(2)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_signed_heads_resolve_close_cutoff_and_exact_ties() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let width = TOP + 8;
        let rows = 2;
        let pos = width - rows;

        // 511 positions score above the cutoff. Row 0 must choose the earlier
        // of two tied keys. Row 1 exposes a new key that beats both by 2^-15.
        let mut keys = vec![0u8; width * INDEX_BYTES];
        let mut expected_scores = Vec::with_capacity(width);
        for (i, key) in keys.as_chunks_mut::<INDEX_BYTES>().0.iter_mut().enumerate() {
            let step = if i < TOP - 1 {
                -2.
            } else if i == width - 1 {
                -1.
            } else if i == TOP + 1 || i == TOP + 3 {
                0.
            } else {
                1.
            };
            key[..INDEX_DIM].fill(e4m3_code(1.));
            key[1] = e4m3_code(step / 512.);
            key[INDEX_DIM..].copy_from_slice(&1f32.to_le_bytes());
            expected_scores.push(-4. / 64. - step / 32768.);
        }
        let mut queries = vec![0f32; rows * INDEX_HEADS * INDEX_DIM];
        let mut weights = vec![0f32; rows * INDEX_HEADS];
        for (i, q) in queries
            .as_chunks_mut::<INDEX_DIM>()
            .0
            .iter_mut()
            .enumerate()
        {
            let head = i % INDEX_HEADS;
            q[0] = [0.5, 1., 2., -1.][head % 4];
            q[1] = f32::from(head == 1);
            // Changing only head 2 contributes a constant -32/64 shift.
            weights[i] = if head == 2 {
                -14.
            } else {
                [1., -1., 2., -1.][head % 4]
            };
            // Opposite features cancel. ReLU suppresses every fourth head
            // before the remaining positive and negative weights are applied.
            for pair in q[2..].chunks_exact_mut(2) {
                let v = ((head % 8) + 1) as f32 / 16.;
                pair.copy_from_slice(&[v, -v]);
            }
        }
        let keys = upload(dev, &keys)?;
        let q = upload(dev, &queries)?;
        let w = upload(dev, &weights)?;
        let mut bytes = 0;
        cuda_ok(
            unsafe { ds4_attn_index_bytes(width as i32, rows as i32, &mut bytes) },
            "sizing close-cutoff scratch",
        )?;
        let scratch = upload(dev, &vec![0xffu8; bytes])?;
        for mode in [1, 2, 3, 4] {
            let picks = upload(dev, &vec![-9i32; rows * TOP])?;
            let mut actual = vec![f32::NAN; width * rows];
            cuda_ok(
                unsafe {
                    ds4_attn_scores(
                        dev,
                        scratch.ptr.as_ptr(),
                        keys.ptr.as_ptr(),
                        q.data(),
                        w.data(),
                        ptr::null(),
                        width as i32,
                        rows as i32,
                        actual.as_mut_ptr(),
                        mode,
                    )
                },
                "checking close-cutoff scores",
            )?;
            // This bound is less than half the 2^-15 cutoff gap. Ranking
            // must agree exactly, including the lower-index tie breaker.
            for (i, row) in actual.chunks_exact(width).enumerate() {
                let boundary_key = if i == 0 { TOP + 1 } else { width - 1 };
                assert!(
                    row[boundary_key] < 0.,
                    "cutoff must be negative, mode={mode} row={i}"
                );
                for (&a, &b) in row.iter().zip(&expected_scores) {
                    assert!((a - b).abs() <= 1e-5, "mode={mode}: {a} vs {b}");
                }
            }
            cuda_ok(
                unsafe {
                    ds4_attn_index_select(
                        dev,
                        scratch.data(),
                        keys.ptr.as_ptr(),
                        q.data(),
                        w.data(),
                        ptr::null(),
                        width as i32,
                        pos as i32,
                        1,
                        rows as i32,
                        picks.data(),
                        ptr::null_mut(),
                        mode,
                    )
                },
                "ranking close-cutoff keys",
            )?;
            let mut actual = vec![-1i32; rows * TOP];
            read(&picks, &mut actual)?;
            for (i, row) in actual.chunks_exact(TOP).enumerate() {
                let expected = best(&expected_scores[..pos + i + 1], TOP);
                assert_eq!(expected[TOP - 1], if i == 0 { TOP + 1 } else { width - 1 });
                assert_eq!(
                    row,
                    expected.into_iter().map(|id| id as i32).collect::<Vec<_>>(),
                    "close-cutoff winners mode={mode}, row={i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_matches_cpu_ranking_across_causal_thresholds() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let short = upload(device, &[-9i32; 6])?;
        cuda_ok(
            unsafe { ds4_attn_index_ids(device, short.data(), 2, 1, 2, 3) },
            "short index rows",
        )?;
        let mut host = [0i32; 6];
        read(&short, &mut host)?;
        assert_eq!(host, [0, -1, 0, -1, 0, 1]);
        check_index_ranking(device, 1)?;
        check_index_ranking(device, 2)?;
        check_index_ranking(device, 3)?;
        check_index_ranking(device, 4)?;
        check_index_ranking(device, INDEX_MODE_MULTIROW)?;
        check_index_ranking(device, INDEX_MODE_MULTIROW_RELAY)?;
        check_index_ranking(device, INDEX_MODE_MULTIROW_INPLACE)
    }

    #[test]
    fn score_epilogue_flag_selects_the_relay_only_for_mode5() {
        // Strict parse: "2" selects the quad relay, "3" its in-place variant.
        for (value, epilogue) in [(None, 1), (Some("0"), 1), (Some("1"), 1), (Some("2"), 2), (Some(" 2"), 1), (Some("3"), 3), (Some("4"), 1)] {
            assert_eq!(parse_index_score_epilogue(value.map(std::ffi::OsStr::new)), epilogue, "{value:?}");
        }
        let layer20 = 404_224;
        // The relay replaces mode 5 exactly where level 3 picks mode 5.
        for (width, rows, filtered) in [(layer20 / 2, 7, false), (layer20, 5, false), (layer20, 1, false), (TOP_BLOCKS * BLOCK, 8, true), (MULTIROW_MIN_WIDTH - 1, 8, false)] {
            for level in [0, 1, 3] {
                let mode = decode_score_mode(level, width, rows, filtered);
                assert_eq!(with_score_epilogue(mode, 1), mode);
                let expected = if mode == INDEX_MODE_MULTIROW { INDEX_MODE_MULTIROW_RELAY } else { mode };
                assert_eq!(with_score_epilogue(mode, 2), expected, "{level} {width}x{rows} {filtered}");
                let expected = if mode == INDEX_MODE_MULTIROW { INDEX_MODE_MULTIROW_INPLACE } else { mode };
                assert_eq!(with_score_epilogue(mode, 3), expected, "{level} {width}x{rows} {filtered}");
            }
        }
        assert_eq!(with_score_epilogue(decode_score_mode(3, layer20, 5, false), 2), INDEX_MODE_MULTIROW_RELAY);
        // Prompt and scalar modes never change.
        for mode in 0..=4 {
            assert_eq!(with_score_epilogue(mode, 2), mode);
            assert_eq!(with_score_epilogue(mode, 3), mode);
        }
        for relay in [INDEX_MODE_MULTIROW_RELAY, INDEX_MODE_MULTIROW_INPLACE] {
            // Context-parallel scans keep mode 2's kernel under either epilogue.
            assert_eq!(cp_score_mode(relay), 2);
            assert!(cp_index::mode_supported(cp_score_mode(relay)));
            // The FP8 batch exclusion does not catch it: the batched selection takes relay tiles.
            let tile = IndexTile { t: 0, rows: 5, width: layer20, filtered: false, score_mode: relay };
            assert!(index_batch::batchable(&[tile]));
        }
    }

    #[test]
    fn multirow_index_mode_needs_a_shared_dense_scan() {
        // The variable is parsed strictly; only 1 and 3 enable the MMA scorer.
        for (value, level) in [(None, 0), (Some("0"), 0), (Some("1"), 1), (Some("2"), 0), (Some("3"), 3), (Some(" 3"), 0)] {
            assert_eq!(parse_decode_index_mma(value.map(std::ffi::OsStr::new)), level, "{value:?}");
        }
        let ratio2 = 404_224 / 2;
        let layer20 = 404_224;
        // Level 3 picks the multi-row scorer for dense scans of two or more rows.
        for (width, rows) in [(ratio2, 2), (ratio2, 7), (ratio2, 10), (layer20, 5), (MULTIROW_MIN_WIDTH, 12)] {
            assert_eq!(decode_score_mode(3, width, rows, false), INDEX_MODE_MULTIROW, "{width}x{rows}");
            // Level 1 stays on mode 2.
            assert_eq!(decode_score_mode(1, width, rows, false), 2);
        }
        // Single rows, gathered candidate rows, short scans and calls above the
        // per-call position cap fall back to mode 2.
        assert_eq!(decode_score_mode(3, layer20, 1, false), 2);
        assert_eq!(decode_score_mode(3, TOP_BLOCKS * BLOCK, 8, true), 2);
        assert_eq!(decode_score_mode(3, MULTIROW_MIN_WIDTH - 1, 8, false), 2);
        assert_eq!(decode_score_mode(3, layer20, 6, false), 2);
        assert_eq!(decode_score_mode(3, INDEX_CALL_POSITIONS / 2 + 1, 2, false), 2);
        // The callers' row split keeps every dense decode call inside the cap.
        for width in [MULTIROW_MIN_WIDTH, ratio2, layer20, 1 << 20] {
            let rows = (INDEX_CALL_POSITIONS / width).max(1);
            let expected = if rows >= 2 { INDEX_MODE_MULTIROW } else { 2 };
            assert_eq!(decode_score_mode(3, width, rows, false), expected, "{width}");
        }
        // Context-parallel scans keep their per-row key streams on mode 2's kernel.
        assert_eq!(cp_score_mode(INDEX_MODE_MULTIROW), 2);
        for mode in 0..=4 {
            assert_eq!(cp_score_mode(mode), mode);
        }
        assert!(cp_index::mode_supported(cp_score_mode(INDEX_MODE_MULTIROW)));
    }

    /// Mode 5 (multi-row) writes the same score bits as mode 2 for every row,
    /// key and masked tail, on the decode shapes: ratio-2 layers and layer 20
    /// at 16k..404k positions, 1..12 rows (1 is mode 2's own kernel).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_multirow_index_scores_match_mode2_bit_for_bit() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let hash = |i: u64| {
            let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let max_rows = 12;
        let max_width = 404_224 + max_rows;
        // Finite E4M3 keys (0x7f/0xff are NaN) and positive scales over 2^-12..2^3,
        // half of them not powers of two.
        let mut keys = vec![0u8; max_width * INDEX_BYTES];
        for (k, row) in keys.as_chunks_mut::<INDEX_BYTES>().0.iter_mut().enumerate() {
            for (j, b) in row[..INDEX_DIM].iter_mut().enumerate() {
                let v = hash((k * INDEX_DIM + j) as u64) as u8;
                *b = if v & 0x7f == 0x7f { v ^ 1 } else { v };
            }
            let h = hash(!(k as u64));
            let scale = 2f32.powi((h % 16) as i32 - 12) * if h & 16 != 0 { 1.0 + (h >> 40) as f32 / 16_777_216.0 } else { 1.0 };
            row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
        }
        let keys = upload(device, &keys)?;
        let q: Vec<f32> = (0..max_rows * INDEX_HEADS * INDEX_DIM)
            .map(|i| {
                let h = hash(i as u64 ^ 0x5151);
                let mag = 2f32.powi((h % 9) as i32 - 6) * (1.0 + ((h >> 8) & 0xffff) as f32 / 65_536.0);
                if h & (1 << 40) != 0 { -mag } else { mag }
            })
            .collect();
        let w: Vec<f32> = (0..max_rows * INDEX_HEADS)
            .map(|i| ((hash(i as u64 ^ 0xa11) >> 40) as f32 / 16_777_216.0 - 0.3) * 96.0)
            .collect();
        let q = upload(device, &q)?;
        let w = upload(device, &w)?;
        let ids = upload(device, &vec![0i32; max_rows * max_width])?;
        let total = max_rows * max_width;
        let mut want = vec![0f32; total];
        let mut got = vec![0f32; total];
        let mut checked = 0usize;
        for (ratio, context) in [(2, 16_384 * 2), (1, 16_384), (2, 65_537 * 2), (1, 101_003), (2, 404_224), (1, 404_224)] {
            for rows in 1..=max_rows {
                // Last row sees every key; earlier rows have masked tails.
                let width = (context + rows) / ratio;
                let pos = context as i32;
                for masked in [true, false] {
                    if !masked && rows % 4 != 2 {
                        continue;
                    }
                    let run = |mode: i32, fill: u32| -> Result<Vec<f32>> {
                        let out = upload(device, &vec![f32::from_bits(fill); rows * width])?;
                        cuda_ok(
                            unsafe {
                                ds4_attn_index_score_rows(
                                    device,
                                    keys.ptr.as_ptr(),
                                    q.data(),
                                    w.data(),
                                    ids.data(),
                                    width as i32,
                                    if masked { pos } else { -1 },
                                    ratio as i32,
                                    rows as i32,
                                    out.data(),
                                    mode,
                                )
                            },
                            "multi-row index scores",
                        )?;
                        let mut host = vec![0f32; rows * width];
                        read(&out, &mut host)?;
                        Ok(host)
                    };
                    // Distinct NaN fills expose any score either kernel leaves unwritten.
                    want[..rows * width].copy_from_slice(&run(2, 0x7fc0_0001)?);
                    got[..rows * width].copy_from_slice(&run(INDEX_MODE_MULTIROW, 0x7fc0_0002)?);
                    let mut masked_count = 0;
                    for i in 0..rows * width {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "ratio {ratio} width {width} rows {rows} masked {masked}: row {} key {}: {} vs {}",
                            i / width,
                            i % width,
                            got[i],
                            want[i]
                        );
                        masked_count += usize::from(want[i] == f32::NEG_INFINITY);
                    }
                    let expected_masked: usize = if masked {
                        (0..rows).map(|j| width - (context + j + 1) / ratio).sum()
                    } else {
                        0
                    };
                    assert_eq!(masked_count, expected_masked, "masked tail {width}x{rows}");
                    checked += rows * width;
                }
            }
        }
        eprintln!("multi-row scorer: {checked} scores identical to mode 2");
        Ok(())
    }

    /// Modes 6 and 7 (quad-relay epilogues) write the same score bits as mode 5 (the
    /// production `WW_DECODE_INDEX_MMA=3` scorer) for every row, key and
    /// masked tail: 25k, 202k and 404k keys, 1..9 rows, causal ids and none,
    /// on every device in `WW_TEST_DEVICES` (default `WW_TEST_DEVICE`).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_index_score_epilogue_matches_mode3() -> Result<()> {
        let devices: Vec<i32> = match crate::env::var("WW_TEST_DEVICES") {
            Ok(list) => list.split(',').map(|d| d.trim().parse()).collect::<Result<_, _>>()?,
            Err(_) => vec![crate::env::var("WW_TEST_DEVICE")?.parse()?],
        };
        let hash = |i: u64| {
            let mut z = i.wrapping_add(0x9e37_79b9_7f4a_7c15);
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let max_rows = 9;
        let max_width = 404_224 + max_rows;
        for &device in &devices {
            let seed = 0x0e91_1000 + device as u64;
            // Finite E4M3 keys (0x7f/0xff are NaN), positive scales 2^-12..2^3,
            // half of them not powers of two. Every 61st key is all zero.
            let mut keys = vec![0u8; max_width * INDEX_BYTES];
            for (k, row) in keys.as_chunks_mut::<INDEX_BYTES>().0.iter_mut().enumerate() {
                if k % 61 != 7 {
                    for (j, b) in row[..INDEX_DIM].iter_mut().enumerate() {
                        let v = hash((k * INDEX_DIM + j) as u64 ^ seed) as u8;
                        *b = if v & 0x7f == 0x7f { v ^ 1 } else { v };
                    }
                }
                let h = hash(!(k as u64) ^ seed);
                let scale = 2f32.powi((h % 16) as i32 - 12) * if h & 16 != 0 { 1.0 + (h >> 40) as f32 / 16_777_216.0 } else { 1.0 };
                row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
            }
            let keys = upload(device, &keys)?;
            let q: Vec<f32> = (0..max_rows * INDEX_HEADS * INDEX_DIM)
                .map(|i| {
                    let h = hash(i as u64 ^ 0x5152 ^ seed);
                    let mag = 2f32.powi((h % 9) as i32 - 6) * (1.0 + ((h >> 8) & 0xffff) as f32 / 65_536.0);
                    if h & (1 << 40) != 0 { -mag } else { mag }
                })
                .collect();
            // Signed weights, some zero, so the chain's cancellations depend on order.
            let w: Vec<f32> = (0..max_rows * INDEX_HEADS)
                .map(|i| {
                    let h = hash(i as u64 ^ 0xa12 ^ seed);
                    if h % 13 == 0 { 0.0 } else { ((h >> 40) as f32 / 16_777_216.0 - 0.5) * 96.0 }
                })
                .collect();
            let q = upload(device, &q)?;
            let w = upload(device, &w)?;
            let ids = upload(device, &vec![0i32; max_rows * max_width])?;
            let mut checked = 0usize;
            let mut positive = 0usize;
            for (ratio, context) in [(1, 25_000), (2, 50_000), (2, 404_224), (1, 404_224)] {
                for rows in 1..=max_rows {
                    let width = (context + rows) / ratio;
                    let pos = context as i32;
                    for masked in [true, false] {
                        let run = |mode: i32, fill: u32| -> Result<Vec<f32>> {
                            let out = upload(device, &vec![f32::from_bits(fill); rows * width])?;
                            cuda_ok(
                                unsafe {
                                    ds4_attn_index_score_rows(
                                        device,
                                        keys.ptr.as_ptr(),
                                        q.data(),
                                        w.data(),
                                        ids.data(),
                                        width as i32,
                                        if masked { pos } else { -1 },
                                        ratio as i32,
                                        rows as i32,
                                        out.data(),
                                        mode,
                                    )
                                },
                                "index score epilogue",
                            )?;
                            let mut host = vec![0f32; rows * width];
                            read(&out, &mut host)?;
                            Ok(host)
                        };
                        // Distinct NaN fills expose any score a kernel leaves unwritten.
                        let want = run(INDEX_MODE_MULTIROW, 0x7fc0_0001)?;
                        let relay = run(INDEX_MODE_MULTIROW_RELAY, 0x7fc0_0002)?;
                        let inplace = run(INDEX_MODE_MULTIROW_INPLACE, 0x7fc0_0003)?;
                        let mut masked_count = 0;
                        for i in 0..rows * width {
                            for (mode, got) in [(INDEX_MODE_MULTIROW_RELAY, &relay), (INDEX_MODE_MULTIROW_INPLACE, &inplace)] {
                                assert_eq!(
                                    got[i].to_bits(),
                                    want[i].to_bits(),
                                    "mode {mode} device {device} ratio {ratio} width {width} rows {rows} masked {masked}: row {} key {}: {} vs {}",
                                    i / width,
                                    i % width,
                                    got[i],
                                    want[i]
                                );
                            }
                            masked_count += usize::from(want[i] == f32::NEG_INFINITY);
                            positive += usize::from(want[i] > 0.0);
                        }
                        let expected_masked: usize = if masked {
                            (0..rows).map(|j| width - (context + j + 1) / ratio).sum()
                        } else {
                            0
                        };
                        assert_eq!(masked_count, expected_masked, "masked tail {width}x{rows}");
                        checked += rows * width;
                    }
                }
            }
            // The fixture must exercise real (non-zero, non-masked) scores.
            assert!(positive > checked / 8, "device {device}: {positive} positive of {checked}");
            eprintln!("device {device}: {checked} scores of modes 6 and 7 identical to mode 5 ({positive} positive)");
        }
        Ok(())
    }

    fn check_index_ranking(device: i32, score_mode: i32) -> Result<()> {
        for (pos, ratio, n, zero) in [
            (1020, 2, 129, false),
            (1530, 1, 7, false),
            (4096, 1, 7, false),
            (24575, 1, 8, true),
            (32760, 1, 8, false),
            (TOP_BLOCKS * BLOCK - 2, 1, 9, false),
            (TOP_BLOCKS * BLOCK + 109, 1, 3, true),
        ] {
            let width = (pos + n) / ratio;
            let scores: Vec<f32> = (0..width)
                .map(|k| {
                    if zero {
                        0.
                    } else {
                        ((k.wrapping_mul(1717) ^ (k / 7)) % 997) as f32
                    }
                })
                .collect();
            let mut packed = vec![0u8; width * INDEX_BYTES];
            for (row, &score) in packed
                .as_chunks_mut::<INDEX_BYTES>()
                .0
                .iter_mut()
                .zip(&scores)
            {
                row[0] = 0x38; // E4M3 1.0
                row[INDEX_DIM..].copy_from_slice(&score.to_le_bytes());
            }
            let packed = upload(device, &packed)?;
            let mut q = vec![0f32; n * INDEX_HEADS * INDEX_DIM];
            let mut w = vec![0f32; n * INDEX_HEADS];
            for j in 0..n {
                q[j * INDEX_HEADS * INDEX_DIM] = 1.;
                w[j * INDEX_HEADS] = 64.;
            }
            let q = upload(device, &q)?;
            let w = upload(device, &w)?;
            let blocks = upload(device, &vec![-1i32; n * TOP_BLOCKS])?;
            let picks = upload(device, &vec![-1i32; n * TOP])?;
            let mut bytes = 0;
            cuda_ok(
                unsafe { ds4_attn_index_bytes(width as i32, n as i32, &mut bytes) },
                "index fixture size",
            )?;
            let work = upload(device, &vec![0u8; bytes])?;
            let has_blocks = width > TOP_BLOCKS * BLOCK;
            cuda_ok(
                unsafe {
                    ds4_attn_index_select(
                        device,
                        work.data(),
                        packed.ptr.as_ptr(),
                        q.data(),
                        w.data(),
                        ptr::null(),
                        width as i32,
                        pos as i32,
                        ratio as i32,
                        n as i32,
                        picks.data(),
                        if has_blocks {
                            blocks.data()
                        } else {
                            ptr::null_mut()
                        },
                        score_mode,
                    )
                },
                "index fixture",
            )?;
            let mut got = vec![0i32; n * TOP];
            read(&picks, &mut got)?;
            let mut chosen = vec![0i32; n * TOP_BLOCKS];
            let mut batched = vec![0i32; n * TOP];
            if has_blocks {
                read(&blocks, &mut chosen)?;
                let filtered_width = (TOP_BLOCKS * BLOCK) as i32;
                let mut bytes = 0;
                cuda_ok(
                    unsafe { ds4_attn_index_bytes(filtered_width, n as i32, &mut bytes) },
                    "batched filtered index fixture size",
                )?;
                let scratch = upload(device, &vec![0u8; bytes])?;
                cuda_ok(
                    unsafe {
                        ds4_attn_index_select(
                            device,
                            scratch.data(),
                            packed.ptr.as_ptr(),
                            q.data(),
                            w.data(),
                            blocks.data(),
                            filtered_width,
                            pos as i32,
                            ratio as i32,
                            n as i32,
                            picks.data(),
                            ptr::null_mut(),
                            score_mode,
                        )
                    },
                    "batched filtered index fixture",
                )?;
                read(&picks, &mut batched)?;
            }
            for j in 0..n {
                let visible = (pos + j + 1) / ratio;
                let mut want: Vec<i32> = best(&scores[..visible], TOP)
                    .into_iter()
                    .map(|x| x as i32)
                    .collect();
                want.resize(TOP, -1);
                assert_eq!(got[j * TOP..(j + 1) * TOP], want, "visible {visible}");
                if visible <= TOP_BLOCKS * BLOCK {
                    continue;
                }
                let spans = candidate_blocks(&scores[..visible]);
                assert_eq!(
                    chosen[j * TOP_BLOCKS..(j + 1) * TOP_BLOCKS],
                    spans.iter().map(|&k| k as i32).collect::<Vec<_>>()
                );
                let ids: Vec<usize> = spans
                    .iter()
                    .flat_map(|&b| b * BLOCK..((b + 1) * BLOCK).min(visible))
                    .collect();
                let mut weight = 0;
                cuda_ok(
                    unsafe { ds4_attn_index_bytes((TOP_BLOCKS * BLOCK) as i32, 1, &mut weight) },
                    "filtered index fixture size",
                )?;
                let scratch = upload(device, &vec![0u8; weight])?;
                cuda_ok(
                    unsafe {
                        ds4_attn_index_select(
                            device,
                            scratch.data(),
                            packed.ptr.as_ptr(),
                            q.data::<f32>().add(j * INDEX_HEADS * INDEX_DIM),
                            w.data::<f32>().add(j * INDEX_HEADS),
                            blocks.data::<i32>().add(j * TOP_BLOCKS),
                            (TOP_BLOCKS * BLOCK) as i32,
                            (pos + j) as i32,
                            ratio as i32,
                            1,
                            picks.data(),
                            ptr::null_mut(),
                            score_mode,
                        )
                    },
                    "filtered index fixture",
                )?;
                let mut actual = vec![0i32; TOP];
                read(&picks, &mut actual)?;
                let filtered: Vec<f32> = ids.iter().map(|&k| scores[k]).collect();
                let want: Vec<i32> = best(&filtered, TOP)
                    .into_iter()
                    .map(|k| ids[k] as i32)
                    .collect();
                assert_eq!(actual, want, "filtered visible {visible}");
                assert_eq!(
                    batched[j * TOP..(j + 1) * TOP],
                    want,
                    "batched visible {visible}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn cuda_resident_compressor_bytes_match_restored_and_rejected_prefixes() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let n = 9;
        let mut values: Vec<f32> = (0..n * DIM)
            .map(|i| ((i as f32 + 0.1) * 0.179).sin() * 13.317)
            .collect();
        let mut keys: Vec<f32> = (0..n * INDEX_DIM)
            .map(|i| b16(((i as f32 + 0.9) * 0.207).cos() * 7.059))
            .collect();
        let gamma: Vec<f32> = (0..DIM)
            .map(|j| 0.01 + ((j + 3) % 93) as f32 / 88.)
            .collect();
        let angles: Vec<_> = (0..n).map(|t| rotary_freqs(991 + 2 * t, true)).collect();
        let v = upload(device, &values)?;
        let k = upload(device, &keys)?;
        let g = upload(device, &gamma)?;
        let f = upload(device, &angles)?;
        cuda_ok(
            unsafe { ds4_attn_normalize_raw(device, v.data(), g.data(), n as i32) },
            "raw compressor normalization fixture",
        )?;
        cuda_ok(
            unsafe { ds4_attn_normalize(device, k.data(), g.data(), INDEX_DIM as i32, n as i32) },
            "index normalization fixture",
        )?;
        normalize(&mut values, &gamma);
        normalize(&mut keys, &gamma[..INDEX_DIM]);
        for (d, src, width) in [(&v, &mut values, DIM), (&k, &mut keys, INDEX_DIM)] {
            cuda_ok(
                unsafe {
                    ds4_attn_transform(
                        device,
                        d.data(),
                        ptr::null_mut(),
                        f.data(),
                        1,
                        width as i32,
                        0,
                        0,
                        n as i32,
                    )
                },
                "compressed rotary fixture",
            )?;
            for (row, angle) in src.chunks_exact_mut(width).zip(&angles) {
                rotate(row, angle, false);
            }
        }
        let mut ref_v = Vec::new();
        let mut ref_k = Vec::new();
        pack_values(&values, &mut ref_v);
        pack_index_keys(&keys, &mut ref_k);
        let mut vs = Rows {
            packed: PackedRows::Owned(ref_v[..KV_BYTES].to_vec()),
            ..Rows::default()
        };
        let mut ks = Rows {
            packed: PackedRows::Owned(ref_k[..INDEX_BYTES].to_vec()),
            ..Rows::default()
        };
        // Begin with a host snapshot. Append GPU rows, roll back three, and
        // append new bytes into the previously rejected slots.
        for (start, end) in [(1, n), (n - 3, n)] {
            let size = end - start;
            let mut dest = [ptr::null_mut(); 2];
            for ((r, width), dst) in [(&mut vs, KV_BYTES), (&mut ks, INDEX_BYTES)]
                .into_iter()
                .zip(&mut dest)
            {
                r.truncate(start * width);
                let h = r.with_tail(device, None, size * width)?;
                *dst = unsafe { ds4_attn_data(h).cast::<u8>().add(start * width) };
            }
            cuda_ok(
                unsafe {
                    ds4_attn_pack_compressed(
                        device,
                        v.data::<f32>().add(start * DIM),
                        k.data::<f32>().add(start * INDEX_DIM),
                        dest[0],
                        dest[1],
                        size as i32,
                    )
                },
                "packing compressed fixture",
            )?;
            vs.finish_append(device, size * KV_BYTES);
            ks.finish_append(device, size * INDEX_BYTES);
            for (actual, expected) in [(&vs, &ref_v), (&ks, &ref_k)] {
                let mut bytes = Vec::new();
                actual.append_snapshot(&mut bytes)?;
                assert_eq!(&bytes, expected);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs"]
    fn cuda_checkpoint_compressor_matches_across_split_pairs() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask to both inference GPUs"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        for (owner, ratio) in [(2, 2), (20, 1)] {
            rt.layer(owner)?;
            let (mut cpu, mut gpu) = (Source::default(), Source::default());
            let prefix = format!("layers.{owner}.attn");
            for (pos, n) in [(0, 1), (1, 4), (5, 2), (7, 8)] {
                let x: Vec<_> = (0..n * HIDDEN)
                    .map(|i| b16(((i + pos * HIDDEN) as f32 * 0.1369).cos()))
                    .collect();
                let x = rt.to_device(&x)?;
                let mark = || Verification {
                    pos,
                    batch: n,
                    pending: HashMap::new(),
                    pending_dev: HashMap::new(),
                    tree: None,
                    tree_branch: None,
                };
                let (mut cp, mut gp) = (mark(), mark());
                append_source(
                    &mut rt,
                    &mut cpu,
                    &prefix,
                    &x,
                    pos,
                    n,
                    ratio,
                    owner,
                    Some(&mut cp),
                    false,
                )?;
                append_source(
                    &mut rt,
                    &mut gpu,
                    &prefix,
                    &x,
                    pos,
                    n,
                    ratio,
                    owner,
                    Some(&mut gp),
                    true,
                )?;
                for (got, want) in [(&gpu.keys, &cpu.keys), (&gpu.values, &cpu.values)] {
                    let mut bytes = Vec::new();
                    got.append_snapshot(&mut bytes)?;
                    assert_eq!(
                        bytes, &*want.packed,
                        "checkpoint compressed rows owner={owner}, pos={pos}"
                    );
                }
                assert_eq!(cpu.pending_kv, gpu.pending_kv);
                assert_eq!(cpu.pending_gate, gpu.pending_gate);
                if ratio == 2 {
                    assert_eq!(cp.pending[&owner].kv, gp.pending[&owner].kv);
                    assert_eq!(cp.pending[&owner].gates, gp.pending[&owner].gates);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs"]
    fn cuda_checkpoint_prefill_pool_pairs_preserves_cache_and_orphans() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask the two inference GPUs"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        let owner = 2;
        rt.layer(owner)?;
        rt.target_prefill = true;
        rt.gpu_pair_pool = true;
        let (mut cpu, mut gpu) = (Source::default(), Source::default());
        let mut pos = 0;
        for n in [4, 1, 3, 9, 2, 1] {
            let x: Vec<_> = (pos * HIDDEN..(pos + n) * HIDDEN)
                .map(|i| b16((i as f32 * 0.1369).cos()))
                .collect();
            let x = rt.to_device(&x)?;
            // Verification must retain the original host pooling/capture path.
            let mut mark = Verification {
                pos,
                batch: n,
                pending: HashMap::new(),
                pending_dev: HashMap::new(),
                tree: None,
                tree_branch: None,
            };
            append_source(
                &mut rt,
                &mut cpu,
                "layers.2.attn",
                &x,
                pos,
                n,
                2,
                owner,
                Some(&mut mark),
                true,
            )?;
            assert!(mark.pending.contains_key(&owner));
            append_source(
                &mut rt,
                &mut gpu,
                "layers.2.attn",
                &x,
                pos,
                n,
                2,
                owner,
                None,
                true,
            )?;
            for (a, b) in [(&gpu.keys, &cpu.keys), (&gpu.values, &cpu.values)] {
                let (mut got, mut expected) = (Vec::new(), Vec::new());
                a.append_snapshot(&mut got)?;
                b.append_snapshot(&mut expected)?;
                assert_eq!(got, expected, "packed checkpoint bytes at {pos}+{n}");
            }
            assert_eq!(gpu.pending_kv, cpu.pending_kv);
            assert_eq!(gpu.pending_gate, cpu.pending_gate);
            pos += n;
        }
        Ok(())
    }

    #[test]
    fn changed_key_history_receives_a_new_peer_identity() {
        let mut rows = Rows::default();
        rows.packed.for_append().resize(4 * INDEX_BYTES, 0);
        let id = rows.peer_identity();
        rows.truncate(4 * INDEX_BYTES);
        assert_eq!(id, rows.peer_identity());
        rows.truncate(INDEX_BYTES);
        assert_ne!(id, rows.peer_identity());
        assert_ne!(rows.peer_identity(), Rows::default().peer_identity());
    }

    #[test]
    #[ignore = "needs WW_TEST_PACK and two peer-accessible inference GPUs"]
    fn cuda_peer_index_matches_local_tiles_and_handles_changed_history() -> Result<()> {
        let path = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(std::path::Path::new(&path), [0, 1])?;
        rt.target_prefill = true;
        const N: usize = 384;
        for owner in [0, 1] {
            rt.layer(if owner == 0 { 0 } else { 20 })?;
            let mut queries = vec![0.; N * INDEX_HEADS * INDEX_DIM];
            let mut weights = vec![0.; N * INDEX_HEADS];
            let mut winner_groups = Vec::new();
            for row in 0..N {
                // Both heads identify different key groups. The active head
                // and its coordinate vary across rows and across tile offsets.
                let dims = [
                    (row + 3 * (row / 13)) % 16,
                    16 + (5 * row + 3 * (row / 11)) % 16,
                ];
                for (head, &dim) in dims.iter().enumerate() {
                    queries[(row * INDEX_HEADS + head) * INDEX_DIM + dim] = 1.;
                }
                let head = usize::from(row % 7 >= 3);
                weights[row * INDEX_HEADS + head] = 1.;
                winner_groups.push(dims[head] as i32);
            }
            let q = rt.to_device(&queries)?;
            let w = rt.to_device(&weights)?;
            let picks = upload(owner, &vec![-9i32; N * TOP])?;
            let keys = GpuBuffer::new(owner)?;
            let pool = rt.index_pool(1 - owner);
            let mut identity = Rows::default();
            let mut previous = Vec::new();
            for (pass, width) in [32768, 32896, 32896, 32896].into_iter().enumerate() {
                if pass == 2 {
                    identity.truncate(INDEX_BYTES);
                }
                if pass == 3 {
                    pool.lock().unwrap().reclaim(usize::MAX);
                }
                identity.packed.for_append().resize(width * INDEX_BYTES, 0);
                let mut data = vec![0u8; width * INDEX_BYTES];
                for (id, row) in data.chunks_exact_mut(INDEX_BYTES).enumerate() {
                    row[id % 32] = 0x38;
                    let weight = if pass < 2 {
                        id % 8191
                    } else {
                        (width - id) % 8191
                    } as f32;
                    row[INDEX_DIM..].copy_from_slice(&weight.to_le_bytes());
                }
                keys.write(&data)?;
                let pos = width - N;
                let mut both = Vec::new();
                for epoch in [0, identity.peer_identity()] {
                    picks.write(&vec![-9i32; N * TOP])?;
                    device_select(
                        &mut rt,
                        2,
                        pos,
                        N,
                        1,
                        width,
                        keys.ptr.as_ptr(),
                        &q,
                        &w,
                        ptr::null_mut(),
                        picks.data::<i32>(),
                        epoch,
                    )?;
                    let mut ids = vec![0; N * TOP];
                    read(&picks, &mut ids)?;
                    both.push(ids);
                }
                assert_eq!(both[0], both[1], "owner={owner} pass={pass}");
                for (ids, &group) in both[0].chunks_exact(TOP).zip(&winner_groups) {
                    assert!(ids.iter().all(|&id| id >= 0 && id % 32 == group));
                }
                if pass == 2 {
                    assert_ne!(both[0], previous);
                }
                previous = both.remove(0);
                let pool = pool.lock().unwrap();
                let cache = pool.peer_index.as_ref().expect("TP2 scan did not run");
                let (uploads, tiles) = cache.stats();
                let expected = if pass == 2 {
                    2 * width * INDEX_BYTES
                } else {
                    width * INDEX_BYTES
                };
                assert_eq!(
                    uploads, expected as u64,
                    "mirror transfer owner={owner} pass={pass}"
                );
                assert!(tiles > 0 && cache.bytes() <= 256 << 20);
            }
            // Drop a later peer tile after one real DMA and kernel have been
            // submitted. The owner rejoins before recomputing the failed tile.
            picks.write(&vec![-9i32; N * TOP])?;
            peer_index::UNAVAILABLE_AFTER.with(|f| f.set(Some(1)));
            device_select(
                &mut rt,
                2,
                32896 - N,
                N,
                1,
                32896,
                keys.ptr.as_ptr(),
                &q,
                &w,
                ptr::null_mut(),
                picks.data::<i32>(),
                identity.peer_identity(),
            )?;
            let mut recovered = vec![0i32; N * TOP];
            read(&picks, &mut recovered)?;
            assert_eq!(recovered, previous);
            assert!(pool.lock().unwrap().peer_index.is_none());
            let mut identities = Vec::new();
            for _ in 0..8 {
                let mut history = Rows::default();
                let id = history.peer_identity();
                identities.push(id);
                let scan =
                    peer_index::Scan::begin(&mut rt, id, keys.ptr.as_ptr(), 32896, 48 << 20, N)?
                        .unwrap();
                scan.finish()?;
                assert!(pool.lock().unwrap().peer_index.as_ref().unwrap().bytes() <= 256 << 20);
            }
            let before = pool.lock().unwrap().peer_index.as_ref().unwrap().stats().0;
            peer_index::Scan::begin(
                &mut rt,
                identities[0],
                keys.ptr.as_ptr(),
                32896,
                48 << 20,
                N,
            )?
            .unwrap()
            .finish()?;
            let after = pool.lock().unwrap().peer_index.as_ref().unwrap().stats().0;
            assert_eq!(after - before, (32896 * INDEX_BYTES) as u64);
            assert!(peer_index::Scan::begin(
                &mut rt,
                identity.peer_identity(),
                keys.ptr.as_ptr(),
                4 << 20,
                48 << 20,
                N
            )?
            .is_none());
        }
        Ok(())
    }

    #[test]
    #[ignore = "times real prompt index scans on both inference GPUs"]
    fn cuda_peer_index_stage_timing() -> Result<()> {
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
        }
        let path = crate::env::var("WW_TEST_PACK")?;
        let mut rt = Runtime::open(std::path::Path::new(&path), [0, 1])?;
        rt.target_prefill = true;
        rt.layer(0)?;
        const N: usize = 512;
        let q = rt.to_device(&vec![1.; N * INDEX_DIM * INDEX_HEADS])?;
        let w = rt.to_device(&vec![1.; N * INDEX_HEADS])?;
        let picks = upload(0, &vec![-9i32; N * TOP])?;
        for width in [32768, 131072, 252500] {
            let mut data = vec![0u8; width * INDEX_BYTES];
            for (i, row) in data.chunks_exact_mut(INDEX_BYTES).enumerate() {
                row[0] = 0x38;
                let score = ((i * 39829) % 8191) as f32;
                row[INDEX_DIM..].copy_from_slice(&score.to_le_bytes());
            }
            let keys = upload(0, &data)?;
            let id = Rows::default().peer_identity();
            let mut expected = Vec::new();
            for epoch in [0, id] {
                let mut scan = || {
                    device_select(
                        &mut rt,
                        2,
                        width - N,
                        N,
                        1,
                        width,
                        keys.ptr.as_ptr(),
                        &q,
                        &w,
                        ptr::null_mut(),
                        picks.data::<i32>(),
                        epoch,
                    )
                };
                picks.write(&vec![-9i32; N * TOP])?;
                scan()?;
                let mut got = vec![0i32; N * TOP];
                read(&picks, &mut got)?;
                if epoch == 0 {
                    expected = got;
                } else {
                    assert_eq!(expected, got);
                }
                let mut trials = Vec::new();
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..3 {
                        scan()?;
                    }
                    cuda_ok(
                        unsafe { cudaDeviceSynchronize() },
                        "timing owner after peer return",
                    )?;
                    trials.push(start.elapsed().as_secs_f64() * 1e3 / 3.);
                }
                trials.sort_by(f64::total_cmp);
                eprintln!(
                    "prompt index stage rows={N} width={width} peer={} median_ms={:.3}",
                    epoch != 0,
                    trials[2]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "compares full 512k index selection timing on WW_TEST_DEVICE"]
    fn cuda_index_512k_timing_and_parity() -> Result<()> {
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
        }
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        for (width, n) in [
            (600, 129),
            (8192, 4),
            (16391, 64),
            (32768, 4),
            (65536, 8),
            (65536, 32),
            (131072, 16),
            (262144, 8),
            (505000, 4),
            (524288, 4),
            (524288, 1),
        ] {
            let mut keys = vec![0u8; width * INDEX_BYTES];
            for (k, row) in keys.as_chunks_mut::<INDEX_BYTES>().0.iter_mut().enumerate() {
                row[0] = 0x38;
                let scale = ((k.wrapping_mul(6563) ^ (k / 19)) % 8191) as f32;
                row[INDEX_DIM..].copy_from_slice(&scale.to_le_bytes());
            }
            let keys = upload(dev, &keys)?;
            let q = upload(dev, &vec![1f32; n * INDEX_HEADS * INDEX_DIM])?;
            let w = upload(dev, &vec![2f32; n * INDEX_HEADS])?;
            let picks = upload(dev, &vec![-1i32; n * TOP])?;
            let blocks = upload(dev, &vec![-1i32; n * TOP_BLOCKS])?;
            let mut bytes = 0;
            cuda_ok(
                unsafe { ds4_attn_index_bytes(width as i32, n as i32, &mut bytes) },
                "index benchmark layout",
            )?;
            let workspace = upload(dev, &vec![0u8; bytes])?;
            let scratch = GpuBuffer::new(dev)?;
            let has_blocks = width > TOP_BLOCKS * BLOCK;
            let pos = width - n;
            let run = |score_mode| {
                cuda_ok(
                    unsafe {
                        ds4_attn_index_select(
                            dev,
                            workspace.data(),
                            keys.ptr.as_ptr(),
                            q.data(),
                            w.data(),
                            ptr::null(),
                            width as i32,
                            pos as i32,
                            1,
                            n as i32,
                            picks.data(),
                            if has_blocks {
                                blocks.data()
                            } else {
                                ptr::null_mut()
                            },
                            score_mode,
                        )
                    },
                    "index benchmark selection",
                )
            };
            let mut scores = vec![0f32; width * n];
            let mut reference = || -> Result<(Vec<i32>, Vec<i32>)> {
                cuda_ok(
                    unsafe {
                        ds4_attn_scores(
                            dev,
                            scratch.ptr.as_ptr(),
                            keys.ptr.as_ptr(),
                            q.data(),
                            w.data(),
                            ptr::null(),
                            width as i32,
                            n as i32,
                            scores.as_mut_ptr(),
                            0,
                        )
                    },
                    "index benchmark baseline",
                )?;
                let mut selected = Vec::with_capacity(n * TOP);
                let mut candidates = Vec::with_capacity(n * TOP_BLOCKS);
                for (j, row) in scores.chunks_exact(width).enumerate() {
                    let visible = &row[..pos + j + 1];
                    selected.extend(best(visible, TOP).into_iter().map(|id| id as i32));
                    selected.resize((j + 1) * TOP, -1);
                    if has_blocks {
                        candidates.extend(
                            if visible.len() <= TOP_BLOCKS * BLOCK {
                                // The native tile emits blocks for every row, even if the
                                // caller ignores these below the filtering threshold.
                                (0..visible.len().div_ceil(BLOCK)).collect()
                            } else {
                                candidate_blocks(visible)
                            }
                            .into_iter()
                            .map(|id| id as i32),
                        );
                        candidates.resize((j + 1) * TOP_BLOCKS, -1);
                    }
                }
                Ok((selected, candidates))
            };
            let (expected, expected_blocks) = reference()?;
            if width == 16391 {
                for out_blocks in [false, true] {
                    let mut needed = 0;
                    cuda_ok(
                        unsafe {
                            ds4_attn_scan_bytes(
                                width as i32,
                                n as i32,
                                3,
                                out_blocks.into(),
                                &mut needed,
                            )
                        },
                        "sizing prompt selection",
                    )?;
                    assert!(needed <= bytes);
                    let guarded = upload(dev, &vec![0xa5u8; needed + 512])?;
                    let untouched = vec![-9i32; n * TOP_BLOCKS];
                    blocks.write(&untouched)?;
                    picks.write(&vec![-9i32; n * TOP])?;
                    cuda_ok(
                        unsafe {
                            ds4_attn_index_select(
                                dev,
                                guarded.data::<u8>().add(256),
                                keys.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                ptr::null(),
                                width as i32,
                                pos as i32,
                                1,
                                n as i32,
                                picks.data(),
                                if out_blocks {
                                    blocks.data()
                                } else {
                                    ptr::null_mut()
                                },
                                3,
                            )
                        },
                        "using the serving allocation size",
                    )?;
                    let mut got = vec![0; n * TOP];
                    read(&picks, &mut got)?;
                    assert_eq!(got, expected);
                    let mut got_blocks = vec![0i32; n * TOP_BLOCKS];
                    read(&blocks, &mut got_blocks)?;
                    assert_eq!(
                        got_blocks,
                        if out_blocks {
                            &expected_blocks
                        } else {
                            &untouched
                        }
                        .as_slice()
                    );
                    for offset in [0, 256 + needed] {
                        let mut guard = [0u8; 256];
                        cuda_ok(
                            unsafe {
                                ds4_attn_read(
                                    dev,
                                    guarded.data::<u8>().add(offset).cast(),
                                    guard.as_mut_ptr().cast(),
                                    guard.len(),
                                )
                            },
                            "reading attention scratch guard",
                        )?;
                        assert_eq!(guard, [0xa5; 256]);
                    }
                }
            }
            for mode in [1, 2, 3, 4] {
                // Poison both outputs so an omitted write by the second
                // scorer cannot inherit a passing result from the first.
                picks.write(&vec![-9i32; n * TOP])?;
                blocks.write(&vec![-9i32; n * TOP_BLOCKS])?;
                run(mode)?;
                let mut got = vec![0i32; n * TOP];
                read(&picks, &mut got)?;
                assert_eq!(
                    got, expected,
                    "index token winners width={width} rows={n} mode={mode}"
                );
                if has_blocks {
                    let mut got = vec![0i32; n * TOP_BLOCKS];
                    read(&blocks, &mut got)?;
                    assert_eq!(
                        got, expected_blocks,
                        "index block winners width={width} rows={n} mode={mode}"
                    );
                }
            }
            let time_gpu = |run: &dyn Fn(i32) -> Result<()>, mode| -> Result<f64> {
                run(mode)?;
                cuda_ok(unsafe { cudaDeviceSynchronize() }, "warming GPU index")?;
                let start = std::time::Instant::now();
                for _ in 0..5 {
                    run(mode)?;
                }
                cuda_ok(unsafe { cudaDeviceSynchronize() }, "timing GPU index")?;
                Ok(start.elapsed().as_secs_f64() * 1e6 / 5.)
            };
            let scalar_us = time_gpu(&run, 0)?;
            let packed_us = time_gpu(&run, 1)?;
            let mma_us = time_gpu(&run, 2)?;
            let fp8_us = time_gpu(&run, 3)?;
            let mqa_us = time_gpu(&run, 4)?;
            if pos >= TOP_BLOCKS * BLOCK {
                let filtered_width = (TOP_BLOCKS * BLOCK) as i32;
                let mut bytes = 0;
                cuda_ok(
                    unsafe { ds4_attn_index_bytes(filtered_width, n as i32, &mut bytes) },
                    "sizing filtered index benchmark",
                )?;
                let filtered_workspace = upload(dev, &vec![0u8; bytes])?;
                let filtered = |mode| {
                    cuda_ok(
                        unsafe {
                            ds4_attn_index_select(
                                dev,
                                filtered_workspace.data(),
                                keys.ptr.as_ptr(),
                                q.data(),
                                w.data(),
                                blocks.data(),
                                filtered_width,
                                pos as i32,
                                1,
                                n as i32,
                                picks.data(),
                                ptr::null_mut(),
                                mode,
                            )
                        },
                        "benchmarking filtered index selection",
                    )
                };
                // Every full top-512 winner is inside one of the winning
                // 2048 blocks, even with the newest block forced in.
                for mode in [2, 3] {
                    picks.write(&vec![-9i32; n * TOP])?;
                    filtered(mode)?;
                    let mut got = vec![0i32; n * TOP];
                    read(&picks, &mut got)?;
                    assert_eq!(
                        got, expected,
                        "filtered winners at width={width} mode={mode}"
                    );
                }
                let bf16_us = time_gpu(&filtered, 2)?;
                let fp8_us = time_gpu(&filtered, 3)?;
                eprintln!("filtered index rows={n} source={width} candidates={filtered_width} mma={bf16_us:.1}us fp8={fp8_us:.1}us");
            }
            let start = std::time::Instant::now();
            for _ in 0..3 {
                std::hint::black_box(reference()?);
            }
            let host_us = start.elapsed().as_secs_f64() * 1e6 / 3.;
            eprintln!(
                "index rows={n} positions={width} workspace={} bytes scalar={scalar_us:.1}us packed={packed_us:.1}us mma={mma_us:.1}us fp8={fp8_us:.1}us batched-mqa={mqa_us:.1}us CPU-rank={host_us:.1}us",
                bytes
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to a visible CUDA sm_120 inference GPU ordinal"]
    fn cuda_tensor_core_sparse_matches_scalar_and_rowwise_verification() -> Result<()> {
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
        }
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let sample = |i: usize| {
            let mut z = (i as u32).wrapping_mul(0x9e3779b9);
            z ^= z >> 15;
            z = z.wrapping_mul(0x735a2d97);
            b16(((z >> 16) as f32 - 32768.) / 24491.)
        };
        for (pos, n, width, span, decode) in [
            (0, 5, 0, 5, 0),
            (11, 3, 5, 128, 1),
            (260, 8, 128, 128, 0),
            (902, 8, 512, 128, 1),
            (902, 1, 512, 128, 1),
        ] {
            let prior: Vec<_> = (0..2 * WINDOW * DIM)
                .map(|i| bf16::from_f32(sample(i + 707)).to_bits())
                .collect();
            let current: Vec<_> = (0..n * DIM)
                .map(|i| bf16::from_f32(sample(i + 307)).to_bits())
                .collect();
            let queries: Vec<_> = (0..n * HEADS * DIM).map(|i| sample(i + 993)).collect();
            let sinks: Vec<_> = (0..HEADS).map(|i| sample(i + 107) * 3.).collect();
            let ids: Vec<_> = (0..n * width)
                .map(|i| {
                    let j = i % width;
                    if j % 19 == i / width {
                        -1
                    } else {
                        ((37 * j + i / width) % (width + 1)) as i32
                    }
                })
                .collect();
            let mut source = Rows::default();
            pack_values(
                &(0..(width + 1) * DIM)
                    .map(|i| sample(i + 223))
                    .collect::<Vec<_>>(),
                source.packed.for_append(),
            );
            let cache = source.on(device, None)?;
            let prior = upload(device, &prior)?;
            let current = upload(device, &current)?;
            let q = upload(device, &queries)?;
            let sinks = upload(device, &sinks)?;
            let ids = upload(device, &ids)?;
            let work = GpuBuffer::new(device)?;
            let out = upload(device, &vec![0f32; queries.len()])?;
            let run = |fast: bool, t: usize, rows: usize| -> Result<()> {
                let sparse = if fast {
                    ds4_attn_sparse_fast
                } else {
                    ds4_attn_sparse
                };
                cuda_ok(
                    unsafe {
                        sparse(
                            device,
                            work.ptr.as_ptr(),
                            q.data::<f32>().add(t * HEADS * DIM),
                            prior.data(),
                            current.data(),
                            pos,
                            t as i32,
                            span,
                            decode,
                            cache,
                            ids.data::<i32>().wrapping_add(t * width),
                            width as i32,
                            sinks.data(),
                            rows as i32,
                            out.data::<f32>().add(t * HEADS * DIM),
                        )
                    },
                    "sparse parity fixture",
                )
            };
            let mut expected = vec![0f32; queries.len()];
            let mut actual = expected.clone();
            run(false, 0, n)?;
            read(&out, &mut expected)?;
            run(true, 0, n)?;
            read(&out, &mut actual)?;
            let mut sq_err = 0f64;
            let mut sq_ref = 0f64;
            let mut max_err = 0f32;
            for (x, y) in actual.iter().zip(&expected) {
                assert!(x.is_finite());
                sq_err += f64::from(x - y).powi(2);
                sq_ref += f64::from(*y).powi(2);
                max_err = max_err.max((x - y).abs());
            }
            let relative = (sq_err / sq_ref).sqrt();
            assert!(
                relative < 0.006 && max_err < 0.015,
                "width {width}: relative {relative}, max {max_err}"
            );
            for t in 0..n {
                run(true, t, 1)?;
            }
            let mut split = vec![0f32; queries.len()];
            read(&out, &mut split)?;
            assert_eq!(
                split, actual,
                "verification rows changed with batch size at {pos}"
            );
            if crate::env::var_os("WW_BENCH_ATTN").is_some() {
                for fast in [false, true] {
                    let timed = std::time::Instant::now();
                    for _ in 0..60 {
                        run(fast, 0, n)?;
                    }
                    cuda_ok(
                        unsafe { cudaDeviceSynchronize() },
                        "timing attention fixture",
                    )?;
                    eprintln!(
                        "batch={n} width={width} fast={fast} us={:.2} relative_error={relative:.6} max_error={max_err:.6}",
                        timed.elapsed().as_secs_f64() * 1e6 / 60.
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "set WW_TEST_DEVICE to a visible CUDA sm_120 inference GPU ordinal"]
    fn cuda_sparse_places_compressed_values_after_masked_window_columns() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let work = GpuBuffer::new(device)?;
        // Encode two raw window values and a third, exactly representable FP8
        // latent. Vary the head queries to exercise changes in the block max.
        let mut window = vec![0u16; 2 * DIM];
        for (pos, (k, v)) in [(1.5, -1.75), (1., 2.5)].into_iter().enumerate() {
            window[pos * DIM] = bf16::from_f32(k).to_bits();
            window[pos * DIM + 1] = bf16::from_f32(v).to_bits();
        }
        let mut key = vec![0.; DIM];
        key[0] = 2.;
        key[1] = -0.25;
        key[2] = 3.;
        let mut rows = Rows::default();
        pack_values(&key, rows.packed.for_append());
        let latent = rows.on(device, None)?;
        let mut query = vec![0.; HEADS * DIM];
        let sink = [-2.0f32; HEADS];
        for h in 0..HEADS {
            query[h * DIM] = b16((h + 1) as f32 * 0.75);
        }
        let mut actual = vec![0.; query.len()];
        let q_dev = upload(device, &query)?;
        let win_dev = upload(device, &window)?;
        let ids_dev = upload(device, &[0i32])?;
        let sink_dev = upload(device, &sink)?;
        let out = upload(device, &actual)?;
        let mut distinguished = 0;
        for decode in [0, 1] {
            cuda_ok(
                unsafe {
                    ds4_attn_sparse(
                        device,
                        work.ptr.as_ptr(),
                        q_dev.data(),
                        ptr::null(),
                        win_dev.data(),
                        0,
                        1,
                        128,
                        decode,
                        latent,
                        ids_dev.data(),
                        1,
                        sink_dev.data(),
                        1,
                        out.data(),
                    )
                },
                "padded window regression",
            )?;
            read(&out, &mut actual)?;
            for h in 0..HEADS {
                let q = query[h * DIM] / (DIM as f32).sqrt();
                let scores = [1.5 * q, q, 2. * q];
                let m = scores[2];
                let exp = scores.map(|s| (s - m).exp());
                let norm = exp.iter().sum::<f32>() + (-2. - m).exp();
                let f = (scores[0] - m).exp();
                let expected =
                    b16((-1.75 * f + 2.5 * b16((scores[1] - scores[0]).exp()) * f - 0.25) / norm);
                let compact = b16((-1.75 * b16(exp[0]) + 2.5 * b16(exp[1]) - 0.25) / norm);
                assert!(
                    (actual[h * DIM + 1] - expected).abs() <= 0.00001,
                    "head {h}: {} vs {expected}",
                    actual[h * DIM + 1]
                );
                if expected != compact {
                    distinguished += 1;
                }
            }
        }
        assert!(distinguished > 0);
        Ok(())
    }

    /// `WW_UPLOAD_STREAM` (docs/notes/upload-stream-2026-12-07.md): the grouped
    /// decode attention with its three uploads on the copy stream is
    /// bit-identical to the legacy uploads, over two consecutive decode
    /// steps (the second reads the first's KV/window writes), for layers 0
    /// (plain), 2 (index + compressed) and 20, one and six spans, alternating
    /// off/on four times. Negative control: with the copy stream held for
    /// 2 ms and the legacy wait skipped, the rotation reads the poisoned ring
    /// (NaN); with the wait it reads the angles. L1b: the router read-back on
    /// the copy stream lands the same bytes as the legacy read.
    /// Run with the production grouping flags:
    /// `WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1`.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production grouping flags"]
    fn cuda_upload_stream_matches_legacy() -> Result<()> {
        use crate::upload_stream::{self, Mode};
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
            fn cudaSetDevice(device: i32) -> i32;
            fn ds_upload_test_skip_wait(on: i32);
            fn ds_upload_test_poison(device: i32, byte: i32) -> i32;
            fn ds_upload_test_hold(device: i32, ns: u64) -> i32;
            fn ds_moe_router_start_up(
                host: *mut *mut f32,
                capacity: *mut usize,
                ready: *mut *mut c_void,
                logits: *const f32,
                count: usize,
                on_up: *mut i32,
                use_up: i32,
            ) -> i32;
            fn ds_moe_router_wait(ready: *mut c_void) -> i32;
            fn ds_moe_router_free(device: i32, host: *mut f32, ready: *mut c_void);
        }
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask to both inference GPUs"
        );
        ensure!(
            group_attn() && group_rot() && group_win() && fast_attention(),
            "set WW_GROUP_ATTN=1 WW_GROUP_ROT=1 WW_GROUP_WIN=1 WW_FAST_ATTN=1"
        );
        let mut rt = Runtime::open(std::path::Path::new(&crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.verification = true;
        upload_stream::enable([0, 1], Mode { attn: true, route: true })?;
        ensure!(upload_stream::attn(), "upload ring setup failed");
        let counters = || upload_stream::stats().unwrap_or_default();
        fn values(rows: usize, seed: usize) -> Vec<f32> {
            (0..rows * HIDDEN)
                .map(|i| b16((((i * 13 + seed) % 257) as f32 - 129.) / 97.))
                .collect()
        }
        const HISTORY: usize = 80; // past the scalar-kernel prefix (pos >= 64)
        for layer in [0, 2, 20] {
            rt.layer(layer)?;
            for (sessions, rows) in [(1usize, 1usize), (6, 4)] {
                // Histories, built once with the legacy uploads.
                upload_stream::set_mode_for_test(Mode::default());
                let mut bases = Vec::new();
                for s in 0..sessions {
                    let mut state = AttentionState::default();
                    state.begin_prefill_with_limit(HISTORY, 640);
                    let input = rt.to_device(&values(HISTORY, 11 + 7 * s))?;
                    forward_dev(&mut rt, &mut state, layer, 0, &input, HISTORY)?;
                    bases.push(state.host_snapshot()?);
                }
                let mut reference: Option<Vec<Vec<u32>>> = None;
                for run in 0..4 {
                    let on = run % 2 == 1;
                    upload_stream::set_mode_for_test(if on { Mode { attn: true, route: true } } else { Mode::default() });
                    let before = counters();
                    let mut states = Vec::new();
                    for b in &bases {
                        let mut s = b.host_snapshot()?;
                        s.begin_prefill_with_limit(HISTORY, 640);
                        states.push(s);
                    }
                    let mut outputs = Vec::new();
                    for step in 0..2 {
                        let pos = HISTORY + step * rows;
                        let mut all = Vec::new();
                        for s in 0..sessions {
                            all.extend(values(rows, 101 + 31 * s + 7 * step));
                        }
                        let input = rt.to_device(&all)?;
                        let mut errors: Vec<Option<anyhow::Error>> = (0..sessions).map(|_| None).collect();
                        let mut spans: Vec<Span<'_>> = states
                            .iter_mut()
                            .zip(errors.iter_mut())
                            .map(|(state, error)| Span { state, pos, rows, error })
                            .collect();
                        let y = forward_group(&mut rt, layer, &input, &mut spans)?;
                        drop(spans);
                        ensure!(errors.iter().all(Option::is_none), "a span failed");
                        outputs.push(rt.to_host(&y)?.iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
                    }
                    let after = counters();
                    let uploads = after.upload_stream_uploads - before.upload_stream_uploads;
                    if on {
                        // rotary + descriptors + window pairs, per step.
                        ensure!(uploads == 6, "layer {layer}: {uploads} ring uploads in an on run (expected 6)");
                        ensure!(after.upload_stream_fallbacks == before.upload_stream_fallbacks, "fallbacks");
                    } else {
                        ensure!(uploads == 0, "ring used with the flag off");
                    }
                    match &reference {
                        None => reference = Some(outputs),
                        Some(r) => ensure!(
                            r == &outputs,
                            "layer {layer}, {sessions} sessions: run {run} differs from run 0"
                        ),
                    }
                }
            }
        }
        // Negative control on device 0: rotate 4 rows of queries.
        unsafe { cudaSetDevice(0) };
        rt.device = 0;
        let rows = 4;
        let angles: Vec<f32> =
            (0..rows).flat_map(|r| rotary_freqs(400_000 + r, true).into_iter().flatten()).collect();
        let q0 = values((rows * HEADS * DIM).div_ceil(HIDDEN), 3)[..rows * HEADS * DIM].to_vec();
        let rotate = |rt: &mut Runtime, freqs: *const f32| -> Result<Vec<f32>> {
            let mut q = rt.to_device(&q0)?;
            cuda_ok(
                unsafe {
                    ds4_attn_transform(0, q.as_mut_ptr(), ptr::null_mut(), freqs, HEADS as i32, DIM as i32, 0, 0, rows as i32)
                },
                "rotating test queries",
            )?;
            rt.to_host(&q)
        };
        let legacy = rt.to_device(&angles)?;
        let expected = rotate(&mut rt, legacy.as_ptr())?;
        upload_stream::set_mode_for_test(Mode { attn: true, route: true });
        for skip in [true, false] {
            ensure!(unsafe { ds_upload_test_poison(0, 0xff) } == 0, "poison");
            unsafe { ds_upload_test_skip_wait(i32::from(skip)) };
            ensure!(unsafe { ds_upload_test_hold(0, 2_000_000) } == 0, "hold");
            let slot = upload_stream::stage(0, &angles)?.context("stage refused")?;
            let got = rotate(&mut rt, slot.as_ptr())?;
            drop(slot);
            unsafe { ds_upload_test_skip_wait(0) };
            ensure!(unsafe { cudaDeviceSynchronize() } == 0, "sync");
            if skip {
                ensure!(got.iter().any(|v| v.is_nan()), "negative control: the unwaited read saw the angles");
            } else {
                ensure!(
                    got.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())),
                    "waited read differs from the legacy upload"
                );
            }
        }
        // L1b: the read-back lands the same bytes on either stream.
        let logits: Vec<f32> = (0..6 * 384).map(|i| (i as f32 * 0.37).sin()).collect();
        let dev = rt.to_device(&logits)?;
        let (mut host, mut capacity, mut ready, mut on_up) = (ptr::null_mut(), 0usize, ptr::null_mut(), 0i32);
        for use_up in [1, 0, 1] {
            let rc = unsafe {
                ds_moe_router_start_up(&mut host, &mut capacity, &mut ready, dev.as_ptr(), logits.len(), &mut on_up, use_up)
            };
            ensure!(rc == 0 && unsafe { ds_moe_router_wait(ready) } == 0, "router read");
            ensure!(on_up == use_up, "read went to the wrong stream");
            let got = unsafe { std::slice::from_raw_parts(host, logits.len()) };
            ensure!(got.iter().map(|v| v.to_bits()).eq(logits.iter().map(|v| v.to_bits())), "router read bytes");
            unsafe { std::ptr::write_bytes(host, 0, logits.len()) };
        }
        unsafe { ds_moe_router_free(0, host, ready) };
        upload_stream::set_mode_for_test(Mode::default());
        Ok(())
    }
}

#[cfg(test)]
mod dense_group_tests {
    use super::*;

    /// The dependency analysis of the decode layer's dense projections
    /// (`WW_DENSE_GROUPED`): which projections may share a launch.
    #[test]
    fn decode_dense_groups_follow_the_data_dependencies() {
        let groups = dense_groups(&DECODE_LAUNCHES);
        assert_eq!(
            groups,
            vec![
                vec!["wq_a", "wkv"],
                vec!["compressor.wkv", "compressor.wgate", "indexer.weights_proj"],
                vec!["indexer.wk"],
                vec!["indexer.wq_b"],
            ]
        );
        // Never grouped: the tensor-parallel projections, and anything that
        // reads `wq_a`'s output with something that reads `x`.
        let flat: Vec<_> = groups.iter().flatten().copied().collect();
        for tp in ["wq_b", "wo_a", "wo_b"] {
            assert!(!flat.contains(&tp), "{tp} is tensor-parallel");
        }
        assert!(!groups.iter().any(|g| g.contains(&"wq_a") && g.contains(&"indexer.wq_b")));
        // Every implemented group lies inside one allowed group.
        for (members, _) in IMPLEMENTED_GROUPS {
            assert!(
                groups.iter().any(|g| members.iter().all(|m| g.contains(m))),
                "{members:?} is not an allowed group"
            );
        }
    }

    /// Negative controls for the rule: a writer of `x` between `wq_a` and
    /// `wkv`, or `wkv` reading `wq_a`'s output, splits the pair; different
    /// kernel families never share a launch.
    #[test]
    fn dense_groups_reject_dependent_projections() {
        let mut launches = DECODE_LAUNCHES.to_vec();
        launches.insert(1, Launch { name: "x writer", input: Tensor::X, output: Tensor::X, kind: LaunchKind::Other, scope: Scope::Layer });
        let groups = dense_groups(&launches);
        assert!(!groups.iter().any(|g| g.contains(&"wq_a")), "{groups:?}");
        let mut launches = DECODE_LAUNCHES.to_vec();
        launches[3].input = Tensor::QueryLatent;
        let groups = dense_groups(&launches);
        assert!(!groups.iter().any(|g| g.contains(&"wq_a") && g.contains(&"wkv")), "{groups:?}");
        let mut launches = DECODE_LAUNCHES.to_vec();
        launches[3].kind = LaunchKind::Dot;
        let groups = dense_groups(&launches);
        assert!(!groups.iter().any(|g| g.contains(&"wq_a") && g.contains(&"wkv")), "{groups:?}");
    }

    /// The source keeps the grouped call sites where the analysis says the
    /// inputs are final: `wq_a` + `wkv` replace the `wq_a` projection, the
    /// index projections run after the `wq_b` launch (after `q_norm`), the
    /// compressor pair only when `wgate` follows.
    #[test]
    fn grouped_call_sites_match_the_analysis() {
        let src = include_str!("attention.rs");
        let fg = &src[src.find("pub(crate) fn forward_group(").unwrap()..];
        let wq_a = fg.find("grouped_wq_a_wkv(rt, &prefix, x, batch, has_kv)").unwrap();
        let q_norm = fg.find("normalize_q(qkv_prep_fuse()").unwrap();
        let wq_b = fg.find("linear_dev_split(&format!(\"{prefix}.wq_b.weight\"), &qr, batch, false)").unwrap();
        let index = fg.find("grouped_index_projections(rt, layer, &prefix, x, &qr, spans)").unwrap();
        assert!(wq_a < q_norm && q_norm < wq_b && wq_b < index);
        let tp = &src[src.find("fn forward_group_tp(").unwrap()..];
        assert!(tp.find("grouped_index_projections(rt, layer, prefix, x, qr, spans)").unwrap() < tp.find("let d = apply_span(").unwrap());
        assert!(src.contains("let grouped = if ratio != 1 && rt.dense_grouped_on() && !rt.target_prefill {"));
    }
}
