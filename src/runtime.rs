#[path = "parallel_dense.rs"]
mod parallel_dense;
#[path = "scratch_epoch.rs"]
mod scratch_epoch;
#[path = "decode_arena.rs"]
pub(crate) mod decode_arena;
#[path = "decode_arena_v2.rs"]
pub(crate) mod decode_arena_v2;
#[path = "prompt_release.rs"]
pub(crate) mod prompt_release;
#[path = "split_argmax.rs"]
pub(crate) mod split_argmax;
#[path = "dense_contexts.rs"]
pub(crate) mod dense_contexts;
#[path = "runtime_lanes.rs"]
pub(crate) mod lanes;
use crate::{moe::{MoeCache, TRANSIENT_MARGIN}, weights::Weights};
use anyhow::{ensure, Context, Result};
use std::{
    collections::HashMap,
    ffi::{c_char, c_int, c_void, CStr},
    path::Path,
    ptr,
    sync::{Arc, Mutex},
};
extern "C" {
    fn ds4_split_new(home: i32, peer: i32, max_rows: i32, half: i32, out: *mut *mut c_void) -> i32;
    fn ds4_split_free(state: *mut c_void);
    fn ds4_split_select(
        state: *mut c_void,
        home_logits: *const f32,
        peer_logits: *const f32,
        ids: *mut f32,
        rows: i32,
        temperature: f32,
        seed: u64,
        wrong_tie: i32,
    ) -> i32;
    fn ds4_split_select_batch(
        state: *mut c_void,
        home_logits: *const f32,
        peer_logits: *const f32,
        sessions: i32,
        src_row: *const i32,
        rows: *const i32,
        temperature: *const f32,
        seed: *const u64,
        ids: *mut f32,
        wrong_tie: i32,
    ) -> i32;
    fn ds4_split_gather(
        state: *mut c_void,
        home_logits: *const f32,
        peer_logits: *const f32,
        landing: *mut f32,
        out: *mut f32,
        rows: i32,
    ) -> i32;
    fn ds4_sample(
        device: i32,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        rows: i32,
        cols: i32,
        temperature: f32,
        seed: u64,
    ) -> i32;
    fn ds4_argmax(
        device: i32,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn ds4_markov_tree(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
        branch_at: i32,
        branch_rows: i32,
    ) -> i32;
    fn ds4_markov_row(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        out: *mut f32,
        seed: i32,
        vocab: i32,
    ) -> i32;
    fn ds4_markov(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
    ) -> i32;
    fn ds4_markov_sample(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        base: *const f32,
        q_out: *mut f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: i32,
        rows: i32,
        vocab: i32,
        temperature: f32,
        rng: u64,
    ) -> i32;
    fn ds4_markov_sample_batch(
        device: i32,
        emb: *const c_void,
        head: *const c_void,
        count: i32,
        base: *const *const f32,
        q: *const *mut f32,
        seed: *const i32,
        rows: *const i32,
        temperature: *const f32,
        rng: *const u64,
        scratch: *mut f32,
        ids: *mut f32,
        vocab: i32,
        tau: f32,
        chosen: *mut f32,
    ) -> i32;
    fn ds4_spec_verify(
        device: i32,
        p: *const f32,
        q: *const f32,
        draft: *const f32,
        rows_q: i32,
        rows: i32,
        vocab: i32,
        tp: f32,
        tq: f32,
        seed: u64,
        out: *mut f32,
    ) -> i32;
    // The plain split (`ds4_spec_verify_split_ex` without the levers); the GPU tests call it.
    #[cfg_attr(not(test), allow(dead_code))]
    fn ds4_spec_verify_split(
        device: i32,
        p: *const f32,
        q: *const f32,
        draft: *const f32,
        rows_q: i32,
        rows: i32,
        vocab: i32,
        tp: f32,
        tq: f32,
        seed: u64,
        out: *mut f32,
        scratch: *mut f32,
        parts: i32,
    ) -> i32;
    fn ds4_spec_verify_split_floats(rows: i32, parts: i32) -> usize;
    fn ds4_spec_verify_split_ex(
        device: i32,
        p: *const f32,
        q: *const f32,
        draft: *const f32,
        rows_q: i32,
        rows: i32,
        vocab: i32,
        tp: f32,
        tq: f32,
        seed: u64,
        out: *mut f32,
        scratch: *mut f32,
        parts: i32,
        hoisted: *mut f32,
        slot: i32,
        prefetch: i32,
    ) -> i32;
    fn ds4_spec_verify_norm_hoist(
        device: i32,
        q: *const f32,
        rows_q: i32,
        rows: i32,
        vocab: i32,
        tq: f32,
        warps: *mut f32,
        prefetch: i32,
        slot: *mut i32,
    ) -> i32;
    fn ds4_spec_verify_norm_join(device: i32, slot: i32) -> i32;
    fn ds4_spec_typical(
        device: i32,
        p: *const f32,
        draft: *const f32,
        rows_q: i32,
        rows: i32,
        vocab: i32,
        tp: f32,
        seed: u64,
        eps: f32,
        delta: f32,
        out: *mut f32,
    ) -> i32;
    fn ds_upload(
        dev: c_int,
        out: *mut *mut c_void,
        src: *const c_void,
        scales: *const c_void,
        rows: c_int,
        cols: c_int,
        mode: c_int,
    ) -> c_int;
    fn ds_alloc_f32(dev: c_int, out: *mut *mut f32, len: usize) -> c_int;
    fn ds_fill_bytes(dev: c_int, ptr: *mut c_void, bytes: usize, value: c_int) -> c_int;
    fn ds_arena_snapshot_async(dev: c_int, host: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn ds_arena_sync(dev: c_int) -> c_int;
    fn ds_trace_cuda_host_alloc(host: *mut *mut c_void, bytes: usize, flags: u32, tag: *const c_char) -> c_int;
    fn ds_copy_f32(dev: c_int, dst: *mut f32, src: *const f32, len: usize, to_host: c_int)
        -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn ds_copy_peer_bf16(
        dst_dev: c_int,
        dst: *mut f32,
        src_dev: c_int,
        src: *const f32,
        src_wire: *mut c_void,
        dst_wire: *mut c_void,
        n: usize,
    ) -> c_int;
    fn ds_copy_peer_f32_async(
        dst_dev: i32,
        dst: *mut f32,
        src_dev: i32,
        src: *const f32,
        n: usize,
    ) -> i32;
    fn ds_copy_peer_f32(
        dst_dev: i32,
        dst: *mut f32,
        src_dev: i32,
        src: *const f32,
        len: usize,
    ) -> i32;
    /// `WW_PREFILL_COPY_HIDE=1` layer-20 hand-off (native/dense.cu): 0 queued,
    /// 1 declined (stream tracking off), else a CUDA error.
    fn ds_copy_peer_f32_hidden(
        dst_dev: i32,
        dst: *mut f32,
        src_dev: i32,
        src: *const f32,
        len: usize,
        rows: usize,
        slices: i32,
    ) -> i32;
    #[cfg(test)]
    fn ds_dense_growth(
        ctx: *mut c_void,
        rows: i32,
        cols: i32,
        batch: i32,
        groups: i32,
        mode: i32,
        full_rows: i32,
        prefill: i32,
    ) -> usize;
    fn ds_dense_need_growth(
        ctx: *mut c_void,
        rows: i32,
        cols: i32,
        batch: i32,
        groups: i32,
        mode: i32,
        full_rows: i32,
        prefill: i32,
        lt_only: i32,
    ) -> usize;
    fn ds_dense_prepare(
        ctx: *mut c_void,
        rows: i32,
        cols: i32,
        batch: i32,
        groups: i32,
        mode: i32,
        full_rows: i32,
        prefill: i32,
        lt_only: i32,
        malloc_oom: *mut i32,
    ) -> i32;
    fn ds_project_groups(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        first: c_int,
        count: c_int,
        mode: c_int,
        round_output: c_int,
        prefill: c_int,
    ) -> c_int;
    fn ds_project(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        mode: c_int,
        round_output: c_int,
        prefill: c_int,
        mx_tiles: c_int,
        full_rows: c_int,
    ) -> c_int;
    #[cfg(test)]
    fn ds_gemm(
        ctx: *mut c_void,
        w: *const c_void,
        x: *const f32,
        y: *mut f32,
        rows: c_int,
        cols: c_int,
        batch: c_int,
        groups: c_int,
        mode: c_int,
    ) -> c_int;
    fn ds_project_grouped(
        ctx: *mut c_void,
        x: *const f32,
        x_elems: usize,
        jobs: *const DenseJob,
        n: c_int,
        mode: c_int,
        growth: *mut usize,
    ) -> c_int;
    fn ds_stable_dot_ws_set_tiles(r: c_int, tb: c_int) -> c_int;
    fn ds_dense_create(device: c_int, out: *mut *mut c_void) -> c_int;
    fn ds_dense_create_bytes(ctx: *const c_void) -> i64;
    fn ds_hc_side_prepare(device: c_int) -> c_int;
    fn ds_dense_set_workspace(ctx: *mut c_void, bytes: usize) -> c_int;
    fn ds_dense_destroy(ctx: *mut c_void);
    fn ds_dense_y_bf16_once(ctx: *mut c_void);
    fn ds_dense_y_bf16_clear(ctx: *mut c_void);
    fn ds_dense_release_prompt(ctx: *mut c_void, floor: usize) -> usize;
    fn ds_dense_reuse_input_once(ctx: *mut c_void);
    fn ds_dense_reuse_input_clear(ctx: *mut c_void);
    fn ds_dense_x_bf16_once(ctx: *mut c_void);
    fn ds_free_scratch_batch(device: i32, ptrs: *mut *mut c_void, count: usize) -> i32;
    fn ds_scratch_wait(event: *mut c_void) -> i32;
    fn ds_scratch_snapshot(device: i32, event: *mut *mut c_void) -> c_int;
    fn ds_scratch_query(event: *mut c_void, ready: *mut bool) -> c_int;
    fn ds_scratch_destroy(event: *mut c_void);
    fn ds_free(device: c_int, ptr: *mut c_void);
    fn ds_free_batch(device: c_int, ptrs: *const *mut c_void, count: usize, wait: usize);
    fn ds_free_collect(device: c_int, force: c_int);
    fn ds_free_deferred_pending(device: c_int) -> usize;
    fn ds_dense_error() -> *const c_char;
    fn ds_set_device(device: c_int) -> c_int;
    #[cfg(test)]
    fn ds_tracked_stream_create(stream: *mut *mut c_void, flags: u32) -> c_int;
    #[cfg(test)]
    fn ds_tracked_stream_destroy(stream: *mut c_void) -> c_int;
}
// Device entry points used by the scratch allocator. In test builds a thread
// may switch them to an in-memory fake (`fake_cuda`) so allocator paths run
// without a GPU; in the server binary they are the plain native calls.
fn dev_alloc_f32(device: c_int, out: &mut *mut f32, len: usize) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::alloc(out, len);
    }
    unsafe { ds_alloc_f32(device, out, len) }
}
fn dev_free(device: c_int, ptr: *mut c_void) {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::free(ptr);
    }
    unsafe { ds_free(device, ptr) }
}
// `WW_FREE_BATCH=1`: retire several plain buffers of one device behind one
// all-stream fence (`ds_free_batch`); otherwise one `ds_free` each. `wait`:
// the caller re-measures free memory next, so give the fence a short poll
// window (`WW_FREE_BATCH_SPIN_US` per buffer) before deferring the frees.
fn dev_free_batch(device: c_int, ptrs: &[*mut c_void], wait: bool) {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::free_batch(ptrs, wait);
    }
    let waited = if wait { ptrs.len() } else { 0 };
    unsafe { ds_free_batch(device, ptrs.as_ptr(), ptrs.len(), waited) }
}
// Issue the deferred plain frees whose all-stream fences have completed.
fn dev_free_collect(device: c_int) {
    #[cfg(test)]
    if fake_cuda::on() {
        return;
    }
    unsafe { ds_free_collect(device, 0) }
}
fn dev_set_device(device: c_int) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return 0;
    }
    unsafe { ds_set_device(device) }
}
fn dev_dense_create(device: c_int, out: &mut *mut c_void) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::dense_create(device, out);
    }
    unsafe { ds_dense_create(device, out) }
}
fn dev_dense_create_bytes(ctx: *mut c_void) -> i64 {
    #[cfg(test)]
    if fake_cuda::on() {
        return 64 << 20;
    }
    unsafe { ds_dense_create_bytes(ctx) }
}
fn dev_dense_set_workspace(ctx: *mut c_void, bytes: usize) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::dense_set_workspace(ctx, bytes);
    }
    unsafe { ds_dense_set_workspace(ctx, bytes) }
}
fn dev_dense_destroy(ctx: *mut c_void) {
    #[cfg(test)]
    if fake_cuda::on() {
        return fake_cuda::dense_destroy(ctx);
    }
    unsafe { ds_dense_destroy(ctx) }
}
fn dev_hc_side_prepare(device: i32) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return 0;
    }
    unsafe { ds_hc_side_prepare(device) }
}
fn dev_hc_side_drain(device: i32) {
    #[cfg(test)]
    if fake_cuda::on() {
        return;
    }
    crate::model::residual::hc_side_drain(device)
}

/// Create one dense context (`ds_dense_create` → `cublasCreate`), then: mark
/// the meminfo anchors of `device` stale (the creation allocated cuBLAS's
/// default workspace outside the tracked wrappers; a no-op at boot, where no
/// anchor exists yet), install the engine-owned workspace when
/// `WW_CUBLAS_WORKSPACE_MIB` is set, and log the untracked bytes.
/// docs/notes/eager-side-contexts-2026-12-07.md.
fn create_dense_context(
    device: i32,
    role: dense_contexts::Role,
    ws: Option<dense_contexts::Workspace>,
) -> Result<*mut c_void> {
    let mut ctx = ptr::null_mut();
    checked(dev_dense_create(device, &mut ctx))?;
    crate::moe::meminfo_note_untracked(device);
    if let Some(w) = ws {
        if let Err(error) = checked(dev_dense_set_workspace(ctx, w.bytes(role))) {
            dev_dense_destroy(ctx);
            return Err(error.context(format!("cuBLAS workspace of the {} context on device {device}", role.name())));
        }
    }
    eprintln!("{}", dense_contexts::creation_line(device, role, dev_dense_create_bytes(ctx), ws));
    Ok(ctx)
}
fn dev_upload_f32(device: c_int, dst: *mut f32, src: *const f32, len: usize) -> c_int {
    #[cfg(test)]
    if fake_cuda::on() {
        return 0;
    }
    unsafe { ds_copy_f32(device, dst, src, len, 0) }
}
/// Rows one split selection handles (`sample`'s bound).
const SPLIT_MAX_ROWS: usize = 512;
/// Sessions one batched split selection handles (`SPLIT_MAX_SESSIONS`,
/// `native/sample.cu`: the per-session table is a kernel parameter).
pub(crate) const SPLIT_MAX_SESSIONS: usize = 64;

/// A step's target logits (see `Runtime::head_logits`).
pub(crate) enum Logits {
    /// [rows, vocabulary] on the owner.
    Full(Dev),
    /// Rows [row, row + rows) of tensor-parallel halves kept where computed.
    Split { halves: std::rc::Rc<SplitHalves>, row: usize, rows: usize },
    /// The session's token ids, already selected from its `Split` rows by
    /// the step's batched selection (`Runtime::select_split_batch`).
    Selected(Vec<u32>),
}

impl Logits {
    /// The halves and row range of split logits.
    pub(crate) fn split_rows(&self) -> Option<(&std::rc::Rc<SplitHalves>, usize, usize)> {
        match self {
            Logits::Split { halves, row, rows } => Some((halves, *row, *rows)),
            _ => None,
        }
    }
}

/// One session's chain in `Runtime::markov_sample_batch`.
pub(crate) struct MarkovSample {
    pub(crate) first_row: usize,
    pub(crate) seed: u32,
    pub(crate) rows: usize,
    pub(crate) temperature: f32,
    pub(crate) rng: u64,
}

/// One session's draw from `Runtime::markov_sample_batch`: the tokens
/// (placeholders while `feed` is set), its q rows (`rows` x vocabulary,
/// pooled), the positions that took the argmax (adaptive draft; 0 while
/// fed) and, with `WW_SPEC_SAMPLING_DEVICE`, the ids on the device.
pub(crate) struct MarkovDrawn {
    pub(crate) tokens: Vec<u32>,
    /// `WW_SPEC_VERIFY_HOIST_Q`: the q half of the verification normalisers,
    /// already launched (declared before `q`: dropped, i.e. joined, first).
    pub(crate) q_norm: Option<HoistedNorm>,
    pub(crate) q: Dev,
    pub(crate) argmax: usize,
    pub(crate) feed: Option<crate::model::spec_feed::Slot>,
}

/// `WW_SPEC_VERIFY_HOIST_Q` (src/spec_verify_split.rs): the q half of one
/// round's verification normalisers, launched right after the draw on the
/// device's side stream (`ds4_spec_verify_norm_hoist`). `warps` holds the
/// split's rows x 2 x 8 warp states (q slots written there, the p slots at
/// verification). The side launch is joined exactly once: by the
/// verification (`Runtime::spec_verify`, which consumes the slot) or, for a
/// round dropped unverified, by `Drop` (the current stream waits the event,
/// no host sync), before `warps` and the round's q rows return to the pool:
/// every holder declares this field before the q rows it was computed from.
pub(crate) struct HoistedNorm {
    device: i32,
    slot: i32,
    /// Drafted rows and drafter temperature the half was computed for.
    rows_q: usize,
    tq: f32,
    warps: Dev,
}
impl HoistedNorm {
    fn take_slot(&mut self) -> i32 {
        std::mem::replace(&mut self.slot, -1)
    }
}
impl Drop for HoistedNorm {
    fn drop(&mut self) {
        let slot = self.take_slot();
        if slot < 0 {
            return;
        }
        // During a decode-graph recording the current stream is the capture
        // stream (it may not wait an outside event) and a host wait is a
        // prohibited call under the thread-local capture mode: park the join
        // with the buffers (`Dev::drop` parks them too) and run it in
        // `release_capture_drops`, before they return to their pools.
        if crate::decode_graph::capturing() {
            CAPTURE_JOINS.with(|j| j.borrow_mut().push((self.device, slot)));
            return;
        }
        // A failed join leaves the slot retired (held) in the native
        // table; it then already waited on the host, or the device is lost.
        let _ = unsafe { ds4_spec_verify_norm_join(self.device, slot) };
    }
}
thread_local! {
    /// `HoistedNorm` joins (device, slot) deferred by a decode graph recording.
    static CAPTURE_JOINS: std::cell::RefCell<Vec<(i32, i32)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// One session's share of a batched split selection.
pub(crate) struct SplitRequest<'a> {
    pub(crate) logits: &'a Logits,
    pub(crate) rows: usize,
    pub(crate) temperature: f32,
    pub(crate) seed: u64,
}

/// The vocabulary head's halves: ids [0, half) on the owner (`home`), ids
/// [half, 2 * half) on the peer, both [rows, half].
pub(crate) struct SplitHalves {
    home: Dev,
    peer: Dev,
    half: usize,
}

/// `ds4_split_new` state (events, copy stream, persistent candidate buffers).
struct SplitSelect {
    raw: *mut c_void,
    peer: i32,
    half: usize,
}
impl Drop for SplitSelect {
    fn drop(&mut self) {
        unsafe { ds4_split_free(self.raw) };
    }
}

#[cfg(test)]
pub(crate) mod fake_cuda {
    use std::cell::{Cell, RefCell};
    use std::collections::HashSet;
    use std::ffi::{c_int, c_void};
    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static NEXT: Cell<usize> = const { Cell::new(0x1000) };
        static LIVE: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
        static MALLOCS: Cell<usize> = const { Cell::new(0) };
        static FREES: Cell<usize> = const { Cell::new(0) };
        static SNAPSHOTS: Cell<usize> = const { Cell::new(0) };
        static FENCE_READY: Cell<bool> = const { Cell::new(true) };
        static BATCHES: Cell<usize> = const { Cell::new(0) };
        static WAITED_BATCHES: Cell<usize> = const { Cell::new(0) };
        static FREED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        /// Fake dense contexts: (device, workspace bytes) per live handle.
        static DENSE: RefCell<std::collections::HashMap<usize, (c_int, usize)>> =
            RefCell::new(std::collections::HashMap::new());
        static DENSE_CREATES: Cell<usize> = const { Cell::new(0) };
        static NEXT_DENSE: Cell<usize> = const { Cell::new(0xd000_0000) };
    }
    pub(super) fn dense_create(device: c_int, out: &mut *mut c_void) -> c_int {
        let at = NEXT_DENSE.with(|n| {
            let at = n.get();
            n.set(at + 0x100);
            at
        });
        DENSE.with(|d| d.borrow_mut().insert(at, (device, 0)));
        DENSE_CREATES.with(|c| c.set(c.get() + 1));
        *out = at as *mut c_void;
        0
    }
    pub(super) fn dense_set_workspace(ctx: *mut c_void, bytes: usize) -> c_int {
        DENSE.with(|d| match d.borrow_mut().get_mut(&(ctx as usize)) {
            Some(entry) if entry.1 == 0 && bytes > 0 => {
                entry.1 = bytes;
                0
            }
            _ => -1,
        })
    }
    pub(super) fn dense_destroy(ctx: *mut c_void) {
        assert!(DENSE.with(|d| d.borrow_mut().remove(&(ctx as usize))).is_some(), "fake destroy of an unknown dense context");
    }
    pub(crate) fn dense_creates() -> usize {
        DENSE_CREATES.with(Cell::get)
    }
    /// (device, workspace bytes) of a live fake dense context.
    pub(crate) fn dense(ctx: *mut c_void) -> Option<(c_int, usize)> {
        DENSE.with(|d| d.borrow().get(&(ctx as usize)).copied())
    }
    /// Route this thread's allocator calls to the fake until dropped.
    pub(crate) struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ON.with(|c| c.set(false));
        }
    }
    pub(crate) fn enable() -> Guard {
        ON.with(|c| c.set(true));
        Guard
    }
    pub(crate) fn on() -> bool {
        ON.with(Cell::get)
    }
    pub(super) fn alloc(out: &mut *mut f32, len: usize) -> c_int {
        let at = NEXT.with(|n| {
            let at = n.get();
            n.set(at + (len * 4).next_multiple_of(256));
            at
        });
        LIVE.with(|l| l.borrow_mut().insert(at));
        MALLOCS.with(|m| m.set(m.get() + 1));
        *out = at as *mut f32;
        0
    }
    pub(super) fn free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        assert!(LIVE.with(|l| l.borrow_mut().remove(&(ptr as usize))), "fake free of an unknown pointer");
        FREES.with(|f| f.set(f.get() + 1));
        FREED.with(|f| f.borrow_mut().push(ptr as usize));
    }
    /// One retirement fence for the whole batch (`ds_free_batch`).
    pub(super) fn free_batch(ptrs: &[*mut c_void], wait: bool) {
        BATCHES.with(|b| b.set(b.get() + 1));
        if wait {
            WAITED_BATCHES.with(|b| b.set(b.get() + 1));
        }
        for &ptr in ptrs {
            free(ptr);
        }
    }
    pub(crate) fn batches() -> usize {
        BATCHES.with(Cell::get)
    }
    /// Batches whose caller asked for the fence poll window.
    pub(crate) fn waited_batches() -> usize {
        WAITED_BATCHES.with(Cell::get)
    }
    /// Pointers freed so far on this thread, in order (drains the log).
    pub(crate) fn take_freed() -> Vec<usize> {
        FREED.with(|f| std::mem::take(&mut *f.borrow_mut()))
    }
    pub(crate) fn mallocs() -> usize {
        MALLOCS.with(Cell::get)
    }
    pub(crate) fn frees() -> usize {
        FREES.with(Cell::get)
    }
    pub(crate) fn snapshots() -> usize {
        SNAPSHOTS.with(Cell::get)
    }
    pub(crate) fn set_fence_ready(ready: bool) {
        FENCE_READY.with(|c| c.set(ready));
    }
    pub(super) fn snapshot() {
        SNAPSHOTS.with(|s| s.set(s.get() + 1));
    }
    pub(super) fn fence_ready() -> bool {
        FENCE_READY.with(Cell::get)
    }
}
fn checked(code: c_int) -> Result<()> {
    ensure!(
        code == 0,
        "{}",
        unsafe { CStr::from_ptr(ds_dense_error()) }.to_string_lossy()
    );
    Ok(())
}
// ds_alloc_f32 returns 2 only for an actual malloc refusal. In particular,
// pool setup and publication failures cannot repeat an allocation.
fn finish_f32_allocation(
    mut status: i32,
    pooled: bool,
    mut allocate: impl FnMut() -> i32,
    mut recover: impl FnMut(bool) -> Result<bool>,
) -> Result<()> {
    if status == 2 {
        recover(false)?;
        status = allocate();
        if pooled && status == 2 {
            let failure = checked(status).unwrap_err();
            if !recover(true)? {
                return Err(failure);
            }
            status = allocate();
        }
    }
    checked(status)
}

fn finish_transient_allocation(
    cache: &mut MoeCache, device: i32, len: usize, raw: &mut *mut f32, status: i32, resource: &'static str,
) -> Result<()> {
    let pooled = async_transients();
    let resident = (status == 2).then(|| cache.resident_slots(device));
    let result = finish_f32_allocation(status, pooled, || unsafe { ds_alloc_f32(device, raw, len) },
        |retry_failed| cache.recover_transient_allocation(device, len * size_of::<f32>(), resource, pooled, retry_failed));
    if let Some(resident) = resident {
        let evicted = resident.saturating_sub(cache.resident_slots(device));
        crate::scratch_recovery::note(resource, device, len * size_of::<f32>(), evicted, result.is_ok());
    }
    result
}
/// One dense projection call on one context, as `ds_dense_prepare` sizes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseShape {
    pub rows: i32,
    pub cols: i32,
    pub batch: i32,
    pub groups: i32,
    pub mode: i32,
    pub full_rows: i32,
    pub prefill: bool,
    /// A `ds_project_groups` call (wide prompt path only).
    pub lt_only: bool,
}

/// Grow `ctx`'s projection scratch (cuBLASLt prompt workspace, BF16 input
/// copy, split-K partials; native/dense.cu `ds_dense_prepare`) to what one
/// call of `shape` uses, before the call is enqueued. The net growth is
/// reserved first (preflight eviction, as before); a refused cudaMalloc then
/// gets one evict-and-retry (src/scratch_recovery.rs) instead of failing the
/// request. The projection itself afterwards allocates nothing.
pub(crate) fn prepare_dense_scratch(
    cache: &mut MoeCache,
    ctx: *mut c_void,
    device: i32,
    shape: DenseShape,
    name: &str,
) -> Result<()> {
    let s = shape;
    let growth = || unsafe {
        ds_dense_need_growth(ctx, s.rows, s.cols, s.batch, s.groups, s.mode, s.full_rows, s.prefill.into(), s.lt_only.into())
    };
    let extra = growth();
    if extra == 0 {
        return Ok(());
    }
    checked(unsafe { ds_set_device(device) })?;
    cache.reserve(device, extra)?;
    let buffer = format!("dense-scratch {name}");
    let status = crate::scratch_recovery::grow_with_recovery(
        &buffer,
        device,
        crate::scratch_recovery::margin(),
        |oom| unsafe {
            ds_dense_prepare(ctx, s.rows, s.cols, s.batch, s.groups, s.mode, s.full_rows, s.prefill.into(), s.lt_only.into(), oom)
        },
        growth,
        |target| cache.recover_scratch(device, target, "dense-scratch"),
    )?;
    checked(status).with_context(|| format!("growing {buffer} on device {device} ({extra} bytes)"))
}
/// Consume a pending cudaErrorMemoryAllocation on `device` (a refused
/// cudaMalloc the caller recovers from); any other pending error stays for
/// its own caller. Leaves `device` selected.
fn clear_malloc_error(device: i32) {
    unsafe extern "C" {
        fn cudaPeekAtLastError() -> i32;
        fn cudaGetLastError() -> i32;
    }
    unsafe {
        if ds_set_device(device) == 0 && cudaPeekAtLastError() == 2 {
            cudaGetLastError();
        }
    }
}
pub fn packed_dense() -> bool {
    crate::env::var_os("WW_PACKED_DENSE").is_some_and(|v| v == "1")
}
pub fn tp_dense() -> bool {
    crate::env::var_os("WW_TP_DENSE").is_some_and(|v| v == "1")
}
/// Opt-in host wall-clock split of each prompt chunk (`WW_PREFILL_TIMING=1`).
pub(crate) mod phase {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    use std::time::Instant;
    pub(crate) const ATTENTION: usize = 0;
    pub(crate) const MOE: usize = 1;
    pub(crate) const ROUTER_WAIT: usize = 2;
    pub(crate) const ROUTES: usize = 3;
    pub(crate) const TP2_BROADCAST: usize = 4;
    pub(crate) const TP2_RANKS: usize = 5;
    pub(crate) const TP2_COLLECT: usize = 6;
    pub(crate) const ENGRAM: usize = 7;
    pub(crate) const RESIDUAL: usize = 8;
    pub(crate) const SHARED: usize = 9;
    pub(crate) const RANK_ACQUIRE: usize = 10;
    pub(crate) const RANK_LAUNCH: usize = 11;
    pub(crate) const RANK_CAPACITY: usize = 12;
    pub(crate) const UPLOAD_EVICT: usize = 13;
    pub(crate) const UPLOAD_MALLOC: usize = 14;
    pub(crate) const STAGE_WAIT: usize = 15;
    pub(crate) const STAGE_FILL: usize = 16;
    pub(crate) const STAGE_COMMIT: usize = 17;
    pub(crate) const UPLOAD_COUNT: usize = 18;
    pub(crate) const HEAD_PARALLEL_LAYERS: usize = 19;
    pub(crate) const STAGE_PREAD: usize = 20;
    pub(crate) const SHARD_LOCAL: usize = 21;
    pub(crate) const SHARD_PEER: usize = 22;
    pub(crate) const ACQ_HIT: usize = 23;
    pub(crate) const ACQ_MISS: usize = 24;
    pub(crate) const ACQ_DESC: usize = 25;
    pub(crate) const CAP_FREE: usize = 26;
    pub(crate) const CAP_RECLAIM: usize = 27;
    pub(crate) const CAP_EVICT: usize = 28;
    pub(crate) const CAP_RECLAIMED: usize = 29;
    pub(crate) const COLD_HITS: usize = 30;
    pub(crate) const EMBED: usize = 31;
    pub(crate) const ENGRAM_WAIT: usize = 32;
    pub(crate) const ENGRAM_APPLY: usize = 33;
    pub(crate) const MOVE20: usize = 34;
    pub(crate) const HC_ATTN: usize = 35;
    pub(crate) const EXPAND: usize = 36;
    pub(crate) const TAIL: usize = 37;
    /// Expert slots allocated (not refilled in place) and evicted, per chunk:
    /// the uploads, mallocs and evictions a bracket reads per step.
    pub(crate) const SLOT_MALLOCS: usize = 38;
    pub(crate) const SLOT_EVICTIONS: usize = 39;
    const NAMES: [&str; 40] = [
        "attention",
        "moe",
        "router_wait",
        "routes",
        "tp2_broadcast",
        "tp2_ranks",
        "tp2_collect",
        "engram",
        "residual",
        "shared_expert",
        "rank_acquire_sum",
        "rank_launch_sum",
        "rank_capacity_sum",
        "upload_evict_sum",
        "upload_malloc_sum",
        "stage_wait_sum",
        "stage_fill_sum",
        "stage_commit_sum",
        "uploads_x1000",
        "head_parallel_layers_x1000",
        "stage_pread_sum",
        "shard_local_x1000",
        "shard_peer_x1000",
        "acq_hit_sum",
        "acq_miss_sum",
        "acq_desc_sum",
        "cap_free_sum",
        "cap_reclaim_sum",
        "cap_evict_sum",
        "cap_reclaimed_x1000",
        "cold_hits_x1000",
        "embed",
        "engram_wait",
        "engram_apply",
        "move20",
        "hc_attn",
        "expand",
        "tail",
        "slot_mallocs_x1000",
        "slot_evictions_x1000",
    ];
    static NS: [AtomicU64; 40] = [const { AtomicU64::new(0) }; 40];
    /// Counts appear in the report divided by 1000 (`uploads_x1000_ms` = count).
    pub(crate) fn count(id: usize) {
        if start().is_some() {
            NS[id].fetch_add(1_000_000, Relaxed);
        }
    }
    /// `WW_COLD_RESIDENT_FIRST` (src/moe.rs `group_lists`): cold-plan experts
    /// of wide prompt groups served from a resident slot / read from the
    /// pinned host copy / of those host reads, the ones with a resident slot
    /// copy (`probe`). Plain counts on the `prefill-timing` line
    /// (`cold_from_cache=`, `cold_from_host=`, `cold_host_resident=`).
    static COLD: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub(crate) fn count_cold(from_cache: usize, from_host: usize, host_resident: usize) {
        if start().is_some() {
            for (cell, n) in COLD.iter().zip([from_cache, from_host, host_resident]) {
                cell.fetch_add(n as u64, Relaxed);
            }
        }
    }
    /// The `prefill-timing` suffix of the cold counts (and reset them).
    pub(crate) fn cold_suffix() -> String {
        let [cache, host, resident] = [0, 1, 2].map(|i| COLD[i].swap(0, Relaxed));
        format!("cold_from_cache={cache} cold_from_host={host} cold_host_resident={resident}")
    }
    pub(crate) fn start() -> Option<Instant> {
        static ON: OnceLock<bool> = OnceLock::new();
        ON.get_or_init(|| crate::env::var("WW_PREFILL_TIMING").as_deref() == Ok("1"))
            .then(Instant::now)
    }
    pub(crate) fn add(id: usize, started: Option<Instant>) {
        if let Some(t) = started {
            NS[id].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    unsafe extern "C" {
        fn ds_nvtx_push(name: *const std::ffi::c_char);
        fn ds_nvtx_pop();
    }
    /// `WW_NVTX=1`: emit NVTX ranges for the prompt phases (Nsight only).
    fn nvtx_on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::env::var("WW_NVTX").as_deref() == Ok("1"))
    }
    pub(crate) struct Range(bool);
    pub(crate) fn range(name: &'static std::ffi::CStr) -> Range {
        if nvtx_on() {
            unsafe { ds_nvtx_push(name.as_ptr()) };
            Range(true)
        } else {
            Range(false)
        }
    }
    impl Drop for Range {
        fn drop(&mut self) {
            if self.0 {
                unsafe { ds_nvtx_pop() };
            }
        }
    }
    /// Host time between the previous prompt chunk's report and this chunk's
    /// start (scheduler, DSpark observe, snapshots), reported as `gap_ms`.
    static LAST_END: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    static GAP_NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) fn mark_chunk_start() {
        if let Some(end) = LAST_END.lock().unwrap().take() {
            GAP_NS.store(end.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    pub(crate) fn mark_chunk_end() {
        if start().is_some() {
            *LAST_END.lock().unwrap() = Some(Instant::now());
        }
    }
    /// Discard phase time accumulated since the last report (decode steps
    /// between prompt chunks add to the same counters).
    pub(crate) fn reset() {
        if start().is_some() {
            for ns in NS.iter().chain(&COLD) {
                ns.store(0, Relaxed);
            }
        }
    }
    /// `WW_DECODE_PHASE_WINDOW=<steps>` (with `WW_PREFILL_TIMING=1`):
    /// print the accumulated phase split every `<steps>` decode steps, so
    /// decode-only waves report too (the split is otherwise flushed only by
    /// the next prompt chunk). Unset: off.
    pub(crate) fn decode_step_done() {
        static WINDOW: OnceLock<usize> = OnceLock::new();
        let window = *WINDOW.get_or_init(|| {
            crate::env::int_or("WW_DECODE_PHASE_WINDOW", 0) as usize
        });
        if window == 0 {
            return;
        }
        static STATE: std::sync::Mutex<Option<(Instant, usize)>> = std::sync::Mutex::new(None);
        let Some(now) = start() else { return };
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let (since, steps) = state.get_or_insert((now, 0));
        *steps += 1;
        if *steps >= window {
            let (since, steps) = (*since, *steps);
            *state = None;
            report(Some(since), &format!("decode-window steps={steps}"));
        }
    }
    pub(crate) fn report(started: Option<Instant>, label: &str) {
        let Some(t) = started else { return };
        let parts: Vec<String> = NAMES
            .iter()
            .zip(&NS)
            .map(|(name, ns)| format!("{name}_ms={:.1}", ns.swap(0, Relaxed) as f64 / 1e6))
            .collect();
        eprintln!(
            "prefill-timing {label} total_ms={:.1} gap_ms={:.1} {} {}",
            t.elapsed().as_secs_f64() * 1e3,
            GAP_NS.swap(0, Relaxed) as f64 / 1e6,
            parts.join(" "),
            cold_suffix()
        );
    }
}
#[derive(Default)]
pub(crate) struct ScratchFence(*mut c_void);
// Owned by a single pool. CUDA permits cross-thread event queries/destruction.
unsafe impl Send for ScratchFence {}
impl Drop for ScratchFence {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ds_scratch_destroy(self.0) };
        }
    }
}
impl ScratchFence {
    fn record(device: i32) -> Result<Self> {
        let mut fence = Self::default();
        #[cfg(test)]
        if fake_cuda::on() {
            fake_cuda::snapshot();
            return Ok(fence);
        }
        checked(unsafe { ds_scratch_snapshot(device, &mut fence.0) })?;
        Ok(fence)
    }
    pub(crate) fn wait(device: i32) -> Result<()> {
        let fence = Self::record(device)?;
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::ScratchFence)?;
        checked(unsafe { ds_scratch_wait(fence.0) })
    }
    fn ready(&self) -> Result<bool> {
        let mut ready = false;
        #[cfg(test)]
        if fake_cuda::on() {
            return Ok(fake_cuda::fence_ready());
        }
        checked(unsafe { ds_scratch_query(self.0, &mut ready) })?;
        Ok(ready)
    }
}
struct Allocation {
    generation: u64,
    device: i32,
    ptr: *mut f32,
    capacity: usize,
}
// Device pointers may move between threads. Lifetime tracking fences the
// registered local and peer readers before a cached allocation is reissued.
unsafe impl Send for Allocation {}
impl Drop for Allocation {
    fn drop(&mut self) {
        dev_free(self.device, self.ptr.cast())
    }
}
// All entries in a Rust scratch pool belong to the same device. Transfer
// ownership to the batched native retirement before their destructors run.
fn release_cached(allocations: &mut Vec<Allocation>) {
    release_cached_mode(allocations, async_transients(), free_batch(), false)
}
// `batch` (`WW_FREE_BATCH=1`): plain buffers retire behind one shared
// all-stream fence instead of one `ds_free` (and one fence) each. The same
// buffers are freed either way; only the fence count changes.
fn release_cached_mode(allocations: &mut Vec<Allocation>, async_mode: bool, batch: bool, wait: bool) {
    if (async_mode || batch) && allocations.len() > 1 {
        let device = allocations[0].device;
        let mut pointers: Vec<_> = allocations.iter_mut().map(|a| {
            debug_assert_eq!(a.device, device);
            std::mem::replace(&mut a.ptr, ptr::null_mut()).cast()
        }).collect();
        if async_mode {
            unsafe { ds_free_scratch_batch(device, pointers.as_mut_ptr(), pointers.len()) };
        } else {
            dev_free_batch(device, &pointers, wait);
        }
    }
    allocations.clear();
}
#[derive(Default)]
pub(crate) struct Pool {
    pub(crate) peer_index: Option<crate::attention::peer_index::Cache>,
    /// `WW_CP_INDEX=1`: the context-parallel index link of this owner GPU.
    pub(crate) cp_index: Option<crate::attention::cp_index::Link>,
    limit: usize,
    idle: Vec<Allocation>,
    epoch: scratch_epoch::Epoch<ScratchFence>,
    elements: usize,
    /// `WW_DECODE_ARENA=1`: decode buffers owned outside `idle`, so neither
    /// `reclaim` nor `trim` (the expert cache's and the post-prompt release)
    /// can free them. Shares this pool's mutex and reader epoch.
    arena: decode_arena::DecodeArena,
    /// `WW_DECODE_ARENA=2`: the per-step bump arena (no reader fence).
    arena2: decode_arena_v2::Arena,
}
pub(crate) fn transient_pool_limit(value: Result<String, std::env::VarError>) -> Result<usize> {
    let mib = match value {
        Ok(v) => v
            .parse::<usize>()
            .context("invalid WW_TRANSIENT_POOL_MIB")?,
        Err(std::env::VarError::NotPresent) => 256,
        Err(e) => return Err(e.into()),
    };
    Ok(mib
        .checked_mul(1 << 20)
        .context("transient pool byte limit overflow")?
        / size_of::<f32>())
}
pub(crate) fn scratch_recovery_margin(value: Result<String, std::env::VarError>) -> Result<usize> {
    match value {
        Ok(raw) => raw.parse::<usize>()
            .context("WW_SCRATCH_RECOVERY_MARGIN_MIB must be a nonnegative integer")?
            .checked_mul(1 << 20)
            .context("WW_SCRATCH_RECOVERY_MARGIN_MIB overflows bytes"),
        Err(std::env::VarError::NotPresent) => Ok(TRANSIENT_MARGIN),
        Err(e) => Err(e).context("invalid WW_SCRATCH_RECOVERY_MARGIN_MIB"),
    }
}

const LARGE_SCRATCH_BYTES: usize = 256 << 20;

fn needs_scratch_preflight(enabled: bool, bytes: usize, pooled: bool) -> bool {
    enabled && bytes >= LARGE_SCRATCH_BYTES && !pooled
}

/// Whether a new transient buffer reserves before its allocation: always
/// without `WW_RESERVE_ON_FAIL`, and with it while a transient floor
/// (`WW_TRANSIENT_FLOOR_MIB`) is set; never when the large-scratch preflight
/// runs instead.
fn reserve_first(optimistic: bool, preflight: bool, floor: usize) -> bool {
    (!optimistic || floor > 0) && !preflight
}

/// The plain scratch recovery margin in effect: `WW_SCRATCH_RECOVERY_MARGIN_MIB`
/// raised to the transient floor.
fn scratch_margin_now(boot: usize, floor: usize) -> usize {
    boot.max(floor)
}

fn scratch_recovery_target(bytes: usize, margin: usize) -> Result<usize> {
    bytes.checked_add(margin).context("scratch size plus WW_SCRATCH_RECOVERY_MARGIN_MIB overflows bytes")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScratchAttempt {
    Initial,
    Reservation,
    Physical,
}

pub(crate) fn allocate_plain_scratch(optimistic: bool, mut attempt: impl FnMut(ScratchAttempt) -> Result<i32>) -> Result<()> {
    let mut status = attempt(ScratchAttempt::Initial)?;
    // Native code returns 2 only for an actual malloc refusal. Retry neither
    // a failed pressure pass nor a deferred free or publication error.
    if optimistic && status == 2 {
        status = attempt(ScratchAttempt::Reservation)?;
    }
    if status == 2 {
        status = attempt(ScratchAttempt::Physical)?;
    }
    checked(status)
}

// The observer binds only its own thread. A failed sample must never change
// the worker's selected device, CUDA last error or native allocation error text.
fn sample_physical_free(device: i32) -> Option<usize> {
    std::thread::Builder::new().spawn(move || {
        unsafe extern "C" {
            fn cudaSetDevice(device: i32) -> i32;
            fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        }
        let (mut free, mut total) = (0, 0);
        unsafe {
            (cudaSetDevice(device) == 0 && cudaMemGetInfo(&mut free, &mut total) == 0)
                .then_some(free)
        }
    }).ok()?.join().ok()?
}

impl Pool {
    /// Free every idle allocation (keeps the peer index cache).
    pub(crate) fn trim(&mut self) -> usize {
        let freed = self.elements * 4;
        release_cached(&mut self.idle);
        self.elements = 0;
        freed
    }
    /// Free idle buffers until `bytes` are reclaimed. The caller measures free
    /// memory next (`capacity()`, `reserve_storage`): with `WW_FREE_BATCH=1`
    /// the batch polls its fence briefly so those frees are visible.
    pub(crate) fn reclaim(&mut self, bytes: usize) -> usize {
        self.reclaim_mode(bytes, async_transients(), free_batch(), true)
    }
    /// `reclaim` for callers that drain the devices and collect every
    /// deferred free themselves (allocation pressure): no poll window.
    pub(crate) fn reclaim_no_wait(&mut self, bytes: usize) -> usize {
        self.reclaim_mode(bytes, async_transients(), free_batch(), false)
    }
    /// `reclaim` with the retirement mode explicit (tests). The victims and
    /// their order are the same in every mode; `batch` only retires them
    /// behind one fence after the loop instead of one `ds_free` per pop.
    fn reclaim_mode(&mut self, bytes: usize, async_mode: bool, batch: bool, wait: bool) -> usize {
        let mut reclaimed = 0;
        // `WW_RECLAIM_LARGE_FIRST=1`: free the largest idle buffers first
        // (prompt leftovers). The small per-layer decode transients stay
        // pooled, so the next layer does not cudaMalloc them again.
        if reclaim_large_first() || reclaim_min_elements() > 0 {
            self.idle.sort_unstable_by_key(|a| a.capacity);
        }
        // `WW_RECLAIM_MIN_MIB=n`: idle buffers below n MiB (the per-layer
        // decode transients) are never reclaimed; once the prompt leftovers
        // are gone the expert cache evicts its own slots instead of freeing
        // buffers the next layer re-allocates.
        let floor = reclaim_min_elements();
        let mut victims = Vec::new();
        while reclaimed < bytes {
            if floor > 0 && self.idle.last().is_some_and(|a| a.capacity < floor) {
                break;
            }
            let Some(a) = self.idle.pop() else { break };
            self.elements -= a.capacity;
            reclaimed += a.capacity * 4;
            if async_mode || batch {
                victims.push(a);
            }
        }
        release_cached_mode(&mut victims, async_mode, batch, wait);
        if reclaimed < bytes {
            if let Some(cache) = self.peer_index.take() {
                reclaimed += cache.bytes();
                drop(cache);
            }
            if reclaimed < bytes {
                if let Some(link) = self.cp_index.take() {
                    // The link lives in its peer's pool: count this device's bytes.
                    reclaimed += link.peer_bytes();
                    drop(link);
                }
            }
        }
        reclaimed
    }
    /// The caller holds this pool's lock across the all-device drain and removal.
    /// Prefer a single fitting buffer, otherwise release the largest one available.
    pub(crate) fn reclaim_drained_plain(&mut self, missing: usize, free: impl FnOnce(*mut c_void) -> Result<()>) -> Result<Option<usize>> {
        let needed = missing.div_ceil(size_of::<f32>());
        let Some((index, _)) = self.idle.iter().enumerate().min_by_key(|(_, a)| {
            if a.capacity >= needed { (false, a.capacity) } else { (true, usize::MAX - a.capacity) }
        }) else { return Ok(None) };
        let mut allocation = self.idle.swap_remove(index);
        self.elements -= allocation.capacity;
        let bytes = allocation.capacity * size_of::<f32>();
        // A CUDA error may follow a submitted free. Never return this pointer
        // to the pool or let its destructor issue a second free.
        free(std::mem::replace(&mut allocation.ptr, ptr::null_mut()).cast())?;
        Ok(Some(bytes))
    }

    // A real OOM justifies waiting for a retired allocation and accepting a
    // larger size class. Keep the mutex across the reader fence and removal.
    fn reuse_after_oom(&mut self, len: usize, wait: impl FnOnce() -> Result<()>) -> Result<Option<Allocation>> {
        let candidate = self.idle.iter().enumerate()
            .filter(|(_, a)| a.capacity >= len)
            .min_by_key(|(_, a)| (a.generation > self.epoch.completed(), a.capacity))
            .map(|(index, _)| index);
        let Some(index) = candidate else { return Ok(None) };
        if self.idle[index].generation > self.epoch.completed() {
            wait()?;
            // Every current idle entry predates the snapshot. Returns after
            // releasing this mutex still receive a later epoch.
            for a in &mut self.idle {
                a.generation = self.epoch.completed();
            }
        }
        let allocation = self.idle.swap_remove(index);
        self.elements -= allocation.capacity;
        Ok(Some(allocation))
    }

    // Retire all scratch, including singletons, through the checked batch
    // path. Ownership transfers once, even if CUDA stops mid-batch.
    fn trim_after_oom(&mut self, retire: impl FnOnce(i32, &mut [*mut c_void]) -> Result<()>) -> Result<usize> {
        let Some(first) = self.idle.first() else { return Ok(0) };
        let device = first.device;
        let mut pointers: Vec<_> = self.idle.iter_mut().map(|a| {
            debug_assert_eq!(device, a.device);
            std::mem::replace(&mut a.ptr, ptr::null_mut()).cast()
        }).collect();
        let bytes = std::mem::take(&mut self.elements) * size_of::<f32>();
        self.idle.clear();
        retire(device, &mut pointers)?;
        Ok(bytes)
    }

    /// Reissue an idle arena buffer whose readers have retired. As in
    /// `checkout`, a miss with a quarantined fit may advance the epoch.
    fn arena_checkout(
        &mut self,
        len: usize,
        advance: impl FnOnce(&mut scratch_epoch::Epoch<ScratchFence>) -> Result<()>,
    ) -> Result<Option<Allocation>> {
        let mut index = self.arena.best_ready(len, self.epoch.completed());
        if index.is_none() && self.arena.quarantined_fit(len, self.epoch.completed()) {
            let completed = self.epoch.completed();
            advance(&mut self.epoch)?;
            if completed != self.epoch.completed() {
                index = self.arena.best_ready(len, self.epoch.completed());
            }
        }
        Ok(index.map(|i| self.arena.take(i)))
    }

    /// Last resort of the allocation recovery (no evictable expert slot is
    /// left): free the arena's idle buffers. Plain frees are deferred behind
    /// the same all-stream fence as any scratch free.
    pub(crate) fn release_arena_idle(&mut self) -> usize {
        let released = self.arena.release_idle();
        let bytes: usize = released.iter().map(|a| a.capacity * size_of::<f32>()).sum();
        if !self.arena2.enabled() {
            return bytes;
        }
        let chunks = self.arena2.release_idle();
        bytes + chunks.iter().map(|a| a.capacity * size_of::<f32>()).sum::<usize>()
    }

    pub(crate) fn trim_scratch_checked(&mut self) -> Result<usize> {
        self.trim_after_oom(|dev, pointers| checked(unsafe {
            ds_free_scratch_batch(dev, pointers.as_mut_ptr(), pointers.len())
        }))
    }

    fn checkout(
        &mut self,
        len: usize,
        advance: impl FnOnce(&mut scratch_epoch::Epoch<ScratchFence>) -> Result<()>,
    ) -> Result<Option<Allocation>> {
        let mut index = self.best_ready(len);
        if index.is_none() && self.epoch.has_retirements() && self.idle.iter().any(|a| {
            a.generation > self.epoch.completed() && self.fits(a.capacity, len)
        }) {
            let completed = self.epoch.completed();
            advance(&mut self.epoch)?;
            if completed != self.epoch.completed() {
                index = self.best_ready(len);
            }
        }
        Ok(index.map(|i| {
            let a = self.idle.swap_remove(i);
            self.elements -= a.capacity;
            a
        }))
    }

    fn best_ready(&self, len: usize) -> Option<usize> {
        self.idle.iter().enumerate()
            .filter(|(_, a)| a.generation <= self.epoch.completed() && self.fits(a.capacity, len))
            .min_by_key(|(_, a)| a.capacity)
            .map(|(i, _)| i)
    }
    fn fits(&self, allocation: usize, requested: usize) -> bool {
        allocation >= requested
            && (self.limit <= (64 << 20)
                || allocation <= requested.saturating_add((requested / 4).max(16384))
                || ((pool_classes() || pool_classes_decode()) && allocation == class_capacity(requested)))
    }
}
/// `WW_POOL_CLASSES` (default 1): transient buffers are allocated with a
/// size-class capacity (geometric steps of 2^(1/4), ≤ 19 % slack above 16k
/// elements) so decode steps with varying row counts reuse idle buffers
/// instead of pairing a cudaMalloc with a device-synchronising cudaFree per
/// layer (the round-22 C6 profile: ~2 of each per layer, 13 % of the window).
/// Default OFF: decode was flat, but fresh 196k prompts were 6 % slower with
/// classes on (20.63 -> 21.95 s, 2026-11-30): rounded-up prompt-sized buffers
/// keep the cache from reclaiming the pool slack.
pub(crate) fn pool_classes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_POOL_CLASSES").as_deref() == Ok("1"))
}
pub(crate) static FULL_DENSE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) fn decode_full_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_FULL_DENSE").as_deref() == Ok("1"))
}
pub(crate) fn decode_peer_move() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DECODE_PEER_MOVE").as_deref() == Ok("1"))
}
/// `WW_FREE_BATCH=1`: the idle-pool reclaim and trim retire their plain
/// buffers behind one all-stream fence per batch (`ds_free_batch`) instead of
/// one per buffer. Same buffers, same cudaFree count; ~15 fewer CUDA API
/// calls (event records/waits, event create/destroy) per freed buffer.
pub(crate) fn free_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FREE_BATCH").as_deref() == Ok("1"))
}
pub(crate) fn async_transients() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_ASYNC_TRANSIENTS").as_deref() == Ok("1"))
}
fn scratch_lifetime_fencing_enabled(async_alloc: bool, free_all_devices: bool) -> bool {
    async_alloc || free_all_devices
}
fn free_all_devices_tracking(value: &str) -> bool {
    value.starts_with('1')
}
fn scratch_lifetime_fencing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        scratch_lifetime_fencing_enabled(
            async_transients(),
            crate::env::var_os("WW_FREE_ALL_DEVICES")
                .is_some_and(|value| free_all_devices_tracking(&value.to_string_lossy())),
        )
    })
}
pub(crate) fn reserve_on_fail() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RESERVE_ON_FAIL").as_deref() == Ok("1"))
}
/// `WW_POOL_CLASSES=2`: size classes for decode allocations only (prompt
/// buffers keep exact sizes; classes everywhere cost fresh 196k prompts 6 %).
pub(crate) fn pool_classes_decode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_POOL_CLASSES").as_deref() == Ok("2"))
}
// Boot-only switches read on every layer or step, cached once (code-review-ops-2026-12-13 M14:
// a `crate::env::var` is a `getenv` under the process environment lock plus a `String`).

/// `WW_DEBUG_SYNC=1`: synchronize and check both GPUs after each stage (diagnostic).
pub(crate) fn debug_sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DEBUG_SYNC").as_deref() == Ok("1"))
}
/// `WW_ACT_TRACE=1`: print activation checksums (diagnostic).
pub(crate) fn act_trace_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_ACT_TRACE").as_deref() == Ok("1"))
}
/// `WW_Y_BF16=1`: the MoE output of a fused layer is stored as BF16.
pub(crate) fn y_bf16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_Y_BF16").as_deref() == Ok("1"))
}
/// `WW_H_BF16=1` as read by `move_activation_bf16` (`residual::h_bf16` adds the target-prefill test).
fn h_bf16_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_H_BF16").as_deref() == Ok("1"))
}
pub(crate) fn reclaim_min_elements() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        (crate::env::int_or("WW_RECLAIM_MIN_MIB", 0) as usize) << 18
    })
}
pub(crate) fn reclaim_large_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RECLAIM_LARGE_FIRST").as_deref() == Ok("1"))
}
/// `WW_POOL_EVICT=1`: a full pool evicts its largest idle allocations that are
/// bigger than the one being released, so the released one is kept. Without it,
/// a pool filled by prompt-sized leftovers (any fresh multi-chunk prompt) freed
/// and re-allocated every decode transient: varied decode C4 ~10 % slower after
/// one fresh 24k prompt (2026-11-30).
pub(crate) fn pool_evict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_POOL_EVICT").as_deref() == Ok("1"))
}
/// `WW_ALLOC_TRACE=1` (diagnostic, slow): histogram of the call sites that
/// miss the transient pool and allocate, logged every 20 s.
fn alloc_trace(elements: usize, tag: &str) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::env::var("WW_ALLOC_TRACE").as_deref() == Ok("1")) {
        return;
    }
    static SITES: Mutex<Option<(std::time::Instant, HashMap<String, (usize, usize)>)>> = Mutex::new(None);
    let bt = std::backtrace::Backtrace::force_capture().to_string();
    let mut frames = Vec::new();
    let mut take = false;
    for line in bt.lines() {
        let line = line.trim();
        if let Some((_, name)) = line.split_once(": ") {
            // the crate ident (white_whale since the rename's stage 3), so labels keep their short form
            const CRATE: &str = concat!(env!("CARGO_CRATE_NAME"), "::");
            if name.starts_with(CRATE) {
                let short = name.trim_start_matches(CRATE);
                let short = short.split("::h").next().unwrap_or(short);
                if short.contains("alloc_trace") || short.starts_with("runtime::Runtime::buffer") {
                    take = true;
                    continue;
                }
                if take {
                    frames.push(short.to_string());
                    if frames.len() == 3 {
                        break;
                    }
                }
            }
        }
    }
    let key = if tag.is_empty() { frames.join(" < ") } else { format!("[{tag}] {}", frames.join(" < ")) };
    let mut guard = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let (start, map) = guard.get_or_insert_with(|| (std::time::Instant::now(), HashMap::new()));
    let e = map.entry(key).or_insert((0, 0));
    e.0 += 1;
    e.1 = e.1.max(elements);
    if start.elapsed().as_secs() >= 20 {
        let mut v: Vec<_> = map.drain().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (k, (n, max)) in v.iter().take(15) {
            eprintln!("alloc trace: {n} allocs (max {max} elements) {k}");
        }
        *start = std::time::Instant::now();
    }
}

pub(crate) fn class_capacity(len: usize) -> usize {
    if len <= 16384 {
        return len;
    }
    // Smallest 2^(k/4) step at or above len, rounded to 256 elements.
    let mut cap = 16384usize;
    let mut k = 0u32;
    while cap < len {
        k += 1;
        cap = ((16384f64 * 2f64.powf(k as f64 / 4.)).ceil() as usize).div_ceil(256) * 256;
    }
    cap
}
fn buffer_fill() -> Option<c_int> {
    static FILL: std::sync::OnceLock<Option<c_int>> = std::sync::OnceLock::new();
    *FILL.get_or_init(|| match crate::env::var("WW_BUFFER_FILL").as_deref() {
        Ok("zero") => Some(0),
        Ok("nan") => Some(0xff),
        _ => None,
    })
}
/// Return the buffers parked by `Dev::drop` during a decode graph recording
/// to their pools or arenas (called after the recording ends).
pub(crate) fn release_capture_drops() {
    // Hoisted normaliser halves dropped during the recording: join them on
    // the (eager again) current stream before their buffers are reused.
    for (device, slot) in CAPTURE_JOINS.with(|j| std::mem::take(&mut *j.borrow_mut())) {
        let _ = unsafe { ds4_spec_verify_norm_join(device, slot) };
    }
    let parked = CAPTURE_DROPS.with(|d| std::mem::take(&mut *d.borrow_mut()));
    drop(parked);
}
thread_local! {
    /// Buffers dropped while a decode graph was being recorded.
    static CAPTURE_DROPS: std::cell::RefCell<Vec<Dev>> =
        const { std::cell::RefCell::new(Vec::new()) };
}
pub struct Dev {
    allocation: Option<Allocation>,
    pool: Arc<Mutex<Pool>>,
    len: usize,
    /// Owned by the pool's decode arena: returns there when dropped.
    arena: bool,
    /// A slice of the pool's v2 arena (`WW_DECODE_ARENA=2`): the allocation
    /// points into an arena chunk and is never freed on its own.
    slice: Option<decode_arena_v2::Slice>,
    /// A view into storage owned elsewhere (a decode-graph arena or fixed
    /// segment buffer): dropping it neither pools nor frees the memory.
    borrowed: bool,
}
/// Synchronous read of a device range without a `Runtime` (snapshots of state
/// kept on the device); restores the caller's current device.
pub(crate) fn read_dev(input: &Dev, start: usize, len: usize) -> Result<Vec<f32>> {
    ensure!(
        start.checked_add(len).is_some_and(|end| end <= input.len()),
        "invalid device read range"
    );
    let mut out = vec![0.; len];
    if len == 0 {
        return Ok(out);
    }
    crate::decode_graph::host_sync(crate::decode_graph::HostSync::DeviceRead)?;
    let mut current = 0;
    unsafe { cudaGetDevice(&mut current) };
    let copied =
        checked(unsafe { ds_copy_f32(input.device(), out.as_mut_ptr(), input.as_ptr().add(start), len, 1) });
    checked(unsafe { ds_set_device(current) })?;
    copied?;
    Ok(out)
}

impl Dev {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn as_ptr(&self) -> *const f32 {
        self.allocation.as_ref().unwrap().ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.allocation.as_ref().unwrap().ptr
    }
    pub(crate) fn device(&self) -> i32 {
        self.allocation.as_ref().unwrap().device
    }
    /// Release session storage at eviction, bypassing the transient buffer pool.
    pub(crate) fn release(mut self) {
        if self.borrowed {
            std::mem::forget(self.allocation.take());
            return;
        }
        if self.slice.is_some() {
            // Part of an arena chunk: it can only go back to the arena.
            return;
        }
        if self.arena {
            if let Some(a) = &self.allocation {
                self.pool.lock().unwrap_or_else(|e| e.into_inner()).arena.forget(a.capacity);
            }
        }
        drop(self.allocation.take());
    }
}
impl Drop for Dev {
    fn drop(&mut self) {
        let Some(mut a) = self.allocation.take() else {
            return;
        };
        if self.borrowed {
            std::mem::forget(a);
            return;
        }
        // While a decode graph is recorded nothing may reach the allocator
        // (a full pool frees, and frees take the non-reentrant lifetime
        // mutex): park the buffer and return it after the recording.
        if crate::decode_graph::capturing() {
            let parked = Dev {
                allocation: Some(a),
                pool: self.pool.clone(),
                len: self.len,
                arena: self.arena,
                slice: self.slice.take(),
                borrowed: false,
            };
            CAPTURE_DROPS.with(|d| d.borrow_mut().push(parked));
            return;
        }
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slice) = self.slice.take() {
            if pool.arena2.poisoning() {
                poison_return(&mut pool.arena2, &slice, &a, self.len);
            }
            // No fence: every use was enqueued on the owner's legacy stream
            // before this drop (see `decode_arena_v2`).
            pool.arena2.give_back(slice);
            std::mem::forget(a);
            return;
        }
        if self.arena {
            // Always quarantined behind the reader epoch, whatever
            // `WW_FREE_ALL_DEVICES` says (see `decode_arena`).
            let generation = pool.epoch.retire();
            pool.arena.give_back(a, generation);
            return;
        }
        if (pool_classes() || pool_evict()) && a.capacity <= pool.limit {
            // A full pool keeps the most recent working set: drop the largest
            // idle allocations (prompt-sized leftovers) until this one fits,
            // instead of freeing every decode transient on every layer.
            let mut victims = Vec::new();
            while a.capacity > pool.limit - pool.elements {
                let Some((i, _)) = pool
                    .idle
                    .iter()
                    .enumerate()
                    .filter(|(_, x)| pool_classes() || x.capacity > a.capacity)
                    .max_by_key(|(_, x)| x.capacity)
                else {
                    break;
                };
                let victim = pool.idle.swap_remove(i);
                pool.elements -= victim.capacity;
                if async_transients() {
                    victims.push(victim);
                }
            }
            release_cached(&mut victims);
        }
        if a.capacity <= pool.limit - pool.elements {
            pool.elements += a.capacity;
            if scratch_lifetime_fencing() {
                a.generation = pool.epoch.retire();
            }
            pool.idle.push(a);
        }
    }
}
/// `WW_DECODE_ARENA_POISON=1` at a slice's return: copy its tail (canary
/// bytes) to the pinned check slot, then NaN-fill the request bytes, both on
/// the owner's legacy stream, so a late reader of the old contents sees NaN
/// and an overrun shows at the next step start. Restores the current device.
fn poison_return(arena: &mut decode_arena_v2::Arena, slice: &decode_arena_v2::Slice, a: &Allocation, len: usize) {
    let mut current = 0;
    unsafe { cudaGetDevice(&mut current) };
    let (used, bytes) = decode_arena_v2::Arena::tail(slice, len);
    let base = a.ptr.cast::<u8>();
    let mut status = 0;
    if let Some(host) = arena.poison_slot(slice, len) {
        status = unsafe { ds_arena_snapshot_async(a.device, host.cast(), base.add(used).cast(), bytes) };
    }
    if status == 0 {
        status = unsafe { ds_fill_bytes(a.device, base.cast(), used, decode_arena_v2::POISON.into()) };
    }
    unsafe { ds_set_device(current) };
    if status != 0 {
        eprintln!("decode arena v2 poison: device={} return not poisoned (CUDA status {status})", a.device);
    }
}
fn scratch_pools(
    devices: [i32; 2],
    limit: usize,
    arena: Option<decode_arena::Config>,
    arena2: Option<decode_arena_v2::Config>,
) -> HashMap<i32, Arc<Mutex<Pool>>> {
    let arena = arena.unwrap_or(decode_arena::Config { limit: 0, idle_steps: 0 });
    let arena2 = arena2.unwrap_or(decode_arena_v2::Config { limit: 0, max_slice: 0 });
    devices
        .into_iter()
        .map(|d| {
            (
                d,
                Arc::new(Mutex::new(Pool {
                    limit,
                    arena: decode_arena::DecodeArena::new(d, arena),
                    arena2: decode_arena_v2::Arena::new(d, arena2),
                    ..Pool::default()
                })),
            )
        })
        .collect()
}
struct Matrix {
    peer: Option<parallel_dense::PeerWeight>,
    /// `WW_DECODE_FULL_DENSE=1`: an owner-side copy of all rows of a
    /// tensor-parallel weight, used by decode so a projection needs no
    /// cross-GPU handoff.
    full: *mut c_void,
    device: i32,
    ptr: *mut c_void,
    rows: usize,
    cols: usize,
    mode: c_int,
    round_output: bool,
}
impl Drop for Matrix {
    fn drop(&mut self) {
        if !self.full.is_null() {
            unsafe { ds_free(self.device, self.full) }
        }
        unsafe { ds_free(self.device, self.ptr) }
    }
}
pub struct Runtime {
    pub weights: Arc<Weights>,
    pub device: i32,
    pub moe_cache: MoeCache,
    pub(crate) attention_scratch: crate::attention::Workspace,
    /// `WW_PREFILL_COPY_HIDE=1`: the peer's persistent copy of the owner's
    /// index picks (head-parallel prompt attention, `crate::copy_hide`).
    pub(crate) peer_picks: crate::copy_hide::PeerPicks,
    pub verification: bool,
    pub(crate) target_prefill: bool,
    /// One-shot (`WW_Y_BF16`): the next MoE forward returns its output as
    /// BF16 (half-length `Dev`) for the fused residual expand that consumes it.
    pub(crate) moe_y_b16: bool,
    pub(crate) tp_index: bool,
    peer_prefill_boundary: bool,
    /// `WW_HOME=<0|1>`: every layer runs on this device (the session home);
    /// unset = the layer-staged policy (layers 0–19 on the first device,
    /// 20–39 on the second).
    home: Option<i32>,
    /// The current session's home (set by the model before any per-session
    /// GPU work); overrides the layer-staged policy when set.
    session_home: Option<i32>,
    pub(crate) gpu_pair_pool: bool,
    /// Set while a tensor-parallel decode attention layer runs: the
    /// head-parallel helpers then accept decode-sized verification batches.
    pub(crate) decode_tp_active: bool,
    prefill_tiles: i32,
    verification_tiles: i32,
    /// `WW_VERIFY_MX_TILES_UPTO`: verification projections of at most this
    /// many rows use one token tile per block (0 = off). See
    /// [`verification_mx_tiles`].
    verification_single_upto: usize,
    head_row_tiles: bool,
    /// `WW_HEAD_TOKEN_TILES` (unset: today's head tiling). See
    /// [`head_token_tiles`].
    head_token_tiles: Option<i32>,
    /// `WW_DENSE_GROUPED=1`: see [`Runtime::linear_dev_grouped`].
    dense_grouped: bool,
    packed: bool,
    parallel: Option<parallel_dense::ParallelDense>,
    pub(crate) devices: [i32; 2],
    pools: HashMap<i32, Arc<Mutex<Pool>>>,
    scratch_margin: usize,
    scratch_trace: bool,
    scratch_preflight: bool,
    /// `WW_DECODE_ARENA=1` (and not disabled by async transients).
    arena_enabled: bool,
    /// Set by the model while the decode part of a scheduler step runs.
    arena_scope: bool,
    /// Set around allocations that must stay pooled (peer-written
    /// destinations, other-device buffers, cached vectors).
    arena_bypass: bool,
    /// `WW_DECODE_ARENA=2` (not refused at open).
    arena2_enabled: bool,
    /// v2 serves this decode step (in scope, one home).
    arena2_step: bool,
    /// Set by the model: the coming decode step has sessions on two homes.
    arena2_two_homes: bool,
    /// Set around allocations that outlive the step: v2 only, v1 and the
    /// default path ignore it.
    arena2_bypass: bool,
    /// Site class of the allocations being issued (v2 sizing counters).
    arena2_class: decode_arena_v2::Class,
    /// `WW_DECODE_ARENA_POISON=1`: canary-fill slice tails at hand-out.
    arena2_poison: bool,
    vectors: HashMap<String, Dev>,
    matrices: HashMap<String, Matrix>,
    // Head-parallel prefill: upper output rows of grouped matrices on the peer.
    upper_rows: HashMap<String, parallel_dense::PeerWeight>,
    /// Decode tensor parallelism: the lower half of a grouped matrix's rows as
    /// a standalone matrix on the owner (pointer kept for the process).
    lower_rows: HashMap<String, usize>,
    contexts: HashMap<i32, *mut c_void>,
    /// `WW_HC_SIDE_STREAM=1`: a second dense context per device for the
    /// hyper-connection projection on the side stream (its split-sum scratch
    /// must not be shared with legacy-stream projections running meanwhile).
    hc_contexts: HashMap<i32, *mut c_void>,
    /// `WW_DECODE_GRAPH=1`: arena cursor of the segment being recorded or
    /// warmed (see `decode_graph`).
    pub(crate) graph_cursor: Option<crate::decode_graph::Cursor>,
    pub(crate) decode_graphs: crate::decode_graph::DecodeGraphs,
    /// `WW_SPLIT_ARGMAX`: persistent candidate buffers and events per owner
    /// device (created at the first split selection on that owner).
    split_select: HashMap<i32, SplitSelect>,
    /// `WW_PROMPT_LANES=2`: the second prompt lane's resources (`lanes`).
    lanes: Option<Box<lanes::Lanes>>,
}
// All CUDA handles and mutable caches belong to the single locked inference worker.
// Native entry points bind the current OS thread to the requested CUDA device.
unsafe impl Send for Runtime {}
impl Runtime {
    pub fn open(path: &Path, devices: [i32; 2]) -> Result<Self> {
        ensure!(
            devices[0] != devices[1],
            "two distinct CUDA devices required"
        );
        // `WW_MEMINFO_CACHE`: decide (and arm the native allocation count)
        // before the first device allocation.
        crate::moe::init_meminfo();
        ensure!(
            !crate::attention::flash_prefill() || cfg!(feature = "flashinfer-prefill"),
            "WW_FLASHINFER_PREFILL requires the flashinfer-prefill build feature"
        );
        crate::moe::recipe_prefill_enabled()?;
        crate::moe::tp2_prefill_enabled()?;
        if let Some(line) = split_argmax::configured()? {
            eprintln!("{line}");
        }
        // `WW_PDL`: validated (and refused with captured graphs) before any launch.
        if let Some(line) = crate::pdl::configured()? {
            eprintln!("{line}");
        }
        // `WW_DECODE_FUSE`: validated before any launch.
        if let Some(line) = crate::decode_fuse::configured()? {
            eprintln!("{line}");
        }
        let scratch_margin = scratch_recovery_margin(crate::env::var("WW_SCRATCH_RECOVERY_MARGIN_MIB"))?;
        let scratch_trace = crate::moe::switch("WW_SCRATCH_RECOVERY_TRACE", false)?;
        let scratch_preflight = crate::moe::switch("WW_SCRATCH_PREFLIGHT", false)?;
        let mut weights = Weights::open(path)?;
        match crate::env::var("WW_DRAFTER").as_deref() {
            Ok("code") => weights.overlay_mtp(&path.join("drafter-code-k7"))?,
            Ok("released" | "none") | Err(_) => (),
            Ok(name) => anyhow::bail!("unknown WW_DRAFTER {name}"),
        }
        weights.lock_engram()?;
        // `WW_STABLE_DOT_WS_R` / `_TB`: process-wide weight-stationary tile
        // sizes (native/dense.cu reads them at every launch).
        let (ws_r, ws_tb) =
            stable_dot_ws_tiles(crate::env::var("WW_STABLE_DOT_WS_R"), crate::env::var("WW_STABLE_DOT_WS_TB"))?;
        checked(unsafe { ds_stable_dot_ws_set_tiles(ws_r, ws_tb) })?;
        let _ = BOOT_WS_TILES.set((ws_r, ws_tb));
        let configured_tiles = |name: &str| -> Result<i32> {
            let parsed = match crate::env::var(name) {
                Ok(v) => configured_tiles_value(Some(&v)).ok(),
                Err(std::env::VarError::NotPresent) => configured_tiles_value(None).ok(),
                Err(_) => None,
            };
            parsed.ok_or_else(|| anyhow::anyhow!("{name} must be 1, 2 or 4"))
        };
        let tp_index = match crate::env::var("WW_TP2_INDEX").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            _ => anyhow::bail!("WW_TP2_INDEX must be 0 or 1"),
        };
        let limit = transient_pool_limit(crate::env::var("WW_TRANSIENT_POOL_MIB"))?;
        let requested = decode_arena::config(
            crate::env::var("WW_DECODE_ARENA"),
            crate::env::var("WW_DECODE_ARENA_MIB"),
            crate::env::var("WW_DECODE_ARENA_IDLE_STEPS"),
        )?;
        let (arena, refused) = decode_arena::effective(requested, async_transients(), scratch_lifetime_fencing());
        if let Some(reason) = refused {
            eprintln!("decode arena: WW_DECODE_ARENA=1 refused, running without the arena: {reason}");
        }
        if let Some(c) = arena {
            eprintln!("decode arena: on, limit_bytes={} per device, idle_steps={}", c.limit * size_of::<f32>(), c.idle_steps);
        }
        decode_arena::publish_enabled(arena.is_some());
        let requested2 = decode_arena_v2::config(
            crate::env::var("WW_DECODE_ARENA"),
            crate::env::var("WW_DECODE_ARENA_MIB"),
            crate::env::var("WW_DECODE_ARENA_MAX_SLICE_MIB"),
        )?;
        let (arena2, refused2) = decode_arena_v2::effective(requested2, |flag| crate::env::var(flag).ok());
        if let Some(reason) = refused2 {
            eprintln!("decode arena v2: WW_DECODE_ARENA=2 refused, running without the arena: {reason}");
        }
        if let Some(c) = arena2 {
            eprintln!("decode arena v2: on, limit_bytes={} per device, max_slice_bytes={}", c.limit, c.max_slice);
        }
        decode_arena_v2::publish_enabled(arena2.is_some());
        crate::moe::log_decode_moe_path();
        let pools = scratch_pools(devices, limit, arena, arena2);
        let arena2_poison =
            arena2.is_some() && decode_arena_v2::poison_requested(crate::env::var("WW_DECODE_ARENA_POISON"))?;
        if arena2_poison {
            for (&device, pool) in &pools {
                let mut host = ptr::null_mut();
                let bytes = decode_arena_v2::POISON_SLOTS * decode_arena_v2::POISON_SLOT;
                checked(unsafe { ds_trace_cuda_host_alloc(&mut host, bytes, 0, c"arena-v2-poison".as_ptr()) })?;
                pool.lock().unwrap_or_else(|e| e.into_inner()).arena2.set_poison_host(host.cast());
                eprintln!("decode arena v2: poison on, device={device}: returns NaN-filled, tail canaries checked every step");
            }
        }
        let mut moe_cache = MoeCache::default();
        moe_cache.execution_devices = devices.to_vec();
        if limit > (64 << 20) || tp_index {
            for (&dev, pool) in &pools {
                moe_cache.reclaimable.insert(dev, Arc::downgrade(pool));
            }
        }
        let mut rt = Self {
            tp_index,
            weights: Arc::new(weights),
            device: devices[0],
            devices,
            moe_cache,
            attention_scratch: Default::default(),
            peer_picks: Default::default(),
            verification: false,
            target_prefill: false,
            moe_y_b16: false,
            home: match crate::env::var("WW_HOME").as_deref() {
                Ok("0") => Some(devices[0]),
                Ok("1") => Some(devices[1]),
                Ok("") | Err(std::env::VarError::NotPresent) => None,
                _ => anyhow::bail!("WW_HOME must be 0 or 1"),
            },
            session_home: None,
            peer_prefill_boundary: match crate::env::var("WW_TP2_PEER_BOUNDARY").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("WW_TP2_PEER_BOUNDARY must be 0 or 1"),
            },
            gpu_pair_pool: crate::attention::prefill_gpu_pool_pairs(),
            decode_tp_active: false,
            prefill_tiles: configured_tiles("WW_PREFILL_MX_TILES")?,
            verification_tiles: configured_tiles("WW_VERIFY_MX_TILES")?,
            verification_single_upto: {
                let upto = verification_single_upto(crate::env::var("WW_VERIFY_MX_TILES_UPTO"))?;
                if let Some(w) = verification_single_upto_warning(upto) {
                    eprintln!("{w}");
                }
                upto
            },
            head_row_tiles: match crate::env::var("WW_HEAD_ROW_TILES").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => anyhow::bail!("WW_HEAD_ROW_TILES must be 0 or 1"),
            },
            head_token_tiles: head_token_tiles(crate::env::var("WW_HEAD_TOKEN_TILES"))?,
            dense_grouped: dense_grouped(crate::env::var("WW_DENSE_GROUPED"))?,
            packed: packed_dense(),
            parallel: None,
            pools,
            scratch_margin,
            scratch_trace,
            scratch_preflight,
            arena_enabled: arena.is_some(),
            arena_scope: false,
            arena_bypass: false,
            arena2_enabled: arena2.is_some(),
            arena2_step: false,
            arena2_two_homes: false,
            arena2_bypass: false,
            arena2_class: decode_arena_v2::Class::Other,
            arena2_poison,
            vectors: HashMap::new(),
            matrices: HashMap::new(),
            upper_rows: HashMap::new(),
            lower_rows: HashMap::new(),
            contexts: HashMap::new(),
            hc_contexts: HashMap::new(),
            graph_cursor: None,
            decode_graphs: Default::default(),
            split_select: HashMap::new(),
            lanes: None,
        };
        if let Ok(path) = crate::env::var("WW_COLD_PLAN") {
            if !path.is_empty() {
                crate::moe::load_cold_plan(&rt.weights, &path)?;
                crate::moe::load_hot_set(&mut rt)?;
                crate::moe::init_cpu_experts()?;
            }
        }
        crate::boot_progress::begin(crate::boot_progress::Step::Runtime, 0);
        // `WW_CUBLAS_WORKSPACE_MIB`: before the first cublasCreate.
        dense_contexts::configure_cublas_pool()?;
        let workspace = dense_contexts::workspace()?;
        for dev in devices {
            let ctx = create_dense_context(dev, dense_contexts::Role::Legacy, workspace)?;
            rt.contexts.insert(dev, ctx);
        }
        // `WW_HC_SIDE_STREAM=1`: the side contexts now, before the warm-up
        // and before any meminfo anchor (docs/notes/eager-side-contexts-2026-12-07.md).
        // A graph boot creates them too: a runtime `WW_DECODE_GRAPH=0` runs its
        // steps eagerly, side stream included (`decode_graph::active_mode`).
        rt.create_hc_contexts(
            crate::model::residual::hc_side_stream()?,
            crate::model::residual::fuse_residual(),
            0,
            workspace,
        )?;
        if tp_dense() {
            rt.parallel = Some(parallel_dense::ParallelDense::new(devices)?);
        }
        // `WW_HOP_FUSION` (R4-9): landings, flags and the boot canary, once,
        // before any decode (warm-up included). Off: nothing happens.
        crate::hop::init(devices, rt.parallel.is_some())?;
        // `WW_DECODE_FUSE` (runtime-switchable, so always): the entry sites'
        // counters and the fused kernels loaded on both devices, before any
        // decode step (warm-up included).
        crate::decode_fuse::init(devices)?;
        // `WW_RESIDENT_DISPATCH` (runtime-switchable, so always with a cold
        // plan): the cold-copy tables, report rings and kernels, before any
        // decode step. A failure only leaves the path unprepared.
        crate::moe::resident_dispatch_init(&mut rt)?;
        // `WW_UPLOAD_STREAM` (docs/notes/upload-stream-2026-12-07.md): the copy
        // stream and the per-device upload ring, once. Off: nothing happens.
        crate::upload_stream::init(devices)?;
        Ok(rt)
    }
    pub(crate) fn index_pool(&self, device: i32) -> Arc<Mutex<Pool>> {
        self.pools[&device].clone()
    }
    /// `WW_DEBUG_SYNC=1`: synchronize both inference GPUs and report the
    /// first asynchronous fault against `stage`. Diagnostic only; very slow.
    /// Unconditional variant of `debug_sync` for targeted diagnostics.
    pub(crate) fn debug_sync_force(&self, stage: &str) -> Result<()> {
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
        }
        for dev in self.devices {
            checked(unsafe { ds_set_device(dev) })?;
            let code = unsafe { cudaDeviceSynchronize() };
            if code != 0 {
                eprintln!("debug-sync fault after {stage} on device {dev}: CUDA error {code}");
                unsafe { cudaGetLastError() };
                anyhow::bail!("CUDA error {code} after {stage} on device {dev}");
            }
        }
        checked(unsafe { ds_set_device(self.device) })?;
        Ok(())
    }

    /// [`Self::trace_act`] with the label built only when the trace is on (per-layer call sites).
    pub(crate) fn trace_act_with(&self, label: impl FnOnce() -> String, t: &Dev) -> Result<()> {
        if !act_trace_on() {
            return Ok(());
        }
        self.trace_act(&label(), t)
    }

    /// [`Self::debug_sync`] with the stage text built only when the check is on.
    pub(crate) fn debug_sync_with(&self, stage: impl FnOnce() -> String) -> Result<()> {
        if !debug_sync_on() {
            return Ok(());
        }
        self.debug_sync(&stage())
    }

    /// `WW_ACT_TRACE=1` (diagnostic): print a checksum of a device tensor.
    pub(crate) fn trace_act(&self, label: &str, t: &Dev) -> Result<()> {
        if !act_trace_on() {
            return Ok(());
        }
        let host = self.to_host(t)?;
        let (mut sum, mut abs, mut hash) = (0f64, 0f64, 0xcbf29ce484222325u64);
        for &v in &host {
            sum += v as f64;
            abs += (v as f64).abs();
            hash = (hash ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
        }
        eprintln!(
            "act-trace {label}: n={} sum={sum:.6e} abs={abs:.6e} hash={hash:016x}",
            host.len()
        );
        Ok(())
    }

    pub(crate) fn debug_sync(&self, stage: &str) -> Result<()> {
        if !debug_sync_on() {
            return Ok(());
        }
        unsafe extern "C" {
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
        }
        for dev in self.devices {
            checked(unsafe { ds_set_device(dev) })?;
            let code = unsafe { cudaDeviceSynchronize() };
            if code != 0 {
                eprintln!("debug-sync fault after {stage} on device {dev}: CUDA error {code}");
                unsafe { cudaGetLastError() };
                anyhow::bail!("CUDA error {code} after {stage} on device {dev}");
            }
        }
        if !stage.contains("layer") {
            eprintln!("debug-sync ok: {stage}");
        }
        checked(unsafe { ds_set_device(self.device) })
    }
    /// Dense weights are cached per device (`name@device`), so a layer's
    /// matrices can live on both GPUs when a session's home asks for them.
    fn mkey(&self, name: &str) -> String {
        format!("{name}@{}", self.device)
    }
    /// The dense weight `name` is uploaded on this device (`linear_dev` will not upload it).
    pub(crate) fn has_matrix(&self, name: &str) -> bool {
        self.matrices.contains_key(&self.mkey(name))
    }
    /// `WW_HOP_FUSION_TP_INPUT=direct` (R4-9 §10.13): the peer's TP-input
    /// landing when the next `linear_dev(name, x, batch, 1)` on this device
    /// takes the fused TP path: the weight is uploaded, tensor-parallel, not
    /// served from a full decode copy, in the fused shape class, and the row
    /// bound / capture / disabled rules allow it (`hop::tp_input_target`).
    /// Null otherwise (also before the weight's first upload); the producer
    /// then stores nothing and the fused call pushes. A store for a call that
    /// later does not fuse is harmless (§10.13.3).
    pub(crate) fn tp_input_target(&self, name: &str, batch: usize) -> *mut f32 {
        if !crate::hop::tp_input_direct() || self.target_prefill || self.parallel.is_none() {
            return ptr::null_mut();
        }
        let Some(w) = self.matrices.get(&self.mkey(name)) else {
            return ptr::null_mut();
        };
        let Some(peer) = w.peer.as_ref() else {
            return ptr::null_mut();
        };
        if !w.full.is_null() || w.device != self.device || !parallel_dense::fused_class(w.rows, w.cols, w.mode) {
            return ptr::null_mut();
        }
        crate::hop::tp_input_target(peer.device(), batch, w.cols)
    }
    /// Whether tensor-parallel dense projections are set up (decode graphs
    /// with such projections record and replay across both devices).
    pub(crate) fn tensor_parallel(&self) -> bool {
        self.parallel.is_some()
    }
    /// See `parallel_dense::staging_epoch`.
    pub(crate) fn tp_staging_epoch() -> u64 {
        parallel_dense::staging_epoch()
    }
    pub fn peer_device(&self) -> i32 {
        self.devices[usize::from(self.device == self.devices[0])]
    }
    pub fn layer(&mut self, layer: usize) -> Result<()> {
        self.device = self
            .session_home
            .or(self.home)
            .unwrap_or(self.stage_owner(layer));
        checked(unsafe { ds_set_device(self.device) })
    }
    /// Bind the following per-session work to the session's home device.
    /// With a home the current device moves there at once (sampling, drafts
    /// and snapshots run before any `layer()` call); `None` only clears it.
    pub(crate) fn set_home(&mut self, home: Option<i32>) {
        self.session_home = home;
        if let Some(device) = home {
            self.device = device;
            // A valid device index cannot fail to bind; `layer()` rechecks.
            unsafe { ds_set_device(device) };
        }
    }
    /// `WW_HOME_TRACE=1`: log home bindings and window placements (diagnostic).
    pub(crate) fn home_trace() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::env::var("WW_HOME_TRACE").as_deref() == Ok("1"))
    }
    /// `WW_HOMES=2`: sessions alternate between the two GPUs as their home
    /// (attention state and owner-only work for all 40 layers); 1 = the
    /// layer-staged policy for everyone.
    pub(crate) fn homes() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| match crate::env::var("WW_HOMES").as_deref() {
            Ok("2") => 2,
            _ => 1,
        })
    }
    /// Home device for the `index`-th admitted session, or `None` under the
    /// layer-staged policy.
    pub(crate) fn home_for(&self, index: usize) -> Option<i32> {
        (Self::homes() == 2).then(|| self.devices[index % 2])
    }
    /// The device that holds the layer's owner share of the pinned hot set
    /// (even experts): the first device for layers 0–19, the second for 20–39.
    pub(crate) fn stage_owner(&self, layer: usize) -> i32 {
        self.devices[usize::from(layer >= 20)]
    }
    /// True when the current device runs a layer whose pinned owner share
    /// lives on the other device (a session home on the other stage): the
    /// primary then takes the odd experts and the peer the even ones.
    pub(crate) fn swapped_roles(&self, layer: usize) -> bool {
        self.device != self.stage_owner(layer)
    }
    /// `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): free the grow-only buffers a
    /// prompt sized (see `prompt_release`) that hold more than `floor` bytes.
    /// Call only between scheduler steps with no prompt chunk in flight: no
    /// open MoE peer link, no TP projection and no prompt group is enqueued by
    /// this thread past this point, and every free is fenced against (or
    /// preceded by a drain of) the readers the buffer's own growth fences.
    pub(crate) fn release_prompt_buffers(&mut self, floor: usize) -> Result<prompt_release::Released> {
        let mut released = prompt_release::Released {
            tp_staging: self.parallel.as_mut().map_or(0, |p| p.release_above(floor)),
            ..Default::default()
        };
        let mut devices: Vec<_> = self.contexts.keys().copied().collect();
        devices.sort_unstable();
        for device in devices {
            released.dense += unsafe { ds_dense_release_prompt(self.contexts[&device], floor) };
        }
        // `WW_PREFILL_COPY_HIDE`: no prompt chunk is in flight here.
        self.peer_picks.release();
        let moe = self.moe_cache.release_prompt_buffers(floor);
        checked(unsafe { ds_set_device(self.device) })?;
        let moe = moe?;
        released.rank_io = moe.rank_io;
        released.kernel_scratch = moe.kernel_scratch;
        released.cold_scratch = moe.cold_scratch;
        released.peer_link = moe.peer_link;
        // `WW_PROMPT_LANES=2`: the second lane's buffers of the same classes
        // (no-op without lanes).
        released.lane_b = self.release_lane_b(floor)?;
        Ok(released)
    }
    /// `WW_PROMPT_BUFFER_RELEASE=1`: issue the deferred plain frees whose
    /// all-stream fences have completed (non-blocking) on every device.
    /// `true` once no deferred free is left on any device.
    pub(crate) fn collect_released_frees(&self) -> bool {
        let mut devices: Vec<_> = self.contexts.keys().copied().collect();
        devices.sort_unstable();
        let mut pending = 0;
        for device in devices {
            dev_free_collect(device);
            #[cfg(test)]
            if fake_cuda::on() {
                continue;
            }
            pending += unsafe { ds_free_deferred_pending(device) };
        }
        pending == 0
    }
    /// Return every pool's idle transient buffers to the device, so the expert
    /// cache can use that memory again (a prompt grows the pools by evicting
    /// expert slots; decode then ran ~10 % slower with the memory held idle).
    pub(crate) fn trim_pools(&mut self) -> usize {
        let mut freed = 0;
        for pool in self.pools.values() {
            freed += pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
        }
        freed
    }
    fn trace_plain_scratch(&self, len: usize, bytes: usize, attempt: ScratchAttempt, phase: &str, status: &str) {
        let device = self.device;
        let physical_free = sample_physical_free(device)
            .map_or_else(|| "unknown".into(), |free| free.to_string());
        let (idle_buffers, idle_bytes) = {
            let pool = self.pools[&device].lock().unwrap_or_else(|e| e.into_inner());
            (pool.idle.len(), pool.elements * size_of::<f32>())
        };
        let (resident_slots, resident_bytes, evictable_slots, evictable_bytes) =
            self.moe_cache.scratch_expert_usage(device);
        let margin_bytes = scratch_margin_now(self.scratch_margin, crate::moe::transient_floor::bytes());
        let requested_bytes = len * size_of::<f32>();
        eprintln!("scratch-trace device={device} requested_bytes={requested_bytes} buffer_bytes={bytes} margin_bytes={margin_bytes} attempt={attempt:?} phase={phase} status={status} physical_free={physical_free} idle_scratch_buffers={idle_buffers} idle_scratch_bytes={idle_bytes} resident_slots={resident_slots} resident_expert_bytes={resident_bytes} evictable_slots={evictable_slots} evictable_expert_bytes={evictable_bytes}");
    }

    fn new_plain_scratch(&mut self, len: usize, capacity: usize, bytes: usize, raw: &mut *mut f32, optimistic: bool, preflight: bool) -> Result<()> {
        // Resident expert slots before the first recovery (only on that path).
        let mut resident = None;
        let margin = scratch_margin_now(self.scratch_margin, crate::moe::transient_floor::bytes());
        let result = allocate_plain_scratch(optimistic && !preflight, |attempt| {
            if attempt != ScratchAttempt::Initial && resident.is_none() {
                resident = Some(self.moe_cache.resident_slots(self.device));
            }
            let trace = self.scratch_trace && (attempt != ScratchAttempt::Initial || bytes >= LARGE_SCRATCH_BYTES);
            if preflight {
                let target = scratch_recovery_target(bytes, margin)?;
                self.moe_cache.preflight_plain_scratch(self.device, &self.pools[&self.device],
                    bytes, target, attempt, self.scratch_trace)?;
            }
            if !preflight && attempt != ScratchAttempt::Initial {
                if trace {
                    self.trace_plain_scratch(len, bytes, attempt, "before-recovery", "oom");
                }
                let target = scratch_recovery_target(bytes, margin)?;
                let recovered = match attempt {
                    ScratchAttempt::Reservation => self.moe_cache.reserve_plain_scratch(self.device, bytes, target),
                    ScratchAttempt::Physical => self.moe_cache.recover_plain_scratch(self.device, target),
                    ScratchAttempt::Initial => unreachable!(),
                };
                if trace {
                    let status = if recovered.is_ok() { "ok" } else { "failed" };
                    self.trace_plain_scratch(len, bytes, attempt, "after-recovery", status);
                }
                recovered?;
            } else if trace {
                self.trace_plain_scratch(len, bytes, attempt, "before-allocation", "pending");
            }
            let status = dev_alloc_f32(self.device, raw, capacity);
            if trace || (self.scratch_trace && status == 2) {
                self.trace_plain_scratch(len, bytes, attempt, "after-allocation", &status.to_string());
            }
            Ok(status)
        });
        if let Some(resident) = resident {
            let evicted = resident.saturating_sub(self.moe_cache.resident_slots(self.device));
            crate::scratch_recovery::note("pooled-scratch", self.device, bytes, evicted, result.is_ok());
        }
        result
    }

    /// Enter or leave the decode part of a scheduler step (drafting and the
    /// target verification pass). With `WW_DECODE_ARENA=1` the transients
    /// allocated meanwhile come from the device's decode arena.
    pub(crate) fn set_decode_arena_scope(&mut self, on: bool) {
        if self.arena2_enabled {
            self.set_decode_arena_v2_step(on);
        }
        self.arena_scope = on && self.arena_enabled;
        // The decode expert-fill counter runs in both A/B arms.
        decode_arena::set_scope(on);
        if self.arena_scope {
            // One step on the arena clock; buffers idle past
            // `WW_DECODE_ARENA_IDLE_STEPS` are freed (fenced `ds_free`).
            for (&device, pool) in &self.pools {
                let aged = pool.lock().unwrap_or_else(|e| e.into_inner()).arena.tick();
                if !aged.is_empty() {
                    drop(aged);
                    dev_free_collect(device);
                }
            }
        }
    }

    /// Before `set_decode_arena_scope(true)`: whether the coming decode step
    /// has sessions on two homes. v2 then sits the step out (counted): its
    /// main-stream proof covers one issuing thread per device and lanes that
    /// do not read each other's buffers, which two-home steps do not promise.
    pub(crate) fn set_decode_arena_two_homes(&mut self, two_homes: bool) {
        self.arena2_two_homes = two_homes;
    }

    /// `WW_DECODE_ARENA=2` step boundary. Entering the scope is the reset
    /// point: the calling thread becomes the owner of every device's arena for
    /// the step and chunks without live slices go back to empty. No fence is
    /// needed: every slice returned so far had all its uses enqueued on its
    /// device's legacy stream, so the next step's work on that stream is
    /// ordered after them.
    fn set_decode_arena_v2_step(&mut self, on: bool) {
        let serve = on && !self.arena2_two_homes;
        if on && !serve {
            decode_arena_v2::disabled_step();
        }
        if serve {
            // Pointer-keyed: never let a prompt-time prelaunch match a slice.
            self.moe_cache.clear_prelaunched();
        }
        let thread = std::thread::current().id();
        for (&device, pool) in &self.pools {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            if on && p.arena2.poison_pending() {
                // Lifetime check: every tail copied at a return must still be
                // the canary. Fail loudly: abort the process.
                crate::decode_graph::note_host_sync(crate::decode_graph::HostSync::ArenaSync);
                let synced = unsafe { ds_arena_sync(device) };
                unsafe { ds_set_device(self.device) };
                if synced != 0 {
                    eprintln!("decode arena v2 POISON CHECK FAILED: device={device} stream sync status {synced}");
                    std::process::abort();
                }
                if let Err(overrun) = p.arena2.check_poison() {
                    eprintln!("decode arena v2 POISON CHECK FAILED: {overrun}");
                    std::process::abort();
                }
            }
            if serve {
                let begin = p.arena2.begin_step(thread);
                if !begin.freed.is_empty() {
                    // Consolidated chunks: freed behind ds_free's fence.
                    drop(begin.freed);
                    drop(p);
                    dev_free_collect(device);
                }
            } else {
                p.arena2.end_step();
            }
        }
        self.arena2_step = serve;
    }

    /// A transient that outlives the decode step that allocated it (drafter
    /// state, pending compressor rows, captured features): with
    /// `WW_DECODE_ARENA=2` it takes the pooled path. v1 and the default path
    /// treat it as `buffer`.
    pub(crate) fn step_outliving_buffer(&mut self, len: usize) -> Result<Dev> {
        let saved = std::mem::replace(&mut self.arena2_bypass, true);
        let result = self.buffer(len);
        self.arena2_bypass = saved;
        result
    }

    /// `f`'s allocations outlive the decode step (see `step_outliving_buffer`).
    pub(crate) fn step_outliving<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = std::mem::replace(&mut self.arena2_bypass, true);
        let result = f(self);
        self.arena2_bypass = saved;
        result
    }

    /// Set the site class for the v2 sizing counters; returns the previous one.
    pub(crate) fn set_arena_class(&mut self, class: decode_arena_v2::Class) -> decode_arena_v2::Class {
        std::mem::replace(&mut self.arena2_class, class)
    }

    /// Attribute `f`'s v2 allocations to `class` (sizing counters only).
    pub(crate) fn with_arena_class<T>(&mut self, class: decode_arena_v2::Class, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = std::mem::replace(&mut self.arena2_class, class);
        let result = f(self);
        self.arena2_class = saved;
        result
    }

    /// Serve `len` elements from this device's v2 arena, growing it by a
    /// chunk if the cap allows. `None`: the pooled path serves it (counted).
    fn arena2_buffer(&mut self, len: usize, pool: &Arc<Mutex<Pool>>) -> Result<Option<Dev>> {
        let class = self.arena2_class;
        let thread = std::thread::current().id();
        let mut grown = false;
        loop {
            let (fit, slice) = pool.lock().unwrap_or_else(|e| e.into_inner()).arena2.allocate(len, class, thread);
            match fit {
                decode_arena_v2::Fit::Slice(ptr) => {
                    decode_arena_v2::hit();
                    let allocation = Allocation { generation: 0, device: self.device, ptr, capacity: len };
                    let dev = Dev { allocation: Some(allocation), pool: pool.clone(), len, arena: false, slice, borrowed: false };
                    if self.arena2_poison {
                        // Canary the tail (rounding slack + pad); checked
                        // at the next step start after this slice returns.
                        let (used, bytes) = decode_arena_v2::Arena::tail(dev.slice.as_ref().unwrap(), len);
                        checked(unsafe {
                            ds_fill_bytes(self.device, ptr.cast::<u8>().add(used).cast(), bytes, decode_arena_v2::CANARY.into())
                        })?;
                    }
                    if let Some(value) = buffer_fill() {
                        // Dropping `dev` on failure returns the slice.
                        checked(unsafe { ds_fill_bytes(self.device, ptr as *mut c_void, len * 4, value) })?;
                    }
                    return Ok(Some(dev));
                }
                decode_arena_v2::Fit::Grow(bytes) if !grown => {
                    grown = true;
                    let capacity = bytes / size_of::<f32>();
                    alloc_trace(capacity, "arena2-grow");
                    match self.buffer_new_plain(capacity, capacity) {
                        Ok(raw) => {
                            let chunk = Allocation { generation: 0, device: self.device, ptr: raw, capacity };
                            pool.lock().unwrap_or_else(|e| e.into_inner()).arena2.add_chunk(chunk);
                        }
                        Err(error) => {
                            // The request itself is smaller than the chunk:
                            // let the pooled path (and its recovery) try it.
                            eprintln!("decode arena v2: device={} chunk_bytes={bytes} not allocated, request served pooled: {error:#}", self.device);
                            decode_arena_v2::fallback(class);
                            return Ok(None);
                        }
                    }
                }
                decode_arena_v2::Fit::Grow(_) | decode_arena_v2::Fit::OverCap => {
                    decode_arena_v2::fallback(class);
                    return Ok(None);
                }
                decode_arena_v2::Fit::Oversize => {
                    decode_arena_v2::oversize(class);
                    return Ok(None);
                }
                decode_arena_v2::Fit::Foreign => {
                    decode_arena_v2::foreign(class);
                    return Ok(None);
                }
            }
        }
    }

    /// A transient that must stay in the pooled path even inside the decode
    /// scope: its memory is written or read by the peer GPU's copy engine or a
    /// side stream outside this device's main-stream order (MoE peer-collect
    /// destinations).
    pub(crate) fn pooled_buffer(&mut self, len: usize) -> Result<Dev> {
        let saved = std::mem::replace(&mut self.arena_bypass, true);
        let result = self.buffer(len);
        self.arena_bypass = saved;
        result
    }

    // Allocate a new plain scratch buffer of `capacity` elements: reserve first
    // unless `WW_RESERVE_ON_FAIL` tries the allocation first, with the large
    // scratch preflight and OOM recovery of `new_plain_scratch`.
    fn buffer_new_plain(&mut self, len: usize, capacity: usize) -> Result<*mut f32> {
        let mut raw = ptr::null_mut();
        let bytes = capacity.checked_mul(size_of::<f32>()).context("scratch buffer size overflow")?;
        let optimistic = reserve_on_fail();
        let preflight = needs_scratch_preflight(self.scratch_preflight, bytes, false);
        if reserve_first(optimistic, preflight, crate::moe::transient_floor::bytes()) {
            self.moe_cache.reserve_transient(self.device, bytes)?;
        }
        self.new_plain_scratch(len, capacity, bytes, &mut raw, optimistic, preflight)?;
        Ok(raw)
    }

    fn buffer_hand_out(&self, allocation: Allocation, len: usize, pool: Arc<Mutex<Pool>>, arena: bool) -> Result<Dev> {
        // `WW_BUFFER_FILL=zero|nan` (diagnostic): overwrite every handed-out
        // transient so results cannot depend on stale pool contents.
        if let Some(value) = buffer_fill() {
            let filled = checked(unsafe {
                ds_fill_bytes(self.device, allocation.ptr as *mut c_void, len * 4, value)
            });
            if let Err(error) = filled {
                if arena {
                    // The allocation is freed on return: it leaves the arena.
                    pool.lock().unwrap_or_else(|e| e.into_inner()).arena.forget(allocation.capacity);
                }
                return Err(error);
            }
        }
        Ok(Dev {
            allocation: Some(allocation),
            len,
            pool,
            arena,
            slice: None,
            borrowed: false,
        })
    }

    pub fn buffer(&mut self, len: usize) -> Result<Dev> {
        ensure!(
            len > 0 && len <= isize::MAX as usize / 4,
            "invalid device buffer size"
        );
        // While a decode-graph segment is recorded (or warmed), every
        // transient comes from the fixed arena so replays see the same
        // addresses.
        if let Some(cursor) = self.graph_cursor.as_mut() {
            let ptr = cursor.take(self.device, len)?;
            return Ok(self.borrow_dev(self.device, ptr, len));
        }
        ensure!(
            !crate::decode_graph::capturing(),
            "pool allocation inside a decode graph recording"
        );
        let pool = self.pools[&self.device].clone();
        let mut arena_miss = false;
        let mut arena2_miss = false;
        if self.arena2_step && !self.arena_bypass && !self.arena2_bypass && !self.target_prefill {
            if let Some(dev) = self.arena2_buffer(len, &pool)? {
                return Ok(dev);
            }
            arena2_miss = true;
        }
        if self.arena_scope && !self.arena_bypass && !self.target_prefill {
            let cached = {
                let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
                p.arena_checkout(len, |epoch| {
                    epoch.advance(|| ScratchFence::record(self.device), ScratchFence::ready)
                })?
            };
            if let Some(a) = cached {
                decode_arena::hit();
                return self.buffer_hand_out(a, len, pool, true);
            }
            let capacity = decode_arena::class(len);
            let admitted = {
                let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
                // Evicted idle buffers are freed here, each behind ds_free's
                // all-stream fence.
                let (admitted, evicted) = p.arena.admit(len, capacity);
                if !evicted.is_empty() {
                    drop(evicted);
                    // Return the bytes whose fences already completed before
                    // the allocation below reserves or measures free VRAM.
                    dev_free_collect(self.device);
                }
                admitted
            };
            if admitted {
                alloc_trace(capacity, "arena-grow");
                match self.buffer_new_plain(len, capacity) {
                    Ok(raw) => {
                        decode_arena::grow();
                        let a = Allocation { generation: 0, device: self.device, ptr: raw, capacity };
                        return self.buffer_hand_out(a, len, pool, true);
                    }
                    Err(error) => {
                        pool.lock().unwrap_or_else(|e| e.into_inner()).arena.cancel(capacity);
                        return Err(error);
                    }
                }
            }
            // Over the cap: today's pooled path serves it (counted).
            decode_arena::fallback();
            arena_miss = true;
        }
        let cached = {
            let mut p = pool.lock().unwrap_or_else(|e| e.into_inner());
            p.checkout(len, |epoch| {
                epoch.advance(|| ScratchFence::record(self.device), ScratchFence::ready)
            })?
        };
        let allocation = if let Some(a) = cached {
            a
        } else {
            let capacity = if pool_classes() || (pool_classes_decode() && !self.target_prefill) {
                class_capacity(len)
            } else {
                len
            };
            alloc_trace(capacity, if arena_miss {
                "arena-fallback"
            } else if arena2_miss {
                "arena2-fallback"
            } else {
                ""
            });
            let mut raw = ptr::null_mut();
            let bytes = capacity.checked_mul(size_of::<f32>()).context("scratch buffer size overflow")?;
            let optimistic = reserve_on_fail();
            let pooled = async_transients();
            let preflight = needs_scratch_preflight(self.scratch_preflight, bytes, pooled);
            if reserve_first(optimistic, preflight, crate::moe::transient_floor::bytes()) {
                self.moe_cache.reserve_transient(self.device, bytes)?;
            }
            let mut recovered = None;
            if pooled {
                let status = unsafe { ds_alloc_f32(self.device, &mut raw, capacity) };
                if status == 2 {
                    let mut pool = pool.lock().unwrap_or_else(|e| e.into_inner());
                    let idle = pool.elements * size_of::<f32>();
                    recovered = pool.reuse_after_oom(len, || ScratchFence::wait(self.device))?;
                    if let Some(a) = &recovered {
                        static REUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let n = REUSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                        if n.is_power_of_two() {
                            eprintln!("scratch OOM reuse_count={n} device={} requested_bytes={bytes} idle_bytes={idle} reused_bytes={}",
                                self.device, a.capacity * size_of::<f32>());
                        }
                    } else {
                        let initial = unsafe { CStr::from_ptr(ds_dense_error()) }.to_string_lossy().into_owned();
                        let released = pool.trim_scratch_checked()?;
                        drop(pool);
                        eprintln!("scratch recovery: {initial}; idle_bytes={idle} released_bytes={released}");
                    }
                }
                if recovered.is_none() {
                    finish_transient_allocation(&mut self.moe_cache, self.device, capacity, &mut raw, status, "pooled-scratch")?;
                }
            } else {
                self.new_plain_scratch(len, capacity, bytes, &mut raw, optimistic, preflight)?;
            }
            recovered.unwrap_or_else(|| Allocation { generation: 0, device: self.device, ptr: raw, capacity })
        };
        self.buffer_hand_out(allocation, len, pool, false)
    }
    /// A non-owning `Dev` over `len` elements at `ptr` on `device` (decode
    /// graph arenas). The caller keeps the storage alive and stream-ordered.
    pub(crate) fn borrow_dev(&self, device: i32, ptr: *mut f32, len: usize) -> Dev {
        Dev {
            allocation: Some(Allocation { generation: 0, device, ptr, capacity: len }),
            pool: self.pools[&device].clone(),
            len,
            arena: false,
            slice: None,
            borrowed: true,
        }
    }
    #[allow(clippy::wrong_self_convention)]
    pub fn to_device(&mut self, input: &[f32]) -> Result<Dev> {
        let mut out = self.buffer(input.len())?;
        checked(dev_upload_f32(self.device, out.as_mut_ptr(), input.as_ptr(), input.len()))?;
        Ok(out)
    }
    /// `move_activation` for BF16-exact data (the residual streams): crosses
    /// the link as BF16 (`WW_MOVE_BF16=1`), otherwise the plain move.
    pub(crate) fn move_activation_bf16(&mut self, input: Dev) -> Result<Dev> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| crate::env::var("WW_MOVE_BF16").as_deref() == Ok("1"));
        // BF16-stored streams (`WW_H_BF16`) are already half size: plain move.
        let rows_bf16 = h_bf16_env() && self.target_prefill;
        if !(on && self.target_prefill && self.peer_prefill_boundary)
            || input.device() == self.device
            || rows_bf16
        {
            return self.move_activation(input);
        }
        let n = input.len();
        let src_dev = input.device();
        let mut src_wire = self.buffer_on(src_dev, n.div_ceil(2))?;
        let mut dst_wire = self.buffer(n.div_ceil(2))?;
        let mut out = self.buffer(n)?;
        checked(unsafe {
            ds_copy_peer_bf16(
                self.device,
                out.as_mut_ptr(),
                src_dev,
                input.as_ptr(),
                src_wire.as_mut_ptr().cast(),
                dst_wire.as_mut_ptr().cast(),
                n,
            )
        })?;
        Ok(out)
    }
    pub(crate) fn move_activation(&mut self, input: Dev) -> Result<Dev> {
        if input.device() == self.device {
            return Ok(input);
        }
        if self.target_prefill && self.peer_prefill_boundary {
            let mut out = self.buffer(input.len())?;
            // `WW_PREFILL_COPY_HIDE=1`: stream-ordered on the destination's
            // copy stream, no host wait (1 = declined: no stream tracking, so
            // the source's reuse would not be fenced; take the sync copy).
            if crate::copy_hide::enabled() {
                let n = input.len();
                let status = unsafe {
                    ds_copy_peer_f32_hidden(
                        self.device,
                        out.as_mut_ptr(),
                        input.device(),
                        input.as_ptr(),
                        n,
                        crate::copy_hide::handoff_rows(n),
                        crate::copy_hide::slices(),
                    )
                };
                if status == 0 {
                    return Ok(out);
                }
                if status != 1 {
                    checked(status)?;
                }
            }
            checked(unsafe {
                ds_copy_peer_f32(
                    self.device,
                    out.as_mut_ptr(),
                    input.device(),
                    input.as_ptr(),
                    input.len(),
                )
            })?;
            Ok(out)
        } else if decode_peer_move() && !self.target_prefill {
            // `WW_DECODE_PEER_MOVE=1`: the decode handoff was a synchronous
            // D2H + H2D round trip through the host.
            let mut out = self.buffer(input.len())?;
            checked(unsafe {
                ds_copy_peer_f32_async(
                    self.device,
                    out.as_mut_ptr(),
                    input.device(),
                    input.as_ptr(),
                    input.len(),
                )
            })?;
            Ok(out)
        } else {
            let host = self.to_host(&input)?;
            self.to_device(&host)
        }
    }

    pub fn to_host(&self, input: &Dev) -> Result<Vec<f32>> {
        self.to_host_range(input, 0, input.len())
    }
    pub(crate) fn to_host_range(&self, input: &Dev, start: usize, len: usize) -> Result<Vec<f32>> {
        ensure!(
            start.checked_add(len).is_some_and(|end| end <= input.len()),
            "invalid device read range"
        );
        let mut out = vec![0.; len];
        if len == 0 {
            return Ok(out);
        }
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::DeviceRead)?;
        let copied = checked(unsafe {
            ds_copy_f32(
                input.device(),
                out.as_mut_ptr(),
                input.as_ptr().add(start),
                len,
                1,
            )
        });
        if self.device != input.device() {
            checked(unsafe { ds_set_device(self.device) })?;
        }
        copied?;
        Ok(out)
    }
    pub fn slice(&mut self, x: &Dev, start: usize, len: usize) -> Result<Dev> {
        ensure!(
            x.device() == self.device && start.checked_add(len).is_some_and(|end| end <= x.len()),
            "invalid device slice"
        );
        let mut out = self.buffer(len)?;
        checked(unsafe {
            ds_copy_f32(self.device, out.as_mut_ptr(), x.as_ptr().add(start), len, 2)
        })?;
        Ok(out)
    }
    pub(crate) fn copy_into(&self, dst: &mut Dev, offset: usize, src: &Dev) -> Result<()> {
        ensure!(
            dst.device() == self.device
                && src.device() == self.device
                && offset
                    .checked_add(src.len())
                    .is_some_and(|end| end <= dst.len()),
            "invalid batched device copy"
        );
        checked(unsafe {
            ds_copy_f32(
                self.device,
                dst.as_mut_ptr().add(offset),
                src.as_ptr(),
                src.len(),
                2,
            )
        })
    }

    pub(crate) fn raw_bf16(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<*const c_void> {
        let key = self.mkey(name);
        if !self.matrices.contains_key(&key) {
            let w = self.weights.tensor(name)?;
            ensure!(
                w.dtype == "BF16" && w.shape == [rows, cols],
                "invalid BF16 table {name}"
            );
            self.moe_cache.reserve(self.device, w.data.len())?;
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    self.device,
                    &mut raw,
                    w.data.as_ptr().cast(),
                    ptr::null(),
                    rows.try_into()?,
                    cols.try_into()?,
                    1,
                )
            })?;
            self.matrices.insert(
                key.clone(),
                Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device: self.device,
                    ptr: raw,
                    rows,
                    cols,
                    mode: 1,
                    round_output: false,
                },
            );
        }
        let m = &self.matrices[&key];
        ensure!(
            m.mode == 1 && m.device == self.device && m.rows == rows && m.cols == cols,
            "wrong Markov table placement"
        );
        Ok(m.ptr.cast_const())
    }
    pub(crate) fn token_ids(&self, ids: &Dev) -> Result<Vec<u32>> {
        crate::draft::confidence::ids_from_host(&self.to_host(ids)?)
    }
    pub fn sample(
        &mut self,
        logits: &Dev,
        rows: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        const VOCAB: usize = 129280;
        ensure!(
            rows > 0
                && rows <= 512
                && logits.device() == self.device
                && logits.len() == rows * VOCAB,
            "invalid greedy logits shape"
        );
        let mut tmp = self.buffer(rows * VOCAB.div_ceil(256) * 2)?;
        let mut ids = self.buffer(rows)?;
        let e = unsafe {
            if temperature == 0. {
                ds4_argmax(
                    self.device,
                    logits.as_ptr(),
                    tmp.as_mut_ptr(),
                    ids.as_mut_ptr(),
                    rows as i32,
                    VOCAB as i32,
                )
            } else {
                ds4_sample(
                    self.device,
                    logits.as_ptr(),
                    tmp.as_mut_ptr(),
                    ids.as_mut_ptr(),
                    rows as i32,
                    VOCAB as i32,
                    temperature,
                    seed,
                )
            }
        };
        ensure!(e == 0, "CUDA greedy selection failed ({e})");
        self.token_ids(&ids)
    }
    /// The target's vocabulary head over `batch` rows of `x`: today's
    /// gathered logits, or with `WW_SPLIT_ARGMAX` (resident decode on the
    /// tensor-parallel head) the two halves left on the GPUs that computed
    /// them. The halves come from `ds_tp_project_split`, which runs the same
    /// input copy and the same `ds_project` calls (rows, tiles, prompt flag)
    /// as `ds_tp_project`, so every logit has today's bits; only the return
    /// copy and the `interleave` are not issued.
    pub(crate) fn head_logits(&mut self, x: &Dev, batch: usize) -> Result<Logits> {
        if split_argmax::mode().on() {
            let split = self.head_split(x, batch)?;
            split_argmax::count_head(split.is_some());
            if let Some(logits) = split {
                return Ok(logits);
            }
        }
        Ok(Logits::Full(self.linear_dev("head.weight", x, batch, 1)?))
    }

    fn head_split(&mut self, x: &Dev, batch: usize) -> Result<Option<Logits>> {
        let key = self.mkey("head.weight");
        // The first call uploads the weight through `linear_dev`.
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_none()
            || !w.full.is_null()
            || !matches!(w.mode, 3 | 7)
            || w.device != self.device
            || self.parallel.is_none()
            || self.target_prefill
            || self.graph_cursor.is_some()
            || crate::decode_graph::capturing()
            || !(1..=SPLIT_MAX_ROWS).contains(&batch)
            || x.device() != self.device
            || x.len() != batch * w.cols
        {
            return Ok(None);
        }
        let half = w.rows / 2;
        let peer_device = self.peer_device();
        let mut home = self.buffer(batch * half)?;
        // Written and read on the peer's legacy stream only: the pooled path
        // (`buffer_on`), as head-parallel prefill's peer halves.
        let mut peer = self.buffer_on(peer_device, batch * half)?;
        let w = &self.matrices[&key];
        let (prefill, mx_tiles) = (!self.verification, self.dense_tiles(w.mode, batch));
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .project_split(
                &mut self.moe_cache,
                w,
                self.contexts[&self.device],
                self.contexts[&peer_device],
                x.as_ptr(),
                home.as_mut_ptr(),
                peer.as_mut_ptr(),
                batch,
                prefill,
                mx_tiles,
            )
            .context("split project head.weight")?;
        Ok(Some(Logits::Split {
            halves: std::rc::Rc::new(SplitHalves { home, peer, half }),
            row: 0,
            rows: batch,
        }))
    }

    /// Rows [row, row + rows) of a step's logits (one session's share).
    pub(crate) fn slice_logits(&mut self, logits: &Logits, row: usize, rows: usize) -> Result<Logits> {
        const VOCAB: usize = 129280;
        match logits {
            Logits::Full(all) => Ok(Logits::Full(self.slice(all, row * VOCAB, rows * VOCAB)?)),
            Logits::Split { halves, row: first, rows: count } => {
                ensure!(row + rows <= *count, "invalid split logits slice");
                Ok(Logits::Split { halves: halves.clone(), row: first + row, rows })
            }
            Logits::Selected(_) => anyhow::bail!("selected token ids cannot be sliced"),
        }
    }

    /// `sample` over either form of logits. Split logits select from
    /// per-half candidates (`ds4_split_select`), except sampled rows under
    /// `WW_SPLIT_ARGMAX=greedy`, which gather the full rows first
    /// (`ds4_split_gather`, the bytes `ds_tp_project` returns) and then run
    /// `sample` unchanged.
    pub(crate) fn sample_logits(
        &mut self,
        logits: &Logits,
        rows: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>> {
        let (halves, row, count) = match logits {
            Logits::Full(all) => return self.sample(all, rows, temperature, seed),
            Logits::Split { halves, row, rows } => (halves.clone(), *row, *rows),
            Logits::Selected(ids) => {
                ensure!(ids.len() == rows, "selected ids for {} rows, {rows} requested", ids.len());
                return Ok(ids.clone());
            }
        };
        ensure!(
            rows == count
                && (1..=SPLIT_MAX_ROWS).contains(&rows)
                && halves.home.device() == self.device
                && (row + rows) * halves.half <= halves.home.len()
                && halves.peer.len() == halves.home.len(),
            "invalid split logits shape"
        );
        let half = halves.half;
        let path = split_argmax::path(split_argmax::mode(), temperature);
        let state = self.split_state(halves.peer.device(), half)?;
        let (home, peer) = unsafe { (halves.home.as_ptr().add(row * half), halves.peer.as_ptr().add(row * half)) };
        match path {
            split_argmax::Path::Split => split_argmax::count_batch(1),
            split_argmax::Path::Gather => split_argmax::count_select(path),
        }
        match path {
            split_argmax::Path::Gather => {
                let full = self.gather_split(logits, rows)?;
                self.sample(&full, rows, temperature, seed)
            }
            split_argmax::Path::Split => {
                let mut ids = self.buffer(rows)?;
                let e = unsafe {
                    ds4_split_select(state, home, peer, ids.as_mut_ptr(), rows as i32, temperature, seed, 0)
                };
                checked(unsafe { ds_set_device(self.device) })?;
                ensure!(e == 0, "CUDA split selection failed ({e})");
                self.token_ids(&ids)
            }
        }
    }

    /// The full [rows, vocabulary] logits of split rows on the owner
    /// (`ds4_split_gather`, the bytes `ds_tp_project` returns).
    fn gather_split(&mut self, logits: &Logits, rows: usize) -> Result<Dev> {
        let (halves, row, count) = logits.split_rows().context("gather of unsplit logits")?;
        let halves = halves.clone();
        ensure!(
            rows == count
                && (1..=SPLIT_MAX_ROWS).contains(&rows)
                && halves.home.device() == self.device
                && (row + rows) * halves.half <= halves.home.len()
                && halves.peer.len() == halves.home.len(),
            "invalid split logits shape"
        );
        let half = halves.half;
        let state = self.split_state(halves.peer.device(), half)?;
        let (home, peer) = unsafe { (halves.home.as_ptr().add(row * half), halves.peer.as_ptr().add(row * half)) };
        let mut landing = self.pooled_buffer(rows * half)?;
        let mut full = self.buffer(rows * 2 * half)?;
        let e = unsafe {
            ds4_split_gather(state, home, peer, landing.as_mut_ptr(), full.as_mut_ptr(), rows as i32)
        };
        checked(unsafe { ds_set_device(self.device) })?;
        ensure!(e == 0, "CUDA split logits gather failed ({e})");
        Ok(full)
    }

    /// One split selection for several sessions' rows of the same head
    /// pass (`ds4_split_select_batch`): one `start`, one peer `score_rows`
    /// over every row of every session, one candidate copy, one `landed`,
    /// one owner `score_rows` and one `finish_split`, then today's id
    /// read-back once for all rows (a synchronous D2H on the owner's legacy
    /// stream; no other host wait). Each session keeps its own temperature
    /// (greedy or Gumbel-max per row) and seed, and its Gumbel key's row is
    /// the row within the session, so every id equals the per-session
    /// `sample_logits`. Callers pass only `Path::Split` sessions sharing one
    /// `SplitHalves` on this runtime's device; at most `SPLIT_MAX_SESSIONS`.
    pub(crate) fn select_split_batch(&mut self, requests: &[SplitRequest<'_>]) -> Result<Vec<Result<Vec<u32>>>> {
        let first = requests.first().context("empty split selection batch")?;
        let (halves, _, _) = first.logits.split_rows().context("batched selection of unsplit logits")?;
        let halves = halves.clone();
        let half = halves.half;
        ensure!(
            requests.len() <= SPLIT_MAX_SESSIONS
                && halves.home.device() == self.device
                && halves.peer.len() == halves.home.len(),
            "invalid split selection batch"
        );
        let (mut src, mut rows, mut temperature, mut seed) = (vec![], vec![], vec![], vec![]);
        for r in requests {
            let (h, row, count) = r.logits.split_rows().context("batched selection of unsplit logits")?;
            ensure!(
                std::rc::Rc::ptr_eq(h, &halves)
                    && r.rows == count
                    && r.rows > 0
                    && (row + count) * half <= halves.home.len()
                    && split_argmax::path(split_argmax::mode(), r.temperature) == split_argmax::Path::Split,
                "invalid split selection batch member"
            );
            src.push(i32::try_from(row)?);
            rows.push(i32::try_from(count)?);
            temperature.push(r.temperature);
            seed.push(r.seed);
        }
        let total = rows.iter().map(|&r| r as usize).sum::<usize>();
        ensure!(total <= SPLIT_MAX_ROWS, "split selection batch of {total} rows");
        let state = self.split_state(halves.peer.device(), half)?;
        let mut ids = self.buffer(total)?;
        let e = unsafe {
            ds4_split_select_batch(
                state,
                halves.home.as_ptr(),
                halves.peer.as_ptr(),
                requests.len() as i32,
                src.as_ptr(),
                rows.as_ptr(),
                temperature.as_ptr(),
                seed.as_ptr(),
                ids.as_mut_ptr(),
                0,
            )
        };
        checked(unsafe { ds_set_device(self.device) })?;
        ensure!(e == 0, "CUDA batched split selection failed ({e})");
        split_argmax::count_batch(requests.len());
        // `token_ids`' read-back once for every row; the id check per
        // session, so a non-finite row fails only its own session (as the
        // per-session selection did).
        let all = self.to_host(&ids)?;
        let mut at = 0;
        Ok(rows
            .iter()
            .map(|&n| {
                let n = n as usize;
                at += n;
                crate::draft::confidence::ids_from_host(&all[at - n..at])
            })
            .collect())
    }

    /// The persistent split-selection state of this owner (created once:
    /// 3 x `SPLIT_MAX_ROWS` x 253 winners, ~1 MiB each, plain `cudaMalloc`).
    fn split_state(&mut self, peer: i32, half: usize) -> Result<*mut c_void> {
        let home = self.device;
        if !self.split_select.contains_key(&home) {
            let bytes = SPLIT_MAX_ROWS * half.div_ceil(256) * 8;
            self.moe_cache.reserve(home, 2 * bytes)?;
            self.moe_cache.reserve(peer, bytes)?;
            let mut raw = ptr::null_mut();
            let half_i32: i32 = half.try_into()?;
            // ds4_split_new frees everything and submits nothing on failure:
            // a refused allocation (2) gets one evict-and-retry on both GPUs.
            let margin = crate::scratch_recovery::margin();
            let cache = &mut self.moe_cache;
            let e = crate::scratch_recovery::grow_with_recovery(
                "split-select",
                home,
                margin,
                |oom| {
                    let e = unsafe { ds4_split_new(home, peer, SPLIT_MAX_ROWS as i32, half_i32, &mut raw) };
                    if e == 2 {
                        *oom = 1;
                        clear_malloc_error(home);
                        clear_malloc_error(peer);
                    }
                    e
                },
                || 2 * bytes,
                |target| {
                    let home_evicted = cache.recover_scratch(home, target, "split-select")?;
                    Ok(home_evicted + cache.recover_scratch(peer, bytes + margin, "split-select")?)
                },
            );
            checked(unsafe { ds_set_device(home) })?;
            let e = e?;
            ensure!(e == 0, "CUDA split selection setup failed ({e})");
            self.split_select.insert(home, SplitSelect { raw, peer, half });
        }
        let s = &self.split_select[&home];
        ensure!(s.peer == peer && s.half == half, "split selection pair mismatch");
        Ok(s.raw)
    }

    pub fn markov(&mut self, logits: &Dev, seed: u32, rows: usize) -> Result<Dev> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32
                && (1..=16).contains(&rows)
                && logits.len() == rows * VOCAB
                && logits.device() == self.device,
            "invalid Markov input"
        );
        let mut tmp = self.buffer(Self::MARKOV_SCRATCH)?;
        let mut ids = self.buffer(rows)?;
        unsafe { self.markov_into(logits.as_ptr(), tmp.as_mut_ptr(), ids.as_mut_ptr(), seed, rows)? };
        Ok(ids)
    }
    /// Floats of Markov scratch one chain needs (rewritten at every position).
    pub(crate) const MARKOV_SCRATCH: usize = 129280usize.div_ceil(64) * 2;
    /// Enqueue the greedy Markov chain of `rows` positions from `logits`
    /// (`rows` x vocabulary floats) into `ids` (`rows` floats), using
    /// `scratch` (`MARKOV_SCRATCH` floats). Nothing is read back.
    ///
    /// # Safety
    /// All three pointers must address live device memory of at least those
    /// sizes on the current device, valid until the launches complete
    /// (stream-ordered frees of pooled buffers satisfy this).
    pub(crate) unsafe fn markov_into(
        &mut self,
        logits: *const f32,
        scratch: *mut f32,
        ids: *mut f32,
        seed: u32,
        rows: usize,
    ) -> Result<()> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && (1..=16).contains(&rows),
            "invalid Markov input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let e = unsafe {
            ds4_markov(
                self.device,
                emb,
                head,
                logits,
                scratch,
                ids,
                seed as i32,
                rows as i32,
                VOCAB as i32,
            )
        };
        ensure!(e == 0, "CUDA Markov selection failed ({e})");
        Ok(())
    }
    /// `WW_SPEC_PROBE` (measurement only): the first position's Markov-biased
    /// logits over the vocabulary (the values `markov` takes the argmax of
    /// at position 0), read back to the host. `logits` holds at least one
    /// vocabulary row (the first is used). One extra kernel (one pass over
    /// the 129,280 x 256 Markov head, as one `markov` position) and a
    /// synchronous 517 KB copy; the buffer stays out of the decode arenas.
    pub(crate) fn markov_row(&mut self, logits: &Dev, seed: u32) -> Result<Vec<f32>> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && logits.len() >= VOCAB && logits.len() % VOCAB == 0
                && logits.device() == self.device,
            "invalid Markov row input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let mut out = self.pooled_buffer(VOCAB)?;
        let e = unsafe {
            ds4_markov_row(
                self.device,
                emb,
                head,
                logits.as_ptr(),
                out.as_mut_ptr(),
                seed as i32,
                VOCAB as i32,
            )
        };
        ensure!(e == 0, "CUDA Markov row failed ({e})");
        self.to_host(&out)
    }
    /// `WW_SPEC_SAMPLING`: the chains of several sessions drawn from the
    /// drafter's distribution (`ds4_markov_sample_batch`): per position one
    /// launch computes every active session's Markov-biased row over the
    /// vocabulary (the Markov head read once for all of them), one scores
    /// and one reduces them; one id read-back for the whole call. Each
    /// request: (first row of its drafter logits in `logits`, anchor token,
    /// chain length, temperature, Philox key). Returns per request the drawn
    /// tokens and its q rows (`rows` x vocabulary, pooled outside the decode
    /// arenas: they live until the round is verified) and how many of its
    /// positions took the argmax under `WW_SPEC_SAMPLING_ADAPTIVE_TAU`
    /// (`tau` in (0, 1), `None` = pure sampled draft; those positions' q rows
    /// come back one-hot for the verification, decided in the same scoring
    /// pass: no extra vocabulary read).
    ///
    /// `feed` (`WW_SPEC_SAMPLING_DEVICE`, src/spec_feed.rs): no blocking
    /// read-back. The ids stay in the draw's buffer, an async read-back is
    /// enqueued behind the kernels, and each request gets placeholder tokens
    /// (0) of its length plus its `Slot`; the argmax counts come with the
    /// read-back (`spec_feed::Pending::argmax`, 0 here).
    ///
    /// `WW_SPEC_VERIFY_HOIST_Q` (read once per call, effective with the
    /// split verification on): each request also gets the q half of its
    /// verification normalisers, launched on the side stream behind the draw
    /// (`MarkovDrawn::q_norm`).
    pub(crate) fn markov_sample_batch(
        &mut self,
        logits: &Dev,
        requests: &[MarkovSample],
        tau: Option<f32>,
        feed: bool,
    ) -> Result<Vec<MarkovDrawn>> {
        const VOCAB: usize = 129280;
        const MAX: usize = 16;
        let hoist = crate::model::spec_verify_split::hoist_q();
        ensure!(logits.device() == self.device, "Markov sampling logits on another device");
        ensure!(tau.is_none_or(|t| t > 0. && t < 1.), "invalid adaptive draft threshold");
        for r in requests {
            ensure!(
                r.seed < VOCAB as u32
                    && (1..=16).contains(&r.rows)
                    && logits.len() >= (r.first_row + r.rows) * VOCAB
                    && r.temperature > 0.
                    && r.temperature.is_finite(),
                "invalid Markov sampling input"
            );
        }
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let mut out = Vec::with_capacity(requests.len());
        for chunk in requests.chunks(MAX) {
            let mut qs = Vec::with_capacity(chunk.len());
            for r in chunk {
                qs.push(self.pooled_buffer(r.rows * VOCAB)?);
            }
            // Winners (2 floats each): the draws, and with tau the argmaxes
            // and the (max, sum) normalisers.
            let planes = if tau.is_some() { 3 } else { 1 };
            let mut tmp = self.pooled_buffer(planes * chunk.len() * VOCAB.div_ceil(256) * 2)?;
            // ids[k * 16 + i], then chosen[k * 16 + i]: one read-back.
            let mut ids = self.pooled_buffer(chunk.len() * 32)?;
            let chosen = unsafe { ids.as_mut_ptr().add(chunk.len() * 16) };
            let base: Vec<*const f32> =
                chunk.iter().map(|r| unsafe { logits.as_ptr().add(r.first_row * VOCAB) }).collect();
            let q: Vec<*mut f32> = qs.iter_mut().map(|d| d.as_mut_ptr()).collect();
            let seed: Vec<i32> = chunk.iter().map(|r| r.seed as i32).collect();
            let rows: Vec<i32> = chunk.iter().map(|r| r.rows as i32).collect();
            let temperature: Vec<f32> = chunk.iter().map(|r| r.temperature).collect();
            let rng: Vec<u64> = chunk.iter().map(|r| r.rng).collect();
            let e = unsafe {
                ds4_markov_sample_batch(
                    self.device,
                    emb,
                    head,
                    chunk.len() as i32,
                    base.as_ptr(),
                    q.as_ptr(),
                    seed.as_ptr(),
                    rows.as_ptr(),
                    temperature.as_ptr(),
                    rng.as_ptr(),
                    tmp.as_mut_ptr(),
                    ids.as_mut_ptr(),
                    VOCAB as i32,
                    tau.unwrap_or(0.),
                    chosen,
                )
            };
            ensure!(e == 0, "CUDA Markov sampling failed ({e})");
            // `WW_SPEC_VERIFY_HOIST_Q`: each session's q half of the
            // verification normalisers, on the side stream right behind the
            // draw. Declared after `qs` and zipped first, so on any early
            // return the remaining halves drop (join) before their q rows.
            let mut norms = Vec::with_capacity(chunk.len());
            for (r, q) in chunk.iter().zip(&qs) {
                norms.push(match hoist {
                    Some(prefetch) => self.hoist_q_norm(q, r.rows, r.temperature, prefetch)?,
                    None => None,
                });
            }
            use crate::model::{spec_feed, spec_sampling::Counts};
            if feed {
                let pending = spec_feed::Pending::publish(ids, chunk.len())?;
                spec_feed::record(Counts { device_feed_steps: 1, ..Counts::default() });
                for (q_norm, ((k, r), q)) in norms.into_iter().zip(chunk.iter().enumerate().zip(qs)) {
                    let slot = spec_feed::Slot { pending: pending.clone(), index: k, rows: r.rows };
                    out.push(MarkovDrawn { tokens: vec![0; r.rows], q_norm, q, argmax: 0, feed: Some(slot) });
                }
                continue;
            }
            let host = self.to_host(&ids)?;
            spec_feed::record(Counts { host_roundtrips: 1, ..Counts::default() });
            let flags = &host[chunk.len() * 16..];
            for (q_norm, ((k, r), q)) in norms.into_iter().zip(chunk.iter().enumerate().zip(qs)) {
                let tokens = crate::draft::confidence::ids_from_host(&host[k * 16..k * 16 + r.rows])?;
                let argmax = flags[k * 16..k * 16 + r.rows].iter().filter(|&&f| f != 0.).count();
                out.push(MarkovDrawn { tokens, q_norm, q, argmax, feed: None });
            }
        }
        Ok(out)
    }

    /// `WW_SPEC_VERIFY_HOIST_Q`: launch the q half of one round's split
    /// normalisers (`rows_q` drafted rows of `q` at drafter temperature `tq`,
    /// plus the bonus row's empty slot) on this device's side stream behind
    /// everything already queued on the current stream. `None` when the
    /// native side declines (a capture or prompt-lane stream, every join slot
    /// held): the verification then computes both halves itself.
    fn hoist_q_norm(&mut self, q: &Dev, rows_q: usize, tq: f32, prefetch: u32) -> Result<Option<HoistedNorm>> {
        const VOCAB: usize = 129280;
        ensure!(rows_q > 0 && q.len() >= rows_q * VOCAB && q.device() == self.device, "invalid hoisted q rows");
        let rows = rows_q + 1;
        let mut warps = self.pooled_buffer(rows * 32)?;
        let mut slot = -1;
        let e = unsafe {
            ds4_spec_verify_norm_hoist(
                self.device,
                q.as_ptr(),
                rows_q as i32,
                rows as i32,
                VOCAB as i32,
                tq,
                warps.as_mut_ptr(),
                prefetch as i32,
                &mut slot,
            )
        };
        ensure!(e == 0, "CUDA hoisted verification normaliser failed ({e})");
        if slot < 0 {
            crate::model::spec_sampling::record(&crate::model::spec_sampling::Counts {
                verify_hoist_declined: 1,
                ..Default::default()
            });
            return Ok(None);
        }
        Ok(Some(HoistedNorm { device: self.device, slot, rows_q, tq, warps }))
    }

    /// `WW_SPEC_SAMPLING` verification of one round (`ds4_spec_verify`):
    /// rows 0..draft.len() test the draft token against the target at
    /// `temperature` and the drafter's rows `q` at `q_temperature`
    /// (accept with min(1, p/q), else a draw from norm(max(0, p - q))); the
    /// last row is the target's own draw (the bonus token). Split logits
    /// are gathered to full rows first (`ds4_split_gather`). Returns
    /// (accepted, token) per row; one launch and one 2 x rows read-back.
    /// `draft_dev` (`WW_SPEC_SAMPLING_DEVICE`): the same draft ids already on
    /// this device (the draw's buffer, float ids as `draft` would upload
    /// them), so nothing is uploaded. `q_norm` (`WW_SPEC_VERIFY_HOIST_Q`):
    /// the q half of the split normalisers, already launched at the draw.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spec_verify(
        &mut self,
        logits: &Logits,
        rows: usize,
        q: &Dev,
        q_norm: Option<HoistedNorm>,
        draft: &[u32],
        draft_dev: Option<&crate::model::spec_feed::Slot>,
        temperature: f32,
        q_temperature: f32,
        seed: u64,
    ) -> Result<Vec<(bool, u32)>> {
        const VOCAB: usize = 129280;
        ensure!(
            rows == draft.len() + 1
                && rows <= SPLIT_MAX_ROWS
                && q.len() >= draft.len() * VOCAB
                && q.device() == self.device
                && temperature > 0.
                && q_temperature > 0.,
            "invalid speculative sampling input"
        );
        let gathered;
        let full: &Dev = match logits {
            Logits::Full(all) => all,
            Logits::Split { .. } => {
                gathered = self.gather_split(logits, rows)?;
                &gathered
            }
            Logits::Selected(_) => anyhow::bail!("speculative sampling needs logits, not selected ids"),
        };
        ensure!(
            full.device() == self.device && full.len() == rows * VOCAB,
            "invalid speculative sampling logits"
        );
        let uploaded;
        let draft_ptr = match draft_dev.filter(|s| s.pending.device() == self.device && !draft.is_empty()) {
            Some(slot) => {
                ensure!(slot.rows == draft.len(), "device draft ids do not match the draft");
                slot.pending.device_ids(slot.index)
            }
            None => {
                let host_draft: Vec<f32> =
                    if draft.is_empty() { vec![0.] } else { draft.iter().map(|&t| t as f32).collect() };
                uploaded = self.to_device(&host_draft)?;
                uploaded.as_ptr()
            }
        };
        let mut out = self.buffer(2 * rows)?;
        // `WW_SPEC_VERIFY_SPLIT`: the same verification spread over `parts`
        // blocks per row (bit-identical, src/spec_verify_split.rs); read once
        // per verification.
        // `WW_SPEC_VERIFY_PREFETCH` (read once per verification) and a
        // `WW_SPEC_VERIFY_HOIST_Q` half computed at the draw: both only with
        // the split, both bit-identical. A half that does not match this
        // round (never by construction: `spec_sampling::mode` verifies only
        // the stored chain) is dropped, i.e. joined, and both halves run here.
        let e = match crate::model::spec_verify_split::parts() {
            Some(parts) => {
                let floats = unsafe { ds4_spec_verify_split_floats(rows as i32, parts as i32) };
                let mut scratch = self.buffer(floats)?;
                let prefetch = crate::model::spec_verify_split::prefetch();
                let mut hoisted = q_norm.filter(|h| {
                    h.device == self.device
                        && h.rows_q == draft.len()
                        && h.tq.to_bits() == q_temperature.to_bits()
                        && h.warps.len() >= rows * 32
                });
                let (hoisted_ptr, slot) = match hoisted.as_mut() {
                    Some(h) => (h.warps.as_mut_ptr(), h.take_slot()),
                    None => (ptr::null_mut(), -1),
                };
                crate::model::spec_sampling::record(&crate::model::spec_sampling::Counts {
                    verify_split_rounds: 1,
                    verify_hoisted_rounds: u64::from(slot >= 0),
                    verify_prefetch_rounds: u64::from(prefetch > 0),
                    ..Default::default()
                });
                // Consumes `slot` (joined before `spec_verify_part`, also on
                // an error return); `hoisted` keeps its buffer alive past the
                // launches.
                unsafe {
                    ds4_spec_verify_split_ex(
                        self.device,
                        full.as_ptr(),
                        q.as_ptr(),
                        draft_ptr,
                        draft.len() as i32,
                        rows as i32,
                        VOCAB as i32,
                        temperature,
                        q_temperature,
                        seed,
                        out.as_mut_ptr(),
                        scratch.as_mut_ptr(),
                        parts as i32,
                        hoisted_ptr,
                        slot,
                        prefetch as i32,
                    )
                }
            }
            None => unsafe {
                ds4_spec_verify(
                    self.device,
                    full.as_ptr(),
                    q.as_ptr(),
                    draft_ptr,
                    draft.len() as i32,
                    rows as i32,
                    VOCAB as i32,
                    temperature,
                    q_temperature,
                    seed,
                    out.as_mut_ptr(),
                )
            },
        };
        ensure!(e == 0, "CUDA speculative sampling verification failed ({e})");
        let host = self.to_host(&out)?;
        host.chunks(2)
            .map(|pair| {
                let token = pair[1];
                ensure!(
                    token.is_finite() && token >= 0. && token < VOCAB as f32,
                    "nonfinite target logits in speculative sampling"
                );
                Ok((pair[0] != 0., token as u32))
            })
            .collect()
    }

    /// `WW_SPEC_ACCEPT=typical` verification of one chain round
    /// (`ds4_spec_typical`, src/spec_accept.rs): row i < draft.len() accepts
    /// draft[i] iff it equals the row's own token or P(draft[i]) >
    /// min(eps, delta * exp(-H(P))), P = softmax(logits / T) (T = 1 for a
    /// greedy session, `temperature` = 0); every row returns its own token
    /// (`ds4_argmax` / `ds4_sample` of the row with `seed`, the last row's is
    /// the bonus token). Split logits are gathered to full rows first
    /// (`ds4_split_gather`); preselected ids cannot be verified (the caller
    /// falls back to the exact path). One launch and one 2 x rows read-back.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spec_typical(
        &mut self,
        logits: &Logits,
        rows: usize,
        draft: &[u32],
        temperature: f32,
        seed: u64,
        eps: f32,
        delta: f32,
    ) -> Result<Vec<(bool, u32)>> {
        const VOCAB: usize = 129280;
        ensure!(
            rows == draft.len() + 1
                && rows <= SPLIT_MAX_ROWS
                && temperature >= 0.
                && eps > 0.
                && delta > 0.,
            "invalid typical acceptance input"
        );
        let gathered;
        let full: &Dev = match logits {
            Logits::Full(all) => all,
            Logits::Split { .. } => {
                gathered = self.gather_split(logits, rows)?;
                &gathered
            }
            Logits::Selected(_) => anyhow::bail!("typical acceptance needs logits, not selected ids"),
        };
        ensure!(
            full.device() == self.device && full.len() == rows * VOCAB,
            "invalid typical acceptance logits"
        );
        let host_draft: Vec<f32> = if draft.is_empty() { vec![0.] } else { draft.iter().map(|&t| t as f32).collect() };
        let draft_dev = self.to_device(&host_draft)?;
        let mut out = self.buffer(2 * rows)?;
        let e = unsafe {
            ds4_spec_typical(
                self.device,
                full.as_ptr(),
                draft_dev.as_ptr(),
                draft.len() as i32,
                rows as i32,
                VOCAB as i32,
                temperature,
                seed,
                eps,
                delta,
                out.as_mut_ptr(),
            )
        };
        ensure!(e == 0, "CUDA typical acceptance verification failed ({e})");
        let host = self.to_host(&out)?;
        host.chunks(2)
            .map(|pair| {
                let token = pair[1];
                ensure!(
                    token.is_finite() && token >= 0. && token < VOCAB as f32,
                    "nonfinite target logits in typical acceptance"
                );
                Ok((pair[0] != 0., token as u32))
            })
            .collect()
    }

    /// `markov` plus the runner-up token at the first step (`WW_TREE_PROBE`);
    /// the chain is identical to `markov`'s.
    pub(crate) fn markov_probe(&mut self, logits: &Dev, seed: u32, rows: usize) -> Result<(Dev, u32)> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && (1..=16).contains(&rows) && logits.len() == rows * VOCAB,
            "invalid Markov input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let mut tmp = self.buffer(VOCAB.div_ceil(64) * 4)?;
        let mut ids = self.buffer(rows + 2)?;
        let e = unsafe {
            ds4_markov_tree(
                self.device,
                emb,
                head,
                logits.as_ptr(),
                tmp.as_mut_ptr(),
                ids.as_mut_ptr(),
                seed as i32,
                rows as i32,
                VOCAB as i32,
                0,
                1,
            )
        };
        ensure!(e == 0, "CUDA Markov tree selection failed ({e})");
        let host = self.to_host(&ids)?;
        let chain = self.slice(&ids, 0, rows)?;
        Ok((chain, host[rows] as u32))
    }
    /// `WW_TREE_LOWCONF` width 2: the drafter's best and runner-up first
    /// tokens, each continued greedily for `depth` positions (`ds4_markov_tree`
    /// branching at step 0: chain A is `markov`'s chain, chain B starts at the
    /// runner-up). `logits` holds at least `depth` vocabulary rows. One small
    /// read-back. `None` when no runner-up exists.
    pub(crate) fn markov_branches(&mut self, logits: &Dev, seed: u32, depth: usize) -> Result<Option<[Vec<u32>; 2]>> {
        const VOCAB: usize = 129280;
        ensure!(
            seed < VOCAB as u32 && (1..=16).contains(&depth) && logits.len() >= depth * VOCAB
                && logits.len() % VOCAB == 0 && logits.device() == self.device,
            "invalid Markov branch input"
        );
        let emb = self.raw_bf16("mtp.2.markov_head.embed.weight", VOCAB, 256)?;
        let head = self.raw_bf16("mtp.2.markov_head.head.weight", VOCAB, 256)?;
        let mut tmp = self.buffer(VOCAB.div_ceil(64) * 4)?;
        let mut ids = self.buffer(2 * depth + 1)?;
        let e = unsafe {
            ds4_markov_tree(
                self.device,
                emb,
                head,
                logits.as_ptr(),
                tmp.as_mut_ptr(),
                ids.as_mut_ptr(),
                seed as i32,
                depth as i32,
                VOCAB as i32,
                0,
                depth as i32,
            )
        };
        ensure!(e == 0, "CUDA Markov branch selection failed ({e})");
        let host = self.to_host(&ids)?;
        let valid = |v: &f32| (0.0..VOCAB as f32).contains(v);
        if !host[..2 * depth].iter().all(valid) {
            return Ok(None);
        }
        let a = host[..depth].iter().map(|&v| v as u32).collect();
        let b = host[depth..2 * depth].iter().map(|&v| v as u32).collect();
        Ok(Some([a, b]))
    }
    /// `WW_TREE_LOWCONF` depth 2: the drafter's greedy second token after
    /// each `parent` (the Markov selection of position 1 with `parent` as the
    /// previous token: what the chain would draft after it). One read-back.
    pub(crate) fn markov_children(&mut self, logits: &Dev, parents: &[u32]) -> Result<Vec<u32>> {
        const VOCAB: usize = 129280;
        ensure!(
            logits.len() >= 2 * VOCAB && logits.len() % VOCAB == 0 && logits.device() == self.device
                && !parents.is_empty() && parents.iter().all(|&p| p < VOCAB as u32),
            "invalid Markov child input"
        );
        let mut tmp = self.buffer(Self::MARKOV_SCRATCH)?;
        let mut ids = self.buffer(parents.len())?;
        for (i, &parent) in parents.iter().enumerate() {
            // In bounds: row 1 of `logits`, one id per parent.
            unsafe {
                self.markov_into(logits.as_ptr().add(VOCAB), tmp.as_mut_ptr(), ids.as_mut_ptr().add(i), parent, 1)?
            };
        }
        self.token_ids(&ids)
    }
    pub fn vector_ptr(&mut self, name: &str, len: usize) -> Result<*const f32> {
        // Head-parallel prefill reads some vectors on both devices.
        let key = format!("{name}@{}", self.device);
        if !self.vectors.contains_key(&key) {
            let host = self.weights.vector(name)?;
            ensure!(host.len() == len, "invalid vector shape at {name}");
            // Cached for the process: never part of the decode arena or a
            // decode-graph segment's arena (inside a capture the upload fails
            // and the segment runs eagerly).
            let bypass = std::mem::replace(&mut self.arena_bypass, true);
            let cursor = self.graph_cursor.take();
            let data = self.to_device(&host);
            self.graph_cursor = cursor;
            self.arena_bypass = bypass;
            let data = data?;
            self.vectors.insert(key.clone(), data);
            // `WW_PROMPT_LANES=2`: the other lane may read it next.
            lanes::publish(self.device)?;
        }
        let v = &self.vectors[&key];
        ensure!(
            v.len() == len && v.device() == self.device,
            "wrong vector placement or shape at {name}"
        );
        Ok(v.as_ptr())
    }
    pub fn linear(&mut self, name: &str, x: &[f32], batch: usize) -> Result<Vec<f32>> {
        self.group_linear(name, x, batch, 1)
    }
    pub fn group_linear(
        &mut self,
        name: &str,
        x: &[f32],
        batch: usize,
        groups: usize,
    ) -> Result<Vec<f32>> {
        let input = self.to_device(x)?;
        let output = self.linear_dev(name, &input, batch, groups)?;
        self.to_host(&output)
    }
    /// `linear_dev` whose input is the unchanged input of the previous dense
    /// projection on this device (`WW_REUSE_QUANT=1`): the prefill MXFP8
    /// path reuses that call's quantized copy instead of quantizing again.
    pub(crate) fn linear_dev_reuse(&mut self, name: &str, x: &Dev, batch: usize, groups: usize) -> Result<Dev> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| crate::env::var("WW_REUSE_QUANT").as_deref() == Ok("1")) {
            return self.linear_dev(name, x, batch, groups);
        }
        let ctx = self.contexts[&self.device];
        unsafe { ds_dense_reuse_input_once(ctx) };
        let result = self.linear_dev(name, x, batch, groups);
        unsafe { ds_dense_reuse_input_clear(ctx) };
        result
    }
    pub(crate) fn reuse_quant() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::env::var("WW_REUSE_QUANT").as_deref() == Ok("1"))
    }
    pub fn linear_dev(&mut self, name: &str, x: &Dev, batch: usize, groups: usize) -> Result<Dev> {
        ensure!(groups > 0, "invalid group count");
        let key = self.mkey(name);
        if !self.matrices.contains_key(&key) {
            ensure!(
                !crate::decode_graph::capturing(),
                "weight upload {name} inside a decode graph recording"
            );
            let w = self.weights.tensor(name)?;
            ensure!(w.shape.len() == 2, "expected matrix {name}");
            let (rows, cols) = (w.shape[0], w.shape[1]);
            let mut scales = ptr::null();
            let mode = match w.dtype {
                "F32" => {
                    if self.packed {
                        5
                    } else {
                        0
                    }
                }
                "BF16" if name == "head.weight" => {
                    ensure!(cols % 32 == 0, "unaligned vocabulary head");
                    if self.packed
                        && !crate::env::var_os("WW_MMA_HEAD").is_some_and(|v| v == "0")
                        && rows.is_multiple_of(64)
                    {
                        7
                    } else {
                        3
                    }
                }
                "BF16" => {
                    if self.packed {
                        6
                    } else {
                        1
                    }
                }
                "F8_E4M3" => {
                    let s = self.weights.tensor(&name.replace(".weight", ".scale"))?;
                    ensure!(
                        s.dtype == "F8_E8M0" && s.shape == [rows.div_ceil(32), cols.div_ceil(32)],
                        "invalid MXFP8 scales {name}"
                    );
                    scales = s.data.as_ptr().cast();
                    if self.packed
                        && rows.is_multiple_of(64)
                        && cols.is_multiple_of(32)
                        && (rows / groups).is_multiple_of(64)
                    {
                        4
                    } else {
                        2
                    }
                }
                other => anyhow::bail!("unsupported matrix {name} {other}"),
            };
            let split =
                self.parallel.is_some() && parallel_dense::eligible(rows, cols, groups, mode);
            let shard_rows = if split { rows / 2 } else { rows };
            // The packed MXFP8 tensor, scales and expanded BF16 destination coexist during upload.
            let elements = shard_rows
                .checked_mul(cols)
                .context("dense shape overflow")?;
            let mut transient = elements
                .checked_mul([4, 2, 3, 3, 2, 4, 2, 4][mode as usize])
                .context("dense size overflow")?;
            if mode == 2 || mode == 4 {
                transient = transient
                    .checked_add(shard_rows.div_ceil(32) * cols.div_ceil(32))
                    .context("scale size overflow")?;
            }
            if mode == 3 || mode == 7 {
                transient = transient
                    .checked_add(elements / 32)
                    .context("head scale size overflow")?;
            }
            let peer = if split {
                let peer_device = self.peer_device();
                Some(parallel_dense::PeerWeight::upload(
                    &mut self.moe_cache,
                    self.device,
                    peer_device,
                    w.data,
                    scales,
                    shard_rows,
                    cols,
                    mode,
                    transient,
                )?)
            } else {
                None
            };
            let mut full = ptr::null_mut();
            if split && decode_full_dense() {
                let full_transient = transient * 2;
                self.moe_cache.reserve(self.device, full_transient)?;
                checked(unsafe {
                    ds_upload(
                        self.device,
                        &mut full,
                        w.data.as_ptr().cast(),
                        scales.cast(),
                        rows.try_into()?,
                        cols.try_into()?,
                        mode,
                    )
                })
                .with_context(|| format!("upload full {name}"))?;
                FULL_DENSE_BYTES.fetch_add(rows * cols, std::sync::atomic::Ordering::Relaxed);
            }
            self.moe_cache.reserve(self.device, transient)?;
            let mut buf = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    self.device,
                    &mut buf,
                    w.data.as_ptr().cast(),
                    scales.cast(),
                    shard_rows.try_into()?,
                    cols.try_into()?,
                    mode,
                )
            })
            .with_context(|| format!("upload {name}"))?;
            self.matrices.insert(
                key.clone(),
                Matrix {
                    peer,
                    full,
                    device: self.device,
                    ptr: buf,
                    rows,
                    cols,
                    mode,
                    round_output: mode != 0
                        && mode != 5
                        && mode != 3
                        && !name.ends_with(".ffn.gate.weight")
                        && !(name.contains(".attn.compressor.")
                            && (name.ends_with(".wkv.weight") || name.ends_with(".wgate.weight"))),
                },
            );
        }
        let w = &self.matrices[&key];
        ensure!(
            groups > 0
                && w.rows.is_multiple_of(groups)
                && (w.mode != 4 || (w.rows / groups).is_multiple_of(64))
                && x.device() == self.device
                && w.device == self.device
                && batch > 0
                && x.len() == batch * groups * w.cols,
            "input or placement mismatch at {name}"
        );
        ensure!(
            !matches!(w.mode, 3 | 7) || groups == 1,
            "vocabulary head expects one group"
        );
        let n = batch.checked_mul(w.rows).context("dense output overflow")?;
        let mut out = self.buffer(n)?;
        let w = &self.matrices[&key];
        let mx_tiles = dense_mx_tiles(
            self.tile_config(),
            w.mode,
            self.target_prefill,
            self.verification,
            batch,
        );
        let full_decode = w.peer.is_some() && !w.full.is_null() && !self.target_prefill;
        if w.peer.is_some() && !full_decode {
            ensure!(groups == 1, "grouped call on tensor-parallel weight {name}");
            let peer_device = self.peer_device();
            self.parallel
                .as_mut()
                .context("missing parallel projection")?
                .project(
                    &mut self.moe_cache,
                    w,
                    self.contexts[&self.device],
                    self.contexts[&peer_device],
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    batch,
                    !self.verification,
                    mx_tiles,
                    !self.target_prefill,
                )
                .with_context(|| format!("parallel project {name}"))?;
            return Ok(out);
        }
        let shape = DenseShape {
            rows: w.rows.try_into()?,
            cols: w.cols.try_into()?,
            batch: batch.try_into()?,
            groups: groups.try_into()?,
            mode: w.mode,
            full_rows: w.rows.try_into()?,
            prefill: !self.verification,
            lt_only: false,
        };
        prepare_dense_scratch(&mut self.moe_cache, self.contexts[&self.device], self.device, shape, name)?;
        checked(unsafe {
            ds_project(
                self.contexts[&self.device],
                if full_decode { w.full } else { w.ptr },
                x.as_ptr(),
                out.as_mut_ptr(),
                w.rows.try_into()?,
                w.cols.try_into()?,
                batch.try_into()?,
                groups.try_into()?,
                w.mode,
                w.round_output.into(),
                (!self.verification).into(),
                mx_tiles,
                w.rows.try_into()?,
            )
        })
        .with_context(|| format!("project {name}"))?;
        Ok(out)
    }
}
impl Runtime {
    /// `WW_ENGRAM_RETURN_SLICED=1` (docs/notes/prompt-owner-rebalance-2026-12-08.md
    /// §4): `linear_dev` of an already uploaded tensor-parallel matrix on a
    /// prompt chunk with the peer's half returned in token slices; after slice
    /// `k` (tokens `[t0, t1)`) of the output landed, `consume(out_ptr, t0, t1)`
    /// queues that slice's consumer on this device's stream (`out_rows`: the
    /// matrix's expected output rows, checked before launch). `Ok(None)` with
    /// nothing launched when the call is not eligible (flag off, decode, not
    /// tensor-parallel, not uploaded yet, too few rows): the caller then runs
    /// `linear_dev` and its consumer over all rows. The output equals the
    /// `linear_dev` output bit for bit (same GEMMs; the slices only split the
    /// return copy, the pack and the interleave by element range).
    pub(crate) fn linear_dev_tp_sliced(
        &mut self,
        name: &str,
        x: &Dev,
        batch: usize,
        out_rows: usize,
        slices: usize,
        mut consume: impl FnMut(*mut f32, usize, usize) -> Result<()>,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let tp = self
            .matrices
            .get(&key)
            .is_some_and(|w| w.peer.is_some() && w.device == self.device);
        if !crate::prompt_rebalance::engram_sliced_eligible(
            crate::prompt_rebalance::engram_sliced(),
            self.target_prefill && !self.verification,
            tp,
            batch,
        ) || x.device() != self.device
        {
            return Ok(None);
        }
        let w = &self.matrices[&key];
        ensure!(x.len() == batch * w.cols, "input mismatch at {name}");
        ensure!(w.rows == out_rows, "output rows of {name}: {} (expected {out_rows})", w.rows);
        let n = batch.checked_mul(w.rows).context("dense output overflow")?;
        let mut out = self.buffer(n)?;
        let w = &self.matrices[&key];
        let mx_tiles = dense_mx_tiles(self.tile_config(), w.mode, true, false, batch);
        let bounds = crate::prompt_rebalance::engram_bounds(batch, slices);
        let peer_device = self.peer_device();
        let y = out.as_mut_ptr();
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .project_sliced(
                &mut self.moe_cache,
                w,
                self.contexts[&self.device],
                self.contexts[&peer_device],
                x.as_ptr(),
                y,
                batch,
                mx_tiles,
                &bounds,
                |_, t0, t1| consume(y, t0, t1),
            )
            .with_context(|| format!("sliced parallel project {name}"))?;
        crate::prompt_rebalance::ENGRAM_SLICED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::prompt_rebalance::ENGRAM_SLICES
            .fetch_add(bounds.len() as u64 - 1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(out))
    }

    /// `WW_DENSE_GROUPED=1` on this runtime (a runtime override wins over
    /// the boot value).
    pub(crate) fn dense_grouped_on(&self) -> bool {
        crate::runtime_flags::DENSE_GROUPED.flag().unwrap_or(self.dense_grouped)
    }

    /// The token-tile settings, with the runtime overrides of
    /// `WW_HEAD_ROW_TILES`, `WW_HEAD_TOKEN_TILES`, `WW_VERIFY_MX_TILES` and
    /// `WW_VERIFY_MX_TILES_UPTO` (src/runtime_flags.rs) over the boot values.
    fn tile_config(&self) -> TileConfig {
        use crate::runtime_flags as rf;
        TileConfig {
            head_row_tiles: rf::HEAD_ROW_TILES.flag().unwrap_or(self.head_row_tiles),
            head_token_tiles: rf::HEAD_TOKEN_TILES
                .get()
                .map_or(self.head_token_tiles, |v| (v != 0).then_some(v as i32)),
            prefill_tiles: self.prefill_tiles,
            verification_tiles: rf::VERIFY_MX_TILES.get().map_or(self.verification_tiles, |v| v as i32),
            verification_single_upto: rf::VERIFY_MX_TILES_UPTO
                .get()
                .map_or(self.verification_single_upto, |v| v as usize),
        }
    }

    /// `WW_DENSE_GROUPED=1`: independent decode / verification projections
    /// that read the same device input `x` (each its own rows,
    /// `GroupedProjection::row`) in one grouped launch sequence
    /// (`ds_project_grouped`, native/dense.cu). Packed MXFP8 matrices (mode 4)
    /// share one `prepare`, one `mx_project` and one `mx_sum`; FP32/BF16 dots
    /// (modes 5/6, weight-stationary `stable_dot` only) one `stable_dot` and
    /// one `mx_sum`. Each output has the bits of the `linear_dev` call it
    /// replaces (same split count, token tiling, partial layout, rounding).
    ///
    /// `Ok(None)`, with nothing launched or allocated, when the flag is off,
    /// on prompt ingestion, for fewer than two projections, when a matrix is
    /// not uploaded yet (the first step's `linear_dev` uploads it), is
    /// tensor-parallel or on another device, when the modes differ, or when
    /// the kernels cannot share a launch (`ds_project_grouped` returns -2).
    /// The caller then runs `linear_dev` per projection.
    pub(crate) fn linear_dev_grouped(&mut self, x: &Dev, jobs: &[GroupedProjection<'_>]) -> Result<Option<Vec<Dev>>> {
        if !self.dense_grouped_on() || self.target_prefill || jobs.len() < 2 || x.device() != self.device {
            return Ok(None);
        }
        let mut table = Vec::with_capacity(jobs.len());
        let mut mode = None;
        for job in jobs {
            let Some(w) = self.matrices.get(&self.mkey(job.name)) else {
                return Ok(None);
            };
            let fits = job
                .row
                .checked_add(job.batch)
                .and_then(|end| end.checked_mul(w.cols))
                .is_some_and(|end| end <= x.len());
            if w.peer.is_some()
                || !w.full.is_null()
                || w.device != self.device
                || !matches!(w.mode, 4..=6)
                || mode.is_some_and(|m| m != w.mode)
                || job.batch == 0
                || !fits
            {
                return Ok(None);
            }
            mode = Some(w.mode);
            table.push(DenseJob {
                w: w.ptr,
                y: ptr::null_mut(),
                in_offset: (job.row * w.cols).try_into()?,
                rows: w.rows.try_into()?,
                cols: w.cols.try_into()?,
                batch: job.batch.try_into()?,
                round: w.round_output.into(),
                mx_tiles: self.dense_tiles(w.mode, job.batch),
            });
        }
        let mode = mode.context("empty grouped projection")?;
        let ctx = self.contexts[&self.device];
        let n: c_int = table.len().try_into()?;
        let mut growth = 0usize;
        if unsafe { ds_project_grouped(ctx, x.as_ptr(), x.len(), table.as_ptr(), n, mode, &mut growth) } != 0 {
            return Ok(None);
        }
        if growth > 0 {
            self.moe_cache.reserve(self.device, growth)?;
        }
        let mut outs = Vec::with_capacity(jobs.len());
        for (job, entry) in jobs.iter().zip(table.iter_mut()) {
            let mut out = self.buffer(job.batch * entry.rows as usize)?;
            entry.y = out.as_mut_ptr();
            outs.push(out);
        }
        checked(unsafe { ds_project_grouped(ctx, x.as_ptr(), x.len(), table.as_ptr(), n, mode, ptr::null_mut()) })
            .with_context(|| format!("grouped projection {:?}", jobs.iter().map(|j| j.name).collect::<Vec<_>>()))?;
        Ok(Some(outs))
    }

    /// `WW_HC_SIDE_STREAM=1` at boot: create each device's side dense
    /// context in `Runtime::open` (`dense_contexts::eager_hc_devices`), so
    /// cuBLAS's untracked default workspace is allocated before the warm-up
    /// and before any meminfo anchor. Existing contexts are kept.
    fn create_hc_contexts(
        &mut self,
        side_stream: bool,
        fuse_residual: bool,
        graph_mode: u8,
        ws: Option<dense_contexts::Workspace>,
    ) -> Result<()> {
        let devices = dense_contexts::eager_hc_devices(side_stream, fuse_residual, graph_mode, self.devices);
        for &device in &devices {
            if !self.hc_contexts.contains_key(&device) {
                let ctx = create_dense_context(device, dense_contexts::Role::HcSide, ws)?;
                self.hc_contexts.insert(device, ctx);
            }
            // The side stream and its events, also created on first use otherwise.
            let code = dev_hc_side_prepare(device);
            ensure!(code == 0, "hyper-connection side stream on device {device}: CUDA error {code}");
        }
        if !devices.is_empty() {
            checked(dev_set_device(self.device))?;
        }
        Ok(())
    }

    /// This device's side dense context (`WW_HC_SIDE_STREAM`), outside the
    /// side-stream section. Normally created at boot (`create_hc_contexts`);
    /// the lazy creation here is the fallback, and it drops the device's
    /// meminfo anchors (`create_dense_context`).
    pub(crate) fn ensure_hc_context(&mut self) -> Result<()> {
        if !self.hc_contexts.contains_key(&self.device) {
            let ctx = create_dense_context(self.device, dense_contexts::Role::HcSideLazy, dense_contexts::workspace()?)?;
            self.hc_contexts.insert(self.device, ctx);
            checked(dev_set_device(self.device))?;
        }
        Ok(())
    }

    /// Run `f` with the side dense context as this device's context
    /// (`WW_HC_SIDE_STREAM`); the legacy context is restored on every exit.
    pub(crate) fn with_hc_context<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let device = self.device;
        let side = *self
            .hc_contexts
            .get(&device)
            .context("hyper-connection side context not created")?;
        let main = self
            .contexts
            .insert(device, side)
            .context("missing dense context")?;
        let result = f(self);
        self.contexts.insert(device, main);
        result
    }
}

/// `WW_HEAD_PARALLEL_PREFILL=1`: split prompt attention heads across both GPUs.
/// A runtime override (`POST /admin/flags`) wins; it is read per prompt layer
/// and changes only between engine calls, so one prompt chunk sees one value.
pub(crate) fn head_parallel_prefill() -> bool {
    if let Some(on) = crate::runtime_flags::HEAD_PARALLEL_PREFILL.flag() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_HEAD_PARALLEL_PREFILL").as_deref() == Ok("1"))
}

impl Runtime {
    pub(crate) fn buffer_on(&mut self, device: i32, len: usize) -> Result<Dev> {
        let saved = self.device;
        // A buffer on the other device is written or read across the link;
        // it keeps the pooled path (see `decode_arena`).
        let bypass = self.arena_bypass;
        self.arena_bypass = bypass || device != saved;
        self.device = device;
        let result = self.buffer(len);
        self.device = saved;
        self.arena_bypass = bypass;
        checked(dev_set_device(saved))?;
        result
    }

    /// Run `f` with `device` as the runtime's current device.
    pub(crate) fn on_device<T>(
        &mut self,
        device: i32,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let saved = self.device;
        // Work on the other device keeps the pooled path, as in `buffer_on`.
        let bypass = self.arena_bypass;
        self.arena_bypass = bypass || device != saved;
        self.device = device;
        if let Err(error) = checked(dev_set_device(device)) {
            self.arena_bypass = bypass;
            return Err(error);
        }
        let result = f(self);
        self.device = saved;
        self.arena_bypass = bypass;
        checked(dev_set_device(saved))?;
        result
    }

    /// Whether a prompt layer can run head-parallel end to end: the split
    /// and gathered projections are tensor-parallel MXFP8 matrices and the
    /// wide prompt GEMM path (`WW_PREFILL_LT=1`) provides per-group plans.
    /// Tensor-parallel decode attention needs `wq_b` / `wo_b` split and the
    /// grouped `wo_a` already resident (the first eager step loads them).
    pub(crate) fn tp_decode_ready(&self, prefix: &str) -> bool {
        let get = |name: &str| self.matrices.get(&format!("{prefix}.{name}.weight@{}", self.device));
        let split = |name: &str| get(name).is_some_and(|w| w.peer.is_some() && w.mode == 4 && w.device == self.device);
        let grouped = get("wo_a").is_some_and(|w| {
            w.peer.is_none() && w.mode == 4 && w.device == self.device && w.rows.is_multiple_of(8 * 64)
        });
        split("wq_b") && split("wo_b") && grouped
    }

    pub(crate) fn head_parallel_ready(&self, prefix: &str) -> bool {
        static WIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let wide = *WIDE.get_or_init(|| crate::env::var("WW_PREFILL_LT").as_deref() == Ok("1"));
        let split = |name: &str| {
            self.matrices
                .get(&format!("{prefix}.{name}.weight@{}", self.device))
                .is_some_and(|w| w.peer.is_some() && w.mode == 4 && w.device == self.device)
        };
        let grouped = self
            .matrices
            .get(&format!("{prefix}.wo_a.weight@{}", self.device))
            .is_some_and(|w| {
                w.peer.is_none()
                    && w.mode == 4
                    && w.device == self.device
                    && w.rows.is_multiple_of(8 * 64)
            });
        wide && !self.verification && split("wq_b") && split("wo_b") && grouped
    }

    /// `mx_tiles` for a dense projection of `mode` at `batch` rows, as
    /// `linear_dev` chooses it (`dense_mx_tiles`).
    fn dense_tiles(&self, mode: i32, batch: usize) -> i32 {
        dense_mx_tiles(
            self.tile_config(),
            mode,
            self.target_prefill,
            self.verification,
            batch,
        )
    }

    /// Head-parallel prefill: run an output-row tensor-parallel matrix and keep
    /// each half on the device that computed it. `None` when not applicable.
    /// `b16`: the two output halves are BF16 (half the f32 slots each).
    pub(crate) fn linear_dev_split(
        &mut self,
        name: &str,
        x: &Dev,
        batch: usize,
        b16: bool,
    ) -> Result<Option<(Dev, Dev)>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_none()
            || w.mode != 4
            || ((batch <= 128 || self.verification) && !self.decode_tp_active)
            || x.device() != self.device
        {
            return Ok(None);
        }
        ensure!(x.len() == batch * w.cols, "input mismatch at {name}");
        let half = w.rows / 2;
        let peer_device = self.peer_device();
        let elems = if b16 { (batch * half).div_ceil(2) } else { batch * half };
        let mut home = self.buffer(elems)?;
        let mut peer = self.buffer_on(peer_device, elems)?;
        if b16 {
            unsafe {
                ds_dense_y_bf16_once(self.contexts[&self.device]);
                ds_dense_y_bf16_once(self.contexts[&peer_device]);
            }
        }
        // The prompt flag and MX tile count `linear_dev` uses for the gathered
        // projection (prompt chunks: 1 and the prompt tiles, as before), so
        // decode tensor-parallel halves keep its arithmetic at every row count.
        let w = &self.matrices[&key];
        let (prefill, mx_tiles) = (!self.verification, self.dense_tiles(w.mode, batch));
        let (home_ctx, peer_ctx) = (self.contexts[&self.device], self.contexts[&peer_device]);
        let result = match self.parallel.as_mut() {
            Some(parallel) => parallel.project_split(
                &mut self.moe_cache,
                w,
                home_ctx,
                peer_ctx,
                x.as_ptr(),
                home.as_mut_ptr(),
                peer.as_mut_ptr(),
                batch,
                prefill,
                mx_tiles,
            ),
            None => Err(anyhow::anyhow!("missing parallel projection")),
        };
        if result.is_err() && b16 {
            // The one-shot BF16 output flags are consumed only by the
            // projections themselves; a failure before them (staging growth,
            // an unrecovered dense scratch prepare) must not leave them set
            // for the next request's projection on these contexts.
            unsafe {
                ds_dense_y_bf16_clear(home_ctx);
                ds_dense_y_bf16_clear(peer_ctx);
            }
        }
        result.with_context(|| format!("split project {name}"))?;
        Ok(Some((home, peer)))
    }

    /// Head-parallel prefill: an output-row tensor-parallel matrix whose input
    /// columns are split between the devices. `None` when not applicable.
    pub(crate) fn linear_dev_halves(
        &mut self,
        name: &str,
        x_home: &Dev,
        x_peer: &Dev,
        batch: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_none()
            || w.mode != 4
            || ((batch <= 128 || self.verification) && !self.decode_tp_active)
        {
            return Ok(None);
        }
        ensure!(
            x_home.len() == batch * w.cols / 2
                && x_peer.len() == x_home.len()
                && x_home.device() == self.device,
            "input halves mismatch at {name}"
        );
        let peer_device = self.peer_device();
        let mut out = self.buffer(batch * w.rows)?;
        // The prompt flag and MX tile count `linear_dev` uses for the gathered
        // projection (prompt chunks: 1 and the prompt tiles, as before), so
        // decode tensor-parallel halves keep its arithmetic at every row count.
        let w = &self.matrices[&key];
        let (prefill, mx_tiles) = (!self.verification, self.dense_tiles(w.mode, batch));
        self.parallel
            .as_mut()
            .context("missing parallel projection")?
            .project_halves(
                &mut self.moe_cache,
                w,
                self.contexts[&self.device],
                self.contexts[&peer_device],
                x_home.as_ptr(),
                x_peer.as_ptr(),
                out.as_mut_ptr(),
                batch,
                prefill,
                mx_tiles,
            )
            .with_context(|| format!("halves project {name}"))?;
        Ok(Some(out))
    }

    /// Head-parallel prefill: groups [first, first+count) of a grouped matrix
    /// on the current device. `None` when the wide prompt path does not apply.
    pub(crate) fn linear_dev_group_range(
        &mut self,
        name: &str,
        x: &Dev,
        batch: usize,
        groups: usize,
        first: usize,
        count: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_some()
            || w.mode != 4
            || (self.verification && !self.decode_tp_active)
            || w.device != self.device
        {
            return Ok(None);
        }
        let group_rows = w.rows / groups;
        // A BF16 input (half the f32 slots) is read as BF16 by the quantizer.
        let full = batch * count * w.cols;
        let x_b16 = x.len() * 2 == full;
        ensure!(
            (x.len() == full || x_b16) && x.device() == self.device,
            "group range input mismatch at {name}"
        );
        let (rows, cols, mode, round, ptr) = (w.rows, w.cols, w.mode, w.round_output, w.ptr);
        let mut out = self.buffer(batch * group_rows * count)?;
        let shape = DenseShape {
            rows: rows.try_into()?, cols: cols.try_into()?, batch: batch.try_into()?, groups: groups.try_into()?,
            mode, full_rows: rows.try_into()?, prefill: true, lt_only: true,
        };
        prepare_dense_scratch(&mut self.moe_cache, self.contexts[&self.device], self.device, shape, name)?;
        if x_b16 {
            unsafe { ds_dense_x_bf16_once(self.contexts[&self.device]) };
        }
        let status = unsafe {
            ds_project_groups(
                self.contexts[&self.device],
                ptr,
                x.as_ptr(),
                out.as_mut_ptr(),
                rows.try_into()?,
                cols.try_into()?,
                batch.try_into()?,
                groups.try_into()?,
                first.try_into()?,
                count.try_into()?,
                mode,
                round.into(),
                1,
            )
        };
        if status == -2 {
            return Ok(None);
        }
        checked(status).with_context(|| format!("group range {name}"))?;
        Ok(Some(out))
    }

    /// Tensor-parallel decode: a grouped matrix (`wo_a`) with groups
    /// [0, groups/2) applied to `x_home` here and the rest to `x_peer` on the
    /// peer, each half a standalone matrix run through the decode projection.
    /// Each half is launched exactly as `linear_dev` launches the full matrix
    /// (same split-K count from the full row count, same MX tile count and
    /// prompt flag; see `grouped_half_launch`), so every output row is bit-identical
    /// to the single-GPU projection.
    pub(crate) fn tp_grouped_halves(
        &mut self,
        name: &str,
        x_home: &Dev,
        x_peer: &Dev,
        batch: usize,
        groups: usize,
    ) -> Result<(Dev, Dev)> {
        let key = self.mkey(name);
        let (rows, cols, mode, round) = {
            let w = self.matrices.get(&key).context("grouped matrix not resident")?;
            ensure!(w.peer.is_none() && w.mode == 4 && groups.is_multiple_of(2), "unsupported grouped matrix {name}");
            (w.rows, w.cols, w.mode, w.round_output)
        };
        let (owner, peer) = (self.device, self.peer_device());
        let half = rows / 2;
        let full = batch * (groups / 2) * cols;
        ensure!(x_home.len() == full && x_peer.len() == full, "grouped halves input mismatch at {name}");
        let t = self.weights.tensor(name)?;
        let sc = self.weights.tensor(&name.replace(".weight", ".scale"))?;
        if !self.lower_rows.contains_key(&key) {
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            self.moe_cache.reserve(owner, transient)?;
            let mut buf = ptr::null_mut();
            checked(unsafe {
                ds_upload(owner, &mut buf, t.data.as_ptr().cast(), sc.data.as_ptr().cast(), half.try_into()?, cols.try_into()?, mode)
            })
            .with_context(|| format!("upload lower rows of {name}"))?;
            self.lower_rows.insert(key.clone(), buf as usize);
        }
        if !self.upper_rows.contains_key(&key) {
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            let upper = parallel_dense::PeerWeight::upload(
                &mut self.moe_cache, owner, peer, t.data, sc.data.as_ptr().cast(), half, cols, mode, transient,
            )
            .with_context(|| format!("upload upper rows of {name}"))?;
            self.upper_rows.insert(key.clone(), upper);
        }
        let launch = grouped_half_launch(rows, groups)?;
        // The same MX tile count and prompt flag `linear_dev` passes for the
        // full matrix (they select the kernel instance; at decode row counts
        // below 32 the tile count is 1 either way).
        let mx_tiles = self.dense_tiles(mode, batch);
        let prefill = i32::from(!self.verification);
        let mut out_home = self.buffer(batch * half)?;
        let mut out_peer = self.buffer_on(peer, batch * half)?;
        for (dev, ptr, x, out) in [
            (owner, self.lower_rows[&key] as *const c_void, x_home.as_ptr(), out_home.as_mut_ptr()),
            (peer, self.upper_rows[&key].ptr(), x_peer.as_ptr(), out_peer.as_mut_ptr()),
        ] {
            let ctx = self.contexts[&dev];
            let shape = DenseShape {
                rows: launch.rows, cols: cols as i32, batch: batch as i32, groups: launch.groups, mode,
                full_rows: launch.full_rows, prefill: prefill != 0, lt_only: false,
            };
            prepare_dense_scratch(&mut self.moe_cache, ctx, dev, shape, name)?;
            let status = unsafe {
                ds_project(
                    ctx,
                    ptr,
                    x,
                    out,
                    launch.rows,
                    cols as i32,
                    batch as i32,
                    launch.groups,
                    mode,
                    round.into(),
                    prefill,
                    mx_tiles,
                    launch.full_rows,
                )
            };
            checked(unsafe { ds_set_device(owner) })?;
            checked(status).with_context(|| format!("tp grouped half {name} on {dev}"))?;
        }
        Ok((out_home, out_peer))
    }

    /// Head-parallel prefill: the upper half of a grouped matrix's output rows,
    /// computed on the peer from `x_peer` (the upper half of the groups).
    pub(crate) fn linear_dev_upper_groups_on_peer(
        &mut self,
        name: &str,
        x_peer: &Dev,
        batch: usize,
        groups: usize,
    ) -> Result<Option<Dev>> {
        let key = self.mkey(name);
        let Some(w) = self.matrices.get(&key) else {
            return Ok(None);
        };
        if w.peer.is_some()
            || w.mode != 4
            || (self.verification && !self.decode_tp_active)
            || !groups.is_multiple_of(2)
        {
            return Ok(None);
        }
        let (rows, cols, mode, round) = (w.rows, w.cols, w.mode, w.round_output);
        let (owner, peer_device) = (self.device, self.peer_device());
        let half = rows / 2;
        let full = batch * (groups / 2) * cols;
        let x_b16 = x_peer.len() * 2 == full;
        ensure!(
            (x_peer.len() == full || x_b16) && x_peer.device() == peer_device,
            "upper groups input mismatch at {name}"
        );
        if !self.upper_rows.contains_key(&key) {
            let t = self.weights.tensor(name)?;
            let s = self.weights.tensor(&name.replace(".weight", ".scale"))?;
            let transient = 2 * half * cols + half.div_ceil(32) * cols.div_ceil(32);
            let upper = parallel_dense::PeerWeight::upload(
                &mut self.moe_cache,
                owner,
                peer_device,
                t.data,
                s.data.as_ptr().cast(),
                half,
                cols,
                mode,
                transient,
            )
            .with_context(|| format!("upload upper rows of {name}"))?;
            self.upper_rows.insert(key.clone(), upper);
        }
        let mut out = self.buffer_on(peer_device, batch * half)?;
        let ptr = self.upper_rows[&key].ptr();
        let ctx = self.contexts[&peer_device];
        let shape = DenseShape {
            rows: half.try_into()?, cols: cols.try_into()?, batch: batch.try_into()?,
            groups: (groups / 2).try_into()?, mode, full_rows: half.try_into()?, prefill: true, lt_only: true,
        };
        prepare_dense_scratch(&mut self.moe_cache, ctx, peer_device, shape, name)?;
        if x_b16 {
            unsafe { ds_dense_x_bf16_once(ctx) };
        }
        let status = unsafe {
            ds_project_groups(
                ctx,
                ptr,
                x_peer.as_ptr(),
                out.as_mut_ptr(),
                half.try_into()?,
                cols.try_into()?,
                batch.try_into()?,
                (groups / 2).try_into()?,
                0,
                (groups / 2).try_into()?,
                mode,
                round.into(),
                1,
            )
        };
        checked(unsafe { ds_set_device(owner) })?;
        if status == -2 {
            return Ok(None);
        }
        checked(status).with_context(|| format!("upper groups {name}"))?;
        Ok(Some(out))
    }
}

/// Token tiles per block for a packed (MXFP8) verification projection of
/// `batch` rows. `native/dense.cu` only uses more than one tile from 32 rows;
/// there each block decodes a weight fragment once for `8 * tiles` rows, which
/// halves the grid's row dimension. In the C6 404k capture the attention
/// projections' four-tile launches at 33-40 rows took 1.5-2x as long as their
/// one-tile launches at 25-31 rows (owner-phase note 2026-12-06; one tile at
/// 33-40 rows is not measured yet), so `single_upto` returns one tile up to
/// that many rows. The four-tile default comes from the 2026-11-25 prefill
/// sweep and was never qualified for multi-session verification. The tile count does not change any
/// sum: every row is one column of the same `m16n8k16` instruction sequence
/// over the same split-K ranges, summed by `mx_sum` in split order.
pub(crate) fn verification_mx_tiles(configured: i32, single_upto: usize, batch: usize) -> i32 {
    if batch <= single_upto {
        1
    } else {
        configured
    }
}

/// Split-K partitions of a packed MXFP8 decode projection (modes 4 and 7):
/// the Rust mirror of `mx_splits` in `native/dense.cu`, which `ds_project`
/// evaluates on its `full_rows` argument (not on the launched row count).
/// Each output element is the in-order FP32 sum of these partials, so two
/// launches over the same K produce the same bits for a row only if they
/// agree on this count.
#[cfg(test)]
pub(crate) fn mx_splits(full_rows: usize, cols: usize) -> usize {
    (cols / 32).min((512 * 64usize).div_ceil(full_rows)).max(1)
}

/// Launch geometry for one half of a grouped packed matrix (decode
/// tensor-parallel `wo_a`): `rows / 2` rows over `groups / 2` groups, with
/// `full_rows` = the whole matrix's row count so `ds_project` picks the
/// split-K count of the full matrix. With `full_rows = rows / 2` a 4,096-row
/// half of the 8,192 x 4,096 `wo_a` ran 8 splits against the full matrix's 4,
/// which changed the FP32 summation order (docs/notes/r4-6-c1-headsplit-2026-12-06.md).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HalfLaunch {
    pub(crate) rows: i32,
    pub(crate) groups: i32,
    pub(crate) full_rows: i32,
}

pub(crate) fn grouped_half_launch(rows: usize, groups: usize) -> Result<HalfLaunch> {
    ensure!(
        groups >= 2 && groups.is_multiple_of(2) && rows.is_multiple_of(groups) && (rows / groups).is_multiple_of(64),
        "grouped half launch needs an even group count of 64-row multiples ({rows} rows, {groups} groups)"
    );
    Ok(HalfLaunch { rows: (rows / 2).try_into()?, groups: (groups / 2).try_into()?, full_rows: rows.try_into()? })
}

/// The token-tile settings `Runtime::project` chooses from.
#[derive(Clone, Copy)]
pub(crate) struct TileConfig {
    pub(crate) head_row_tiles: bool,
    pub(crate) head_token_tiles: Option<i32>,
    pub(crate) prefill_tiles: i32,
    pub(crate) verification_tiles: i32,
    pub(crate) verification_single_upto: usize,
}

/// `WW_HEAD_TOKEN_TILES` (unset or empty: today's head tiling, i.e.
/// `WW_HEAD_ROW_TILES` for verification and one tile otherwise): the most
/// token tiles (8 rows each) one vocabulary-head CTA covers, 1, 2, 4 or 8.
/// With 8 a 64-row step reads the 331 MB head half once per CTA wave instead
/// of once per 8 or 32 rows. Applies to every `mode` 7 projection (target
/// head, drafter head, prompt logits).
pub(crate) fn head_token_tiles(var: std::result::Result<String, std::env::VarError>) -> Result<Option<i32>> {
    match var {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Ok(v) => match v.trim() {
            "" => Ok(None),
            "1" => Ok(Some(1)),
            "2" => Ok(Some(2)),
            "4" => Ok(Some(4)),
            "8" => Ok(Some(8)),
            _ => anyhow::bail!("WW_HEAD_TOKEN_TILES must be 1, 2, 4 or 8, got {v:?}"),
        },
        Err(e) => anyhow::bail!("WW_HEAD_TOKEN_TILES: {e}"),
    }
}

/// Token tiles of a vocabulary-head projection of `batch` rows under
/// `WW_HEAD_TOKEN_TILES=limit`: the fewest tiles (a power of two) that cover
/// the rows in one CTA, capped at `limit`. Empty tiles would only add MMAs on
/// zero rows. Exact at any count (`mx_project`: each token is one column of
/// the same `m16n8k16` sequence over the same split-K ranges).
pub(crate) fn head_tiles_for(limit: i32, batch: usize) -> i32 {
    let need = batch.div_ceil(8).max(1).next_power_of_two();
    (need.min(limit.max(1) as usize)) as i32
}

/// `WW_VERIFY_MX_TILES` / `WW_PREFILL_MX_TILES`: unset or `1` = 1, `2`, `4`.
pub(crate) fn configured_tiles_value(value: Option<&str>) -> Result<i32> {
    match value {
        Some("4") => Ok(4),
        Some("2") => Ok(2),
        Some("1") | None => Ok(1),
        Some(v) => anyhow::bail!("unsupported MX tile count {v:?}"),
    }
}

/// The boot `WW_STABLE_DOT_WS_R` / `_TB` pair (`Runtime::open`), which a
/// runtime reset restores.
static BOOT_WS_TILES: std::sync::OnceLock<(i32, i32)> = std::sync::OnceLock::new();
pub(crate) fn boot_ws_tiles() -> (i32, i32) {
    *BOOT_WS_TILES.get_or_init(|| {
        stable_dot_ws_tiles(crate::env::var("WW_STABLE_DOT_WS_R"), crate::env::var("WW_STABLE_DOT_WS_TB"))
            .unwrap_or((0, 8))
    })
}

/// `WW_DENSE_GROUPED` (`1` on, unset/`0` off).
pub(crate) fn dense_grouped(var: std::result::Result<String, std::env::VarError>) -> Result<bool> {
    match var.as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Ok("") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => anyhow::bail!("WW_DENSE_GROUPED must be 0 or 1"),
    }
}

/// `WW_STABLE_DOT_WS_R` (unset: 0 = the automatic 8/16 choice; else 4, 8 or
/// 16 rows per CTA) and `WW_STABLE_DOT_WS_TB` (unset: 8; else 4, 8 or 16
/// tokens per CTA) for the weight-stationary `stable_dot`
/// (`WW_STABLE_DOT_WS=1`). Any pair is exact (docs/notes/dense-grouped-launches-2026-12-07.md §5).
pub(crate) fn stable_dot_ws_tiles(
    r: std::result::Result<String, std::env::VarError>,
    tb: std::result::Result<String, std::env::VarError>,
) -> Result<(i32, i32)> {
    let parse = |name: &str, var: std::result::Result<String, std::env::VarError>, unset: i32| -> Result<i32> {
        match var {
            Err(std::env::VarError::NotPresent) => Ok(unset),
            Ok(v) => match v.trim() {
                "" => Ok(unset),
                "4" => Ok(4),
                "8" => Ok(8),
                "16" => Ok(16),
                _ => anyhow::bail!("{name} must be 4, 8 or 16, got {v:?}"),
            },
            Err(e) => anyhow::bail!("{name}: {e}"),
        }
    };
    Ok((parse("WW_STABLE_DOT_WS_R", r, 0)?, parse("WW_STABLE_DOT_WS_TB", tb, 8)?))
}

/// One job of a grouped dense launch (`ds_project_grouped`, native/dense.cu;
/// same layout as its `DsDenseJob`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseJob {
    w: *const c_void,
    y: *mut f32,
    in_offset: i64,
    rows: c_int,
    cols: c_int,
    batch: c_int,
    round: c_int,
    mx_tiles: c_int,
}

/// A projection for [`Runtime::linear_dev_grouped`]: matrix `name` over rows
/// `[row, row + batch)` of the shared input.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GroupedProjection<'a> {
    pub(crate) name: &'a str,
    pub(crate) row: usize,
    pub(crate) batch: usize,
}

/// `mx_tiles` for one dense projection: the vocabulary head (`mode` 7) has its
/// own row-tile rule (`WW_HEAD_TOKEN_TILES` when set, else
/// `WW_HEAD_ROW_TILES`) and ignores both MX tile settings; prompt ingestion
/// (`target_prefill`) takes precedence over verification; everything else
/// (drafter, single-row decode) runs one tile.
pub(crate) fn dense_mx_tiles(
    c: TileConfig,
    mode: i32,
    target_prefill: bool,
    verification: bool,
    batch: usize,
) -> i32 {
    if mode == 7 {
        if let Some(limit) = c.head_token_tiles {
            head_tiles_for(limit, batch)
        } else if c.head_row_tiles && verification {
            match batch {
                0..=8 => 1,
                9..=16 => 2,
                _ => 4,
            }
        } else {
            1
        }
    } else if target_prefill {
        c.prefill_tiles
    } else if verification {
        verification_mx_tiles(c.verification_tiles, c.verification_single_upto, batch)
    } else {
        1
    }
}

/// Parses `WW_VERIFY_MX_TILES_UPTO` (unset or `0`: off). Values 1..=31 are
/// accepted but inert: below 32 rows `native/dense.cu` runs one tile anyway.
pub(crate) fn verification_single_upto_warning(upto: usize) -> Option<String> {
    (1..32).contains(&upto).then(|| {
        format!(
            "warning: WW_VERIFY_MX_TILES_UPTO={upto} has no effect: verification projections \
             below 32 rows already run one token tile (use 0 to disable, or >= 32)"
        )
    })
}

pub(crate) fn verification_single_upto(
    var: std::result::Result<String, std::env::VarError>,
) -> Result<usize> {
    match var {
        Err(std::env::VarError::NotPresent) => Ok(0),
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&n| n <= 4096)
            .with_context(|| format!("WW_VERIFY_MX_TILES_UPTO must be a row count 0..=4096, got {v:?}")),
        Err(e) => anyhow::bail!("WW_VERIFY_MX_TILES_UPTO: {e}"),
    }
}

#[cfg(test)]
impl Runtime {
    /// A runtime over `weights` with two fake devices (0 and 1) and no dense
    /// contexts, for allocator tests under `fake_cuda`.
    fn for_cpu_test(weights: Weights, arena: Option<decode_arena::Config>) -> Self {
        Self::for_cpu_test_v2(weights, arena, None)
    }
    fn for_cpu_test_v2(
        weights: Weights,
        arena: Option<decode_arena::Config>,
        arena2: Option<decode_arena_v2::Config>,
    ) -> Self {
        let devices = [0, 1];
        Self {
            weights: Arc::new(weights),
            device: devices[0],
            moe_cache: MoeCache::default(),
            attention_scratch: Default::default(),
            peer_picks: Default::default(),
            verification: false,
            target_prefill: false,
            moe_y_b16: false,
            tp_index: false,
            peer_prefill_boundary: false,
            home: None,
            session_home: None,
            gpu_pair_pool: false,
            decode_tp_active: false,
            prefill_tiles: 1,
            verification_tiles: 1,
            verification_single_upto: 0,
            head_row_tiles: false,
            head_token_tiles: None,
            dense_grouped: false,
            packed: false,
            parallel: None,
            devices,
            pools: scratch_pools(devices, 1 << 30, arena, arena2),
            scratch_margin: 0,
            scratch_trace: false,
            scratch_preflight: false,
            arena_enabled: arena.is_some(),
            arena_scope: false,
            arena_bypass: false,
            arena2_enabled: arena2.is_some(),
            arena2_step: false,
            arena2_two_homes: false,
            arena2_bypass: false,
            arena2_class: decode_arena_v2::Class::Other,
            arena2_poison: false,
            vectors: HashMap::new(),
            matrices: HashMap::new(),
            upper_rows: HashMap::new(),
            lower_rows: HashMap::new(),
            contexts: HashMap::new(),
            hc_contexts: HashMap::new(),
            graph_cursor: None,
            decode_graphs: Default::default(),
            split_select: HashMap::new(),
            lanes: None,
        }
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        // Graphs reference dense scratch and the router read-back buffer.
        self.decode_graphs.release();
        // The ring stays allocated for the process (later runtimes reuse it);
        // nothing of it is in flight once its copy streams are drained.
        for &device in self.contexts.keys() {
            crate::upload_stream::drain(device);
        }
        for (&device, ctx) in &self.hc_contexts {
            dev_hc_side_drain(device);
            dev_dense_destroy(*ctx);
        }
        for ctx in self.contexts.values() {
            dev_dense_destroy(*ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_allocation(capacity: usize) -> Allocation {
        // Never dereferenced: the paths under test only move it into a pool.
        Allocation { generation: 0, device: 0, ptr: ptr::NonNull::<f32>::dangling().as_ptr(), capacity }
    }

    #[test]
    fn borrowed_dev_drop_neither_pools_nor_frees() {
        let pool = Arc::new(Mutex::new(Pool { limit: 1 << 20, ..Pool::default() }));
        drop(Dev { allocation: Some(fake_allocation(64)), pool: pool.clone(), len: 64, arena: false, slice: None, borrowed: true });
        // A forgotten `forget` would have run `ds_free` on the fake pointer.
        let p = pool.lock().unwrap();
        assert!(p.idle.is_empty());
        assert_eq!(p.elements, 0);
    }

    #[test]
    fn pooled_drops_during_a_graph_recording_wait_for_its_end() {
        let pool = Arc::new(Mutex::new(Pool { limit: 1 << 20, ..Pool::default() }));
        crate::decode_graph::set_capturing_for_test(true);
        drop(Dev { allocation: Some(fake_allocation(64)), pool: pool.clone(), len: 64, arena: false, slice: None, borrowed: false });
        crate::decode_graph::set_capturing_for_test(false);
        assert!(pool.lock().unwrap().idle.is_empty());
        release_capture_drops();
        let mut p = pool.lock().unwrap();
        assert_eq!((p.idle.len(), p.elements), (1, 64));
        // Leave nothing for `Allocation::drop` to free.
        for a in p.idle.drain(..) {
            std::mem::forget(a);
        }
    }

    /// `WW_SPEC_VERIFY_HOIST_Q`: a hoisted half dropped during a decode
    /// graph recording does not join there (no event wait on the capture
    /// stream, no host wait); the join is parked and runs at the release,
    /// with its buffer, after the recording.
    #[test]
    fn hoisted_norm_dropped_during_a_graph_recording_joins_after_it() {
        let pool = Arc::new(Mutex::new(Pool { limit: 1 << 20, ..Pool::default() }));
        let warps = Dev { allocation: Some(fake_allocation(64)), pool: pool.clone(), len: 64, arena: false, slice: None, borrowed: false };
        // Slot 63 of device 15: never taken by a test, so the native join
        // refuses it without a CUDA call.
        crate::decode_graph::set_capturing_for_test(true);
        drop(HoistedNorm { device: 15, slot: 63, rows_q: 1, tq: 1., warps });
        crate::decode_graph::set_capturing_for_test(false);
        assert_eq!(CAPTURE_JOINS.with(|j| j.borrow().clone()), vec![(15, 63)]);
        assert!(pool.lock().unwrap().idle.is_empty());
        release_capture_drops();
        assert!(CAPTURE_JOINS.with(|j| j.borrow().is_empty()));
        let mut p = pool.lock().unwrap();
        assert_eq!(p.idle.len(), 1);
        for a in p.idle.drain(..) {
            std::mem::forget(a);
        }
    }

    #[test]
    fn scratch_preflight_gate_uses_rounded_capacity_and_skips_async_or_disabled() {
        assert!(!needs_scratch_preflight(true, LARGE_SCRATCH_BYTES - 1, false));
        assert!(needs_scratch_preflight(true, LARGE_SCRATCH_BYTES, false));
        assert!(!needs_scratch_preflight(false, LARGE_SCRATCH_BYTES, false));
        assert!(!needs_scratch_preflight(true, LARGE_SCRATCH_BYTES * 2, true));
        let len = LARGE_SCRATCH_BYTES / size_of::<f32>() - 1;
        assert!(needs_scratch_preflight(true, class_capacity(len) * size_of::<f32>(), false));
    }

    #[test]
    fn cached_scratch_lifetime_fence_follows_native_cross_device_tracking() {
        assert!(!scratch_lifetime_fencing_enabled(false, false));
        assert!(scratch_lifetime_fencing_enabled(false, true));
        assert!(scratch_lifetime_fencing_enabled(true, false));
        assert!(scratch_lifetime_fencing_enabled(true, true));
        assert!(free_all_devices_tracking("1"));
        assert!(free_all_devices_tracking("1 "));
        assert!(!free_all_devices_tracking(" 1"));
        assert!(!free_all_devices_tracking("0"));
    }

    #[test]
    fn scratch_preflight_reclaims_a_fitting_idle_buffer_and_does_not_retry_a_failed_free() {
        let mut pool = Pool::default();
        for capacity in [20, 40, 10] {
            pool.idle.push(Allocation { device: 0, generation: 0, ptr: ptr::null_mut(), capacity });
            pool.elements += capacity;
        }
        assert_eq!(pool.reclaim_drained_plain(41, |_| Ok(())).unwrap(), Some(80));
        assert_eq!(pool.elements, 50);
        assert!(pool.reclaim_drained_plain(200, |_| anyhow::bail!("failed free")).is_err());
        assert_eq!((pool.elements, pool.idle.len(), pool.idle[0].capacity), (10, 1, 10));
        assert_eq!(pool.reclaim_drained_plain(200, |_| Ok(())).unwrap(), Some(40));
        assert_eq!(pool.reclaim_drained_plain(200, |_| panic!("no pointer to free")).unwrap(), None);
    }

    #[test]
    fn batched_reclaim_frees_the_same_buffers_behind_one_fence() {
        let _fake = fake_cuda::enable();
        // Same idle pool contents, reclaimed per buffer and as one batch.
        let fill = || {
            let mut pool = Pool { limit: usize::MAX, ..Pool::default() };
            let mut pointers = Vec::new();
            for capacity in [4096usize, 1 << 18, 640, 1 << 20, 77, 1 << 16] {
                let mut raw = ptr::null_mut();
                assert_eq!(dev_alloc_f32(0, &mut raw, capacity), 0);
                pool.idle.push(Allocation { device: 0, generation: 0, ptr: raw, capacity });
                pool.elements += capacity;
                pointers.push(raw as usize);
            }
            (pool, pointers)
        };
        let want = ((1 << 20) + (1 << 16) + 77) * 4;
        let (mut plain, plain_ptrs) = fill();
        let (mut batched, batched_ptrs) = fill();
        let batches = fake_cuda::batches();
        fake_cuda::take_freed();
        let got_plain = plain.reclaim_mode(want, false, false, true);
        let freed_plain = fake_cuda::take_freed();
        assert_eq!(fake_cuda::batches(), batches, "per-buffer mode never batches");
        let waited = fake_cuda::waited_batches();
        let got_batched = batched.reclaim_mode(want, false, true, true);
        let freed_batched = fake_cuda::take_freed();
        assert_eq!(fake_cuda::batches(), batches + 1, "one fence for the whole reclaim");
        assert_eq!(fake_cuda::waited_batches(), waited + 1, "a measured reclaim polls its fence");
        assert_eq!(got_plain, got_batched);
        assert_eq!((plain.elements, plain.idle.len()), (batched.elements, batched.idle.len()));
        // Same victims (by pool position) in the same order.
        let index = |ptrs: &[usize], freed: &[usize]| -> Vec<usize> {
            freed.iter().map(|p| ptrs.iter().position(|q| q == p).unwrap()).collect()
        };
        assert_eq!(index(&plain_ptrs, &freed_plain), vec![5, 4, 3]);
        assert_eq!(index(&plain_ptrs, &freed_plain), index(&batched_ptrs, &freed_batched));
        // Pressure passes (no re-measure) batch without the poll window.
        let (mut pressure, _) = fill();
        let waited = fake_cuda::waited_batches();
        assert_eq!(pressure.reclaim_mode(want, false, true, false), got_batched);
        assert_eq!(fake_cuda::waited_batches(), waited);
        assert_eq!(fake_cuda::batches(), batches + 2);
        fake_cuda::take_freed();
        pressure.trim();
        fake_cuda::take_freed();
        // A single victim takes the per-buffer path.
        assert_eq!(batched.reclaim_mode(1, false, true, true), 640 * 4);
        assert_eq!(fake_cuda::batches(), batches + 2);
        assert_eq!(index(&batched_ptrs, &fake_cuda::take_freed()), vec![2]);
        let trimmed = batched.elements * 4;
        assert_eq!(batched.trim(), trimmed);
        assert_eq!(fake_cuda::take_freed().len(), 2);
        plain.trim();
        fake_cuda::take_freed();
    }

    #[test]
    fn decode_arena_survives_reclaim_and_trim_and_waits_for_readers() -> Result<()> {
        use decode_arena::class;
        let null = ptr::null_mut();
        let arena_limit = 1 << 24;
        let pool = Arc::new(Mutex::new(Pool {
            limit: usize::MAX,
            arena: decode_arena::DecodeArena::new(0, decode_arena::Config { limit: arena_limit, idle_steps: 0 }),
            ..Pool::default()
        }));
        // Two decode buffers admitted as `buffer` grows the arena, then
        // dropped; one ordinary pooled transient for contrast.
        for capacity in [class(5_000), class(70_000)] {
            assert!(pool.lock().unwrap().arena.admit(capacity, capacity).0);
            drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: null, capacity }),
                pool: pool.clone(), len: capacity, arena: true, slice: None,
                borrowed: false, });
        }
        drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: null, capacity: 1000 }),
            pool: pool.clone(), len: 1000, arena: false, slice: None,
            borrowed: false, });
        let mut p = pool.lock().unwrap();
        assert_eq!((p.arena.idle_len(), p.idle.len()), (2, 1));
        // The expert cache's reclaim and the post-prompt trim see only the pool.
        assert_eq!(p.reclaim(usize::MAX), 4000);
        assert_eq!(p.trim(), 0);
        assert_eq!(p.arena.idle_len(), 2);
        // Returned arena buffers are quarantined until a reader snapshot of
        // every stream completes: no hit without one.
        assert!(p.arena_checkout(5_000, |_| Ok(()))?.is_none());
        let mut hit = None;
        for _ in 0..16 {
            hit = p.arena_checkout(5_000, |epoch| {
                epoch.advance(|| Ok(ScratchFence::default()), |_| Ok(true))
            })?;
            if hit.is_some() {
                break;
            }
        }
        let hit = hit.context("arena buffer never left quarantine")?;
        assert_eq!(hit.capacity, class(5_000), "best fit, not the 70k buffer");
        // Last-resort release frees idle arena buffers only.
        assert_eq!(p.release_arena_idle(), class(70_000) * size_of::<f32>());
        assert_eq!(p.arena.idle_len(), 0);
        drop(p);
        // A live arena buffer released as session storage leaves the arena.
        let live = Dev { allocation: Some(hit), pool: pool.clone(), len: 5_000, arena: true, slice: None, borrowed: false };
        live.release();
        assert_eq!(pool.lock().unwrap().arena.idle_len(), 0);
        assert!(pool.lock().unwrap().arena.admit(arena_limit, arena_limit).0, "all arena bytes were returned");
        Ok(())
    }

    /// `WW_TRANSIENT_FLOOR_MIB`: optimistic (`WW_RESERVE_ON_FAIL=1`) buffers
    /// reserve first while a floor is set, and the scratch recovery margin is
    /// raised to it; off, both are today's rule.
    #[test]
    fn transient_floor_reserves_optimistic_buffers_and_raises_the_scratch_margin() {
        let mib = 1 << 20;
        assert!(reserve_first(false, false, 0));
        assert!(!reserve_first(true, false, 0));
        assert!(!reserve_first(false, true, 0));
        assert!(reserve_first(true, false, 1536 * mib));
        assert!(!reserve_first(true, true, 1536 * mib), "large scratch keeps its preflight");
        assert_eq!(scratch_margin_now(512 * mib, 0), 512 * mib);
        assert_eq!(scratch_margin_now(512 * mib, 1536 * mib), 1536 * mib);
        assert_eq!(scratch_margin_now(2048 * mib, 1536 * mib), 2048 * mib);
    }

    #[test]
    fn plain_scratch_margin_checks_units_and_target() {
        use std::env::VarError;
        let mib = 1 << 20;
        assert_eq!(scratch_recovery_margin(Err(VarError::NotPresent)).unwrap(), 64 * mib);
        assert_eq!(scratch_recovery_margin(Ok("0".into())).unwrap(), 0);
        let margin = scratch_recovery_margin(Ok("1024".into())).unwrap();
        assert_eq!(scratch_recovery_target(1536 * mib, margin).unwrap(), 2560 * mib);
        for raw in ["", "-1", "1.5", "2GiB", "x"] {
            assert!(scratch_recovery_margin(Ok(raw.into())).is_err());
        }
        assert!(scratch_recovery_margin(Ok((usize::MAX / mib + 1).to_string())).is_err());
        assert!(scratch_recovery_target(usize::MAX - margin + 1, margin).is_err());
    }

    #[test]
    fn plain_scratch_recovery_retries_only_malloc_oom() {
        use ScratchAttempt::*;
        for (optimistic, codes, expected) in [
            (true, &[0][..], &[Initial][..]),
            (true, &[-1], &[Initial]),
            (true, &[2, 0], &[Initial, Reservation]),
            (true, &[2, -1], &[Initial, Reservation]),
            (true, &[2, 2, 0], &[Initial, Reservation, Physical]),
            (true, &[2, 2, 2], &[Initial, Reservation, Physical]),
            (false, &[2, 0], &[Initial, Physical]),
            (false, &[0], &[Initial]),
        ] {
            let mut attempts = Vec::new();
            let result = allocate_plain_scratch(optimistic, |attempt| {
                let code = codes[attempts.len()];
                attempts.push(attempt);
                Ok(code)
            });
            assert_eq!(attempts, expected);
            assert_eq!(result.is_ok(), codes.last() == Some(&0));
        }
        let result = allocate_plain_scratch(true, |attempt| match attempt {
            Initial => Ok(2),
            Reservation => anyhow::bail!("retirement failed"),
            Physical => panic!("retried a failed reservation"),
        });
        assert_eq!(result.unwrap_err().to_string(), "retirement failed");
    }

    #[test]
    fn validates_transient_limit_in_bytes() {
        use std::env::VarError;
        assert_eq!(
            transient_pool_limit(Err(VarError::NotPresent)).unwrap(),
            64 << 20
        );
        assert_eq!(transient_pool_limit(Ok("0".into())).unwrap(), 0);
        assert!(transient_pool_limit(Ok("invalid".into())).is_err());
        assert!(transient_pool_limit(Ok((usize::MAX / (1 << 20) + 1).to_string())).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            assert!(
                transient_pool_limit(Err(VarError::NotUnicode(std::ffi::OsString::from_vec(
                    vec![0xff]
                ))))
                .is_err()
            );
        }
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs"]
    fn peer_boundary_copies_residual_bits_before_source_pool_reuse() -> Result<()> {
        let mut rt = Runtime::open(Path::new(&crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.peer_prefill_boundary = true;
        rt.target_prefill = true;
        let bits = [0x80000000, 0x7fc00123, 0xff800000, 0x3f800001, 0];
        let values: Vec<_> = bits
            .iter()
            .copied()
            .map(f32::from_bits)
            .cycle()
            .take(262145)
            .collect();
        for (home, other) in [(0, 20), (20, 0)] {
            rt.layer(home)?;
            let input = rt.to_device(&values)?;
            rt.layer(other)?;
            let out = rt.move_activation(input)?;
            rt.layer(home)?;
            let _reuse = rt.to_device(&vec![0.; values.len()])?;
            let actual = rt.to_host(&out)?;
            assert!(actual
                .iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        Ok(())
    }

    #[test]
    fn scratch_oom_reuses_retired_and_oversize_only_after_successful_fence() -> Result<()> {
        let mut pool = Pool { limit: usize::MAX, ..Default::default() };
        let generation = pool.epoch.retire();
        pool.idle.push(Allocation { generation, device: 0, ptr: ptr::null_mut(), capacity: 100_000 });
        pool.elements = 100_000;
        assert!(pool.checkout(40_000, |_| panic!("oversize fits normal checkout"))?.is_none());
        assert!(pool.reuse_after_oom(40_000, || anyhow::bail!("reader failed")).is_err());
        assert_eq!(pool.elements, 100_000);
        let mut waits = 0;
        let reused = pool.reuse_after_oom(40_000, || { waits += 1; Ok(()) })?.unwrap();
        assert_eq!((waits, reused.capacity, pool.elements), (1, 100_000, 0));
        pool.idle.push(reused);
        pool.elements = 100_000;
        assert!(pool.reuse_after_oom(100_001, || panic!("unusable size"))?.is_none());
        assert_eq!(pool.trim_after_oom(|_, pointers| { assert_eq!(pointers.len(), 1); Ok(()) })?, 400_000);
        assert!(pool.idle.is_empty());
        Ok(())
    }

    #[test]
    fn scratch_oom_wait_covers_siblings_but_excludes_new_returns() -> Result<()> {
        let mut pool = Pool::default();
        let add = |pool: &mut Pool, capacity| {
            let generation = pool.epoch.retire();
            pool.idle.push(Allocation { generation, device: 0, ptr: ptr::null_mut(), capacity });
            pool.elements += capacity;
        };
        add(&mut pool, 4);
        add(&mut pool, 8);
        assert!(pool.reuse_after_oom(4, || anyhow::bail!("failed wait")).is_err());
        assert!(pool.idle.iter().all(|a| a.generation > pool.epoch.completed()));
        let mut waits = 0;
        assert!(pool.reuse_after_oom(4, || { waits += 1; Ok(()) })?.is_some());
        add(&mut pool, 16);
        assert!(pool.reuse_after_oom(8, || panic!("covered sibling waited twice"))?.is_some());
        assert!(pool.reuse_after_oom(16, || { waits += 1; Ok(()) })?.is_some());
        assert_eq!(waits, 2);
        Ok(())
    }

    #[test]
    fn scratch_oom_preserves_singleton_retirement_error_and_transfers_ownership_once() {
        let mut pool = Pool::default();
        pool.idle.push(Allocation { generation: 0, device: 1, ptr: ptr::null_mut(), capacity: 8 });
        pool.elements = 8;
        let result = pool.trim_after_oom(|device, pointers| {
            assert_eq!((device, pointers.len()), (1, 1));
            anyhow::bail!("injected singleton retirement failure")
        }).map(|_| panic!("allocation retried after failed retirement"));
        assert_eq!(result.unwrap_err().to_string(), "injected singleton retirement failure");
        assert_eq!(pool.elements, 0);
        assert_eq!(pool.trim_after_oom(|_, _| panic!("double retirement")).unwrap(), 0);
    }

    #[test]
    #[ignore = "requires WW_ASYNC_TRANSIENTS=1 and two CUDA devices"]
    fn cuda_scratch_oom_waits_for_peer_before_reusing_retired_buffer() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(stream: *mut c_void, callback: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
        }
        extern "C" fn finish(data: *mut c_void) {
            let finished = unsafe { Arc::from_raw(data.cast::<AtomicBool>()) };
            std::thread::sleep(std::time::Duration::from_millis(25));
            finished.store(true, Ordering::SeqCst);
        }
        ensure!(async_transients(), "requires async scratch");
        let owner: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = crate::env::var("WW_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");
        let capacity = 4 << 20;
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let mut pool = Pool { limit: capacity, ..Default::default() };
        let generation = pool.epoch.retire();
        pool.idle.push(Allocation { generation, device: owner, ptr: raw, capacity });
        pool.elements = capacity;
        checked(unsafe { ds_set_device(peer) })?;
        let finished = Arc::new(AtomicBool::new(false));
        let ticket = Arc::into_raw(finished.clone());
        let rc = unsafe { cudaLaunchHostFunc(ptr::null_mut(), finish, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue delayed peer reader ({rc})");
        }
        let reused = pool.reuse_after_oom(capacity, || ScratchFence::wait(owner))?.unwrap();
        assert!(finished.load(Ordering::SeqCst));
        assert_eq!(reused.ptr, raw);
        assert_eq!(pool.elements, 0);
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_FREE_ALL_DEVICES=1 and two CUDA devices"]
    fn cuda_plain_scratch_pool_does_not_reuse_while_peer_side_stream_reads() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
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
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            crate::env::var("WW_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = crate::env::var("WW_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        let capacity = 1 << 20;
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let source_allocation = Allocation { generation: 0, device: owner, ptr: raw, capacity };
        checked(unsafe { ds_fill_bytes(owner, source_allocation.ptr.cast(), size_of::<f32>(), 0x2a) })?;
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };
        let pool = Arc::new(Mutex::new(Pool { limit: capacity, ..Pool::default() }));
        let source = Dev {
            allocation: Some(source_allocation),
            pool: pool.clone(),
            len: capacity,
            arena: false,
            slice: None,
            borrowed: false,
        };

        // Declared after the acquired resources so an error first opens this
        // gate, then lets the stream, peer destination and cached source drain.
        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");

        let copy_status = unsafe {
            cudaMemcpyPeerAsync(
                peer_copy.raw,
                peer,
                source.allocation.as_ref().expect("source is live").ptr.cast(),
                owner,
                size_of::<f32>(),
                stream.raw,
            )
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");
        // The callback blocks this stream, so the already queued DMA read is
        // pending when dropping the source records its retirement snapshot.
        drop(source);

        let attempt = (|| -> Result<Option<Allocation>> {
            let mut early = None;
            for _ in 0..32 {
                let checkout = pool.lock().unwrap_or_else(|e| e.into_inner()).checkout(capacity, |epoch| {
                    epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
                })?;
                if checkout.is_some() {
                    early = checkout;
                    break;
                }
            }
            Ok(early)
        })();
        // Always release the callback before propagating a checkout/copy error;
        // an owner-side retirement stream may be waiting for this peer stream.
        gate.1.store(true, Ordering::SeqCst);
        let early = attempt?;

        let premature_reuse = early.is_some();
        let mut reused = early;
        for _ in 0..5000 {
            if reused.is_some() {
                break;
            }
            reused = pool.lock().unwrap_or_else(|e| e.into_inner()).checkout(capacity, |epoch| {
                epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
            })?;
            if reused.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let same_address = reused.as_ref().is_some_and(|a| a.ptr == raw);
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        if let Some(allocation) = reused {
            drop(Dev { allocation: Some(allocation), pool: pool.clone(), len: capacity, arena: false, slice: None, borrowed: false });
        }
        pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
        ensure!(!premature_reuse, "pool reissued scratch while peer side-stream read was pending");
        ensure!(same_address, "pool did not reuse the retired allocation after the side-stream fence");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed the scratch contents: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_FREE_ALL_DEVICES=1 and two CUDA devices"]
    // `WW_FREE_BATCH`: a batched reclaim must not free any buffer while a
    // registered side stream of the peer GPU still reads one of them (the one
    // shared fence covers every buffer of the batch). Run (GPU agent, both
    // inference GPUs idle):
    // WW_FREE_ALL_DEVICES=1 WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    //   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    //   cuda_batched_reclaim_waits_for_peer_side_stream -- --ignored
    fn cuda_batched_reclaim_waits_for_peer_side_stream() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
            fn ds_free_deferred_pending(device: i32) -> usize;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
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
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            crate::env::var("WW_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = crate::env::var("WW_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        // Four idle buffers on the owner; the peer side stream reads the first.
        let capacity = 1 << 18;
        let mut pool = Pool { limit: usize::MAX, ..Pool::default() };
        let mut first = ptr::null_mut();
        for i in 0..4 {
            let mut raw = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
            if i == 0 {
                first = raw;
                checked(unsafe { ds_fill_bytes(owner, raw.cast(), size_of::<f32>(), 0x2a) })?;
            }
            pool.idle.push(Allocation { generation: 0, device: owner, ptr: raw, capacity });
            pool.elements += capacity;
        }
        // The read buffer is the oldest idle entry (popped last): the other
        // three ride on the same fence and must wait for it too.
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };

        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");
        let copy_status = unsafe {
            cudaMemcpyPeerAsync(peer_copy.raw, peer, first.cast(), owner, size_of::<f32>(), stream.raw)
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");

        let baseline = unsafe { ds_free_deferred_pending(owner) };
        let held = (|| -> Result<Vec<usize>> {
            let reclaimed = pool.reclaim_mode(usize::MAX, false, true, true);
            ensure!(reclaimed == 4 * capacity * size_of::<f32>(), "reclaimed {reclaimed} bytes");
            let mut pending = Vec::new();
            for _ in 0..50 {
                unsafe { ds_free_collect(owner, 0) };
                pending.push(unsafe { ds_free_deferred_pending(owner) });
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            Ok(pending)
        })();
        gate.1.store(true, Ordering::SeqCst);
        let held = held?;
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut drained = false;
        for _ in 0..5000 {
            unsafe { ds_free_collect(owner, 0) };
            if unsafe { ds_free_deferred_pending(owner) } <= baseline {
                drained = true;
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        ensure!(
            held.iter().all(|&n| n == baseline + 4),
            "a batched buffer was freed while the peer side stream still read it: pending {held:?}, baseline {baseline}"
        );
        ensure!(drained, "the batch was not freed after the reader finished");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_FREE_ALL_DEVICES=1 and two CUDA devices"]
    // The pooled-scratch regression above with the buffer owned by the decode
    // arena: a returned arena buffer must not be reissued while a peer side
    // stream still reads it. Run (GPU agent, both inference GPUs idle):
    // WW_FREE_ALL_DEVICES=1 WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    //   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    //   cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads -- --ignored
    fn cuda_decode_arena_does_not_reuse_while_peer_side_stream_reads() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(
                stream: *mut c_void,
                callback: extern "C" fn(*mut c_void),
                data: *mut c_void,
            ) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        }
        type Gate = (AtomicBool, AtomicBool, AtomicBool);
        extern "C" fn hold_reader(data: *mut c_void) {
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
        struct ReleaseReader(Arc<Gate>);
        impl Drop for ReleaseReader {
            fn drop(&mut self) {
                self.0.1.store(true, Ordering::SeqCst);
            }
        }
        struct TrackedStream {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TrackedStream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.device);
                    ds_tracked_stream_destroy(self.raw);
                }
            }
        }
        struct TestBuffer {
            device: i32,
            raw: *mut c_void,
        }
        impl Drop for TestBuffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.device, self.raw) };
            }
        }

        ensure!(!async_transients(), "test requires plain scratch allocations");
        ensure!(
            crate::env::var("WW_FREE_ALL_DEVICES").is_ok_and(|v| free_all_devices_tracking(&v)),
            "test requires cross-device lifetime tracking"
        );
        let owner: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = crate::env::var("WW_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");

        let mut stream = ptr::null_mut();
        checked(unsafe { ds_set_device(peer) })?;
        let mut peer_capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut peer_capable, peer, owner) })?;
        ensure!(peer_capable != 0, "test GPUs do not support peer access");
        let peer_access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        const PEER_ACCESS_ALREADY_ENABLED: i32 = 704;
        if peer_access != 0 && peer_access != PEER_ACCESS_ALREADY_ENABLED {
            anyhow::bail!("could not enable peer access ({peer_access})");
        }
        if peer_access == PEER_ACCESS_ALREADY_ENABLED {
            unsafe { cudaGetLastError() };
        }
        checked(unsafe { ds_tracked_stream_create(&mut stream, 1) })?;
        let stream = TrackedStream { device: peer, raw: stream };

        let capacity = decode_arena::class(1 << 20);
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(owner, &mut raw, capacity) })?;
        let source_allocation = Allocation { generation: 0, device: owner, ptr: raw, capacity };
        checked(unsafe { ds_fill_bytes(owner, source_allocation.ptr.cast(), size_of::<f32>(), 0x2a) })?;
        checked(unsafe { ds_set_device(owner) })?;
        let init_sync = unsafe { cudaDeviceSynchronize() };
        ensure!(init_sync == 0, "could not initialize scratch contents ({init_sync})");
        let mut peer_copy = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut peer_copy, 1) })?;
        let peer_copy = TestBuffer { device: peer, raw: peer_copy.cast() };
        let pool = Arc::new(Mutex::new(Pool {
            limit: capacity,
            arena: decode_arena::DecodeArena::new(owner, decode_arena::Config { limit: capacity, idle_steps: 0 }),
            ..Pool::default()
        }));
        ensure!(pool.lock().unwrap_or_else(|e| e.into_inner()).arena.admit(capacity, capacity).0, "arena admission");
        let source = Dev {
            allocation: Some(source_allocation),
            pool: pool.clone(),
            len: capacity,
            arena: true,
            slice: None,
            borrowed: false,
        };

        // Declared after the acquired resources so an error first opens this
        // gate, then lets the stream, peer destination and cached source drain.
        let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
        let _release = ReleaseReader(gate.clone());
        let ticket = Arc::into_raw(gate.clone());
        let rc = unsafe { cudaLaunchHostFunc(stream.raw, hold_reader, ticket.cast_mut().cast()) };
        if rc != 0 {
            drop(unsafe { Arc::from_raw(ticket) });
            anyhow::bail!("could not enqueue held peer side-stream read ({rc})");
        }
        for _ in 0..5000 {
            if gate.0.load(Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        ensure!(gate.0.load(Ordering::SeqCst), "peer stream callback did not start");

        let copy_status = unsafe {
            cudaMemcpyPeerAsync(
                peer_copy.raw,
                peer,
                source.allocation.as_ref().expect("source is live").ptr.cast(),
                owner,
                size_of::<f32>(),
                stream.raw,
            )
        };
        ensure!(copy_status == 0, "could not enqueue delayed peer read ({copy_status})");
        // The callback blocks this stream, so the already queued DMA read is
        // pending when dropping the source records its retirement snapshot.
        drop(source);

        let attempt = (|| -> Result<Option<Allocation>> {
            let mut early = None;
            for _ in 0..32 {
                let checkout = pool.lock().unwrap_or_else(|e| e.into_inner()).arena_checkout(capacity, |epoch| {
                    epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
                })?;
                if checkout.is_some() {
                    early = checkout;
                    break;
                }
            }
            Ok(early)
        })();
        // Always release the callback before propagating a checkout/copy error;
        // an owner-side retirement stream may be waiting for this peer stream.
        gate.1.store(true, Ordering::SeqCst);
        let early = attempt?;

        let premature_reuse = early.is_some();
        let mut reused = early;
        for _ in 0..5000 {
            if reused.is_some() {
                break;
            }
            reused = pool.lock().unwrap_or_else(|e| e.into_inner()).arena_checkout(capacity, |epoch| {
                epoch.advance(|| ScratchFence::record(owner), ScratchFence::ready)
            })?;
            if reused.is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        let same_address = reused.as_ref().is_some_and(|a| a.ptr == raw);
        let stream_status = unsafe { cudaStreamSynchronize(stream.raw) };
        ensure!(stream_status == 0, "peer copy stream failed ({stream_status})");
        ensure!(!gate.2.load(Ordering::SeqCst), "held peer callback exceeded its timeout");
        let mut observed = 0f32;
        checked(unsafe { ds_copy_f32(peer, &mut observed, peer_copy.raw.cast(), 1, 1) })?;
        if let Some(allocation) = reused {
            drop(Dev { allocation: Some(allocation), pool: pool.clone(), len: capacity, arena: true, slice: None, borrowed: false });
        }
        pool.lock().unwrap_or_else(|e| e.into_inner()).release_arena_idle();
        ensure!(!premature_reuse, "arena reissued scratch while peer side-stream read was pending");
        ensure!(same_address, "arena did not reuse the retired allocation after the side-stream fence");
        ensure!(
            observed.to_ne_bytes() == [0x2a; 4],
            "peer read changed the scratch contents: {:02x?}",
            observed.to_ne_bytes()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires two CUDA devices with peer access"]
    // Model-free canary for `WW_DECODE_ARENA=2`'s reuse rule. A peer copy
    // engine reads slice A on a non-blocking peer stream, held behind a
    // host-function gate. A is dropped and the same bytes are handed out
    // as B, which the owner NaN-fills on its main stream before the gate
    // opens.
    // (a) Negative control, no join: the delayed peer read sees NaN, i.e. the
    //     harness can see a premature reuse.
    // (b) Joined, as every arena-served off-stream use is (the owner's main
    //     stream waits on an event recorded after the peer copy, before the
    //     drop): the peer read sees A's contents.
    // Run (GPU agent, both inference GPUs idle):
    // WW_TEST_DEVICE=0 WW_TEST_PEER=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    //   nice -n 19 env CUDA_HOME=/usr/local/cuda WW_FLASHINFER_DIR=/home/theo/.cache/flashinfer-946200de-handoff \
    //   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    //   cuda_decode_arena_v2_peer_read_needs_a_join_before_drop -- --ignored
    fn cuda_decode_arena_v2_peer_read_needs_a_join_before_drop() -> Result<()> {
        use std::sync::atomic::{AtomicBool, Ordering};
        unsafe extern "C" {
            fn cudaLaunchHostFunc(stream: *mut c_void, callback: extern "C" fn(*mut c_void), data: *mut c_void) -> i32;
            fn cudaDeviceCanAccessPeer(can_access: *mut i32, device: i32, peer: i32) -> i32;
            fn cudaDeviceEnablePeerAccess(peer: i32, flags: u32) -> i32;
            fn cudaDeviceSynchronize() -> i32;
            fn cudaGetLastError() -> i32;
            fn cudaMemcpyPeerAsync(
                dst: *mut c_void,
                dst_device: i32,
                src: *const c_void,
                src_device: i32,
                bytes: usize,
                stream: *mut c_void,
            ) -> i32;
            fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
            fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
            fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
            fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
            fn cudaEventDestroy(event: *mut c_void) -> i32;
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
        struct Stream(i32, *mut c_void);
        impl Drop for Stream {
            fn drop(&mut self) {
                unsafe {
                    ds_set_device(self.0);
                    ds_tracked_stream_destroy(self.1);
                }
            }
        }
        struct Buffer(i32, *mut c_void);
        impl Drop for Buffer {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1) };
            }
        }
        const N: usize = 1 << 16;
        const FILL: u8 = 0x3f;
        let owner: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = crate::env::var("WW_TEST_PEER")?.parse()?;
        ensure!(owner != peer, "test requires different devices");
        checked(unsafe { ds_set_device(peer) })?;
        let mut capable = 0;
        checked(unsafe { cudaDeviceCanAccessPeer(&mut capable, peer, owner) })?;
        ensure!(capable != 0, "test GPUs do not support peer access");
        let access = unsafe { cudaDeviceEnablePeerAccess(owner, 0) };
        if access == 704 {
            unsafe { cudaGetLastError() };
        } else {
            ensure!(access == 0, "could not enable peer access ({access})");
        }
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_tracked_stream_create(&mut raw, 1) })?; // non-blocking
        let stream = Stream(peer, raw);
        let mut dst = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(peer, &mut dst, N) })?;
        let dst = Buffer(peer, dst.cast());

        let thread = std::thread::current().id();
        let mut outcomes = Vec::new();
        for joined in [false, true] {
            let chunk_bytes = 1 << 20;
            let pool = Arc::new(Mutex::new(Pool {
                arena2: decode_arena_v2::Arena::new(
                    owner,
                    decode_arena_v2::Config { limit: chunk_bytes, max_slice: chunk_bytes },
                ),
                ..Pool::default()
            }));
            let mut chunk = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(owner, &mut chunk, chunk_bytes / 4) })?;
            let take = |pool: &Arc<Mutex<Pool>>| -> Result<Dev> {
                let (fit, slice) = pool.lock().unwrap().arena2.allocate(N, decode_arena_v2::Class::Other, thread);
                let decode_arena_v2::Fit::Slice(ptr) = fit else { anyhow::bail!("arena did not serve the slice: {fit:?}") };
                Ok(Dev {
                    allocation: Some(Allocation { generation: 0, device: owner, ptr, capacity: N }),
                    pool: pool.clone(),
                    len: N,
                    arena: false,
                    slice,
                    borrowed: false,
                })
            };
            {
                let mut p = pool.lock().unwrap();
                p.arena2.add_chunk(Allocation { generation: 0, device: owner, ptr: chunk, capacity: chunk_bytes / 4 });
                p.arena2.begin_step(thread);
            }
            let a = take(&pool)?;
            let at = a.as_ptr();
            checked(unsafe { ds_fill_bytes(owner, a.as_ptr() as *mut c_void, N * 4, FILL.into()) })?;
            checked(unsafe { ds_set_device(owner) })?;
            ensure!(unsafe { cudaDeviceSynchronize() } == 0, "fill A");

            // Hold the peer stream, then queue its read of A behind the gate.
            let gate = Arc::new((AtomicBool::new(false), AtomicBool::new(false), AtomicBool::new(false)));
            let open = Open(gate.clone());
            let ticket = Arc::into_raw(gate.clone());
            checked(unsafe { ds_set_device(peer) })?;
            let rc = unsafe { cudaLaunchHostFunc(stream.1, hold, ticket.cast_mut().cast()) };
            if rc != 0 {
                drop(unsafe { Arc::from_raw(ticket) });
                anyhow::bail!("could not hold the peer stream ({rc})");
            }
            for _ in 0..5000 {
                if gate.0.load(Ordering::SeqCst) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            ensure!(gate.0.load(Ordering::SeqCst), "peer gate did not start");
            let copy = unsafe { cudaMemcpyPeerAsync(dst.1, peer, a.as_ptr().cast(), owner, N * 4, stream.1) };
            ensure!(copy == 0, "could not queue the peer read ({copy})");
            let mut event = ptr::null_mut();
            if joined {
                // The join every arena-served off-stream use has: the owner's
                // main stream waits for the peer read before A is dropped.
                checked(unsafe { cudaEventCreateWithFlags(&mut event, 2) })?; // disable timing
                checked(unsafe { cudaEventRecord(event, stream.1) })?;
                checked(unsafe { ds_set_device(owner) })?;
                checked(unsafe { cudaStreamWaitEvent(ptr::null_mut(), event, 0) })?;
            }
            drop(a);
            let b = take(&pool)?;
            ensure!(b.as_ptr() == at, "the dropped slice was not handed out again");
            checked(unsafe { ds_fill_bytes(owner, b.as_ptr() as *mut c_void, N * 4, decode_arena_v2::POISON.into()) })?;
            if joined {
                // B's fill waits for the gated read; let it be queued first.
                std::thread::sleep(std::time::Duration::from_millis(20));
            } else {
                checked(unsafe { ds_set_device(owner) })?;
                ensure!(unsafe { cudaStreamSynchronize(ptr::null_mut()) } == 0, "fill B");
            }
            drop(open);
            ensure!(unsafe { cudaStreamSynchronize(stream.1) } == 0, "peer read failed");
            checked(unsafe { ds_set_device(owner) })?;
            ensure!(unsafe { cudaDeviceSynchronize() } == 0, "owner stream failed");
            ensure!(!gate.2.load(Ordering::SeqCst), "the peer gate timed out");
            if !event.is_null() {
                unsafe { cudaEventDestroy(event) };
            }
            let mut seen = vec![0f32; N];
            checked(unsafe { ds_copy_f32(peer, seen.as_mut_ptr(), dst.1.cast(), N, 1) })?;
            let bytes: Vec<u8> = seen.iter().flat_map(|v| v.to_ne_bytes()).collect();
            outcomes.push((joined, bytes.iter().all(|&x| x == FILL), bytes.iter().all(|&x| x == decode_arena_v2::POISON)));
            drop(b);
            drop(pool); // frees the chunk through ds_free
        }
        ensure!(
            outcomes[0] == (false, false, true),
            "negative control: an unjoined delayed peer read must see the reuse's NaN fill (got all-A={}, all-NaN={})",
            outcomes[0].1,
            outcomes[0].2
        );
        ensure!(
            outcomes[1] == (true, true, false),
            "joined: the peer read must see A's contents (got all-A={}, all-NaN={})",
            outcomes[1].1,
            outcomes[1].2
        );
        Ok(())
    }

    fn tiny_weights() -> Result<(tempfile::TempDir, Weights)> {
        let dir = tempfile::tempdir()?;
        let header = br#"{"v.weight":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0; 16]);
        std::fs::write(dir.path().join("m.safetensors"), bytes)?;
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            br#"{"weight_map":{"v.weight":"m.safetensors"}}"#,
        )?;
        let weights = Weights::open(dir.path())?;
        Ok((dir, weights))
    }

    /// `WW_HC_SIDE_STREAM=1`: `Runtime::open` creates both side contexts
    /// (the same `create_hc_contexts` call), so the first decode step's
    /// `ensure_hc_context` finds them and creates nothing. Without the flag,
    /// without `WW_FUSE_RESIDUAL` or under a decode graph mode nothing is
    /// created at boot. The lazy fallback still works and marks the device's
    /// meminfo anchors stale.
    #[test]
    fn side_contexts_exist_before_the_first_decode_step() -> Result<()> {
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let mut rt = Runtime::for_cpu_test(weights, None);
        let creates = fake_cuda::dense_creates();
        rt.create_hc_contexts(false, true, 0, None)?;
        rt.create_hc_contexts(true, true, 1, None)?;
        rt.create_hc_contexts(true, false, 0, None)?;
        assert!(rt.hc_contexts.is_empty() && fake_cuda::dense_creates() == creates);
        // Boot with the flag: both devices, before any decode.
        rt.create_hc_contexts(true, true, 0, None)?;
        assert_eq!(fake_cuda::dense_creates(), creates + 2);
        for device in rt.devices {
            let ctx = rt.hc_contexts[&device];
            assert_eq!(fake_cuda::dense(ctx), Some((device, 0)), "cuBLAS default workspace when the flag is unset");
        }
        // Idempotent, and the decode step's ensure creates nothing.
        rt.create_hc_contexts(true, true, 0, None)?;
        let untracked = [crate::moe::meminfo_untracked(0), crate::moe::meminfo_untracked(1)];
        for device in rt.devices {
            rt.device = device;
            rt.ensure_hc_context()?;
        }
        assert_eq!(fake_cuda::dense_creates(), creates + 2, "no creation in the decode step");
        assert_eq!([crate::moe::meminfo_untracked(0), crate::moe::meminfo_untracked(1)], untracked);
        // Fallback: a missing context is created lazily and drops device 1's anchors.
        let ctx = rt.hc_contexts.remove(&1).context("side context")?;
        dev_dense_destroy(ctx);
        rt.device = 1;
        rt.ensure_hc_context()?;
        assert_eq!(fake_cuda::dense_creates(), creates + 3);
        assert_eq!(crate::moe::meminfo_untracked(1), untracked[1] + 1, "invalidation hook not called");
        assert_eq!(crate::moe::meminfo_untracked(0), untracked[0]);
        rt.device = 0;
        Ok(())
    }

    /// `WW_CUBLAS_WORKSPACE_MIB=<legacy>,<side>`: each context gets its
    /// role's tracked workspace right after creation; every creation (boot
    /// included) calls the meminfo hook.
    #[test]
    fn dense_contexts_get_their_roles_workspace() -> Result<()> {
        let _fake = fake_cuda::enable();
        let ws = Some(dense_contexts::Workspace { legacy_mib: 64, side_mib: 8 });
        let before = crate::moe::meminfo_untracked(5);
        let legacy = create_dense_context(5, dense_contexts::Role::Legacy, ws)?;
        let side = create_dense_context(5, dense_contexts::Role::HcSide, ws)?;
        let lazy = create_dense_context(5, dense_contexts::Role::HcSideLazy, ws)?;
        let plain = create_dense_context(5, dense_contexts::Role::HcSide, None)?;
        assert_eq!(fake_cuda::dense(legacy), Some((5, 64 << 20)));
        assert_eq!(fake_cuda::dense(side), Some((5, 8 << 20)));
        assert_eq!(fake_cuda::dense(lazy), Some((5, 8 << 20)));
        assert_eq!(fake_cuda::dense(plain), Some((5, 0)));
        assert_eq!(crate::moe::meminfo_untracked(5), before + 4);
        for ctx in [legacy, side, lazy, plain] {
            dev_dense_destroy(ctx);
        }
        Ok(())
    }

    #[test]
    fn decode_arena_scope_and_bypasses_route_buffers() -> Result<()> {
        // Declared first: every runtime and buffer below is dropped while the
        // fake device is still active.
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let config = decode_arena::Config { limit: 1 << 20, idle_steps: 0 };
        let mut rt = Runtime::for_cpu_test(weights, Some(config));
        assert!(!rt.buffer(1000)?.arena, "outside the decode scope");
        rt.set_decode_arena_scope(true);
        assert!(rt.buffer(1000)?.arena);
        assert!(!rt.pooled_buffer(1000)?.arena, "peer-collect destinations stay pooled");
        let other = rt.buffer_on(1, 1000)?;
        assert!(!other.arena && other.device() == 1, "other-device buffers stay pooled");
        assert!(rt.buffer_on(0, 1000)?.arena, "buffer_on the current device is a decode buffer");
        assert!(!rt.on_device(1, |rt| rt.buffer(1000))?.arena);
        assert!(rt.on_device(0, |rt| rt.buffer(1000))?.arena);
        rt.vector_ptr("v.weight", 4)?;
        assert!(!rt.vectors["v.weight@0"].arena, "cached vectors stay pooled");
        assert!(rt.buffer(1000)?.arena, "every bypass is restored");
        // Reuse through `buffer` waits for the (fake) all-stream fence.
        fake_cuda::set_fence_ready(false);
        for _ in 0..20 {
            drop(rt.buffer(1000)?);
        }
        assert!(fake_cuda::snapshots() > 0, "returns are fenced");
        fake_cuda::set_fence_ready(true);
        let mallocs = fake_cuda::mallocs();
        let hit = rt.buffer(1000)?;
        assert!(hit.arena);
        assert_eq!(fake_cuda::mallocs(), mallocs, "reissued once the fence completed, no new allocation");
        drop(hit);
        rt.target_prefill = true;
        assert!(!rt.buffer(1000)?.arena, "prompt chunks keep the pooled path");
        rt.target_prefill = false;
        rt.set_decode_arena_scope(false);
        assert!(!rt.buffer(1000)?.arena);
        let (_dir2, weights) = tiny_weights()?;
        let mut off = Runtime::for_cpu_test(weights, None);
        off.set_decode_arena_scope(true);
        assert!(!off.buffer(1000)?.arena, "a runtime without the arena never uses it");
        drop((rt, off, other));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees(), "every buffer was freed exactly once");
        Ok(())
    }

    #[test]
    fn decode_arena_v2_scope_bypasses_and_fence_free_reuse() -> Result<()> {
        // Declared first: every runtime and buffer below is dropped while the
        // fake device is still active.
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let config = decode_arena_v2::Config { limit: 256 << 20, max_slice: 64 << 20 };
        let mut rt = Runtime::for_cpu_test_v2(weights, None, Some(config));
        assert!(rt.buffer(1000)?.slice.is_none(), "outside the decode scope");
        rt.set_decode_arena_scope(true);
        let mallocs = fake_cuda::mallocs();
        let a = rt.buffer(1000)?;
        assert!(a.slice.is_some() && !a.arena);
        assert_eq!(fake_cuda::mallocs(), mallocs + 1, "one chunk");
        assert_eq!(a.as_ptr() as usize % decode_arena_v2::ALIGN, 0);
        // Every v1 bypass applies, plus the step-outliving one.
        assert!(rt.pooled_buffer(1000)?.slice.is_none(), "peer-collect destinations stay pooled");
        let other = rt.buffer_on(1, 1000)?;
        assert!(other.slice.is_none() && other.device() == 1, "other-device buffers stay pooled");
        assert!(rt.buffer_on(0, 1000)?.slice.is_some());
        assert!(rt.on_device(1, |rt| rt.buffer(1000))?.slice.is_none());
        assert!(rt.on_device(0, |rt| rt.buffer(1000))?.slice.is_some());
        rt.vector_ptr("v.weight", 4)?;
        assert!(rt.vectors["v.weight@0"].slice.is_none(), "cached vectors stay pooled");
        assert!(rt.step_outliving_buffer(1000)?.slice.is_none(), "step-outliving buffers stay pooled");
        assert!(rt.step_outliving(|rt| rt.buffer(1000))?.slice.is_none());
        let classed = rt.with_arena_class(decode_arena_v2::Class::Indexer, |rt| rt.buffer(1000))?;
        assert!(classed.slice.as_ref().is_some_and(|s| format!("{s:?}").contains("Indexer")));
        assert!(rt.buffer(1000)?.slice.is_some(), "every bypass is restored");
        assert!(rt.buffer((64 << 20) / 4)?.slice.is_none(), "above the slice limit: pooled");
        // Reuse needs no fence: the dropped slice's bytes are handed out again
        // at once, with no snapshot and no new allocation.
        let at = a.as_ptr();
        drop(a);
        let snapshots = fake_cuda::snapshots();
        let mallocs = fake_cuda::mallocs();
        fake_cuda::set_fence_ready(false);
        let b = rt.buffer(900)?;
        assert_eq!(b.as_ptr(), at);
        assert_eq!((fake_cuda::snapshots(), fake_cuda::mallocs()), (snapshots, mallocs));
        fake_cuda::set_fence_ready(true);
        // `release` on a slice returns it to the arena (never frees it).
        let frees = fake_cuda::frees();
        b.release();
        assert_eq!(fake_cuda::frees(), frees);
        assert_eq!(rt.buffer(900)?.as_ptr(), at);
        rt.target_prefill = true;
        assert!(rt.buffer(1000)?.slice.is_none(), "prompt chunks keep the pooled path");
        rt.target_prefill = false;
        // The scope boundary resets and re-owns; a two-home step runs pooled.
        rt.set_decode_arena_scope(false);
        assert!(rt.buffer(1000)?.slice.is_none());
        rt.set_decode_arena_two_homes(true);
        rt.set_decode_arena_scope(true);
        assert!(rt.buffer(1000)?.slice.is_none(), "two homes: v2 sits the step out");
        rt.set_decode_arena_scope(false);
        rt.set_decode_arena_two_homes(false);
        rt.set_decode_arena_scope(true);
        assert_eq!(rt.buffer(1000)?.as_ptr(), at, "the next one-home step starts from an empty chunk");
        {
            let p = rt.pools[&0].lock().unwrap();
            assert_eq!((p.arena2.chunk_count(), p.arena2.live_bytes()), (1, decode_arena_v2::slice_bytes(1000).unwrap()), "only `classed` is live");
            // v1 is off: its arena never saw a buffer.
            assert_eq!(p.arena.owned(), 0);
        }
        // v1 and the default runtime ignore the v2 hooks.
        let (_dir2, weights) = tiny_weights()?;
        let mut v1 = Runtime::for_cpu_test(weights, Some(decode_arena::Config { limit: 1 << 20, idle_steps: 0 }));
        v1.set_decode_arena_scope(true);
        assert!(v1.step_outliving_buffer(1000)?.arena, "v1 keeps step-outliving buffers in its arena");
        let (_dir3, weights) = tiny_weights()?;
        let mut off = Runtime::for_cpu_test(weights, None);
        off.set_decode_arena_scope(true);
        let plain = off.with_arena_class(decode_arena_v2::Class::Moe, |rt| rt.buffer(1000))?;
        assert!(plain.slice.is_none() && !plain.arena);
        drop((rt, v1, off, other, classed, plain));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees(), "every allocation was freed exactly once");
        Ok(())
    }

    #[test]
    fn decode_arena_v2_over_the_cap_falls_back_to_the_pool() -> Result<()> {
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let mut rt = Runtime::for_cpu_test_v2(weights, None, Some(decode_arena_v2::Config { limit: 1 << 20, max_slice: 1 << 20 }));
        rt.set_decode_arena_scope(true);
        let first = rt.buffer(200_000)?; // 800 KB of the 1 MiB chunk
        assert!(first.slice.is_some());
        let over = rt.buffer(100_000)?;
        assert!(over.slice.is_none(), "over the cap: the pooled path serves it");
        let small = rt.buffer(10_000)?;
        assert!(small.slice.is_some(), "what still fits is served");
        drop(first);
        assert!(rt.buffer(100_000)?.slice.is_some(), "freed room is reused within the step");
        {
            let p = rt.pools[&0].lock().unwrap();
            assert_eq!((p.arena2.chunk_count(), p.arena2.owned()), (1, 1 << 20));
        }
        // Last resort: a chunk with a live slice is retired, not freed, and
        // is freed when that slice comes back.
        assert_eq!(rt.pools[&0].lock().unwrap().release_arena_idle(), 0, "live slices keep the chunk");
        let frees = fake_cuda::frees();
        drop(small);
        assert_eq!(fake_cuda::frees(), frees + 1);
        assert_eq!(rt.pools[&0].lock().unwrap().arena2.chunk_count(), 0);
        // The next request grows a fresh chunk; an idle one is freed at once.
        drop(rt.buffer(10)?);
        assert_eq!(rt.pools[&0].lock().unwrap().release_arena_idle(), 1 << 20);
        drop((over, rt));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees());
        Ok(())
    }

    #[test]
    fn decode_arena_cap_falls_back_to_the_pool_or_evicts_unfitting_idle() -> Result<()> {
        let _fake = fake_cuda::enable();
        let (_dir, weights) = tiny_weights()?;
        let mut rt = Runtime::for_cpu_test(weights, Some(decode_arena::Config { limit: 8192, idle_steps: 0 }));
        rt.set_decode_arena_scope(true);
        let first = rt.buffer(5000)?; // class 5120
        assert!(first.arena);
        let over = rt.buffer(5000)?;
        assert!(!over.arena, "over the cap with nothing idle: the pooled path serves it");
        drop(first); // idle in the arena, quarantined
        let small = rt.buffer(2000)?; // class 2048: 5120 + 2048 fits under 8192
        assert!(small.arena);
        let frees = fake_cuda::frees();
        // class 3072 needs room: the idle 5120 cannot serve 3000 (> 1.5x its
        // class), so it is freed and the new class admitted.
        let mid = rt.buffer(3000)?;
        assert!(mid.arena);
        assert_eq!(fake_cuda::frees(), frees + 1);
        {
            let p = rt.pools[&0].lock().unwrap();
            assert_eq!((p.arena.owned(), p.arena.idle_len()), (2048 + 3072, 0));
        }
        drop((over, small, mid, rt));
        assert_eq!(fake_cuda::mallocs(), fake_cuda::frees());
        Ok(())
    }

    #[test]
    fn decode_arena_reuse_needs_a_completed_fence_covering_the_return() -> Result<()> {
        use decode_arena::class;
        use std::cell::Cell;
        let pool = Arc::new(Mutex::new(Pool {
            limit: usize::MAX,
            arena: decode_arena::DecodeArena::new(0, decode_arena::Config { limit: 1 << 24, idle_steps: 0 }),
            ..Pool::default()
        }));
        let give = |capacity: usize| {
            assert!(pool.lock().unwrap().arena.admit(capacity, capacity).0);
            drop(Dev { allocation: Some(Allocation { generation: 0, device: 0, ptr: ptr::null_mut(), capacity }),
                pool: pool.clone(), len: capacity, arena: true, slice: None,
                borrowed: false, });
        };
        // Sixteen returns of class A trigger a snapshot at the next miss.
        for _ in 0..16 {
            give(class(4096));
        }
        let (ready, snapshots) = (Cell::new(false), Cell::new(0));
        let checkout = |len: usize| {
            pool.lock().unwrap().arena_checkout(len, |epoch| {
                epoch.advance(|| {
                    snapshots.set(snapshots.get() + 1);
                    Ok(ScratchFence::default())
                }, |_| Ok(ready.get()))
            })
        };
        assert!(checkout(4096)?.is_none(), "snapshot outstanding but not ready");
        assert_eq!(snapshots.get(), 1);
        // Returned after that snapshot was recorded: needs a second fence.
        give(class(100_000));
        assert!(checkout(4096)?.is_none());
        assert_eq!(snapshots.get(), 1, "one outstanding snapshot at a time");
        ready.set(true);
        assert_eq!(checkout(4096)?.map(|a| a.capacity), Some(class(4096)), "first fence completed");
        assert_eq!(snapshots.get(), 1);
        let mut late = None;
        let mut misses = 0;
        while late.is_none() && misses < 16 {
            late = checkout(100_000)?;
            misses += usize::from(late.is_none());
        }
        assert!(misses > 0, "the later return was not covered by the first fence");
        assert_eq!(late.map(|a| a.capacity), Some(class(100_000)));
        assert_eq!(snapshots.get(), 2, "it needed a second fence");
        Ok(())
    }

    #[test]
    fn repeated_scratch_checkout_shares_a_single_reader_snapshot() -> Result<()> {
        let mut pool = Pool::default();
        let mut fences = 0;
        for _ in 0..10 {
            for _ in 0..32 {
                let generation = pool.epoch.retire();
                pool.idle.push(Allocation { ptr: ptr::null_mut(), device: 0, capacity: 8, generation });
                pool.elements += 8;
            }
            let first = pool.checkout(8, |epoch| {
                epoch.advance(|| { fences += 1; Ok(ScratchFence::default()) }, |_| Ok(false))
            })?;
            assert!(first.is_none());
            assert_eq!(pool.elements, 256);
            assert!(pool.checkout(8, |epoch| epoch.advance(|| panic!(), |_| Ok(true)))?.is_some());
            for _ in 1..32 {
                assert!(pool.checkout(8, |_| panic!("completed scratch triggered a fence"))?.is_some());
            }
            assert_eq!(pool.elements, 0);
        }
        assert_eq!(fences, 10);
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn rank_headroom_reclaims_idle_device_allocations() -> Result<()> {
        let dev = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let pool = Arc::new(Mutex::new(Pool {
            limit: 1024 << 18,
            ..Pool::default()
        }));
        for _ in 0..2 {
            let mut ptr = ptr::null_mut();
            let n = 2 << 20;
            checked(unsafe { ds_alloc_f32(dev, &mut ptr, n) })?;
            drop(Dev {
                allocation: Some(Allocation {
                    generation: 0,
                    device: dev,
                    ptr,
                    capacity: n,
                }),
                pool: pool.clone(),
                len: n,
                arena: false,
                slice: None,
                borrowed: false,
            });
        }
        assert_eq!(pool.lock().unwrap().elements, 4 << 20);
        // Exercise the pressure path with an injected free-byte reading, keeping
        // the rest of the workstation available to its other GPU clients.
        let available = crate::moe::reclaim_rank_headroom(
            dev,
            Some(&Arc::downgrade(&pool)),
            510 << 20,
            8 << 20,
        )?;
        assert!(available > 10 << 20);
        assert_eq!(pool.lock().unwrap().elements, 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn failed_request_allocation_leaves_next_cuda_launch_clean() -> Result<()> {
        unsafe extern "C" {
            fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
            fn cudaPeekAtLastError() -> i32;
        }
        let dev = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        checked(unsafe { ds_set_device(dev) })?;
        let (mut free, mut total) = (0, 0);
        assert_eq!(unsafe { cudaMemGetInfo(&mut free, &mut total) }, 0);
        let mut p = ptr::null_mut();
        assert_ne!(unsafe { ds_alloc_f32(dev, &mut p, total / 4 + 1) }, 0);
        assert!(p.is_null());
        assert_eq!(unsafe { cudaPeekAtLastError() }, 0);
        checked(unsafe { ds_alloc_f32(dev, &mut p, 1) })?;
        unsafe { ds_free(dev, p.cast()) };
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn scratch_growth_covers_grouped_inputs_and_large_batch_head() -> Result<()> {
        let dev = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        let growth = |rows, cols, n, groups, mode| unsafe {
            ds_dense_growth(ctx, rows, cols, n, groups, mode, rows, 0)
        };
        let head = growth(129280, 5120, 512, 1, 7);
        let grouped = growth(1024, 512, 32, 8, 2);
        let stable = growth(24, 20480, 17, 1, 5);
        let fp32 = growth(512, 512, 32, 1, 0);
        unsafe { ds_dense_destroy(ctx) };
        assert_eq!(head, 512 * (5120 * 2 + 129280 * 4));
        assert_eq!(grouped, 32 * 8 * 512 * 2);
        assert_eq!(stable, 17 * 20 * 24 * 4);
        assert_eq!(fp32, 0);
        Ok(())
    }
    #[test]
    #[ignore = "requires WW_PREFILL_BLAS=1 and WW_TEST_DEVICE"]
    fn wide_blas_controls_match_grouped_dyadic_reference() -> Result<()> {
        ensure!(
            crate::env::var("WW_PREFILL_BLAS")? == "1",
            "enable wide BLAS"
        );
        let device = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let (rows, cols, tokens, groups) = (48, 160, 193, 2);
        let mut raw = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut raw) })?;
        struct Guard(*mut c_void);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Guard(raw);
        let mut weights = vec![0f32; rows * cols];
        for r in 0..rows {
            weights[r * cols + r * 19 % cols] = if r % 2 == 0 { 2. } else { -0.25 };
        }
        let half: Vec<_> = weights.iter().copied().map(half::bf16::from_f32).collect();
        let inputs: Vec<f32> = (0..tokens * groups * cols)
            .map(|i| ((i * 13 % 73) as f32 - 36.) / 8.)
            .collect();
        for (mode, source) in [
            (5, weights.as_ptr().cast::<c_void>()),
            (6, half.as_ptr().cast()),
        ] {
            let mut data = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    device,
                    &mut data,
                    source,
                    ptr::null(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device,
                ptr: data,
                rows,
                cols,
                mode,
                round_output: false,
            };
            let mut expected = vec![0.; rows * tokens];
            checked(unsafe {
                ds_gemm(
                    ctx.0,
                    w.ptr,
                    inputs.as_ptr(),
                    expected.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    tokens as i32,
                    groups as i32,
                    mode,
                )
            })?;
            let alloc = |n| -> Result<Allocation> {
                let mut raw = ptr::null_mut();
                checked(unsafe { ds_alloc_f32(device, &mut raw, n) })?;
                Ok(Allocation {
                    generation: 0,
                    device,
                    ptr: raw,
                    capacity: n,
                })
            };
            let x = alloc(inputs.len())?;
            let y = alloc(expected.len())?;
            checked(unsafe { ds_copy_f32(device, x.ptr, inputs.as_ptr(), inputs.len(), 0) })?;
            checked(unsafe {
                ds_project(
                    ctx.0,
                    w.ptr,
                    x.ptr,
                    y.ptr,
                    rows as i32,
                    cols as i32,
                    tokens as i32,
                    groups as i32,
                    mode,
                    0,
                    1,
                    4,
                    rows as i32,
                )
            })?;
            let mut actual = vec![0.; expected.len()];
            checked(unsafe { ds_copy_f32(device, actual.as_mut_ptr(), y.ptr, actual.len(), 1) })?;
            for i in 0..actual.len() {
                let r = i % rows;
                let k = r * 19 % cols;
                let value = weights[r * cols + k]
                    * inputs[((i / rows) * groups + r / (rows / groups)) * cols + k];
                assert_eq!(expected[i], value);
                assert_eq!(actual[i], value);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_PREFILL_LT=1 and WW_TEST_DEVICE on an RTX PRO 6000"]
    fn wide_mxfp8_checks_groups_scales_and_workspace_reuse() -> Result<()> {
        ensure!(
            crate::env::var("WW_PREFILL_LT")? == "1",
            "enable the wide backend"
        );
        let device = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        struct ContextGuard(*mut c_void);
        impl Drop for ContextGuard {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut ctx) })?;
        let ctx = ContextGuard(ctx);
        for (tokens, groups, group_rows, cols) in
            [(129, 2, 128, 160), (257, 1, 512, 256), (129, 2, 128, 160)]
        {
            let rows = groups * group_rows;
            let mut weight = vec![0u8; rows * cols];
            let mut scales = vec![0u8; rows / 32 * (cols / 32)];
            for r in 0..rows {
                let k = (37 * r + 3) % cols;
                weight[r * cols + k] = if r % 2 == 0 { 0x38 } else { 0xb8 };
                for slab in 0..cols / 32 {
                    scales[(r / 32) * (cols / 32) + slab] = 125 + ((r / 32 + slab) % 6) as u8;
                }
            }
            let mut data = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    device,
                    &mut data,
                    weight.as_ptr().cast(),
                    scales.as_ptr().cast(),
                    rows as i32,
                    cols as i32,
                    4,
                )
            })?;
            let weight = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device,
                ptr: data,
                rows,
                cols,
                mode: 4,
                round_output: false,
            };
            let x: Vec<f32> = (0..tokens * groups * cols)
                .map(|i| {
                    let k = i % cols;
                    (1 + (i / cols + k % 7) % 8) as f32 * 2f32.powi((k / 32 % 4) as i32 - 2)
                })
                .collect();
            let mut y = vec![0.; tokens * rows];
            let buffer = |n| -> Result<Matrix> {
                let mut p = ptr::null_mut();
                checked(unsafe { ds_alloc_f32(device, &mut p, n) })?;
                Ok(Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device,
                    ptr: p.cast(),
                    rows: n,
                    cols: 1,
                    mode: 0,
                    round_output: false,
                })
            };
            let dx = buffer(x.len())?;
            let dy = buffer(y.len())?;
            checked(unsafe { ds_copy_f32(device, dx.ptr.cast(), x.as_ptr(), x.len(), 0) })?;
            let project = |y: &mut Vec<f32>| -> Result<()> {
                checked(unsafe {
                    ds_project(
                        ctx.0,
                        weight.ptr,
                        dx.ptr.cast(),
                        dy.ptr.cast(),
                        rows as i32,
                        cols as i32,
                        tokens as i32,
                        groups as i32,
                        4,
                        1,
                        1,
                        4,
                        rows as i32,
                    )
                })?;
                checked(unsafe { ds_copy_f32(device, y.as_mut_ptr(), dy.ptr.cast(), y.len(), 1) })
            };
            project(&mut y)?;
            for (idx, actual) in y.iter().enumerate() {
                let (t, r) = (idx / rows, idx % rows);
                let k = (37 * r + 3) % cols;
                let scale = 2f32.powi(i32::from(scales[(r / 32) * (cols / 32) + k / 32]) - 127);
                let expected = x[(t * groups + r / group_rows) * cols + k]
                    * scale
                    * if r % 2 == 0 { 1. } else { -1. };
                assert_eq!(*actual, expected, "token {t}, row {r}");
            }
            assert_eq!(
                unsafe {
                    ds_dense_growth(
                        ctx.0,
                        rows as i32,
                        cols as i32,
                        tokens as i32,
                        groups as i32,
                        4,
                        rows as i32,
                        1,
                    )
                },
                0
            );
            // R4-1c (`WW_PROMPT_BUFFER_RELEASE`): a release above the floor
            // frees the prompt workspace, the next call regrows it (the growth
            // estimate is the whole workspace again) and is bit-identical.
            assert_eq!(unsafe { ds_dense_release_prompt(ctx.0, usize::MAX) }, 0);
            assert!(unsafe { ds_dense_release_prompt(ctx.0, 0) } > 0);
            assert_eq!(unsafe { ds_dense_release_prompt(ctx.0, 0) }, 0, "released twice");
            assert!(unsafe {
                ds_dense_growth(ctx.0, rows as i32, cols as i32, tokens as i32, groups as i32, 4, rows as i32, 1)
            } > 0);
            let first = y.clone();
            project(&mut y)?;
            assert_eq!(y, first, "regrown workspace changed the result");
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn packed_head_uses_independent_bf16_to_e4m3_group_scales() -> Result<()> {
        let device: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(device, &mut ctx) })?;
        struct Handle(*mut c_void);
        impl Drop for Handle {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Handle(ctx);
        let weights: Vec<_> = (0..3)
            .flat_map(|r| {
                (0..64).map(move |i| {
                    let n = if i < 32 { 1.0625 } else { 1024.0 }; // The first group ties to 1.0 in E4M3.
                    half::bf16::from_f32([n, -n, 0.][r])
                })
            })
            .collect();
        let mut data = ptr::null_mut();
        checked(unsafe {
            ds_upload(
                device,
                &mut data,
                weights.as_ptr().cast(),
                ptr::null(),
                3,
                64,
                3,
            )
        })?;
        let w = Matrix {
            full: std::ptr::null_mut(),
            peer: None,
            device,
            ptr: data,
            rows: 3,
            cols: 64,
            mode: 3,
            round_output: false,
        };
        let x: Vec<_> = (0..64)
            .map(|i| if i < 32 { 1. } else { 1. / 64. })
            .collect();
        let mut y = [0.; 3];
        checked(unsafe { ds_gemm(ctx.0, w.ptr, x.as_ptr(), y.as_mut_ptr(), 3, 64, 1, 1, 3) })?;
        assert_eq!(y, [544., -544., 0.]);
        let mut batch = vec![];
        for n in 1..=5 {
            batch.extend(x.iter().map(|v| v * n as f32));
        }
        let mut multi = [0.; 15];
        checked(unsafe {
            ds_gemm(
                ctx.0,
                w.ptr,
                batch.as_ptr(),
                multi.as_mut_ptr(),
                3,
                64,
                5,
                1,
                3,
            )
        })?;
        for (n, v) in multi.as_chunks::<3>().0.iter().enumerate() {
            let positive = half::bf16::from_f32(544. * (n + 1) as f32).to_f32();
            assert_eq!(*v, [positive, -positive, 0.]);
        }
        Ok(())
    }
    /// `WW_SPEC_ACCEPT=typical`: `ds4_spec_typical` row by row against the
    /// CPU reference (`spec_accept::reference::typical_row`) on random rows,
    /// greedy and sampled, with drafts that are the own token, a plausible
    /// token or a random one, at vocabularies 4,096 and 129,280 (production);
    /// and the own token equal to `ds4_argmax` / `ds4_sample` of the same
    /// rows. Run with
    /// `WW_TEST_DEVICE=1 cargo test --release spec_accept_kernel -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn spec_accept_kernel_matches_the_cpu_reference() -> Result<()> {
        use crate::model::spec_accept::reference::typical_row;
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        struct Buf(i32, *mut f32);
        impl Drop for Buf {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1.cast()) };
            }
        }
        let upload = |data: &[f32]| -> Result<Buf> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(dev, &mut p, data.len()) })?;
            let b = Buf(dev, p);
            checked(dev_upload_f32(dev, b.1, data.as_ptr(), data.len()))?;
            Ok(b)
        };
        let read = |b: &Buf, len: usize| -> Result<Vec<f32>> {
            let mut out = vec![0f32; len];
            checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), b.1, len, 1) })?;
            Ok(out)
        };
        let mut state = 0x51_7cc1_b727_220au64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32
        };
        let drafts = 5usize;
        let (mut rows_checked, mut mismatches, mut own_mismatches, mut lenient) = (0, 0, 0, 0);
        // A small vocabulary for many trials, then the production vocabulary (129,280: the launch's
        // strided loops, the reductions over 505 columns per thread and the float sums at full size).
        let cases = (0..120u64).map(|t| (4096usize, t)).chain((0..12u64).map(|t| (129_280usize, 1000 + t)));
        for (vocab, trial) in cases {
            // Peaked and flat rows: scale 2..14.
            let scale = 2. + 12. * (trial % 4) as f32 / 3.;
            let p: Vec<f32> = (0..(drafts + 1) * vocab).map(|_| uniform() * scale - scale / 2.).collect();
            let tp = [0.0f32, 1.0, 0.7][trial as usize % 3];
            let (eps, delta) = [(0.09f32, 0.3f32), (0.05, 0.2)][trial as usize % 2];
            let seed = trial.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x33;
            let draft: Vec<u32> = (0..drafts)
                .map(|k| {
                    let row = &p[k * vocab..(k + 1) * vocab];
                    match (trial as usize + k) % 3 {
                        0 => typical_row(row, tp, None, seed, k as u32, eps, delta).unwrap().1,
                        // A plausible token: the best of 8 random ids.
                        1 => (0..8)
                            .map(|_| (uniform() * vocab as f32) as u32 % vocab as u32)
                            .max_by(|&a, &b| row[a as usize].total_cmp(&row[b as usize]))
                            .unwrap(),
                        _ => (uniform() * vocab as f32) as u32 % vocab as u32,
                    }
                })
                .collect();
            let pd = upload(&p)?;
            let dd = upload(&draft.iter().map(|&t| t as f32).collect::<Vec<_>>())?;
            let out = upload(&vec![0.; 2 * (drafts + 1)])?;
            let e = unsafe {
                ds4_spec_typical(dev, pd.1, dd.1, drafts as i32, drafts as i32 + 1, vocab as i32, tp, seed, eps, delta, out.1)
            };
            assert_eq!(e, 0);
            let got = read(&out, 2 * (drafts + 1))?;
            // The own tokens equal the exact path's selection of the same rows.
            let ids = upload(&vec![0.; drafts + 1])?;
            let scratch = upload(&vec![0.; (drafts + 1) * vocab.div_ceil(256) * 2])?;
            let e = unsafe {
                if tp == 0. {
                    ds4_argmax(dev, pd.1, scratch.1, ids.1, drafts as i32 + 1, vocab as i32)
                } else {
                    ds4_sample(dev, pd.1, scratch.1, ids.1, drafts as i32 + 1, vocab as i32, tp, seed)
                }
            };
            assert_eq!(e, 0);
            let exact = read(&ids, drafts + 1)?;
            for k in 0..=drafts {
                let d = (k < drafts).then(|| draft[k]);
                let want = typical_row(&p[k * vocab..(k + 1) * vocab], tp, d, seed, k as u32, eps, delta).unwrap();
                rows_checked += 1;
                if (got[2 * k] != 0., got[2 * k + 1] as u32) != want {
                    mismatches += 1;
                }
                own_mismatches += usize::from(got[2 * k + 1] != exact[k]);
                lenient += usize::from(k < drafts && got[2 * k] != 0. && draft[k] != got[2 * k + 1] as u32);
            }
        }
        eprintln!(
            "spec_typical vs reference (4096 x 120, 129280 x 12): {mismatches}/{rows_checked} rows differ, own token vs exact path: \
             {own_mismatches} differ, lenient acceptances {lenient}"
        );
        assert_eq!(own_mismatches, 0, "the own token must be the exact path's selection");
        assert!(mismatches * 100 <= rows_checked, "device and reference disagree on {mismatches} rows");
        assert!(lenient > 0, "no lenient acceptance on flat rows");
        // Invalid input is refused.
        let pd = upload(&[0.; 8])?;
        let dd = upload(&[0.])?;
        let out = upload(&[0.; 4])?;
        assert_ne!(unsafe { ds4_spec_typical(dev, pd.1, dd.1, 1, 2, 4, 1., 1, 0., 0.3, out.1) }, 0);
        assert_ne!(unsafe { ds4_spec_typical(dev, pd.1, dd.1, 2, 2, 4, 1., 1, 0.09, 0.3, out.1) }, 0);
        Ok(())
    }
    /// `WW_SPEC_SAMPLING` kernels against the CPU reference
    /// (`spec_sampling::reference`, the same Philox keys and formulas):
    /// `ds4_spec_verify` row by row on random rows, its committed-token
    /// histogram on a fixed (p, q) pair, and `ds4_markov_sample`'s rows and
    /// draws on random Markov tables. Run with
    /// `WW_TEST_DEVICE=1 cargo test --release spec_sampling_kernels -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn spec_sampling_kernels_match_the_cpu_reference() -> Result<()> {
        use crate::model::spec_sampling::reference;
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        struct Buf(i32, *mut f32);
        impl Drop for Buf {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1.cast()) };
            }
        }
        let upload = |data: &[f32]| -> Result<Buf> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(dev, &mut p, data.len()) })?;
            let b = Buf(dev, p);
            checked(dev_upload_f32(dev, b.1, data.as_ptr(), data.len()))?;
            Ok(b)
        };
        let read = |b: &Buf, len: usize| -> Result<Vec<f32>> {
            let mut out = vec![0f32; len];
            checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), b.1, len, 1) })?;
            Ok(out)
        };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32
        };
        // 1. Row by row on random rows (4 drafts + the bonus row).
        let (vocab, drafts) = (4096usize, 4usize);
        let (mut rows_checked, mut mismatches) = (0, 0);
        for trial in 0..100u64 {
            let p: Vec<f32> = (0..(drafts + 1) * vocab).map(|_| uniform() * 12. - 6.).collect();
            let q: Vec<f32> = (0..drafts * vocab).map(|_| uniform() * 12. - 6.).collect();
            let (tp, tq) = ([1.0f32, 0.7, 1.3][trial as usize % 3], [1.0f32, 0.5][trial as usize % 2]);
            let seed = trial.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let draft: Vec<u32> = (0..drafts)
                .map(|k| reference::sample(&q[k * vocab..(k + 1) * vocab], tq, seed ^ 1, k as u32).unwrap())
                .collect();
            let (pd, qd) = (upload(&p)?, upload(&q)?);
            let dd = upload(&draft.iter().map(|&t| t as f32).collect::<Vec<_>>())?;
            let out = upload(&vec![0.; 2 * (drafts + 1)])?;
            let e = unsafe {
                ds4_spec_verify(dev, pd.1, qd.1, dd.1, drafts as i32, drafts as i32 + 1, vocab as i32, tp, tq, seed, out.1)
            };
            assert_eq!(e, 0);
            let got = read(&out, 2 * (drafts + 1))?;
            for k in 0..=drafts {
                let d = (k < drafts).then(|| (&q[k * vocab..(k + 1) * vocab], tq, draft[k]));
                let want = reference::verify_row(&p[k * vocab..(k + 1) * vocab], tp, d, seed, k as u32).unwrap();
                rows_checked += 1;
                if (got[2 * k] != 0., got[2 * k + 1] as u32) != want {
                    mismatches += 1;
                }
            }
        }
        eprintln!("spec_verify vs reference: {mismatches}/{rows_checked} rows differ");
        assert!(mismatches * 100 <= rows_checked, "device and reference disagree on {mismatches} rows");
        // 1b. Review F2: tp = 1e-40 (tq = 0.9 tp) overflows s / tp. Every
        //     draft row (drafts never the argmax) must reject and commit the
        //     target's argmax, never the draft; the bonus row is the argmax.
        for trial in 0..20u64 {
            let p: Vec<f32> = (0..(drafts + 1) * vocab).map(|_| uniform() * 26. - 6.).collect();
            let q: Vec<f32> = (0..drafts * vocab).map(|_| uniform() * 26. - 6.).collect();
            let argmax = |k: usize| (0..vocab).fold(0, |m, v| if p[k * vocab + v] > p[k * vocab + m] { v } else { m });
            let draft: Vec<f32> = (0..drafts).map(|k| ((argmax(k) + 1 + k) % vocab) as f32).collect();
            let (pd, qd, dd) = (upload(&p)?, upload(&q)?, upload(&draft)?);
            let out = upload(&vec![-7.; 2 * (drafts + 1)])?;
            let (tp, tq) = (1e-40f32, 1e-40f32 * 0.9);
            let seed = trial ^ 0xf2;
            let e = unsafe {
                ds4_spec_verify(dev, pd.1, qd.1, dd.1, drafts as i32, drafts as i32 + 1, vocab as i32, tp, tq, seed, out.1)
            };
            assert_eq!(e, 0);
            let got = read(&out, 2 * (drafts + 1))?;
            for k in 0..=drafts {
                assert_eq!((got[2 * k], got[2 * k + 1]), (0., argmax(k) as f32), "tp 1e-40 trial {trial} row {k}");
                if k < drafts {
                    let d = (&q[k * vocab..(k + 1) * vocab], tq, draft[k] as u32);
                    let want = reference::verify_row(&p[k * vocab..(k + 1) * vocab], tp, Some(d), seed, k as u32);
                    assert_eq!(want, Some((false, argmax(k) as u32)), "reference, trial {trial} row {k}");
                }
            }
        }
        eprintln!("spec_verify at tp 1e-40: every draft rejected, the target's argmax committed");
        // 2. The committed-token histogram on the device (one draft row).
        let p: [f32; 8] = [1.2, 0.3, 0.9, -0.4, 0.1, 0.8, -1.0, 0.5];
        let q: [f32; 8] = [2.0, 1.4, 0.2, -0.1, -1.5, -2.0, -3.0, 0.0];
        let target = reference::probabilities(&p, 1.);
        let mut padded = p.to_vec();
        padded.extend_from_slice(&p); // the bonus row (unused)
        let (pd, qd, out) = (upload(&padded)?, upload(&q)?, upload(&[0.; 4])?);
        let mut counts = [0u64; 8];
        let n = 20_000u64;
        for trial in 0..n {
            let seed = trial.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x51;
            let x = reference::sample(&q, 1., seed ^ 7, 0).unwrap();
            let dd = upload(&[x as f32])?;
            assert_eq!(unsafe { ds4_spec_verify(dev, pd.1, qd.1, dd.1, 1, 2, 8, 1., 1., seed, out.1) }, 0);
            let got = read(&out, 2)?;
            counts[if got[0] != 0. { x } else { got[1] as u32 } as usize] += 1;
        }
        let chi: f64 = counts
            .iter()
            .zip(&target)
            .map(|(&c, &e)| (c as f64 - f64::from(e) * n as f64).powi(2) / (f64::from(e) * n as f64))
            .sum();
        eprintln!("device committed tokens vs p: chi2={chi:.2} (df 7, critical 29.88 at 1e-4)");
        assert!(chi < 29.88);
        // 3. The drafter's sampled chains: rows and draws, a nonfinite entry,
        //    and the batch of three equal to three single-session calls.
        let (cols, rows) = (517usize, 4usize);
        let bf = |x: f32| half::bf16::from_f32(x);
        let emb: Vec<half::bf16> = (0..cols * 256).map(|_| bf(uniform() * 0.5 - 0.25)).collect();
        let head: Vec<half::bf16> = (0..cols * 256).map(|_| bf(uniform() * 0.5 - 0.25)).collect();
        let mut base: Vec<f32> = (0..3 * rows * cols).map(|_| uniform() * 4. - 2.).collect();
        base[7] = f32::NEG_INFINITY; // session 0, position 0, id 7: never drawn
        base[cols + 11] = f32::INFINITY; // position 1, id 11: written as -inf
        let table = |data: &[half::bf16]| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_upload(dev, &mut p, data.as_ptr().cast(), ptr::null(), cols as i32, 256, 1) })?;
            Ok(p)
        };
        let (e, h) = (table(&emb)?, table(&head)?);
        let bd = upload(&base)?;
        let anchors = [9i32, 300, 42];
        let lens = [4i32, 2, 3];
        let temps = [0.8f32, 1.0, 1.4];
        let rngs = [0x1234_5678_9abc_def0u64, 7, 0xfeed];
        let mut singles = Vec::new();
        for k in 0..3 {
            let qrows = upload(&vec![0.; rows * cols])?;
            let scratch = upload(&vec![0.; cols.div_ceil(256) * 2])?;
            let ids = upload(&vec![0.; rows])?;
            let rc = unsafe {
                ds4_markov_sample(dev, e, h, bd.1.add(k * rows * cols), qrows.1, scratch.1, ids.1, anchors[k], lens[k],
                    cols as i32, temps[k], rngs[k])
            };
            assert_eq!(rc, 0);
            let n = lens[k] as usize;
            let (got_q, got_ids) = (read(&qrows, n * cols)?, read(&ids, n)?);
            let mut source = anchors[k] as usize;
            for i in 0..n {
                for v in 0..cols {
                    let bias: f32 = (0..256).map(|j| emb[source * 256 + j].to_f32() * head[v * 256 + j].to_f32()).sum();
                    let raw = base[k * rows * cols + i * cols + v] + bias;
                    let want = if raw.is_finite() { raw } else { f32::NEG_INFINITY };
                    let got = got_q[i * cols + v];
                    assert!(got == want || (got - want).abs() < 1e-3, "session {k} q row {i} id {v}: {got} vs {want}");
                }
                let row = &got_q[i * cols..(i + 1) * cols];
                assert_eq!(reference::sample_draft(row, temps[k], rngs[k], i as u32), Some(got_ids[i] as u32),
                    "session {k} draw {i}");
                if k == 0 && i == 0 {
                    assert_ne!(got_ids[0] as usize, 7);
                }
                source = got_ids[i] as usize;
            }
            singles.push((got_q, got_ids));
        }
        let qs: Vec<Buf> = (0..3).map(|_| upload(&vec![0.; rows * cols])).collect::<Result<_>>()?;
        let scratch = upload(&vec![0.; 3 * cols.div_ceil(256) * 2])?;
        let ids = upload(&vec![0.; 3 * 16])?;
        let bases: Vec<*const f32> = (0..3).map(|k| unsafe { bd.1.add(k * rows * cols).cast_const() }).collect();
        let qptr: Vec<*mut f32> = qs.iter().map(|b| b.1).collect();
        let rc = unsafe {
            ds4_markov_sample_batch(dev, e, h, 3, bases.as_ptr(), qptr.as_ptr(), anchors.as_ptr(), lens.as_ptr(),
                temps.as_ptr(), rngs.as_ptr(), scratch.1, ids.1, cols as i32, 0., ptr::null_mut())
        };
        assert_eq!(rc, 0);
        let all_ids = read(&ids, 3 * 16)?;
        for k in 0..3 {
            let n = lens[k] as usize;
            assert_eq!(read(&qs[k], n * cols)?, singles[k].0, "batched q rows of session {k}");
            assert_eq!(all_ids[k * 16..k * 16 + n], singles[k].1[..], "batched draws of session {k}");
        }
        // 4. The adaptive draft (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`): a spike of
        //    +12 on every other position makes max q ~0.99 there (argmax,
        //    one-hot row), ~0.01 elsewhere (sampled as before); tau >= 1 and
        //    NaN are rejected.
        let tau = 0.6f32;
        let mut spiky = base.clone();
        spiky[7] = 0.; // drop the -inf / +inf probes of part 3
        spiky[cols + 11] = 0.;
        for k in 0..3 {
            for i in 0..rows {
                if (i + k) % 2 == 0 {
                    spiky[k * rows * cols + i * cols + (i * 37 + k * 11) % cols] += 12.;
                }
            }
        }
        let sd = upload(&spiky)?;
        let qs: Vec<Buf> = (0..3).map(|_| upload(&vec![0.; rows * cols])).collect::<Result<_>>()?;
        let scratch = upload(&vec![0.; 3 * 3 * cols.div_ceil(256) * 2])?;
        let ids = upload(&vec![0.; 3 * 32])?;
        let bases: Vec<*const f32> = (0..3).map(|k| unsafe { sd.1.add(k * rows * cols).cast_const() }).collect();
        let qptr: Vec<*mut f32> = qs.iter().map(|b| b.1).collect();
        let call = |tau: f32| unsafe {
            ds4_markov_sample_batch(dev, e, h, 3, bases.as_ptr(), qptr.as_ptr(), anchors.as_ptr(), lens.as_ptr(),
                temps.as_ptr(), rngs.as_ptr(), scratch.1, ids.1, cols as i32, tau, ids.1.add(3 * 16))
        };
        assert_ne!(call(1.), 0, "tau >= 1 is the host's off, never a kernel value");
        assert_ne!(call(f32::NAN), 0);
        assert_eq!(call(tau), 0);
        let host = read(&ids, 3 * 32)?;
        let (mut took, mut drew) = (0, 0);
        for k in 0..3 {
            let n = lens[k] as usize;
            let got_q = read(&qs[k], n * cols)?;
            let mut source = anchors[k] as usize;
            for i in 0..n {
                let x = host[k * 16 + i] as usize;
                let chosen = host[3 * 16 + k * 16 + i] != 0.;
                let cpu: Vec<f32> = (0..cols)
                    .map(|v| {
                        let bias: f32 = (0..256).map(|j| emb[source * 256 + j].to_f32() * head[v * 256 + j].to_f32()).sum();
                        spiky[k * rows * cols + i * cols + v] + bias
                    })
                    .collect();
                let row = &got_q[i * cols..(i + 1) * cols];
                for v in 0..cols {
                    if !(chosen && v == x) {
                        assert!((row[v] - cpu[v]).abs() < 1e-3, "adaptive session {k} q row {i} id {v}");
                    }
                }
                let max_q = reference::probabilities(&cpu, temps[k]).into_iter().fold(0f32, f32::max);
                if chosen {
                    took += 1;
                    let argmax = (0..cols).fold(0, |b, v| if cpu[v] > cpu[b] { v } else { b });
                    assert_eq!(x, argmax, "session {k} position {i}: the argmax");
                    assert!(max_q >= tau - 1e-3);
                    let q = reference::probabilities(row, temps[k]);
                    assert!(q.iter().enumerate().all(|(v, &p)| p == if v == x { 1. } else { 0. }), "one-hot row");
                } else {
                    drew += 1;
                    assert!(max_q < tau + 1e-3);
                    assert_eq!(reference::sample_draft(row, temps[k], rngs[k], i as u32), Some(x as u32));
                }
                assert_eq!(chosen, (i + k) % 2 == 0, "session {k} position {i}: the spike decides");
                source = x;
            }
        }
        eprintln!("adaptive draft: {took} argmax positions, {drew} sampled, rows and draws match the reference");
        // The verification on a one-hot row: the committed tokens still follow
        // p and the position accepts with P(x) (20k device trials).
        let (_, _, onehot) = reference::sample_draft_adaptive(&q, 1., 0.3, 1, 0).unwrap();
        let x0 = (0..8).fold(0, |b, v| if q[v] > q[b] { v } else { b });
        let qd = upload(&onehot)?;
        let dd = upload(&[x0 as f32])?;
        let mut counts = [0u64; 8];
        let mut accepted = 0u64;
        for trial in 0..n {
            let seed = trial.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xad;
            assert_eq!(unsafe { ds4_spec_verify(dev, pd.1, qd.1, dd.1, 1, 2, 8, 1., 1., seed, out.1) }, 0);
            let got = read(&out, 2)?;
            accepted += u64::from(got[0] != 0.);
            counts[if got[0] != 0. { x0 } else { got[1] as usize }] += 1;
        }
        let chi: f64 = counts
            .iter()
            .zip(&target)
            .map(|(&c, &e)| (c as f64 - f64::from(e) * n as f64).powi(2) / (f64::from(e) * n as f64))
            .sum();
        let rate = accepted as f64 / n as f64;
        eprintln!("device one-hot row: committed vs p chi2={chi:.2} (critical 29.88), acceptance {rate:.4} vs P(x) {:.4}",
            target[x0]);
        assert!(chi < 29.88);
        assert!((rate - f64::from(target[x0])).abs() < 0.015);
        // 5. One session at the full vocabulary (129,280: the strided loops and
        //    the multi-warp (max, sum) merge of 505 blocks), spikes of +16 at
        //    positions 0 and 2 (max q ~0.97; ~0.0001 elsewhere), the last spike
        //    on the tail block's last id; then the verify histogram on the row
        //    the DEVICE raised (p finite on 8 ids only, so df 7).
        let big = 129_280usize;
        let brows = 3usize;
        let emb_b: Vec<half::bf16> = (0..big * 256).map(|_| bf(uniform() * 0.5 - 0.25)).collect();
        let head_b: Vec<half::bf16> = (0..big * 256).map(|_| bf(uniform() * 0.5 - 0.25)).collect();
        let mut base_b: Vec<f32> = (0..brows * big).map(|_| uniform() * 4. - 2.).collect();
        let spikes = [(0usize, 70_001usize), (2, big - 1)];
        for (i, v) in spikes {
            base_b[i * big + v] += 16.;
        }
        let big_table = |data: &[half::bf16]| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_upload(dev, &mut p, data.as_ptr().cast(), ptr::null(), big as i32, 256, 1) })?;
            Ok(p)
        };
        let (eb, hb) = (big_table(&emb_b)?, big_table(&head_b)?);
        let (bdb, qb) = (upload(&base_b)?, upload(&vec![0.; brows * big])?);
        let scratch_b = upload(&vec![0.; 3 * big.div_ceil(256) * 2])?;
        let ids_b = upload(&[0.; 32])?;
        let (anchor, len, temp, rng) = (12_345i32, brows as i32, 1.0f32, 0xbeef_u64);
        let (basep, qp) = (bdb.1.cast_const(), qb.1);
        let rc = unsafe {
            ds4_markov_sample_batch(dev, eb, hb, 1, &basep, &qp, &anchor, &len, &temp, &rng, scratch_b.1, ids_b.1,
                big as i32, tau, ids_b.1.add(16))
        };
        assert_eq!(rc, 0);
        let host = read(&ids_b, 32)?;
        let got_q = read(&qb, brows * big)?;
        let mut source = anchor as usize;
        for i in 0..brows {
            let x = host[i] as usize;
            let chosen = host[16 + i] != 0.;
            let spike = spikes.iter().find(|s| s.0 == i).map(|s| s.1);
            assert_eq!(chosen, spike.is_some(), "full vocabulary position {i}: the spike decides");
            let cpu: Vec<f32> = (0..big)
                .map(|v| {
                    let bias: f32 = (0..256).map(|j| emb_b[source * 256 + j].to_f32() * head_b[v * 256 + j].to_f32()).sum();
                    base_b[i * big + v] + bias
                })
                .collect();
            let row = &got_q[i * big..(i + 1) * big];
            for v in 0..big {
                if !(chosen && v == x) {
                    assert!((row[v] - cpu[v]).abs() < 1e-3, "full vocabulary q row {i} id {v}");
                }
            }
            let max_q = reference::probabilities(&cpu, temp).into_iter().fold(0f32, f32::max);
            if let Some(id) = spike {
                assert_eq!(x, id);
                assert!(max_q >= tau);
                let q = reference::probabilities(row, temp);
                assert!(q.iter().enumerate().all(|(v, &p)| p == if v == x { 1. } else { 0. }), "device one-hot row {i}");
            } else {
                assert!(max_q < tau);
                assert_eq!(reference::sample_draft(row, temp, rng, i as u32), Some(x as u32));
            }
            source = x;
        }
        let keep = [70_001usize, 5, 17, 999, 50_000, 100_000, 120_000, big - 1];
        let mut p_big = vec![f32::NEG_INFINITY; 2 * big];
        for (j, &v) in keep.iter().enumerate() {
            p_big[v] = p[j];
            p_big[big + v] = p[j];
        }
        let pd_big = upload(&p_big)?;
        let dd = upload(&[keep[0] as f32])?;
        let mut counts = [0u64; 8];
        let mut accepted = 0u64;
        for trial in 0..n {
            let seed = trial.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xb16;
            assert_eq!(
                unsafe { ds4_spec_verify(dev, pd_big.1, qb.1, dd.1, 1, 2, big as i32, 1., temp, seed, out.1) },
                0
            );
            let got = read(&out, 2)?;
            accepted += u64::from(got[0] != 0.);
            let token = if got[0] != 0. { keep[0] } else { got[1] as usize };
            let j = keep.iter().position(|&v| v == token).expect("a committed token outside p's support");
            counts[j] += 1;
        }
        let chi: f64 = counts
            .iter()
            .zip(&target)
            .map(|(&c, &e)| (c as f64 - f64::from(e) * n as f64).powi(2) / (f64::from(e) * n as f64))
            .sum();
        let rate = accepted as f64 / n as f64;
        eprintln!("full vocabulary: device-raised row, committed vs p chi2={chi:.2} (critical 29.88), \
                   acceptance {rate:.4} vs P(x) {:.4}", target[0]);
        assert!(chi < 29.88);
        assert!((rate - f64::from(target[0])).abs() < 0.015);
        unsafe {
            ds_free(dev, eb);
            ds_free(dev, hb);
        }
        unsafe {
            ds_free(dev, e);
            ds_free(dev, h);
        }
        Ok(())
    }
    /// `WW_SPEC_VERIFY_SPLIT` (src/spec_verify_split.rs): `ds4_spec_verify_split`
    /// against `ds4_spec_verify` on the same inputs, every output float
    /// bit-identical, at 1 to 256 blocks per row: random rows at 4,096 and at
    /// the full 129,280 vocabulary, -inf entries in p and q, q = p, a NaN in
    /// p, a peaked target, an invalid draft id, three (T, tq) pairs, bonus
    /// rows; each block count also with the normaliser levers
    /// (`ds4_spec_verify_split_ex`: prefetch 8 / 16, and the q half hoisted
    /// through `ds4_spec_verify_norm_hoist` at depth 0 / 8 / 16), plus the
    /// levers' refusals and a dropped hoist's single join. Run with
    /// `WW_TEST_DEVICE=0 cargo test --release spec_verify_split_kernel -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE"]
    fn spec_verify_split_kernel_matches_the_single_block() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        struct Buf(i32, *mut f32);
        impl Drop for Buf {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1.cast()) };
            }
        }
        let upload = |data: &[f32]| -> Result<Buf> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(dev, &mut p, data.len()) })?;
            let b = Buf(dev, p);
            checked(dev_upload_f32(dev, b.1, data.as_ptr(), data.len()))?;
            Ok(b)
        };
        let read = |b: &Buf, len: usize| -> Result<Vec<f32>> {
            let mut out = vec![0f32; len];
            checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), b.1, len, 1) })?;
            Ok(out)
        };
        let mut state = 0x2026_1212_5eed_0001u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f32 / (1u64 << 53) as f32
        };
        let (mut rows_checked, mut mismatches, mut accepted, mut residual) = (0usize, 0usize, 0usize, 0usize);
        for case in 0..40usize {
            let vocab = if case % 8 == 0 { 129_280 } else { 4096 };
            // Case 39: 70 rows, past the 64-block grid z limit the
            // normaliser launch must not depend on.
            let drafts = if case == 39 { 69 } else { 1 + case % 5 };
            let mut p: Vec<f32> = (0..(drafts + 1) * vocab).map(|_| uniform() * 12. - 6.).collect();
            let mut q: Vec<f32> = (0..drafts * vocab).map(|_| uniform() * 12. - 6.).collect();
            match case % 6 {
                1 => {
                    for v in (0..p.len()).step_by(7) {
                        p[v] = f32::NEG_INFINITY;
                    }
                    for v in (3..q.len()).step_by(5) {
                        q[v] = f32::NEG_INFINITY;
                    }
                }
                2 => q.copy_from_slice(&p[..drafts * vocab]),
                3 => p[vocab / 2] = f32::NAN,
                4 => p[vocab + 17] = 40.,
                _ => {}
            }
            let mut draft: Vec<f32> = (0..drafts).map(|_| (uniform() * vocab as f32).floor()).collect();
            if case % 6 == 5 {
                draft[0] = vocab as f32 + 1.;
            }
            let (tp, tq) = ([1.0f32, 0.7, 1.3][case % 3], [1.0f32, 0.5, 0.9][case % 3]);
            let seed = 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(case as u64 + 1);
            let (pd, qd, dd) = (upload(&p)?, upload(&q)?, upload(&draft)?);
            let rows = drafts + 1;
            let want_buf = upload(&vec![0.; 2 * rows])?;
            assert_eq!(
                unsafe { ds4_spec_verify(dev, pd.1, qd.1, dd.1, drafts as i32, rows as i32, vocab as i32, tp, tq, seed, want_buf.1) },
                0
            );
            let want = read(&want_buf, 2 * rows)?;
            for r in 0..drafts {
                if want[2 * r + 1] >= 0. {
                    accepted += usize::from(want[2 * r] != 0.);
                    residual += usize::from(want[2 * r] == 0. && want[2 * r + 1] != draft[r]);
                }
            }
            // Arms: the plain split, then `WW_SPEC_VERIFY_PREFETCH` 8 / 16 and
            // `WW_SPEC_VERIFY_HOIST_Q` (the q half launched first on the side
            // stream into a NaN-filled buffer) at depths 0 / 8 / 16.
            let arms: [(bool, i32); 6] = [(false, 0), (false, 8), (false, 16), (true, 0), (true, 8), (true, 16)];
            for parts in [1i32, 7, 32, 64, 256] {
                for (hoist, prefetch) in arms {
                    let scratch = upload(&vec![0.; unsafe { ds4_spec_verify_split_floats(rows as i32, parts) }])?;
                    let got_buf = upload(&vec![-7.; 2 * rows])?;
                    let hoisted = upload(&vec![f32::NAN; rows * 32])?;
                    let e = if !hoist && prefetch == 0 {
                        unsafe {
                            ds4_spec_verify_split(
                                dev, pd.1, qd.1, dd.1, drafts as i32, rows as i32, vocab as i32, tp, tq, seed,
                                got_buf.1, scratch.1, parts,
                            )
                        }
                    } else {
                        let mut slot = -1;
                        if hoist {
                            let h = unsafe {
                                ds4_spec_verify_norm_hoist(
                                    dev, qd.1, drafts as i32, rows as i32, vocab as i32, tq, hoisted.1, prefetch,
                                    &mut slot,
                                )
                            };
                            assert_eq!(h, 0);
                            assert!(slot >= 0, "the hoist is taken outside a capture");
                        }
                        unsafe {
                            ds4_spec_verify_split_ex(
                                dev, pd.1, qd.1, dd.1, drafts as i32, rows as i32, vocab as i32, tp, tq, seed,
                                got_buf.1, scratch.1, parts, hoisted.1, slot, prefetch,
                            )
                        }
                    };
                    assert_eq!(e, 0);
                    let got = read(&got_buf, 2 * rows)?;
                    for r in 0..rows {
                        rows_checked += 1;
                        let same = got[2 * r].to_bits() == want[2 * r].to_bits()
                            && got[2 * r + 1].to_bits() == want[2 * r + 1].to_bits();
                        if !same {
                            mismatches += 1;
                            eprintln!(
                                "case {case} vocab {vocab} parts {parts} hoist {hoist} prefetch {prefetch} row {r}: \
                                 split ({}, {}) vs single block ({}, {})",
                                got[2 * r], got[2 * r + 1], want[2 * r], want[2 * r + 1]
                            );
                        }
                    }
                }
            }
        }
        eprintln!(
            "spec_verify split vs single block: {mismatches}/{rows_checked} rows differ (draft rows accepted {accepted}, residual draws {residual})"
        );
        assert_eq!(mismatches, 0);
        assert!(accepted > 0 && residual > 0);
        // Review F2: tp = 1e-40 (tq = 0.9 tp) at the full vocabulary and at
        // 4,096: every split arm rejects every draft row and commits the
        // target's argmax, bit-identical to the single block.
        for (case, vocab) in [(0usize, 129_280usize), (1, 4096)] {
            let drafts = 3usize;
            let rows = drafts + 1;
            let p: Vec<f32> = (0..rows * vocab).map(|_| uniform() * 26. - 6.).collect();
            let q: Vec<f32> = (0..drafts * vocab).map(|_| uniform() * 26. - 6.).collect();
            let argmax = |k: usize| (0..vocab).fold(0, |m, v| if p[k * vocab + v] > p[k * vocab + m] { v } else { m });
            let draft: Vec<f32> = (0..drafts).map(|k| ((argmax(k) + 1 + k) % vocab) as f32).collect();
            let (pd, qd, dd) = (upload(&p)?, upload(&q)?, upload(&draft)?);
            let (tp, tq) = (1e-40f32, 1e-40f32 * 0.9);
            let seed = 0xf2 + case as u64;
            let want_buf = upload(&vec![-7.; 2 * rows])?;
            assert_eq!(
                unsafe { ds4_spec_verify(dev, pd.1, qd.1, dd.1, drafts as i32, rows as i32, vocab as i32, tp, tq, seed, want_buf.1) },
                0
            );
            let want = read(&want_buf, 2 * rows)?;
            for k in 0..rows {
                assert_eq!((want[2 * k], want[2 * k + 1]), (0., argmax(k) as f32), "tp 1e-40 vocab {vocab} row {k}");
            }
            for parts in [1i32, 7, 32, 256] {
                for prefetch in [0i32, 8, 16] {
                    let scratch = upload(&vec![0.; unsafe { ds4_spec_verify_split_floats(rows as i32, parts) }])?;
                    let got_buf = upload(&vec![-7.; 2 * rows])?;
                    let e = unsafe {
                        ds4_spec_verify_split_ex(
                            dev, pd.1, qd.1, dd.1, drafts as i32, rows as i32, vocab as i32, tp, tq, seed,
                            got_buf.1, scratch.1, parts, ptr::null_mut(), -1, prefetch,
                        )
                    };
                    assert_eq!(e, 0);
                    let got = read(&got_buf, 2 * rows)?;
                    let same = got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits());
                    assert!(same, "tp 1e-40 vocab {vocab} parts {parts} prefetch {prefetch}: {got:?} vs {want:?}");
                }
            }
        }
        eprintln!("spec_verify split at tp 1e-40: every draft rejected, the argmax committed, equal to the single block");
        // Invalid input is refused.
        let pd = upload(&[0.; 8])?;
        let dd = upload(&[0.])?;
        let out = upload(&[0.; 4])?;
        let scratch = upload(&[0.; 256])?;
        for parts in [0, 257] {
            assert_ne!(
                unsafe { ds4_spec_verify_split(dev, pd.1, pd.1, dd.1, 1, 2, 4, 1., 1., 1, out.1, scratch.1, parts) },
                0
            );
        }
        let hoisted = upload(&[0.; 64])?;
        let null = ptr::null_mut();
        for prefetch in [4, 32] {
            let e = unsafe {
                ds4_spec_verify_split_ex(dev, pd.1, pd.1, dd.1, 1, 2, 4, 1., 1., 1, out.1, scratch.1, 4, null, -1, prefetch)
            };
            assert_ne!(e, 0, "prefetch {prefetch}");
            let mut slot = -1;
            let e = unsafe { ds4_spec_verify_norm_hoist(dev, pd.1, 1, 2, 4, 1., hoisted.1, prefetch, &mut slot) };
            assert!(e != 0 && slot == -1, "prefetch {prefetch}");
        }
        // A hoisted half whose round is dropped unverified: joined once
        // (`HoistedNorm::drop`); a second join of the slot is refused.
        let mut slot = -1;
        assert_eq!(unsafe { ds4_spec_verify_norm_hoist(dev, pd.1, 1, 2, 4, 1., hoisted.1, 8, &mut slot) }, 0);
        assert!(slot >= 0);
        assert_eq!(unsafe { ds4_spec_verify_norm_join(dev, slot) }, 0);
        assert_ne!(unsafe { ds4_spec_verify_norm_join(dev, slot) }, 0);
        Ok(())
    }
    /// `WW_SPEC_SAMPLING_DEVICE` primitives (src/spec_feed.rs,
    /// `native/sample.cu`): the async read-back of a draw's id buffer equals
    /// the blocking copy, and the scatter writes each pair's id (as u32 bits,
    /// a failed id as 0) into a token-id vector on the same device and, with
    /// `WW_TEST_PEER`, on the peer (the peer copy after the source stream),
    /// leaving every other entry untouched. Run with
    /// `WW_TEST_DEVICE=0 WW_TEST_PEER=1 cargo test --release spec_sampling_device_kernels -- --ignored --nocapture`.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE (and WW_TEST_PEER for the peer path)"]
    fn spec_sampling_device_kernels_match_the_read_back() -> Result<()> {
        unsafe extern "C" {
            fn ds_spec_feed_read(device: i32, src: *const f32, n: i32, slot: *mut i32) -> i32;
            fn ds_spec_feed_wait(device: i32, slot: i32, out: *mut f32, n: i32) -> i32;
            fn ds_spec_feed_scatter(
                dst_device: i32,
                ids_bits: *mut u32,
                landing: *mut f32,
                src_device: i32,
                src: *const f32,
                src_n: i32,
                dst: *const i32,
                from: *const i32,
                count: i32,
                vocab: i32,
                fence: *mut i32,
            ) -> i32;
            fn ds_spec_feed_fence(dst_device: i32, fence: i32) -> i32;
        }
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer = crate::env::int_opt("WW_TEST_PEER").map(|p| p as i32);
        let alloc = |device: i32, data: &[f32]| -> Result<*mut f32> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(device, &mut p, data.len()) })?;
            checked(dev_upload_f32(device, p, data.as_ptr(), data.len()))?;
            Ok(p)
        };
        // Two sessions' slots (ids, then the adaptive flags plane).
        let mut src = vec![0f32; 64];
        for (i, v) in src.iter_mut().enumerate().take(32) {
            *v = (i as f32 * 4093.) % 129_280.;
        }
        src[3] = -1.; // a failed chain
        src[40] = 1.; // a flag
        let src_dev = alloc(dev, &src)?;
        let mut slot = -1;
        assert_eq!(unsafe { ds_spec_feed_read(dev, src_dev, 64, &mut slot) }, 0);
        let mut back = vec![0f32; 64];
        assert_eq!(unsafe { ds_spec_feed_wait(dev, slot, back.as_mut_ptr(), 64) }, 0);
        assert_eq!(back, src, "the async read-back equals the draw buffer");
        let pairs_dst = [1i32, 2, 3, 4, 7, 8];
        let pairs_from = [0i32, 1, 2, 3, 16, 17];
        for target in std::iter::once(dev).chain(peer) {
            let base: Vec<f32> = (0..10u32).map(|i| f32::from_bits(1000 + i)).collect();
            let ids = alloc(target, &base)?;
            let landing = alloc(target, &[0f32; 64])?;
            let mut fence = -1;
            let e = unsafe {
                ds_spec_feed_scatter(
                    target,
                    ids.cast(),
                    landing,
                    dev,
                    src_dev,
                    64,
                    pairs_dst.as_ptr(),
                    pairs_from.as_ptr(),
                    6,
                    129_280,
                    &mut fence,
                )
            };
            assert_eq!(e, 0);
            assert_eq!(unsafe { ds_spec_feed_fence(target, fence) }, 0);
            let mut got = vec![0f32; 10];
            checked(unsafe { ds_copy_f32(target, got.as_mut_ptr(), ids, 10, 1) })?;
            let got: Vec<u32> = got.into_iter().map(f32::to_bits).collect();
            let mut want: Vec<u32> = (0..10).map(|i| 1000 + i).collect();
            for (&d, &f) in pairs_dst.iter().zip(&pairs_from) {
                want[d as usize] = crate::model::spec_feed::feed_id(src[f as usize]);
            }
            assert_eq!(want[4], 0, "the failed id embeds token 0");
            assert_eq!(got, want, "scatter onto device {target} (source {dev})");
            unsafe {
                ds_free(target, ids.cast());
                ds_free(target, landing.cast());
            }
        }
        unsafe { ds_free(dev, src_dev.cast()) };
        checked(unsafe { ds_set_device(dev) })?;
        Ok(())
    }
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn markov_chain_and_greedy_reductions() -> Result<()> {
        let dev: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let cols = 517usize;
        let upload =
            |bytes: *const c_void, rows: usize, cols: usize, mode: i32| -> Result<Matrix> {
                let mut p = ptr::null_mut();
                checked(unsafe {
                    ds_upload(
                        dev,
                        &mut p,
                        bytes,
                        ptr::null(),
                        rows.try_into()?,
                        cols.try_into()?,
                        mode,
                    )
                })?;
                Ok(Matrix {
                    full: std::ptr::null_mut(),
                    peer: None,
                    device: dev,
                    ptr: p,
                    rows,
                    cols,
                    mode,
                    round_output: false,
                })
            };
        let as_f32 = |v: &[f32]| upload(v.as_ptr().cast(), 1, v.len(), 0);
        let mut x = vec![-1f32; cols * 3];
        x[15] = 1.;
        x[512] = 1.;
        x[cols + 300] = 2.;
        x[cols * 2 + 2] = f32::NAN;
        let mut scores = as_f32(&x)?;
        let tmp = as_f32(&vec![0.; 3 * 32])?;
        let ids = as_f32(&[0.; 3])?;
        let mut host = [0.; 3];
        let read = |dst: &mut [f32]| {
            checked(unsafe { ds_copy_f32(dev, dst.as_mut_ptr(), ids.ptr.cast(), dst.len(), 1) })
        };
        assert_eq!(
            unsafe {
                ds4_argmax(
                    dev,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [15., 300., -1.]);
        x.fill(0.);
        scores = as_f32(&x)?;
        let mut emb = vec![half::bf16::ZERO; cols * 256];
        let mut head = emb.clone();
        for (i, (from, to)) in [(4, 33), (33, 512), (512, 9)].into_iter().enumerate() {
            emb[from * 256 + i] = half::bf16::ONE;
            head[to * 256 + i] = half::bf16::from_f32(2.);
        }
        let e = upload(emb.as_ptr().cast(), cols, 256, 1)?;
        let h = upload(head.as_ptr().cast(), cols, 256, 1)?;
        assert_eq!(
            unsafe {
                ds4_markov(
                    dev,
                    e.ptr,
                    h.ptr,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    4,
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [33., 512., 9.]);
        x[1] = f32::INFINITY;
        scores = as_f32(&x)?;
        assert_eq!(
            unsafe {
                ds4_markov(
                    dev,
                    e.ptr,
                    h.ptr,
                    scores.ptr.cast(),
                    tmp.ptr.cast(),
                    ids.ptr.cast(),
                    4,
                    3,
                    cols as i32,
                )
            },
            0
        );
        read(&mut host)?;
        assert_eq!(host, [-1.; 3]);
        let n = 4096;
        let mut logits = [0., 3f32.ln()].repeat(n);
        logits[0] = f32::NAN;
        let scores = as_f32(&logits)?;
        let scratch = as_f32(&vec![0.; n * 2])?;
        let samples = as_f32(&vec![0.; n])?;
        assert_eq!(
            unsafe {
                ds4_sample(
                    dev,
                    scores.ptr.cast(),
                    scratch.ptr.cast(),
                    samples.ptr.cast(),
                    n as i32,
                    2,
                    1.,
                    123456,
                )
            },
            0
        );
        let mut draws = vec![0.; n];
        checked(unsafe { ds_copy_f32(dev, draws.as_mut_ptr(), samples.ptr.cast(), n, 1) })?;
        assert_eq!(draws[0], -1.);
        let frequency = draws.iter().filter(|&&x| x == 1.).count() as f64 / (n - 1) as f64;
        assert!(
            (0.72..0.78).contains(&frequency),
            "unexpected categorical probability {frequency}"
        );
        assert_eq!(
            unsafe {
                ds4_sample(
                    dev,
                    scores.ptr.cast(),
                    scratch.ptr.cast(),
                    samples.ptr.cast(),
                    n as i32,
                    2,
                    f32::MAX,
                    123456,
                )
            },
            0
        );
        checked(unsafe { ds_copy_f32(dev, draws.as_mut_ptr(), samples.ptr.cast(), n, 1) })?;
        assert!(draws[1..].iter().all(|v| *v == 0. || *v == 1.));
        let hot = draws[1..].iter().filter(|&&v| v == 1.).count();
        assert!((1800..2300).contains(&hot));
        Ok(())
    }
    /// `WW_SPLIT_ARGMAX` identity on the hardware: per-half candidates
    /// merged on the owner (`ds4_split_select`) give exactly the ids of
    /// `ds4_argmax` / `ds4_sample` over the full rows at the vocabulary size,
    /// with forced ties across and inside the halves, bf16-rounded values,
    /// signed zeros and a NaN row; the fallback gather returns the full
    /// rows' bytes. Negative control: the merge with the larger id on ties
    /// (`wrong_tie`) must differ on the cross-half tie rows. Runs on
    /// `WW_TEST_DEVICE` (owner) and `WW_TEST_PEER` (default: the owner
    /// again; set it to the second GPU for the P2P copy). The batched
    /// selection (`ds4_split_select_batch`) is checked at 1, 3 and 6
    /// sessions with mixed temperatures against per-session full calls.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE (and optionally WW_TEST_PEER) on an RTX PRO 6000"]
    fn cuda_split_argmax_matches_full() -> Result<()> {
        use split_argmax::model;
        const VOCAB: usize = 129280;
        const HALF: usize = VOCAB / 2;
        let home: i32 = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: i32 = match crate::env::var("WW_TEST_PEER") {
            Ok(v) => v.parse()?,
            Err(_) => home,
        };
        if peer != home {
            for (a, b) in [(home, peer), (peer, home)] {
                checked(unsafe { ds_set_device(a) })?;
                extern "C" {
                    fn cudaDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
                    fn cudaGetLastError() -> c_int;
                }
                unsafe {
                    cudaDeviceEnablePeerAccess(b, 0);
                    cudaGetLastError();
                }
            }
        }
        let bf = |x: f32| half::bf16::from_f32(x).to_f32();
        let mut state = 0x853c49e6748fea9bu64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        struct Buf(i32, *mut f32);
        impl Drop for Buf {
            fn drop(&mut self) {
                unsafe { ds_free(self.0, self.1.cast()) };
            }
        }
        let alloc = |dev: i32, len: usize| -> Result<Buf> {
            let mut p = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(dev, &mut p, len) })?;
            Ok(Buf(dev, p))
        };
        let upload = |dev: i32, data: &[f32]| -> Result<Buf> {
            let b = alloc(dev, data.len())?;
            checked(dev_upload_f32(dev, b.1, data.as_ptr(), data.len()))?;
            Ok(b)
        };
        let read = |b: &Buf, len: usize| -> Result<Vec<f32>> {
            let mut out = vec![0f32; len];
            checked(unsafe { ds_copy_f32(b.0, out.as_mut_ptr(), b.1, len, 1) })?;
            Ok(out)
        };
        let mut raw = ptr::null_mut();
        assert_eq!(unsafe { ds4_split_new(home, peer, SPLIT_MAX_ROWS as i32, HALF as i32, &mut raw) }, 0);
        let split = SplitSelect { raw, peer, half: HALF };
        for rows in [1usize, 9, 54] {
            // Row kinds: 0 cross-half tie at the max, 1 tie inside the owner
            // half, 2 tie inside the peer half, 3 signed zeros, 4 NaN,
            // 5 values tying only after bf16 rounding, else random levels.
            let mut full = vec![0f32; rows * VOCAB];
            let mut ties = Vec::new();
            for r in 0..rows {
                let row = &mut full[r * VOCAB..(r + 1) * VOCAB];
                let levels = 1 + next(5);
                for v in row.iter_mut() {
                    *v = bf(next(levels) as f32 * 0.5 - 2.);
                }
                let top = bf(11.);
                match r % 7 {
                    0 => {
                        let (a, b) = (next(HALF as u64) as usize, HALF + next(HALF as u64) as usize);
                        row[a] = top;
                        row[b] = top;
                        ties.push(r);
                    }
                    1 => {
                        row[next(HALF as u64) as usize] = top;
                        row[next(HALF as u64) as usize] = top;
                    }
                    2 => {
                        row[HALF + next(HALF as u64) as usize] = top;
                        row[HALF + next(HALF as u64) as usize] = top;
                    }
                    3 => {
                        for v in row.iter_mut() {
                            *v = -v.abs() - 1.;
                        }
                        row[HALF + 5] = 0.;
                        row[77] = -0.;
                        ties.push(r);
                    }
                    4 => row[next(VOCAB as u64) as usize] = f32::NAN,
                    5 => {
                        row[HALF + 3] = bf(9. - 1e-3);
                        row[3] = bf(9. + 1e-3);
                        ties.push(r);
                    }
                    _ => {}
                }
            }
            let (mut home_half, mut peer_half) = (Vec::new(), Vec::new());
            for r in 0..rows {
                home_half.extend_from_slice(&full[r * VOCAB..r * VOCAB + HALF]);
                peer_half.extend_from_slice(&full[r * VOCAB + HALF..(r + 1) * VOCAB]);
            }
            let d_full = upload(home, &full)?;
            let d_home = upload(home, &home_half)?;
            let d_peer = upload(peer, &peer_half)?;
            let scratch = alloc(home, rows * VOCAB.div_ceil(256) * 2)?;
            let ids = alloc(home, rows)?;
            let run_full = |temperature: f32, seed: u64| -> Result<Vec<f32>> {
                let e = unsafe {
                    if temperature == 0. {
                        ds4_argmax(home, d_full.1, scratch.1, ids.1, rows as i32, VOCAB as i32)
                    } else {
                        ds4_sample(home, d_full.1, scratch.1, ids.1, rows as i32, VOCAB as i32, temperature, seed)
                    }
                };
                assert_eq!(e, 0);
                read(&ids, rows)
            };
            let run_split = |temperature: f32, seed: u64, wrong: i32| -> Result<Vec<f32>> {
                let e = unsafe {
                    ds4_split_select(split.raw, d_home.1, d_peer.1, ids.1, rows as i32, temperature, seed, wrong)
                };
                assert_eq!(e, 0);
                read(&ids, rows)
            };
            let want = run_full(0., 0)?;
            for r in 0..rows {
                let reference = model::reference(&full[r * VOCAB..(r + 1) * VOCAB]);
                assert_eq!(want[r], reference as f32, "rows {rows} row {r}: ds4_argmax vs reference");
            }
            assert_eq!(run_split(0., 0, 0)?, want, "rows {rows}: greedy split differs");
            for (temperature, seed) in [(0.7f32, 12345u64), (1.0, 99), (1.5, 0xdead_beef_cafe)] {
                assert_eq!(
                    run_split(temperature, seed, 0)?,
                    run_full(temperature, seed)?,
                    "rows {rows}: sampled split differs at T={temperature}"
                );
            }
            // Negative control: the wrong merge picks the peer's tied id. It
            // must differ on every forced cross-half tie row and on exactly
            // the rows the host model of the wrong merge predicts (random
            // rows whose top level occurs in both halves tie across too).
            let wrong = run_split(0., 0, 1)?;
            let crossed: Vec<usize> = (0..rows).filter(|&r| wrong[r] != want[r]).collect();
            let predicted: Vec<usize> = (0..rows)
                .filter(|&r| {
                    model::split_with(&full[r * VOCAB..(r + 1) * VOCAB], HALF, model::wrong_tie) as f32 != want[r]
                })
                .collect();
            assert!(
                ties.iter().all(|r| crossed.contains(r)),
                "rows {rows}: wrong tie-break must differ on every cross-half tie row"
            );
            assert_eq!(crossed, predicted, "rows {rows}: wrong tie-break differs outside the predicted rows");
            // The batched selection: 1, 3 and 6 sessions over row ranges of
            // these halves (shuffled order, a gap when there is room), with
            // mixed temperatures and per-session seeds. Every session's ids
            // must equal `ds4_argmax` / `ds4_sample` over its own full rows
            // (one call per session: the Gumbel row is the row within it).
            let run_full_at = |src: usize, n: usize, temperature: f32, seed: u64| -> Result<Vec<f32>> {
                let logits = unsafe { d_full.1.add(src * VOCAB) };
                let e = unsafe {
                    if temperature == 0. {
                        ds4_argmax(home, logits, scratch.1, ids.1, n as i32, VOCAB as i32)
                    } else {
                        ds4_sample(home, logits, scratch.1, ids.1, n as i32, VOCAB as i32, temperature, seed)
                    }
                };
                assert_eq!(e, 0);
                read(&ids, n)
            };
            let run_batch = |sessions: &[(usize, usize, f32, u64)]| -> Result<Vec<f32>> {
                let src: Vec<i32> = sessions.iter().map(|s| s.0 as i32).collect();
                let count: Vec<i32> = sessions.iter().map(|s| s.1 as i32).collect();
                let temperature: Vec<f32> = sessions.iter().map(|s| s.2).collect();
                let seed: Vec<u64> = sessions.iter().map(|s| s.3).collect();
                let e = unsafe {
                    ds4_split_select_batch(
                        split.raw,
                        d_home.1,
                        d_peer.1,
                        sessions.len() as i32,
                        src.as_ptr(),
                        count.as_ptr(),
                        temperature.as_ptr(),
                        seed.as_ptr(),
                        ids.1,
                        0,
                    )
                };
                assert_eq!(e, 0);
                read(&ids, sessions.iter().map(|s| s.1).sum())
            };
            const TEMPS: [f32; 6] = [0., 0.7, 1.0, 1.5, 0., 0.3];
            for want_sessions in [1usize, 3, 6] {
                if want_sessions > rows {
                    continue;
                }
                let mut cuts: Vec<usize> = (1..want_sessions).map(|k| k * rows / want_sessions).collect();
                cuts.insert(0, 0);
                cuts.push(rows);
                let mut sessions: Vec<(usize, usize, f32, u64)> = cuts
                    .windows(2)
                    .enumerate()
                    .map(|(k, w)| (w[0], w[1] - w[0], TEMPS[k % TEMPS.len()], 0x9e37_79b9 * (k as u64 + 1)))
                    .collect();
                if rows >= 2 * want_sessions && sessions[0].1 > 1 {
                    sessions[0].0 += 1; // a gap: row 0 belongs to no session
                    sessions[0].1 -= 1;
                }
                sessions.reverse();
                let got = run_batch(&sessions)?;
                let mut at = 0;
                for &(src, n, temperature, seed) in &sessions {
                    let want = run_full_at(src, n, temperature, seed)?;
                    assert_eq!(
                        got[at..at + n],
                        want[..],
                        "rows {rows}: batched session [{src}, +{n}) T={temperature} differs from the full selection"
                    );
                    at += n;
                }
                // Negative control: the same sessions with their seeds
                // rotated must change some sampled session's ids.
                if sessions.iter().filter(|s| s.2 != 0.).count() >= 2 {
                    let mut rotated = sessions.clone();
                    let seeds: Vec<u64> = rotated.iter().map(|s| s.3).collect();
                    for (k, s) in rotated.iter_mut().enumerate() {
                        s.3 = seeds[(k + 1) % seeds.len()];
                    }
                    assert_ne!(run_batch(&rotated)?, got, "rows {rows}: seeds are not per session");
                }
            }
            // The fallback gather returns the interleaved bytes exactly.
            let landing = alloc(home, rows * HALF)?;
            let out = alloc(home, rows * VOCAB)?;
            assert_eq!(unsafe { ds4_split_gather(split.raw, d_home.1, d_peer.1, landing.1, out.1, rows as i32) }, 0);
            let gathered = read(&out, rows * VOCAB)?;
            assert!(
                gathered.iter().zip(&full).all(|(a, b)| a.to_bits() == b.to_bits()),
                "rows {rows}: gathered logits differ"
            );
        }
        drop(split);
        checked(unsafe { ds_set_device(home) })
    }
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an RTX PRO 6000"]
    fn packed_dense_matches_mxfp8_and_is_batch_invariant() -> Result<()> {
        let dev = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let (rows, cols, batch, groups) = (128usize, 128usize, 9usize, 2usize);
        let w: Vec<u8> = (0..rows * cols)
            .map(|i| (((i * 37 + i / 13) % 125) as u8) | (((i % 3 == 0) as u8) << 7))
            .collect();
        let sc: Vec<u8> = (0..rows / 32 * cols / 32)
            .map(|j| 119 + (j % 7) as u8)
            .collect();
        let x: Vec<f32> = (0..cols * groups * batch)
            .map(|i| half::bf16::from_f32(((i * 17 % 257) as f32 - 127.) / 97.).to_f32())
            .collect();
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        let run = |mode: i32| -> Result<(Vec<f32>, Vec<f32>)> {
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    dev,
                    &mut raw,
                    w.as_ptr().cast(),
                    sc.as_ptr().cast(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device: dev,
                ptr: raw,
                rows,
                cols,
                mode,
                round_output: false,
            };
            let mut all = vec![0.; rows * batch];
            let mut single = all.clone();
            checked(unsafe {
                ds_gemm(
                    ctx,
                    w.ptr,
                    x.as_ptr(),
                    all.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    batch as i32,
                    groups as i32,
                    mode,
                )
            })?;
            for (input, out) in x
                .chunks_exact(cols * groups)
                .zip(single.chunks_exact_mut(rows))
            {
                checked(unsafe {
                    ds_gemm(
                        ctx,
                        w.ptr,
                        input.as_ptr(),
                        out.as_mut_ptr(),
                        rows as i32,
                        cols as i32,
                        1,
                        groups as i32,
                        mode,
                    )
                })?;
            }
            Ok((all, single))
        };
        // Per-row head scales include independent signs and exponents for every
        // vocabulary row and each group of 32 channels. Exercise a partial 8-row tile.
        let head_weights: Vec<_> = (0..rows * cols)
            .map(|i| {
                half::bf16::from_f32(
                    (((i * 11) % 91) as f32 - 45.)
                        * 2f32.powi(((i / cols + i % cols / 32) % 13) as i32 - 6),
                )
            })
            .collect();
        let head_run = |mode: i32| -> Result<Vec<f32>> {
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    dev,
                    &mut raw,
                    head_weights.as_ptr().cast(),
                    ptr::null(),
                    rows as i32,
                    cols as i32,
                    mode,
                )
            })?;
            let w = Matrix {
                full: std::ptr::null_mut(),
                peer: None,
                device: dev,
                ptr: raw,
                rows,
                cols,
                mode,
                round_output: true,
            };
            let mut out = vec![0.; rows * batch];
            checked(unsafe {
                ds_gemm(
                    ctx,
                    w.ptr,
                    x.as_ptr(),
                    out.as_mut_ptr(),
                    rows as i32,
                    cols as i32,
                    batch as i32,
                    1,
                    mode,
                )
            })?;
            Ok(out)
        };
        for (a, b) in head_run(3)?.into_iter().zip(head_run(7)?) {
            assert!(
                (a - b).abs() <= (0.01 * a.abs()).max(0.01),
                "wrong per-row head scale {a}, {b}"
            );
        }
        let (base, _) = run(2)?;
        let (packed, single) = run(4)?;
        unsafe { ds_dense_destroy(ctx) };
        assert_eq!(
            packed, single,
            "projection depended on other tokens in the block"
        );
        for (a, b) in base.into_iter().zip(packed) {
            assert!(
                (a - b).abs() < 0.001 * (1. + a.abs()),
                "wrong packed tile: reference {a}, got {b}"
            );
        }
        Ok(())
    }

    #[test]
    fn verification_tile_policy_keeps_configured_tiles_above_the_limit() {
        // Off (0): the configured count at every row count.
        for rows in [1, 7, 31, 32, 36, 48, 64, 512] {
            assert_eq!(verification_mx_tiles(4, 0, rows), 4);
            assert_eq!(verification_mx_tiles(2, 0, rows), 2);
            assert_eq!(verification_mx_tiles(1, 0, rows), 1);
        }
        // One tile up to and including the limit, configured above it.
        for rows in 1..=64 {
            assert_eq!(verification_mx_tiles(4, 64, rows), 1);
        }
        assert_eq!(verification_mx_tiles(4, 64, 65), 4);
        assert_eq!(verification_mx_tiles(2, 48, 49), 2);
        assert_eq!(verification_mx_tiles(4, 36, 36), 1);
        assert_eq!(verification_mx_tiles(4, 36, 37), 4);
    }

    #[test]
    fn dense_tile_selection_wiring() {
        let c = TileConfig {
            head_row_tiles: true,
            head_token_tiles: None,
            prefill_tiles: 2,
            verification_tiles: 4,
            verification_single_upto: 64,
        };
        // Vocabulary head: its own rule, never the MX tile settings or the limit.
        for (batch, want) in [(1, 1), (8, 1), (9, 2), (16, 2), (17, 4), (36, 4), (64, 4)] {
            assert_eq!(dense_mx_tiles(c, 7, false, true, batch), want, "head batch {batch}");
            assert_eq!(dense_mx_tiles(c, 7, true, true, batch), want, "head prefill batch {batch}");
        }
        assert_eq!(dense_mx_tiles(c, 7, false, false, 36), 1);
        assert_eq!(dense_mx_tiles(TileConfig { head_row_tiles: false, ..c }, 7, false, true, 36), 1);
        // Prompt ingestion takes precedence over verification and ignores the limit.
        for batch in [1, 36, 64, 512] {
            assert_eq!(dense_mx_tiles(c, 4, true, true, batch), 2);
            assert_eq!(dense_mx_tiles(c, 4, true, false, batch), 2);
        }
        // Verification: one tile up to the limit, configured above it.
        assert_eq!(dense_mx_tiles(c, 4, false, true, 36), 1);
        assert_eq!(dense_mx_tiles(c, 4, false, true, 64), 1);
        assert_eq!(dense_mx_tiles(c, 4, false, true, 65), 4);
        assert_eq!(dense_mx_tiles(c, 4, false, true, 129), 4);
        let off = TileConfig { verification_single_upto: 0, ..c };
        assert_eq!(dense_mx_tiles(off, 4, false, true, 36), 4);
        // Neither prefill nor verification (drafter, plain decode): one tile.
        assert_eq!(dense_mx_tiles(c, 4, false, false, 36), 1);
        assert_eq!(dense_mx_tiles(c, 2, false, false, 512), 1);
    }

    #[test]
    fn verification_tile_limit_warns_when_inert() {
        assert!(verification_single_upto_warning(0).is_none());
        assert!(verification_single_upto_warning(1).is_some());
        assert!(verification_single_upto_warning(31).is_some());
        assert!(verification_single_upto_warning(32).is_none());
        assert!(verification_single_upto_warning(64).is_none());
    }

    #[test]
    fn verification_tile_limit_is_parsed_strictly() {
        use std::env::VarError;
        assert_eq!(verification_single_upto(Err(VarError::NotPresent)).unwrap(), 0);
        assert_eq!(verification_single_upto(Ok("0".into())).unwrap(), 0);
        assert_eq!(verification_single_upto(Ok("64".into())).unwrap(), 64);
        assert_eq!(verification_single_upto(Ok(" 48 ".into())).unwrap(), 48);
        for bad in ["", "-1", "1.5", "all", "4097"] {
            assert!(verification_single_upto(Ok(bad.into())).is_err(), "{bad:?}");
        }
    }

    /// Decode verification shapes of the attention and shared-expert packed
    /// projections, run with four token tiles (production `WW_VERIFY_MX_TILES=4`)
    /// and with the one-tile policy (`WW_VERIFY_MX_TILES_UPTO`), compared bit for
    /// bit at every row count 1..=48 plus 64, with `round_output` 0 and 1
    /// (production attention projections round). Rows below 32 run the same kernel
    /// either way (a control); from 32 rows the grids differ. Also checks that a
    /// row's result does not depend on the other rows in the step (row 0 and the
    /// last row against a one-row launch).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn cuda_verification_tiles_are_bit_identical_on_decode_shapes() -> Result<()> {
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Ctx(ctx);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // (name, rows, cols, groups, full_rows): the tensor-parallel halves of
        // `wq_b` and `wo_b` keep the full matrix's split count.
        let shapes = [
            ("wq_a", 1280usize, 5120usize, 1usize, 1280usize),
            ("wq_b half", 16384, 1280, 1, 32768),
            ("wkv", 512, 5120, 1, 512),
            ("wo_a", 8192, 4096, 8, 8192),
            ("wo_b half", 2560, 8192, 1, 5120),
            ("shared 2304", 2304, 5120, 1, 2304),
            ("shared down", 5120, 2048, 1, 5120),
        ];
        let batches: Vec<usize> = (1..=48).chain([64]).collect();
        let max_batch = *batches.iter().max().unwrap();
        let mut checked_values = 0usize;
        for (name, rows, cols, groups, full_rows) in shapes {
            // Finite E4M3 bytes (0x7f / 0xff are NaN) and block exponents
            // around 2^0 with a spread, so sums carry rounding.
            let w: Vec<u8> = (0..rows * cols)
                .map(|_| {
                    let b = next() as u8;
                    if b & 0x7f == 0x7f { b ^ 1 } else { b }
                })
                .collect();
            let sc: Vec<u8> = (0..rows / 32 * cols / 32)
                .map(|_| 112 + (next() % 24) as u8)
                .collect();
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(dev, &mut raw, w.as_ptr().cast(), sc.as_ptr().cast(), rows as c_int, cols as c_int, 4)
            })?;
            let n_in = max_batch * groups * cols;
            let x: Vec<f32> = (0..n_in)
                .map(|_| {
                    let r = next();
                    let m = (r % 20001) as f32 / 10000. - 1.;
                    m * 2f32.powi(((r >> 32) % 9) as i32 - 4)
                })
                .collect();
            let (mut xd, mut ya, mut yb) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
            checked(unsafe { ds_alloc_f32(dev, &mut xd, n_in) })?;
            checked(unsafe { ds_alloc_f32(dev, &mut ya, max_batch * rows) })?;
            checked(unsafe { ds_alloc_f32(dev, &mut yb, max_batch * rows) })?;
            checked(unsafe { ds_copy_f32(dev, xd, x.as_ptr(), n_in, 0) })?;
            let run = |y: *mut f32, batch: usize, x: *const f32, tiles: c_int, round: c_int| -> Result<Vec<f32>> {
                checked(unsafe {
                    ds_project(ctx.0, raw, x, y, rows as c_int, cols as c_int, batch as c_int,
                        groups as c_int, 4, round, 0, tiles, full_rows as c_int)
                })
                .with_context(|| format!("{name} batch {batch} tiles {tiles} round {round}"))?;
                let mut out = vec![0f32; batch * rows];
                checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), y, out.len(), 1) })?;
                Ok(out)
            };
            // Production attention projections run with `round_output` = 1.
            for (round, &batch) in [0, 1].into_iter().flat_map(|r| batches.iter().map(move |b| (r, b))) {
                let four = run(ya, batch, xd, 4, round)?;
                let one = run(yb, batch, xd, verification_mx_tiles(4, 64, batch), round)?;
                assert!(four.iter().all(|v| v.is_finite()), "{name} batch {batch}: non-finite output");
                for (i, (a, b)) in four.iter().zip(&one).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{name} round {round} batch {batch} row {} col {}: four tiles {a} one tile {b}",
                        i / rows,
                        i % rows
                    );
                }
                if batch >= 32 {
                    let two = run(yb, batch, xd, 2, round)?;
                    assert!(four.iter().zip(&two).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{name} batch {batch}: two tiles differ");
                }
                if batch == 36 || batch == 48 {
                    for r in [0, batch - 1] {
                        let x_row = unsafe { xd.add(r * groups * cols) };
                        let single = run(yb, 1, x_row, 1, round)?;
                        assert!(single.iter().zip(&four[r * rows..(r + 1) * rows])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{name} batch {batch}: row {r} depends on the other rows");
                    }
                }
                checked_values += four.len();
            }
            unsafe {
                ds_free(dev, xd.cast());
                ds_free(dev, ya.cast());
                ds_free(dev, yb.cast());
                ds_free(dev, raw);
            }
        }
        eprintln!("verification tiles: {checked_values} outputs bit-identical");
        Ok(())
    }

    /// `WW_STABLE_DOT_WS`: the weight-stationary `stable_dot` overload against
    /// today's `stable_dot<W, false, 4>` (both followed by `mx_sum`), bit for
    /// bit, on the router (BF16 384 x 5,120, mode 6) and hyper-connection
    /// (FP32 24 x 20,480, mode 5) shapes, plus the other mode 5/6 matrices
    /// (compressor, indexer, drafter router) and a K that is not a multiple of
    /// 1,024, at 1 / 6 / 8 / 36 / 48 / 128 rows with `round_output` 0 and 1.
    /// Selects the kernel per call through `ds_stable_dot_ws_force`.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn cuda_stable_dot_ws_matches() -> Result<()> {
        unsafe extern "C" {
            fn ds_stable_dot_ws_force(v: c_int);
            fn ds_stable_dot_ws_launches() -> u64;
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe { ds_stable_dot_ws_force(-1) }
            }
        }
        let _restore = Restore;
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Ctx(ctx);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut value = move || {
            let r = next();
            let m = (r % 20001) as f32 / 10000. - 1.;
            m * 2f32.powi(((r >> 32) % 9) as i32 - 4)
        };
        // (name, rows, cols, mode): mode 5 = FP32 weights, 6 = BF16 weights.
        let shapes = [
            ("router", 384usize, 5120usize, 6),
            ("hc", 24, 20480, 5),
            ("compressor", 512, 5120, 6),
            ("indexer weights_proj", 32, 5120, 6),
            ("indexer wk", 128, 512, 6),
            ("drafter router", 128, 5120, 6),
            ("odd K fp32", 48, 3000, 5),
        ];
        let batches = [1usize, 6, 8, 36, 48, 128];
        let max_batch = *batches.iter().max().unwrap();
        let mut compared = 0usize;
        for (name, rows, cols, mode) in shapes {
            let wf: Vec<f32> = (0..rows * cols).map(|_| value()).collect();
            let bytes: Vec<u8> = if mode == 5 {
                wf.iter().flat_map(|v| v.to_le_bytes()).collect()
            } else {
                wf.iter().flat_map(|v| half::bf16::from_f32(*v).to_bits().to_le_bytes()).collect()
            };
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(dev, &mut raw, bytes.as_ptr().cast(), ptr::null(), rows as c_int, cols as c_int, mode)
            })?;
            let n_in = max_batch * cols;
            let x: Vec<f32> = (0..n_in).map(|_| value()).collect();
            let (mut xd, mut y) = (ptr::null_mut(), ptr::null_mut());
            checked(unsafe { ds_alloc_f32(dev, &mut xd, n_in) })?;
            checked(unsafe { ds_alloc_f32(dev, &mut y, max_batch * rows) })?;
            checked(unsafe { ds_copy_f32(dev, xd, x.as_ptr(), n_in, 0) })?;
            let run = |batch: usize, round: c_int, ws: c_int| -> Result<Vec<f32>> {
                unsafe { ds_stable_dot_ws_force(ws) };
                // 0xff bytes are NaN: an unwritten output fails the finite check.
                checked(unsafe {
                    ds_fill_bytes(dev, y.cast(), max_batch * rows * 4, 0xff)
                })?;
                let before = unsafe { ds_stable_dot_ws_launches() };
                checked(unsafe {
                    ds_project(ctx.0, raw, xd, y, rows as c_int, cols as c_int, batch as c_int, 1, mode, round, 0, 1, rows as c_int)
                })
                .with_context(|| format!("{name} batch {batch} round {round} ws {ws}"))?;
                // The weight-stationary kernel ran iff it was forced on (no silent fallback).
                let launched = unsafe { ds_stable_dot_ws_launches() } - before;
                assert_eq!(launched, ws as u64, "{name} batch {batch} round {round}: ws {ws} launched {launched}");
                let mut out = vec![0f32; batch * rows];
                checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), y, out.len(), 1) })?;
                Ok(out)
            };
            for round in [0, 1] {
                for &batch in &batches {
                    let base = run(batch, round, 0)?;
                    let ws = run(batch, round, 1)?;
                    assert!(base.iter().all(|v| v.is_finite()), "{name} batch {batch}: non-finite output");
                    assert!(ws.iter().all(|v| v.is_finite()), "{name} batch {batch}: non-finite ws output");
                    for (i, (a, b)) in base.iter().zip(&ws).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{name} round {round} batch {batch} token {} row {}: stable_dot {a} ws {b}",
                            i / rows,
                            i % rows
                        );
                    }
                    compared += base.len();
                }
            }
            unsafe {
                ds_free(dev, xd.cast());
                ds_free(dev, y.cast());
                ds_free(dev, raw);
            }
        }
        eprintln!("stable_dot_ws: {compared} outputs bit-identical");
        Ok(())
    }

    /// Rows per CTA the weight-stationary dispatch picks (native/dense.cu
    /// `stable_dot_ws_rows`) for `rows` x one group under a configured R.
    fn ws_rows_for(forced: i32, rows: usize, batch: usize) -> i32 {
        if forced != 0 && rows.is_multiple_of(forced as usize) {
            forced
        } else if batch > 16 && rows.is_multiple_of(16) {
            16
        } else if rows.is_multiple_of(8) {
            8
        } else {
            0
        }
    }

    struct TestRng(u64);
    impl TestRng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// Values in (-1, 1) x 2^[-4, 4]: sums carry rounding.
        fn value(&mut self) -> f32 {
            let r = self.next();
            ((r % 20001) as f32 / 10000. - 1.) * 2f32.powi(((r >> 32) % 9) as i32 - 4)
        }
        /// Finite E4M3 bytes (0x7f / 0xff are NaN).
        fn e4m3(&mut self) -> u8 {
            let b = self.next() as u8;
            if b & 0x7f == 0x7f { b ^ 1 } else { b }
        }
    }

    /// Upload a random matrix in `mode` (4: packed MXFP8, 5: FP32, 6: BF16, 7:
    /// packed head from BF16).
    fn upload_random(dev: c_int, rng: &mut TestRng, rows: usize, cols: usize, mode: c_int) -> Result<*mut c_void> {
        let mut raw = ptr::null_mut();
        match mode {
            4 => {
                let w: Vec<u8> = (0..rows * cols).map(|_| rng.e4m3()).collect();
                let sc: Vec<u8> = (0..rows / 32 * cols / 32).map(|_| 112 + (rng.next() % 24) as u8).collect();
                checked(unsafe { ds_upload(dev, &mut raw, w.as_ptr().cast(), sc.as_ptr().cast(), rows as c_int, cols as c_int, 4) })?;
            }
            5 => {
                let w: Vec<f32> = (0..rows * cols).map(|_| rng.value()).collect();
                checked(unsafe { ds_upload(dev, &mut raw, w.as_ptr().cast(), ptr::null(), rows as c_int, cols as c_int, 5) })?;
            }
            6 | 7 => {
                let w: Vec<u16> = (0..rows * cols).map(|_| half::bf16::from_f32(rng.value()).to_bits()).collect();
                checked(unsafe { ds_upload(dev, &mut raw, w.as_ptr().cast(), ptr::null(), rows as c_int, cols as c_int, mode) })?;
            }
            _ => anyhow::bail!("mode {mode}"),
        }
        Ok(raw)
    }

    /// `WW_DENSE_GROUPED`: `ds_project_grouped` against one `ds_project` per
    /// job, bit for bit, on every group the decode layer launches:
    /// `wq_a` + `wkv` (packed, all rows), `indexer.wq_b` per span (packed,
    /// input `qr`), `indexer.weights_proj` per span (BF16 dot) and the
    /// compressor `wkv` + `wgate` pair (BF16 dot), at 1 / 6 / 36 / 48 / 128
    /// rows (split into up to six spans for the per-span groups), with
    /// `round_output` 0 and 1, packed token tiles 1, 2 and 4, and every
    /// weight-stationary (R, TB) pair (reference: the plain `stable_dot`).
    /// Outputs start as NaN bytes; the grouped-launch counter must advance by
    /// exactly one per grouped call (no silent fallback).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn cuda_dense_grouped_matches() -> Result<()> {
        unsafe extern "C" {
            fn ds_stable_dot_ws_force(v: c_int);
            fn ds_dense_grouped_launches() -> u64;
            fn ds_stable_dot_ws_tile_launches(r: c_int, tb: c_int) -> u64;
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    ds_stable_dot_ws_force(-1);
                    ds_stable_dot_ws_set_tiles(0, 8);
                }
            }
        }
        let _restore = Restore;
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Ctx(ctx);
        let mut rng = TestRng(0x6a09_e667_f3bc_c908);
        let max_batch = 128usize;
        // Inputs: x (5,120 columns) and qr (1,280 columns), random, on the device.
        let mut inputs = HashMap::new();
        for cols in [5120usize, 1280] {
            let host: Vec<f32> = (0..max_batch * cols).map(|_| rng.value()).collect();
            let mut d = ptr::null_mut();
            checked(unsafe { ds_alloc_f32(dev, &mut d, host.len()) })?;
            checked(unsafe { ds_copy_f32(dev, d, host.as_ptr(), host.len(), 0) })?;
            inputs.insert(cols, d);
        }
        // (group, [(name, rows, mode)], input cols, one job per span).
        let groups: [(&str, &[(&str, usize, c_int)], usize, bool); 4] = [
            ("wq_a + wkv", &[("wq_a", 1280, 4), ("wkv", 512, 4)], 5120, false),
            ("indexer.wq_b per span", &[("indexer.wq_b", 4096, 4)], 1280, true),
            ("indexer.weights_proj per span", &[("indexer.weights_proj", 32, 6)], 5120, true),
            ("compressor wkv + wgate", &[("compressor.wkv", 512, 6), ("compressor.wgate", 512, 6)], 5120, false),
        ];
        let mut compared = 0usize;
        let mut grouped_calls = 0usize;
        for (group, shapes, cols, per_span) in groups {
            let weights: Vec<_> = shapes
                .iter()
                .map(|&(_, rows, mode)| upload_random(dev, &mut rng, rows, cols, mode))
                .collect::<Result<_>>()?;
            let mode = shapes[0].2;
            let x = inputs[&cols];
            for batch in [1usize, 6, 36, 48, 128] {
                // Per-span groups: up to six spans as equal as possible.
                let parts: Vec<(usize, usize)> = if per_span {
                    let n = batch.min(6);
                    let mut row = 0;
                    (0..n)
                        .map(|i| {
                            let len = batch / n + usize::from(i < batch % n);
                            row += len;
                            (row - len, len)
                        })
                        .collect()
                } else {
                    vec![(0, batch)]
                };
                // (name, weight, rows, first row, rows of the job)
                let jobs: Vec<(&str, *mut c_void, usize, usize, usize)> = parts
                    .iter()
                    .flat_map(|&(row, len)| shapes.iter().zip(&weights).map(move |(&(name, rows, _), &w)| (name, w, rows, row, len)))
                    .collect();
                let settings: Vec<(c_int, c_int, c_int)> = if mode == 4 {
                    vec![(1, 0, 8), (2, 0, 8), (4, 0, 8)]
                } else {
                    let mut v = vec![(1, 0, 8)];
                    for r in [4, 8, 16] {
                        for tb in [4, 8, 16] {
                            v.push((1, r, tb));
                        }
                    }
                    v
                };
                for round in [0, 1] {
                    for &(tiles, r, tb) in &settings {
                        let mut outs = Vec::new();
                        let mut table = Vec::new();
                        for &(name, w, rows, row, len) in &jobs {
                            let (mut a, mut b) = (ptr::null_mut(), ptr::null_mut());
                            checked(unsafe { ds_alloc_f32(dev, &mut a, len * rows) })?;
                            checked(unsafe { ds_alloc_f32(dev, &mut b, len * rows) })?;
                            for y in [a, b] {
                                checked(unsafe { ds_fill_bytes(dev, y.cast(), len * rows * 4, 0xff) })?;
                            }
                            // Reference: today's path, one `ds_project` per job
                            // (the plain `stable_dot` for dots).
                            unsafe { ds_stable_dot_ws_force(0) };
                            checked(unsafe {
                                ds_project(ctx.0, w, x.add(row * cols), a, rows as c_int, cols as c_int, len as c_int, 1, mode, round, 0, tiles, rows as c_int)
                            })
                            .with_context(|| format!("{group} {name} batch {batch}"))?;
                            table.push(DenseJob {
                                w,
                                y: b,
                                in_offset: (row * cols) as i64,
                                rows: rows as c_int,
                                cols: cols as c_int,
                                batch: len as c_int,
                                round,
                                mx_tiles: tiles,
                            });
                            outs.push((name, rows, row, len, a, b));
                        }
                        unsafe {
                            ds_stable_dot_ws_force(1);
                            checked(ds_stable_dot_ws_set_tiles(r, tb))?;
                        }
                        let r_eff = ws_rows_for(r, jobs[0].2, jobs[0].4);
                        let uniform = jobs.iter().all(|j| ws_rows_for(r, j.2, j.4) == r_eff);
                        let before = unsafe { ds_dense_grouped_launches() };
                        let tiles_before = unsafe { ds_stable_dot_ws_tile_launches(r_eff, tb) };
                        let rc = unsafe {
                            ds_project_grouped(ctx.0, x, max_batch * cols, table.as_ptr(), table.len() as c_int, mode, ptr::null_mut())
                        };
                        let expect = if table.len() > 16 || (mode != 4 && !uniform) { -2 } else { 0 };
                        assert_eq!(rc, expect, "{group} batch {batch} jobs {}: grouped status", table.len());
                        let launched = unsafe { ds_dense_grouped_launches() } - before;
                        assert_eq!(launched, u64::from(rc == 0), "{group} batch {batch}: grouped launches");
                        if rc == 0 {
                            grouped_calls += 1;
                            if mode != 4 {
                                let ran = unsafe { ds_stable_dot_ws_tile_launches(r_eff, tb) } - tiles_before;
                                assert_eq!(ran, 1, "{group} batch {batch}: WS R={r_eff} TB={tb} did not run");
                            }
                        }
                        for (name, rows, row, len, a, b) in outs {
                            let (mut ra, mut rb) = (vec![0f32; len * rows], vec![0f32; len * rows]);
                            checked(unsafe { ds_copy_f32(dev, ra.as_mut_ptr(), a, ra.len(), 1) })?;
                            checked(unsafe { ds_copy_f32(dev, rb.as_mut_ptr(), b, rb.len(), 1) })?;
                            assert!(ra.iter().all(|v| v.is_finite()), "{group} {name} batch {batch}: non-finite reference");
                            if rc == 0 {
                                for (i, (p, q)) in ra.iter().zip(&rb).enumerate() {
                                    assert_eq!(
                                        p.to_bits(),
                                        q.to_bits(),
                                        "{group} {name} batch {batch} rows {row}+{len} round {round} tiles {tiles} R {r} TB {tb} token {} row {}: {p} vs grouped {q}",
                                        i / rows,
                                        i % rows
                                    );
                                }
                                compared += ra.len();
                            }
                            unsafe {
                                ds_free(dev, a.cast());
                                ds_free(dev, b.cast());
                            }
                        }
                    }
                }
            }
            for w in weights {
                unsafe { ds_free(dev, w) };
            }
        }
        for (_, d) in inputs {
            unsafe { ds_free(dev, d.cast()) };
        }
        eprintln!("dense grouped: {grouped_calls} grouped launches, {compared} outputs bit-identical");
        Ok(())
    }

    /// `WW_HEAD_TOKEN_TILES`: the vocabulary head (`mode` 7, packed per-row
    /// scales, always rounded) with 2, 4 and 8 token tiles against one tile and
    /// against today's `WW_HEAD_ROW_TILES` choice, bit for bit, at every row
    /// count 1..=128, on the production head half (64,640 x 5,120: one split)
    /// and a 1,024-row slice (32 splits). The tile count comes from
    /// `dense_mx_tiles` with the knob set, so the wiring is covered too. The
    /// eight-tile kernel's launch counter must advance whenever eight tiles
    /// were requested.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn cuda_head_token_tiles_matches() -> Result<()> {
        unsafe extern "C" {
            fn ds_head_tiles8_launches() -> u64;
        }
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Ctx(ctx);
        let mut rng = TestRng(0xbb67_ae85_84ca_a73b);
        let cols = 5120usize;
        let max_batch = 128usize;
        let host: Vec<f32> = (0..max_batch * cols).map(|_| rng.value()).collect();
        let mut x = ptr::null_mut();
        checked(unsafe { ds_alloc_f32(dev, &mut x, host.len()) })?;
        checked(unsafe { ds_copy_f32(dev, x, host.as_ptr(), host.len(), 0) })?;
        let base = TileConfig {
            head_row_tiles: true,
            head_token_tiles: None,
            prefill_tiles: 4,
            verification_tiles: 4,
            verification_single_upto: 48,
        };
        let mut compared = 0usize;
        let mut eight = 0u64;
        for rows in [64640usize, 1024] {
            let w = upload_random(dev, &mut rng, rows, cols, 7)?;
            let (mut ya, mut yb) = (ptr::null_mut(), ptr::null_mut());
            checked(unsafe { ds_alloc_f32(dev, &mut ya, max_batch * rows) })?;
            checked(unsafe { ds_alloc_f32(dev, &mut yb, max_batch * rows) })?;
            let run = |y: *mut f32, batch: usize, tiles: c_int| -> Result<Vec<f32>> {
                checked(unsafe { ds_fill_bytes(dev, y.cast(), batch * rows * 4, 0xff) })?;
                checked(unsafe {
                    ds_project(ctx.0, w, x, y, rows as c_int, cols as c_int, batch as c_int, 1, 7, 1, 0, tiles, rows as c_int)
                })
                .with_context(|| format!("head {rows} batch {batch} tiles {tiles}"))?;
                let mut out = vec![0f32; batch * rows];
                checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), y, out.len(), 1) })?;
                Ok(out)
            };
            for batch in 1..=max_batch {
                let one = run(ya, batch, 1)?;
                assert!(one.iter().all(|v| v.is_finite()), "head {rows} batch {batch}: non-finite output");
                let today = dense_mx_tiles(base, 7, false, true, batch);
                let mut settings = vec![today];
                for limit in [2, 4, 8] {
                    settings.push(dense_mx_tiles(TileConfig { head_token_tiles: Some(limit), ..base }, 7, false, true, batch));
                }
                settings.dedup();
                for tiles in settings {
                    let before = unsafe { ds_head_tiles8_launches() };
                    let got = run(yb, batch, tiles)?;
                    let ran = unsafe { ds_head_tiles8_launches() } - before;
                    assert_eq!(ran, u64::from(tiles == 8), "head {rows} batch {batch} tiles {tiles}: eight-tile launches");
                    eight += ran;
                    for (i, (a, b)) in one.iter().zip(&got).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "head {rows} batch {batch} tiles {tiles} token {} row {}: one tile {a}, {b}",
                            i / rows,
                            i % rows
                        );
                    }
                    compared += got.len();
                }
            }
            unsafe {
                ds_free(dev, ya.cast());
                ds_free(dev, yb.cast());
                ds_free(dev, w);
            }
        }
        unsafe { ds_free(dev, x.cast()) };
        assert!(eight > 0, "the eight-tile kernel never ran");
        eprintln!("head token tiles: {eight} eight-tile launches, {compared} outputs bit-identical");
        Ok(())
    }

    /// `WW_STABLE_DOT_WS_R` / `_TB`: every weight-stationary (R, TB) pair in
    /// {4, 8, 16} x {4, 8, 16} (plus the automatic R) against today's
    /// `stable_dot<W, false, 4>`, bit for bit, on the same mode 5/6 shapes as
    /// `cuda_stable_dot_ws_matches`, at 1 / 6 / 36 / 48 / 128 rows with
    /// `round_output` 0 and 1. The per-(R, TB) launch counter must advance by
    /// one for the pair the dispatch picks (a configured R that does not divide
    /// the rows falls back to the automatic one).
    #[test]
    #[ignore = "requires WW_TEST_DEVICE on an inference GPU"]
    fn cuda_stable_dot_ws_tiles_match() -> Result<()> {
        unsafe extern "C" {
            fn ds_stable_dot_ws_force(v: c_int);
            fn ds_stable_dot_ws_tile_launches(r: c_int, tb: c_int) -> u64;
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe {
                    ds_stable_dot_ws_force(-1);
                    ds_stable_dot_ws_set_tiles(0, 8);
                }
            }
        }
        let _restore = Restore;
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let mut ctx = ptr::null_mut();
        checked(unsafe { ds_dense_create(dev, &mut ctx) })?;
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let ctx = Ctx(ctx);
        let mut rng = TestRng(0x3c6e_f372_fe94_f82b);
        let shapes = [
            ("router", 384usize, 5120usize, 6),
            ("hc", 24, 20480, 5),
            ("compressor", 512, 5120, 6),
            ("indexer weights_proj", 32, 5120, 6),
            ("indexer wk", 128, 512, 6),
            ("drafter router", 128, 5120, 6),
            ("odd K fp32", 48, 3000, 5),
        ];
        let batches = [1usize, 6, 36, 48, 128];
        let max_batch = 128usize;
        let mut pairs = vec![(0, 8)];
        for r in [4, 8, 16] {
            for tb in [4, 8, 16] {
                pairs.push((r, tb));
            }
        }
        let mut compared = 0usize;
        for (name, rows, cols, mode) in shapes {
            let raw = upload_random(dev, &mut rng, rows, cols, mode)?;
            let host: Vec<f32> = (0..max_batch * cols).map(|_| rng.value()).collect();
            let (mut xd, mut y) = (ptr::null_mut(), ptr::null_mut());
            checked(unsafe { ds_alloc_f32(dev, &mut xd, host.len()) })?;
            checked(unsafe { ds_alloc_f32(dev, &mut y, max_batch * rows) })?;
            checked(unsafe { ds_copy_f32(dev, xd, host.as_ptr(), host.len(), 0) })?;
            let run = |batch: usize, round: c_int| -> Result<Vec<f32>> {
                checked(unsafe { ds_fill_bytes(dev, y.cast(), max_batch * rows * 4, 0xff) })?;
                checked(unsafe {
                    ds_project(ctx.0, raw, xd, y, rows as c_int, cols as c_int, batch as c_int, 1, mode, round, 0, 1, rows as c_int)
                })
                .with_context(|| format!("{name} batch {batch} round {round}"))?;
                let mut out = vec![0f32; batch * rows];
                checked(unsafe { ds_copy_f32(dev, out.as_mut_ptr(), y, out.len(), 1) })?;
                Ok(out)
            };
            for round in [0, 1] {
                for &batch in &batches {
                    unsafe { ds_stable_dot_ws_force(0) };
                    let base = run(batch, round)?;
                    assert!(base.iter().all(|v| v.is_finite()), "{name} batch {batch}: non-finite output");
                    unsafe { ds_stable_dot_ws_force(1) };
                    for &(r, tb) in &pairs {
                        checked(unsafe { ds_stable_dot_ws_set_tiles(r, tb) })?;
                        let r_eff = ws_rows_for(r, rows, batch);
                        assert!(r_eff != 0, "{name}: no weight-stationary row tile");
                        let before = unsafe { ds_stable_dot_ws_tile_launches(r_eff, tb) };
                        let ws = run(batch, round)?;
                        let ran = unsafe { ds_stable_dot_ws_tile_launches(r_eff, tb) } - before;
                        assert_eq!(ran, 1, "{name} batch {batch}: R={r_eff} TB={tb} did not run");
                        for (i, (a, b)) in base.iter().zip(&ws).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "{name} round {round} batch {batch} R {r_eff} TB {tb} token {} row {}: stable_dot {a} ws {b}",
                                i / rows,
                                i % rows
                            );
                        }
                        compared += ws.len();
                    }
                }
            }
            unsafe {
                ds_free(dev, xd.cast());
                ds_free(dev, y.cast());
                ds_free(dev, raw);
            }
        }
        eprintln!("stable_dot_ws tiles: {compared} outputs bit-identical");
        Ok(())
    }

    #[test]
    fn dense_group_knobs_are_parsed_strictly() {
        use std::env::VarError;
        let unset = || Err(VarError::NotPresent);
        assert_eq!(head_token_tiles(unset()).unwrap(), None);
        assert_eq!(head_token_tiles(Ok("".into())).unwrap(), None);
        for n in [1, 2, 4, 8] {
            assert_eq!(head_token_tiles(Ok(format!(" {n} "))).unwrap(), Some(n));
        }
        for bad in ["0", "3", "16", "x", "-1"] {
            assert!(head_token_tiles(Ok(bad.into())).is_err(), "{bad:?}");
        }
        assert!(!dense_grouped(unset()).unwrap());
        assert!(!dense_grouped(Ok("0".into())).unwrap());
        assert!(dense_grouped(Ok("1".into())).unwrap());
        assert!(dense_grouped(Ok("yes".into())).is_err());
        assert_eq!(stable_dot_ws_tiles(unset(), unset()).unwrap(), (0, 8));
        for r in [4, 8, 16] {
            for tb in [4, 8, 16] {
                assert_eq!(stable_dot_ws_tiles(Ok(r.to_string()), Ok(tb.to_string())).unwrap(), (r, tb));
            }
        }
        assert_eq!(stable_dot_ws_tiles(Ok("16".into()), unset()).unwrap(), (16, 8));
        assert_eq!(stable_dot_ws_tiles(unset(), Ok("4".into())).unwrap(), (0, 4));
        for bad in ["0", "2", "32", "eight"] {
            assert!(stable_dot_ws_tiles(Ok(bad.into()), unset()).is_err(), "R {bad:?}");
            assert!(stable_dot_ws_tiles(unset(), Ok(bad.into())).is_err(), "TB {bad:?}");
        }
    }

    #[test]
    fn head_token_tiles_cover_the_rows_up_to_the_limit() {
        for (batch, want8, want4) in [(1, 1, 1), (8, 1, 1), (9, 2, 2), (16, 2, 2), (17, 4, 4), (32, 4, 4), (33, 8, 4), (36, 8, 4), (48, 8, 4), (64, 8, 4), (65, 8, 4), (128, 8, 4)] {
            assert_eq!(head_tiles_for(8, batch), want8, "limit 8 batch {batch}");
            assert_eq!(head_tiles_for(4, batch), want4, "limit 4 batch {batch}");
            assert_eq!(head_tiles_for(1, batch), 1);
        }
        let c = TileConfig {
            head_row_tiles: true,
            head_token_tiles: None,
            prefill_tiles: 4,
            verification_tiles: 4,
            verification_single_upto: 48,
        };
        // Unset: today's rule (row tiles for verification, one tile otherwise).
        assert_eq!(dense_mx_tiles(c, 7, false, true, 48), 4);
        assert_eq!(dense_mx_tiles(c, 7, false, false, 48), 1);
        // Set: every head projection (target verification, drafter, prompt).
        let on = TileConfig { head_token_tiles: Some(8), ..c };
        for (prefill, verification) in [(false, true), (false, false), (true, false)] {
            assert_eq!(dense_mx_tiles(on, 7, prefill, verification, 48), 8);
            assert_eq!(dense_mx_tiles(on, 7, prefill, verification, 6), 1);
        }
        // Other modes ignore it.
        assert_eq!(dense_mx_tiles(on, 4, false, true, 48), 1);
        assert_eq!(dense_mx_tiles(on, 4, false, true, 64), 4);
    }

    /// `DenseJob` mirrors native/dense.cu's `DsDenseJob` (field order and size),
    /// and the grouped plan keeps `ds_project`'s split counts and tile rule.
    #[test]
    fn dense_job_mirrors_the_native_layout_and_split_rules() {
        assert_eq!(std::mem::size_of::<DenseJob>(), 48);
        assert_eq!(std::mem::offset_of!(DenseJob, in_offset), 16);
        assert_eq!(std::mem::offset_of!(DenseJob, mx_tiles), 40);
        let dense = include_str!("../native/dense.cu");
        assert!(dense.contains(
            "struct DsDenseJob {\n  const void *w;\n  float *y;\n  long long in_offset;\n  int rows, cols, batch, round, mx_tiles;\n};"
        ));
        assert!(dense.contains("return mode == 4 ? mx_splits(rows, cols) : (cols + 1023) / 1024;"));
        assert!(dense.contains("kernel = j.batch >= 32 ? j.mx_tiles : 1;"));
        assert!(dense.contains("const int tiles = (mode == 7 || batch >= 32) ? mx_tiles : 1;"));
        assert!(dense.contains("int splits=(cols+1023)/1024;"));
    }

    /// CPU model of the `mx_project` launch (native/mxfp8.cuh): for an output
    /// row, the group whose input it reads and the K range of every split
    /// partial. Two launches give an output row the same bits iff these agree
    /// (same weights, same input bytes, same in-order `mx_sum`).
    fn mx_row_plan(launch_rows: usize, groups: usize, full_rows: usize, cols: usize, row: usize) -> (usize, Vec<(usize, usize)>) {
        let splits = mx_splits(full_rows, cols);
        let kt = cols / 16;
        let group = row / (launch_rows / groups);
        (group, (0..splits).map(|z| (z * kt / splits, (z + 1) * kt / splits)).collect())
    }

    #[test]
    fn mx_splits_mirrors_the_native_formula_and_full_rows_argument() {
        let dense = include_str!("../native/dense.cu");
        assert!(
            dense.contains("static int mx_splits(int rows, int cols) {\n  return std::max(1, std::min(cols / 32, (512 * 64 + rows - 1) / rows));"),
            "native mx_splits changed: update runtime::mx_splits"
        );
        // Both the launch and the scratch sizing take the split count from `full_rows`.
        assert!(dense.contains("int splits=mx_splits(full_rows, cols);"));
        assert!(dense.contains("(packed ? mx_splits(full_rows, cols) : 0)"));
        assert_eq!(mx_splits(8192, 4096), 4); // wo_a, full matrix
        assert_eq!(mx_splits(4096, 4096), 8); // wo_a half with full_rows = half (the old bug)
        assert_eq!(mx_splits(32768, 1280), 1); // wq_b
        assert_eq!(mx_splits(5120, 8192), 7); // wo_b
        assert_eq!(mx_splits(2560, 8192), 13); // a wo_b half launched with its own row count
        assert_eq!(mx_splits(1, 16), 1);
    }

    #[test]
    fn grouped_half_launch_keeps_the_full_matrix_split_count() -> Result<()> {
        // wo_a (8 groups of 1024 rows over 4096 columns) plus other grouped shapes.
        for (rows, groups, cols) in [(8192usize, 8usize, 4096usize), (8192, 8, 1024), (4096, 4, 512), (1024, 2, 8192), (512, 8, 4096)] {
            let launch = grouped_half_launch(rows, groups)?;
            assert_eq!(
                launch,
                HalfLaunch { rows: (rows / 2) as i32, groups: (groups / 2) as i32, full_rows: rows as i32 }
            );
            let half = rows / 2;
            assert_eq!(mx_splits(launch.full_rows as usize, cols), mx_splits(rows, cols));
            // Every output row of either half has the same input group and the
            // same split-K ranges as that row of the full matrix.
            for row in 0..rows {
                let (full_group, full_k) = mx_row_plan(rows, groups, rows, cols, row);
                let (local, offset) = if row < half { (row, 0) } else { (row - half, groups / 2) };
                let (half_group, half_k) = mx_row_plan(half, groups / 2, launch.full_rows as usize, cols, local);
                assert_eq!((half_group + offset, &half_k), (full_group, &full_k), "rows {rows} groups {groups} row {row}");
                // Row tiles of 64 never straddle the halves, so a row keeps
                // its MMA lane position.
                assert_eq!(local % 64, row % 64);
            }
        }
        // The as-built launch (full_rows = half) changed the K partition for wo_a.
        let (_, old) = mx_row_plan(4096, 4, 4096, 4096, 0);
        let (_, full) = mx_row_plan(8192, 8, 8192, 4096, 0);
        assert_eq!((old.len(), full.len()), (8, 4));
        assert!(grouped_half_launch(8192, 7).is_err());
        assert!(grouped_half_launch(8192, 1).is_err());
        assert!(grouped_half_launch(96 * 8, 8).is_err());
        Ok(())
    }

    /// Model-free identity test for decode tensor-parallel `wo_a`
    /// (`WW_DECODE_TP=1`, `Runtime::tp_grouped_halves`): the real 8,192 x
    /// 4,096 shape in 8 groups, random E4M3 weights with spread block
    /// scales, random FP32 inputs (not BF16-exact) and BF16-exact inputs.
    /// The lower half (groups 0-3) runs on WW_TEST_DEVICE and the upper half
    /// (groups 4-7) on WW_TEST_PEER (default: the same device), each launched
    /// with `grouped_half_launch`; the concatenation must equal the full
    /// matrix bit for bit at decode row counts 1..=16 (plus 32 and 64) with
    /// `round_output` 0 and 1. Negative control: the as-built launch
    /// (`full_rows` = half) must differ somewhere, or the test could not see
    /// the bug it guards.
    #[test]
    #[ignore = "requires WW_TEST_DEVICE (and optionally WW_TEST_PEER) on inference GPUs"]
    fn cuda_tp_wo_a_halves_match_full_matrix() -> Result<()> {
        let dev: c_int = crate::env::var("WW_TEST_DEVICE")?.parse()?;
        let peer: c_int = match crate::env::var("WW_TEST_PEER") {
            Ok(v) => v.parse()?,
            Err(_) => dev,
        };
        struct Ctx(*mut c_void);
        impl Drop for Ctx {
            fn drop(&mut self) {
                unsafe { ds_dense_destroy(self.0) }
            }
        }
        let make = |d: c_int| -> Result<Ctx> {
            let mut c = ptr::null_mut();
            checked(unsafe { ds_dense_create(d, &mut c) })?;
            Ok(Ctx(c))
        };
        let home_ctx = make(dev)?;
        let peer_ctx = if peer == dev { None } else { Some(make(peer)?) };
        let peer_raw = peer_ctx.as_ref().map_or(home_ctx.0, |c| c.0);
        let (rows, cols, groups) = (8192usize, 4096usize, 8usize);
        let launch = grouped_half_launch(rows, groups)?;
        let hrows = rows / 2;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let w: Vec<u8> = (0..rows * cols)
            .map(|_| {
                let b = next() as u8;
                if b & 0x7f == 0x7f { b ^ 1 } else { b }
            })
            .collect();
        let sc: Vec<u8> = (0..rows / 32 * cols / 32).map(|_| 112 + (next() % 24) as u8).collect();
        let upload = |d: c_int, row0: usize, n: usize| -> Result<*mut c_void> {
            let mut raw = ptr::null_mut();
            checked(unsafe {
                ds_upload(
                    d,
                    &mut raw,
                    w[row0 * cols..].as_ptr().cast(),
                    sc[(row0 / 32) * (cols / 32)..].as_ptr().cast(),
                    n as c_int,
                    cols as c_int,
                    4,
                )
            })?;
            Ok(raw)
        };
        let full = upload(dev, 0, rows)?;
        let lower = upload(dev, 0, hrows)?;
        let upper = upload(peer, hrows, hrows)?;
        let batches: Vec<usize> = (1..=16).chain([32, 64]).collect();
        let max_batch = *batches.iter().max().unwrap();
        let n_in = max_batch * groups * cols;
        let mut checked_values = 0usize;
        let mut old_launch_differs = false;
        for bf16_inputs in [false, true] {
            let x: Vec<f32> = (0..n_in)
                .map(|_| {
                    let r = next();
                    let m = (r % 20001) as f32 / 10000. - 1.;
                    let v = m * 2f32.powi(((r >> 32) % 9) as i32 - 4);
                    if bf16_inputs { half::bf16::from_f32(v).to_f32() } else { v }
                })
                .collect();
            // The per-device inputs are the group halves, as `forward_group_tp`
            // produces them: [batch, groups/2, cols] on each side.
            let gc = groups / 2 * cols;
            let split = |upper: bool| -> Vec<f32> {
                x.chunks_exact(groups * cols).flat_map(|row| if upper { &row[gc..] } else { &row[..gc] }).copied().collect()
            };
            let (x_lo, x_hi) = (split(false), split(true));
            let alloc = |d: c_int, host: Option<&[f32]>, n: usize| -> Result<*mut f32> {
                let mut p = ptr::null_mut();
                checked(unsafe { ds_alloc_f32(d, &mut p, n) })?;
                if let Some(h) = host {
                    checked(unsafe { ds_copy_f32(d, p, h.as_ptr(), h.len(), 0) })?;
                }
                Ok(p)
            };
            let xd = alloc(dev, Some(&x), n_in)?;
            let xlo = alloc(dev, Some(&x_lo), x_lo.len())?;
            let xhi = alloc(peer, Some(&x_hi), x_hi.len())?;
            let yf = alloc(dev, None, max_batch * rows)?;
            let ylo = alloc(dev, None, max_batch * hrows)?;
            let yhi = alloc(peer, None, max_batch * hrows)?;
            #[allow(clippy::too_many_arguments)]
            let run = |d: c_int, ctx: *mut c_void, wp: *mut c_void, x: *const f32, y: *mut f32, n: usize, g: usize, full_rows: usize, batch: usize, round: c_int| -> Result<Vec<f32>> {
                checked(unsafe {
                    ds_project(ctx, wp, x, y, n as c_int, cols as c_int, batch as c_int, g as c_int, 4, round, 0, 1, full_rows as c_int)
                })
                .with_context(|| format!("rows {n} full_rows {full_rows} batch {batch}"))?;
                let mut out = vec![0f32; batch * n];
                checked(unsafe { ds_copy_f32(d, out.as_mut_ptr(), y, out.len(), 1) })?;
                Ok(out)
            };
            for round in [0, 1] {
                for &batch in &batches {
                    let reference = run(dev, home_ctx.0, full, xd, yf, rows, groups, rows, batch, round)?;
                    let lo = run(dev, home_ctx.0, lower, xlo, ylo, hrows, groups / 2, launch.full_rows as usize, batch, round)?;
                    let hi = run(peer, peer_raw, upper, xhi, yhi, hrows, groups / 2, launch.full_rows as usize, batch, round)?;
                    assert!(reference.iter().all(|v| v.is_finite()), "non-finite reference at batch {batch}");
                    for t in 0..batch {
                        for r in 0..rows {
                            let got = if r < hrows { lo[t * hrows + r] } else { hi[t * hrows + r - hrows] };
                            let want = reference[t * rows + r];
                            assert_eq!(
                                got.to_bits(),
                                want.to_bits(),
                                "bf16 inputs {bf16_inputs} round {round} batch {batch} token {t} row {r}: halves {got} full {want}"
                            );
                        }
                    }
                    checked_values += reference.len();
                    if !old_launch_differs {
                        let old = run(dev, home_ctx.0, lower, xlo, ylo, hrows, groups / 2, hrows, batch, round)?;
                        old_launch_differs = (0..batch)
                            .any(|t| (0..hrows).any(|r| old[t * hrows + r].to_bits() != reference[t * rows + r].to_bits()));
                    }
                }
            }
            unsafe {
                for (d, p) in [(dev, xd), (dev, xlo), (peer, xhi), (dev, yf), (dev, ylo), (peer, yhi)] {
                    ds_free(d, p.cast());
                }
            }
        }
        unsafe {
            ds_free(dev, full);
            ds_free(dev, lower);
            ds_free(peer, upper);
        }
        assert!(old_launch_differs, "negative control: the full_rows = half launch matched the full matrix everywhere");
        eprintln!("tp wo_a halves: {checked_values} outputs bit-identical (devices {dev}/{peer})");
        Ok(())
    }
}
