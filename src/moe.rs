//! DeepSeek V4.1 Flash text MoE. Weights stay mmap-backed on the host until an
//! expert is actually selected. Each GPU independently selects reusable slots.
use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::{
    collections::{BTreeSet, HashMap},
    ffi::{c_char, c_void, CStr},
    ptr,
};

use crate::{
    runtime::{Dev, Pool, Runtime},
    weights::Weights,
};

mod adaptive_cap;
mod balance;
mod dispatch;
mod draft_pinned;
pub(crate) mod meminfo;
pub(crate) mod peer_ring;
mod scratch_preflight;
pub(crate) mod transient_floor;

pub(crate) use meminfo::Stats as MeminfoStats;
pub(crate) use peer_ring::Stats as PeerRingStats;
/// `/metrics` block for `WW_PEER_OUTPUT_RING` (present when the variable is set).
pub(crate) fn peer_ring_stats() -> Option<PeerRingStats> {
    peer_ring::reported().then(peer_ring::stats)
}
/// Evaluate `WW_MEMINFO_CACHE` (logs, arms the native allocation count when
/// accepted). Called at `Runtime::open`, before the first device allocation.
pub(crate) fn init_meminfo() {
    meminfo::config();
}
/// `/metrics` block for `WW_MEMINFO_CACHE` (present when the variable is set).
/// See `meminfo::note_untracked`.
pub(crate) fn meminfo_note_untracked(device: i32) {
    meminfo::note_untracked(device)
}
#[cfg(test)]
pub(crate) fn meminfo_untracked(device: i32) -> u64 {
    meminfo::untracked(device)
}
pub(crate) fn meminfo_stats() -> Option<MeminfoStats> {
    meminfo::reported().then(meminfo::stats)
}

const HIDDEN: usize = 5120;
const INTER: usize = 2304;
const EXPERTS: usize = 384;
const TOP_K: usize = 6;
const DRAFT_EXPERTS: usize = 128;
const DRAFT_TOP_K: usize = 3;
const SLOT_BYTES: usize = 3 * (HIDDEN * INTER * 3 / 8 + 2 * (HIDDEN + INTER));
#[cfg(feature = "recipe-prefill")]
mod tp2;
#[cfg(not(feature = "recipe-prefill"))]
mod recipe_off;
#[cfg(not(feature = "recipe-prefill"))]
use recipe_off::*;
#[cfg(feature = "recipe-prefill")]
pub(crate) const RANK_SLOT_BYTES: usize =
    3 * (HIDDEN * (INTER / 2) * 3 / 8 + 2 * (HIDDEN + INTER / 2));
const MAX_GROUP_ROWS: usize = 256;
const MAX_GROUP_EXPERTS: usize = 64;

#[repr(C)]
#[derive(Debug, PartialEq)]
struct Job {
    expert: usize,
    begin: i32,
    count: i32,
}

/// Device pointers of one device's prompt descriptors (`ds_prompt_desc_build`).
#[repr(C)]
#[derive(Clone, Copy)]
struct PromptDescOut {
    rows: *const c_void,
    jobs: *const c_void,
    cold: *const c_void,
    offsets: *const c_void,
    ids: *const c_void,
    slot: *const c_void,
    zero: *const c_void,
}
impl Default for PromptDescOut {
    fn default() -> Self {
        Self {
            rows: ptr::null(),
            jobs: ptr::null(),
            cold: ptr::null(),
            offsets: ptr::null(),
            ids: ptr::null(),
            slot: ptr::null(),
            zero: ptr::null(),
        }
    }
}
/// A routed row whose expert has no VRAM slot (cold plan or missing).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ColdRow {
    expert: i32,
    token: i32,
    output: i32,
    weight: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct RoutedRow {
    expert: usize,
    token: i32,
    output: i32,
    weight: f32,
}

unsafe extern "C" {
    fn ds_moe_error(error: i32) -> *const c_char;
    fn ds_moe_cache_bytes(device: i32, bytes: *mut usize) -> i32;
    fn ds_moe_free_bytes(device: i32, bytes: *mut usize) -> i32;
    fn ds_moe_transient_bytes(device: i32, bytes: *mut usize) -> i32;
    fn cudaGetDevice(device: *mut i32) -> i32;
    fn cudaPeekAtLastError() -> i32;
    fn cudaGetLastError() -> i32;
    fn ds_trace_cuda_malloc(slot: *mut *mut c_void, bytes: usize, tag: *const std::ffi::c_char) -> i32;
    fn ds_moe_upload_parts(slot: *mut c_void, parts: *const *const c_void, coalesce: i32) -> i32;
    fn ds_moe_free_full_uploads(device: i32, uploads: *mut c_void);
    fn ds_cold_alloc(bytes: usize, ptr: *mut *mut c_void) -> i32;
    fn ds_cpuexp_init(path: *const c_char, cpus: *const i32, ncpus: i32, max_t: i32, prec: i32) -> i32;
    fn ds_cpuexp_register(slot: i32, n_exp: i32, table: *const *const c_void) -> i32;
    fn ds_cpuexp_discard(device: i32, slot: i32);
    fn ds_cpuexp_prepare_host(device: i32) -> i32;
    fn ds_cpuexp_submit(
        slot: i32,
        t: i32,
        jobs: *const i32,
        n_jobs: i32,
        tok: *const i32,
        w: *const f32,
        r: i32,
        x: *const f32,
        device: i32,
    ) -> i32;
    fn ds_cpuexp_combine(slot: i32, rows: *const i32, n: i32, top_k: i32, weighted: *mut f32) -> i32;
    fn ds_cpuexp_stats(out: *mut u64, n: i32) -> i32;
    fn ds_cpuexp_prepare_dev(device: i32, peer: i32, bytes: *mut usize) -> i32;
    fn ds_cpuexp_publish_dev(
        slot: i32,
        packed: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        table_p: *const c_void,
        table_q: *const c_void,
        parity: i32,
        div: i32,
        x: *const f32,
        device: i32,
        peer_device: i32,
    ) -> i32;
    fn ds_cpuexp_misses(device: i32, out: *mut u32, max: i32) -> i32;
    fn ds_cpuexp_combine_dev(slot: i32, max_rows: i32, top_k: i32, weighted: *mut f32, device: i32) -> i32;
    fn ds_moe_peer_collect_dev_n(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        dest: *const i32,
        count: *const i32,
        max_rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_promote_copy(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut *mut c_void,
        done: *mut *mut c_void,
    ) -> i32;
    fn ds_promote_stream_destroy(device: i32, stream: *mut c_void);
    fn ds_promote_done(done: *mut c_void) -> i32;
    fn ds_lookahead_start(packed: *const f32, n: usize, host: *mut f32, ready: *mut *mut c_void) -> i32;
    fn ds_event_mark(ev: *mut *mut c_void) -> i32;
    fn ds_event_wait_host(ev: *mut c_void) -> i32;
    fn ds_event_free(ev: *mut c_void);
    fn ds_stream_wait_event(ev: *mut c_void) -> i32;
    fn ds_promote_copy_after(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut *mut c_void,
        done: *mut *mut c_void,
        before: *mut c_void,
    ) -> i32;
    fn ds_host_pinned(bytes: usize, out: *mut *mut c_void) -> i32;
    fn ds_moe_copy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_fetch_copy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_fetch_join(device: i32, joined: *mut i32) -> i32;
    fn ds_fetch_pending(device: i32) -> i32;
    fn ds_fetch_split_view(table: *const c_void, view: *mut c_void, entries: i32, mask: *const u64, keep: i32) -> i32;
    fn ds_fetch_mark(device: i32) -> i32;
    fn ds_fetch_unmark(device: i32);
    fn ds_fetch_copy_h2d_early(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    fn ds_fetch_early_copies() -> u64;
    fn ds_moe_late_one(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        host_jobs: *const c_void,
        njobs: i32,
        host_rows: *const c_void,
        nrows: i32,
        x: *const f32,
        weighted: *mut f32,
        splits: i32,
        fused: i32,
    ) -> i32;
    #[cfg(test)]
    fn ds_moe_late_one_launches() -> u64;
    #[cfg(test)]
    fn ds_moe_late_one_limits(jobs: *mut i32, rows: *mut i32) -> i32;
    fn ds_expert_flat_on() -> i32;
    fn ds_expert_flat_launches() -> u64;
    #[cfg(test)]
    fn ds_expert_flat_grid(items: i32, capacity: i32, grid: *mut i32, per: *mut i32);
    #[cfg(test)]
    fn ds_expert_flat_loops(items: i32, capacity: i32) -> i32;
    #[cfg(test)]
    fn ds_expert_flat_item(w: i32, tiles: i32, jobs: i32, bx: *mut i32, by: *mut i32, bz: *mut i32);
    #[cfg(test)]
    fn ds_expert_flat_shape(down: i32, splits: i32, tiles: *mut i32, zs: *mut i32);
    fn ds_moe_peer_reduce(
        link: *mut c_void,
        peer_rows: *const f32,
        peer_sum: *mut f32,
        tokens: i32,
        offsets: *const i32,
        ids: *const i32,
        rows: i32,
    ) -> i32;
    fn ds_moe_peer_collect_reduced(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        slot: *const i32,
        zero: *const i32,
        n_zero: i32,
        weighted: *mut f32,
    ) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_stream_create(device: i32, out: *mut *mut c_void) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_stream_destroy(stream: *mut c_void);
    fn ds_moe_peer_tag(link: *mut c_void, lane: i32);
    fn ds_moe_peer_bytes(link: *const c_void) -> usize;
    fn ds_f32_to_half(src: *const f32, dst: *mut c_void, n: usize) -> i32;
    fn ds_moe_peer_prepare(
        link: *mut c_void,
        kind: PeerStorage,
        half: *const c_void,
        count: usize,
        rows: usize,
        bytes: *mut usize,
    ) -> i32;
    fn ds_moe_peer_stage_early(link: *mut c_void, input: *const c_void, bytes: usize) -> i32;
    /// `WW_PREFILL_COPY_HIDE=1`: the early staging in `slices` row slices,
    /// issued after the router read-back (`stage_hidden`).
    fn ds_moe_peer_stage_sliced(
        link: *mut c_void,
        input: *const c_void,
        bytes: usize,
        rows: usize,
        slices: i32,
    ) -> i32;
    fn ds_moe_peer_stage_bytes(
        link: *mut c_void,
        input: *const c_void,
        bytes: usize,
        rows: usize,
        peer_x: *mut *mut c_void,
        peer_output: *mut *mut f32,
    ) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_recipe_group_cold(
        stream: *mut c_void,
        jobs: *const Job,
        n_jobs: i32,
        routes: *const RoutedRow,
        rows: i32,
        x: *const c_void,
        x_half: i32,
        weighted: *mut f32,
        max_ctas: i32,
        staged: i32,
    ) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_scratch_prepare(stream: *mut c_void, bytes: usize) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_scratch_release(stream: *mut c_void, floor: usize, released: *mut usize) -> i32;
    fn ds_moe_peer_release(link: *mut c_void, floor: usize, released: *mut usize) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_ring_init(stream: *mut c_void, slots: i32) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_cold_stage(
        stream: *mut c_void,
        pinned: *const *const c_void,
        n: i32,
        slots_out: *mut *mut c_void,
    ) -> i32;
    fn ds_moe_stage_full_begin(state: *mut *mut c_void, slab: *mut *mut u8) -> i32;
    fn ds_moe_stage_full_fill(slab: *mut u8, parts: *const *const c_void, piece: i32, pieces: i32);
    fn ds_moe_stage_full_commit(state: *mut c_void, slot: *mut c_void) -> i32;
    fn ds_slot_table_alloc(device: i32, entries: i32, table: *mut *mut c_void) -> i32;
    fn ds_slot_table_free(device: i32, table: *mut c_void);
    fn ds_slot_table_set(table: *mut c_void, index: i32, value: u64) -> i32;
    fn ds_slot_table_set_many(table: *mut c_void, index: *const i32, value: *const u64, n: i32) -> i32;
    // Tests replace the fatal path with a panic (`table_divergence_fatal`).
    #[cfg_attr(test, allow(dead_code))]
    fn ds_fatal_exit(what: *const c_char);
    fn ds_slot_table_read(device: i32, table: *const c_void, entries: i32, host: *mut u64) -> i32;
    fn ds_homes_begin(link: *mut *mut c_void, a: i32, b: i32) -> i32;
    fn ds_homes_pull(
        link: *mut c_void,
        slot: i32,
        dst_dev: i32,
        dst: *mut c_void,
        src_dev: i32,
        src: *const c_void,
        bytes: usize,
    ) -> i32;
    fn ds_homes_release(link: *mut c_void, slot: i32, src_dev: i32) -> i32;
    fn ds_homes_zero(device: i32, p: *mut f32, n: usize) -> i32;
    fn ds_homes_copy(device: i32, dst: *mut f32, src: *const f32, n: usize) -> i32;
    fn ds_homes_add(device: i32, dst: *mut f32, src: *const f32, n: usize) -> i32;
    fn ds_moe_build_decode(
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
        skip_missing: i32,
        dest: *mut i32,
    ) -> i32;
    fn ds_moe_side_mask_arm(device: i32, bits: *const u32, words: i32) -> i32;
    fn ds_moe_side_mask_disarm(device: i32);
    fn ds_balance_span_begin(device: i32) -> i32;
    fn ds_balance_span_end(device: i32, slot: i32, kind: i32) -> i32;
    fn ds_balance_spans_harvest(device: i32, kinds: *mut i32, ms: *mut f32, max: i32, dropped: *mut u64) -> i32;
    fn ds_desc_counts_begin(device: i32, counts_dev: *const i32) -> i32;
    fn ds_desc_counts_wait(device: i32, out: *mut i32) -> i32;
    fn ds_moe_peer_collect_dev(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        dest_dev: *const i32,
        rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_peer_routes(
        link: *mut c_void,
        packed: *const f32,
        count: usize,
        peer_packed: *mut *mut f32,
    ) -> i32;
    fn ds_moe_run_resident(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        device_jobs: *const c_void,
        max_jobs: i32,
        device_rows: *const c_void,
        max_rows: i32,
        x: *const f32,
        weighted: *mut f32,
        mcg: i32,
        splits: i32,
        fused: i32,
    ) -> i32;
    fn ds_moe_run_resident_grid(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        device_jobs: *const c_void,
        max_jobs: i32,
        device_rows: *const c_void,
        max_rows: i32,
        x: *const f32,
        weighted: *mut f32,
        mcg: i32,
        splits: i32,
        fused: i32,
        grid_jobs: i32,
    ) -> i32;
    fn ds_moe_route_topk(
        logits: *const f32,
        bias: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        out: *mut f32,
    ) -> i32;
    fn ds_moe_route_topk_to(
        logits: *const f32,
        bias: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        out: *mut f32,
        remote: *mut f32,
    ) -> i32;
    // `WW_DECODE_FUSE=entry`: the top-k as the tail of the coming gate
    // projection's split sum; 1 = registered.
    fn ds_moe_route_tail(
        device: i32,
        bias: *const f32,
        batch: i32,
        experts: i32,
        top_k: i32,
        out: *mut f32,
        remote: *mut f32,
    ) -> i32;
    fn ds_moe_router_start(
        host: *mut *mut f32,
        capacity: *mut usize,
        ready: *mut *mut c_void,
        logits: *const f32,
        count: usize,
    ) -> i32;
    fn ds_moe_router_wait(ready: *mut c_void) -> i32;
    fn ds_moe_router_start_up(
        host: *mut *mut f32,
        capacity: *mut usize,
        ready: *mut *mut c_void,
        logits: *const f32,
        count: usize,
        on_up: *mut i32,
        use_up: i32,
    ) -> i32;
    fn ds_moe_router_free(device: i32, host: *mut f32, ready: *mut c_void);

    fn ds_moe_free(device: i32, slot: *mut c_void);
    fn ds_slot_try_alloc(device: i32, slot: *mut *mut c_void, bytes: usize, malloc_oom: *mut bool) -> i32;
    fn ds_slot_alloc(device: i32, slot: *mut *mut c_void, bytes: usize) -> i32;
    fn ds_slot_free(device: i32, slot: *mut c_void);
    fn ds_slot_pool_release(device: i32, devices: *const i32, n: i32, free: *mut usize) -> i32;
    fn cudaSetDevice(device: i32) -> i32;
    fn cudaDeviceSynchronize() -> i32;
    fn ds_alloc_f32(device: i32, out: *mut *mut f32, len: usize) -> i32;
    fn ds_free(device: i32, ptr: *mut c_void);
    fn ds_moe_peer_begin(link: *mut *mut c_void, primary: i32, peer: i32) -> i32;
    fn ds_moe_peer_open(link: *mut *mut c_void, primary: i32, peer: i32) -> i32;
    fn ds_moe_peer_unmark_compact(link: *mut c_void, cleared: *mut i32) -> i32;
    fn ds_peer_ring_join(device: i32, reader: *mut c_void, writer: *mut c_void, event: *mut *mut c_void) -> i32;
    fn ds_meminfo_sample2(
        device: i32,
        plain_net: *mut i64,
        allocated: *mut u64,
        freed: *mut u64,
        failures: *mut u64,
        pool_reserved: *mut u64,
    ) -> i32;
    fn ds_event_done(event: *mut c_void) -> i32;
    fn ds_prompt_desc_prepare(device: i32, batch: i32, bytes: *mut usize) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_recipe_scratch_bytes(jobs: i32, rows: i32, rank: bool) -> usize;
    fn ds_prompt_desc_build(
        device: i32,
        packed: *const f32,
        batch: i32,
        slots_layer: *const c_void,
        parity: i32,
        div: i32,
        staged: i32,
        max_rows: i32,
        max_jobs: i32,
        sink: i32,
        out: *mut PromptDescOut,
    ) -> i32;
    fn ds_prompt_desc_counts(device: i32, counts: *mut i32) -> i32;
    fn ds_prompt_desc_cold(device: i32, n: i32, host: *mut c_void) -> i32;
    fn ds_moe_peer_reduce_dev(
        link: *mut c_void,
        peer_rows: *const f32,
        peer_sum: *mut f32,
        tokens: i32,
        offsets_dev: *const c_void,
        ids_dev: *const c_void,
    ) -> i32;
    fn ds_moe_peer_collect_reduced_dev(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        slot_dev: *const c_void,
        zero_dev: *const c_void,
        n_zero: i32,
        weighted: *mut f32,
    ) -> i32;
    #[cfg(feature = "recipe-prefill")]
    fn ds_recipe_group_dev(
        scratch: *mut *mut c_void,
        capacity: *mut usize,
        jobs_dev: *const c_void,
        nj: i32,
        rows_dev: *const c_void,
        rows: i32,
        x: *const c_void,
        x_half: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_peer_mark_compact(link: *mut c_void) -> i32;
    fn ds_moe_peer_end(link: *mut c_void) -> i32;
    fn ds_moe_peer_free(link: *mut c_void);
    #[cfg(test)]
    fn ds_moe_peer_capacity(link: *mut c_void) -> usize;
    fn ds_moe_peer_stage(
        link: *mut c_void,
        x: *const f32,
        nx: usize,
        rows: usize,
        peer_x: *mut *mut f32,
        peer_output: *mut *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_moe_peer_stage_direct(
        link: *mut c_void,
        count: usize,
        x: *const f32,
        nx: usize,
        rows: usize,
        x_direct: i32,
        peer_packed: *mut *mut f32,
        peer_x: *mut *mut f32,
        peer_output: *mut *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_moe_peer_stage_fused(
        link: *mut c_void,
        packed: *const f32,
        count: usize,
        x: *const f32,
        nx: usize,
        rows: usize,
        peer_packed: *mut *mut f32,
        peer_x: *mut *mut f32,
        peer_output: *mut *mut f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn ds_moe_peer_stage_decode(
        link: *mut c_void,
        packed: *const f32,
        count: usize,
        x: *const f32,
        nx: usize,
        rows: usize,
        peer_packed: *mut *mut f32,
        peer_x: *mut *mut f32,
        peer_output: *mut *mut f32,
    ) -> i32;
    fn ds_moe_peer_collect(
        link: *mut c_void,
        peer_output: *const f32,
        compact: *mut f32,
        destinations: *const i32,
        rows: i32,
        weighted: *mut f32,
    ) -> i32;
    fn ds_moe_peer_collect_copy(link: *mut c_void, peer_output: *const f32, compact: *mut f32, rows: i32) -> i32;
    fn ds_moe_finish_gather(
        routed: *const f32,
        compact: *const f32,
        src: *const i32,
        n_src: i32,
        shared_out: *mut f32,
        count: usize,
        top_k: i32,
    ) -> i32;
    fn ds_moe_gather_slots() -> i32;
    fn ds_expert_epilogue_on() -> i32;
    fn ds_moe_peer_collect_fused(
        link: *mut c_void,
        peer_output: *const f32,
        destinations: *const i32,
        rows: i32,
        weighted: *mut f32,
        direct: i32,
    ) -> i32;
    fn ds_moe_shared_swiglu(gate: *mut f32, up: *const f32, count: usize) -> i32;
    fn ds_moe_finish(routed: *const f32, shared_out: *mut f32, count: usize, top_k: i32) -> i32;
    fn ds_moe_defer_finish_once(dev: i32);
    fn ds_moe_defer_disarm(dev: i32);
    fn ds_moe_deferred_cancel(dev: i32);
    fn ds_moe_deferred_flush(dev: i32) -> i32;
    fn ds_moe_peer_collect_finish(
        link: *mut c_void,
        peer_sum: *const f32,
        tokens: i32,
        compact: *mut f32,
        codes: *const u8,
        weighted: *const f32,
        shared_out: *mut f32,
        top_k: i32,
        y_bf16: *mut c_void,
    ) -> i32;
    fn ds_moe_run_dev(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        jobs: *const Job,
        n_jobs: i32,
        routes: *const RoutedRow,
        rows: i32,
        x: *const f32,
        weighted: *mut f32,
        mcg: i32,
        splits: i32,
        inline_metadata: i32,
        fused: i32,
        use_graph: i32,
        x_half: i32,
    ) -> i32;
    fn ds_moe_graph_release(scratch: *mut c_void);
    #[cfg(test)]
    fn ds_moe_run(
        scratch: *mut *mut c_void,
        scratch_bytes: *mut usize,
        jobs: *const Job,
        n_jobs: i32,
        experts: *const usize,
        x: *const f32,
        y: *mut f32,
        rows: i32,
    ) -> i32;
}

#[derive(Debug)]
struct MoeCudaError(i32, String);
impl std::fmt::Display for MoeCudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA MoE error {}: {}", self.0, self.1)
    }
}
impl std::error::Error for MoeCudaError {}

#[derive(Debug)]
struct SlotExhausted { resource: &'static str, device: i32, bytes: usize }

impl std::fmt::Display for SlotExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA out of memory allocating {} on device {} ({} bytes)", self.resource, self.device, self.bytes)
    }
}
impl std::error::Error for SlotExhausted {}

// The native slot allocator clears only a matching malloc OOM in the target
// context. Do not consume a pending caller-context error here.
fn slot_result(code: i32, malloc_oom: bool, resource: &'static str, device: i32, bytes: usize) -> Result<()> {
    if code == 0 { return Ok(()) }
    if malloc_oom {
        return Err(SlotExhausted { resource, device, bytes }.into());
    }
    let message = unsafe { CStr::from_ptr(ds_moe_error(code)) }.to_string_lossy();
    Err(anyhow::Error::new(MoeCudaError(code, message.into_owned())))
        .with_context(|| format!("allocating {resource} on device {device} ({bytes} bytes)"))
}

const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;
/// Free VRAM kept outside the expert cache for allocations that do not
/// reclaim expert slots themselves (CUDA libraries, native scratch).
/// `WW_MOE_HEADROOM_MIB` overrides the 512 MiB default.
/// `WW_RANK_RECLAIM=1` restores pool reclaim in the prompt rank-shard path.
#[cfg(feature = "recipe-prefill")]
fn rank_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RANK_RECLAIM").as_deref() == Ok("1"))
}

fn full_reclaim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FULL_RECLAIM").as_deref() != Ok("0"))
}

pub(crate) fn expert_headroom() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        (crate::env::int_or("WW_MOE_HEADROOM_MIB", 512) as usize) << 20
    })
}

fn cuda(code: i32) -> Result<()> {
    if code != 0 {
        // cudaErrorMemoryAllocation is 2 in the CUDA runtime ABI. An exhausted
        // request may retire its state and retry on this same worker thread.
        // Leave unrelated asynchronous errors available to their own caller.
        if code == CUDA_ERROR_MEMORY_ALLOCATION && unsafe { cudaPeekAtLastError() } == code {
            unsafe { cudaGetLastError() };
        }
        let message = unsafe { CStr::from_ptr(ds_moe_error(code)) }.to_string_lossy();
        return Err(MoeCudaError(code, message.into_owned()).into());
    }
    Ok(())
}

fn retry_allocation(
    mut allocate: impl FnMut() -> i32,
    recover: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let code = allocate();
    if code != CUDA_ERROR_MEMORY_ALLOCATION {
        return cuda(code);
    }
    // Consume this OOM before synchronizing or launching anything else.
    let _ = cuda(code);
    recover()?;
    cuda(allocate())
}

// Plain allocations reserve a safety margin. A pooled allocation that fits
// can reuse committed CUDA pool bytes immediately, even inside that margin.
pub(crate) const TRANSIENT_MARGIN: usize = 64 << 20;

fn reservation_shortfall(bytes: usize, target: usize, available: usize, pooled: bool) -> usize {
    if pooled && available >= bytes {
        return 0;
    }
    target.saturating_sub(available)
}

#[derive(Clone, Copy)]
enum Pressure {
    Plain { reclaim: usize },
    Pool { retry_failed: bool },
}

impl Pressure {
    /// Free bytes the pass works toward. A plain pass gets its full target
    /// from the caller; a pooled pass adds max(64 MiB, the transient floor).
    fn target(self, bytes: usize, first_free: usize, floor: usize) -> usize {
        let margin = 64 << 20;
        match self {
            Self::Plain { .. } => bytes,
            Self::Pool { retry_failed: false } => transient_floor::target(bytes, margin, floor),
            Self::Pool { retry_failed: true } => transient_floor::target(bytes.max(first_free), margin, floor),
        }
    }
}

/// The pressure pass's resource name for `WW_TRANSIENT_FLOOR_MIB` checks (its
/// log line says `floor`, not `OOM`).
const TRANSIENT_FLOOR_RESOURCE: &str = "transient-floor";

/// `reserve_storage`'s target: a caller's own (scratch recovery, already
/// raised to the floor by its margin), else the request plus
/// max(`TRANSIENT_MARGIN`, the transient floor).
fn reservation_target(bytes: usize, caller: Option<usize>, floor: usize) -> usize {
    caller.unwrap_or_else(|| transient_floor::target(bytes, TRANSIENT_MARGIN, floor))
}

/// `recover_allocation`'s target (kernel scratch, peer buffers): the request,
/// plus the transient floor when one is set.
fn recovery_target(bytes: usize, floor: usize) -> usize {
    transient_floor::target(bytes, 0, floor)
}

/// `WW_TRANSIENT_FLOOR_MIB` check for an allocation that reserved nothing:
/// before it (`bytes` = the request) or after native growth / at a prompt
/// chunk (`bytes` = 0). `measure` reads free VRAM (no drain); `pressure(target,
/// shortfall)` runs the pressure pass toward `target`. Returns whether it ran.
fn floor_check(
    floor: usize,
    bytes: usize,
    measure: impl FnOnce() -> Result<usize>,
    pressure: impl FnOnce(usize, usize) -> Result<()>,
) -> Result<bool> {
    if floor == 0 {
        return Ok(false);
    }
    let free = measure()?;
    match transient_floor::shortfall(free, bytes, floor) {
        Some(target) => pressure(target, target - free).map(|()| true),
        None => Ok(false),
    }
}

/// The steps of one allocation-pressure pass, in the order `run_pressure`
/// takes them (a trait so the order is testable without a GPU).
trait PressureSteps {
    /// Physical free bytes after draining every execution device.
    fn measure(&mut self) -> Result<usize>;
    /// Free the idle pooled scratch (once per pass).
    fn trim_scratch(&mut self) -> Result<usize>;
    /// Free the idle peer index (once per pass).
    fn trim_index(&mut self) -> Result<usize>;
    /// `WW_DECODE_ARENA=1`: free the arena's idle buffers (once per pass),
    /// only after no expert slot is left to evict.
    fn release_arena(&mut self) -> Result<usize>;
    /// Evict up to a batch of expert slots toward `needed` bytes, decrementing
    /// `remaining`; sets it to 0 when no candidate is left.
    fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()>;
}

fn run_pressure(
    steps: &mut impl PressureSteps,
    mut remaining: usize,
    target: impl Fn(usize) -> usize,
    first_free: &mut Option<usize>,
    final_free: &mut usize,
) -> Result<()> {
    let (mut scratch_done, mut index_done, mut arena_done) = (false, false, false);
    loop {
        let free = steps.measure()?;
        *final_free = free;
        let target = target(*first_free.get_or_insert(free));
        if free >= target {
            return Ok(());
        }
        if !scratch_done {
            scratch_done = true;
            if steps.trim_scratch()? != 0 {
                continue; // Re-measure before relinquishing the idle index.
            }
        }
        if !index_done {
            index_done = true;
            if steps.trim_index()? != 0 {
                continue;
            }
        }
        if remaining == 0 {
            if !arena_done {
                arena_done = true;
                if steps.release_arena()? != 0 {
                    continue;
                }
            }
            return Ok(());
        }
        steps.evict(&mut remaining, target - free)?;
    }
}

struct DevicePressure<'a> {
    cache: &'a mut DeviceCache,
    idle_scratch: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    idle_pool: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    arena_idle: Option<std::sync::Arc<std::sync::Mutex<Pool>>>,
    group_start: u64,
}

impl PressureSteps for DevicePressure<'_> {
    fn measure(&mut self) -> Result<usize> {
        drained_physical_free(self.cache.device, &self.cache.execution_devices)
    }
    fn trim_scratch(&mut self) -> Result<usize> {
        reclaim_once(&mut self.idle_scratch, |pool| {
            pool.lock().unwrap_or_else(|p| p.into_inner()).trim_scratch_checked()
        })
    }
    fn trim_index(&mut self) -> Result<usize> {
        let released = reclaim_once(&mut self.idle_pool, |pool| {
            let mut idle = pool.lock().unwrap_or_else(|p| p.into_inner());
            let mut released = idle.peer_index.as_mut().map_or(Ok(0), |index| index.trim_idle())?;
            // An idle context-parallel index link (its peer buffers live here).
            if let Some(link) = idle.cp_index.take() {
                released += link.peer_bytes();
            }
            Ok(released)
        })?;
        if released != 0 {
            eprintln!("scratch recovery device={} peer_index_released_bytes={released}", self.cache.device);
        }
        Ok(released)
    }
    fn release_arena(&mut self) -> Result<usize> {
        let released = reclaim_once(&mut self.arena_idle, |pool| {
            Ok(pool.lock().unwrap_or_else(|p| p.into_inner()).release_arena_idle())
        })?;
        if released != 0 {
            eprintln!("scratch recovery device={} decode_arena_released_bytes={released}", self.cache.device);
        }
        Ok(released)
    }
    fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()> {
        let cache = &mut *self.cache;
        let mut released = 0;
        for _ in 0..8.min(*remaining) {
            let Some(victim) = cache.eviction_candidate(self.group_start) else {
                *remaining = 0;
                break;
            };
            let (slot, count) = cache.remove_victim(victim)?;
            unsafe { ds_slot_free(cache.device, slot as *mut c_void) };
            *remaining -= 1;
            released += count;
            if released >= needed {
                break;
            }
        }
        Ok(())
    }
}

fn drained_physical_free(device: i32, execution_devices: &[i32]) -> Result<usize> {
    let mut free = 0;
    let rc = unsafe {
        ds_slot_pool_release(device, execution_devices.as_ptr(), execution_devices.len().try_into()?, &mut free)
    };
    if rc < 0 { cuda(-rc)?; }
    ensure!(rc == 1, "unexpected CUDA pressure drain status {rc}");
    Ok(free)
}

// A concurrent return must not keep a pressure pass cycling through the
// Rust pools ahead of its bounded expert-slot eviction budget.
fn reclaim_once<T>(source: &mut Option<T>, reclaim: impl FnOnce(T) -> Result<usize>) -> Result<usize> {
    source.take().map_or(Ok(0), reclaim)
}

/// Bytes one `release_prompt_buffers` pass freed, per MoE buffer class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PromptMoeRelease {
    pub rank_io: usize,
    pub kernel_scratch: usize,
    pub cold_scratch: usize,
    pub peer_link: usize,
}

impl PromptMoeRelease {
    fn total(&self) -> usize {
        self.rank_io + self.kernel_scratch + self.cold_scratch + self.peer_link
    }
}

type IdlePool = std::sync::Weak<std::sync::Mutex<Pool>>;
/// The meminfo accounting of `device` (`WW_MEMINFO_CACHE`), read without a
/// device sync or switch; `None` if the native read failed.
fn meminfo_sample(device: i32) -> Option<meminfo::Sample> {
    let mut s = meminfo::Sample::default();
    (unsafe {
        ds_meminfo_sample2(
            device,
            &mut s.plain_net,
            &mut s.allocated,
            &mut s.freed,
            &mut s.failures,
            &mut s.pool_reserved,
        )
    } == 0)
        .then(|| meminfo::Sample { untracked: meminfo::untracked(device), ..s })
}

/// `WW_MEMINFO_CACHE=2` pre-query (see `DeviceCache::meminfo_prequery`):
/// in the route wait of a decode layer, before blocking on `ready`, anchor
/// the free-memory estimate of each listed device whose anchor could not
/// serve the coming check, but only while the router is still running.
fn meminfo_route_wait_prequery(rt: &mut Runtime, ready: *mut c_void, devices: &[i32], current: i32) -> Result<()> {
    let Some(config) = meminfo::config().filter(|c| c.prequery) else { return Ok(()) };
    let Some(step) = crate::runtime::decode_arena::scope_step() else { return Ok(()) };
    if ready.is_null() {
        meminfo::count_prequery_skipped(true);
        return Ok(());
    }
    let mut result = Ok(());
    for &device in devices {
        // Re-checked before each device: if the router finished during the
        // previous device's query (~35 us), a further query would sit on the
        // critical path; the capacity check then asks the driver as before.
        if unsafe { ds_event_done(ready) } != 0 {
            meminfo::count_prequery_skipped(true);
            break;
        }
        result = rt.moe_cache.device(device).and_then(|cache| cache.meminfo_prequery(&config, step));
        if result.is_err() {
            break;
        }
    }
    let restore = cuda(unsafe { cudaSetDevice(current) });
    result.and(restore)
}

pub(crate) fn reclaim_rank_headroom(
    device: i32,
    pool: Option<&IdlePool>,
    free: usize,
    slot: usize,
) -> Result<usize> {
    let missing = (expert_headroom() + slot).saturating_sub(free);
    if missing > 0 {
        if let Some(pool) = pool.and_then(|p| p.upgrade()) {
            if pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .reclaim(missing)
                > 0
            {
                let mut measured = 0;
                cuda(unsafe { ds_moe_cache_bytes(device, &mut measured) })?;
                return Ok(measured);
            }
        }
    }
    Ok(free)
}

#[derive(Default)]
pub struct MoeCache {
    pub(crate) execution_devices: Vec<i32>,
    pub(crate) reclaimable: HashMap<i32, IdlePool>,
    devices: HashMap<i32, DeviceCache>,
    metrics: Metrics,
}

#[derive(Default)]
struct Metrics {
    routes: usize,
    unique: usize,
    uploads: usize,
    capacity_queries: usize,
}

/// `WW_PROMPT_LANES=2`: the per-lane part of each device's expert cache.
/// Everything a prompt chunk writes and reuses in the lane's stream order
/// lives here (kernel scratch, the router read-back, the peer link with its
/// staging and metadata, the retired collect / weighted buffers whose
/// lifetime follows the lane's own router read) together with the chunk's
/// own policy inputs (prompt tokens left, full-slot path). Shared
/// (`DeviceCache`): the slots, eviction order, LFU counts, the residency
/// clock, and the cold-expert stream (`cold_stream`: its ring of
/// `WW_COLD_RING` = 256 x 13.3 MB slots would cost lane B 3.2 GiB per GPU;
/// its kernels and copies run on its own streams, so its slot-recycling
/// fences stay single-stream; the two lanes' cold groups queue on it in issue
/// order). See `MoeCache::swap_lane`.
#[derive(Default)]
pub(crate) struct LaneMoe {
    devices: HashMap<i32, DeviceLane>,
}

struct DeviceLane {
    device: i32,
    scratch: usize,
    scratch_bytes: usize,
    router: RouterRead,
    prelaunched: Option<Prelaunched>,
    retired_collect: Option<Dev>,
    retired_weighted: Option<Dev>,
    peer_link: *mut c_void,
    prompt_remaining: usize,
    prompt_full_path: bool,
}

impl DeviceLane {
    fn new(device: i32) -> Self {
        Self {
            device,
            scratch: 0,
            scratch_bytes: 0,
            router: RouterRead::default(),
            prelaunched: None,
            retired_collect: None,
            retired_weighted: None,
            peer_link: ptr::null_mut(),
            prompt_remaining: 0,
            prompt_full_path: false,
        }
    }
}

impl LaneMoe {
    /// Device bytes of the stored lane's grow-only buffers on `device`.
    pub(crate) fn device_bytes(&self, device: i32) -> usize {
        self.devices
            .get(&device)
            .map_or(0, |l| l.scratch_bytes + unsafe { ds_moe_peer_bytes(l.peer_link) })
    }
}

impl Drop for DeviceLane {
    // The same releases as `DeviceCache::drop` for the per-lane fields.
    fn drop(&mut self) {
        drop(self.retired_collect.take());
        drop(self.retired_weighted.take());
        drop(self.prelaunched.take());
        unsafe {
            ds_moe_peer_free(self.peer_link);
            ds_moe_router_free(self.device, self.router.host, self.router.ready);
            ds_moe_graph_release(self.scratch as *mut c_void);
            ds_moe_free(self.device, self.scratch as *mut c_void);
        }
    }
}

impl MoeCache {
    /// `WW_PROMPT_LANES=2` (`Runtime::lane_enter`): exchange every device's
    /// per-lane fields with `lane`'s. Shared state is untouched: the slots,
    /// eviction order, LFU counts, pins, the residency clock (so an expert one
    /// lane uploaded is a hit for the other), the slot table, the cold-expert
    /// stream, the step's decoder flag and the upload / promotion machinery.
    /// No CUDA call.
    pub(crate) fn swap_lane(&mut self, lane: &mut LaneMoe) {
        for (&device, cache) in self.devices.iter_mut() {
            let l = lane.devices.entry(device).or_insert_with(|| DeviceLane::new(device));
            std::mem::swap(&mut cache.scratch, &mut l.scratch);
            std::mem::swap(&mut cache.scratch_bytes, &mut l.scratch_bytes);
            std::mem::swap(&mut cache.router, &mut l.router);
            std::mem::swap(&mut cache.prelaunched, &mut l.prelaunched);
            std::mem::swap(&mut cache.retired_collect, &mut l.retired_collect);
            std::mem::swap(&mut cache.retired_weighted, &mut l.retired_weighted);
            std::mem::swap(&mut cache.peer_link, &mut l.peer_link);
            std::mem::swap(&mut cache.prompt_remaining, &mut l.prompt_remaining);
            std::mem::swap(&mut cache.prompt_full_path, &mut l.prompt_full_path);
        }
    }

    /// Device bytes of the installed lane's per-lane buffers on `device`.
    pub(crate) fn installed_lane_bytes(&self, device: i32) -> usize {
        self.devices
            .get(&device)
            .map_or(0, |c| c.scratch_bytes + unsafe { ds_moe_peer_bytes(c.peer_link) })
    }

    /// Called once per scheduler step: whether any resident request decodes.
    pub(crate) fn set_decoders_active(&mut self, active: bool) {
        for cache in self.devices.values_mut() {
            cache.decoders_active = active;
        }
    }

    /// Whether the current scheduler step also decodes requests.
    pub(crate) fn decoders_active(&self) -> bool {
        self.devices.values().any(|c| c.decoders_active)
    }

    /// `WW_RANK_DROP=1`: with no prompt in progress, free every prompt rank
    /// shard at once. Prompts fill free VRAM with rank slots up to the expert
    /// headroom and nothing reclaimed them after the prompt, so decode ran at
    /// that edge: each transient allocation paid `cudaMemGetInfo` plus
    /// synchronous slot frees (C4 decode ~13 % slower after one fresh 60k prompt).
    #[cfg(feature = "recipe-prefill")]
    pub(crate) fn drop_rank_slots(&mut self) -> usize {
        let mut freed = 0;
        for cache in self.devices.values_mut() {
            if cache.rank_bytes == 0 {
                continue;
            }
            let victims: Vec<_> = cache
                .eviction_order
                .iter()
                .filter(|(_, _, key)| {
                    matches!(key.2, SlotFormat::Rank(_)) && !cache.pinned.contains(key)
                })
                .copied()
                .collect();
            for victim in victims {
                cache.eviction_order.remove(&victim);
                let key = victim.2;
                let bytes = key.2.bytes();
                if let Some((slot, ..)) = cache.slots.remove(&key) {
                    cache.resident_bytes -= bytes;
                    expert_cache::resident(cache.device, cache.resident_bytes);
                    cache.rank_bytes = cache.rank_bytes.saturating_sub(bytes);
                    unsafe { ds_slot_free(cache.device, slot as *mut c_void) };
                    freed += bytes;
                }
            }
        }
        freed
    }

    /// `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): free every device's prompt-sized
    /// MoE buffers above `floor` bytes (see `DeviceCache::release_prompt_buffers`).
    /// Devices in ascending order; the first error stops the pass.
    pub(crate) fn release_prompt_buffers(&mut self, floor: usize) -> Result<PromptMoeRelease> {
        let mut total = PromptMoeRelease::default();
        let mut devices: Vec<_> = self.devices.keys().copied().collect();
        devices.sort_unstable();
        for device in devices {
            let r = self.device(device)?.release_prompt_buffers(floor)?;
            total.rank_io += r.rank_io;
            total.kernel_scratch += r.kernel_scratch;
            total.cold_scratch += r.cold_scratch;
            total.peer_link += r.peer_link;
        }
        Ok(total)
    }

    /// Called before each prompt chunk with the prompt tokens still to ingest.
    pub(crate) fn set_prompt_remaining(&mut self, tokens: usize) {
        for cache in self.devices.values_mut() {
            cache.prompt_remaining = tokens;
        }
    }

    /// Whether the prompt being prefilled runs its expert layers on the
    /// full-format (decode) slots instead of the TP2 rank shards: prompts with
    /// fewer new tokens than `WW_FULL_TAIL_ROWS` (default 8192, one chunk).
    /// Short tails after decode then skip re-staging thousands of rank shards.
    pub(crate) fn set_prompt_full_path(&mut self, new_tokens: usize) {
        let full = new_tokens < full_tail_rows();
        for cache in self.devices.values_mut() {
            cache.prompt_full_path = full;
        }
    }

    /// Verify every device's slot-table mirror (diagnostic).
    pub(crate) fn verify_slot_tables(&self) -> Result<()> {
        for cache in self.devices.values() {
            cache.verify_slot_table()?;
        }
        Ok(())
    }

    /// Drop every device's prelaunched router (`WW_DECODE_ARENA=2` step
    /// start). Its match key is a raw `x` pointer, which arena reuse makes
    /// more likely to collide; a mismatch already drops it the same way.
    pub(crate) fn clear_prelaunched(&mut self) {
        for cache in self.devices.values_mut() {
            cache.prelaunched = None;
        }
    }
    fn device(&mut self, device: i32) -> Result<&mut DeviceCache> {
        Ok(match self.devices.entry(device) {
            std::collections::hash_map::Entry::Occupied(v) => v.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut cache = DeviceCache::new(device)?;
                if !self.execution_devices.is_empty() {
                    cache.execution_devices.clone_from(&self.execution_devices);
                }
                cache.idle_pool = self.reclaimable.get(&device).cloned();
                v.insert(cache)
            }
        })
    }
    pub(crate) fn recover_transient_allocation(
        &mut self, device: i32, bytes: usize, resource: &'static str, pooled: bool, retry_failed: bool,
    ) -> Result<bool> {
        let cache = self.device(device)?;
        if pooled {
            cache.release_pressure(resource, bytes, Pressure::Pool { retry_failed }, u64::MAX)
        } else {
            // Ordinary malloc needs physical bytes. The preflight has already
            // reclaimed idle buffers; drain all execution devices before eviction.
            let target = transient_floor::target(bytes, TRANSIENT_MARGIN, transient_floor::bytes());
            cache.release_pressure(resource, target, Pressure::Plain { reclaim: 0 }, u64::MAX)
        }
    }

    /// `WW_TRANSIENT_FLOOR_MIB` at a prompt chunk boundary: on every device
    /// with less than the floor free, run the pressure pass up to it. Catches
    /// growth the Rust allocation paths do not see (native buffers sized
    /// inside a kernel call). No-op with the floor off.
    pub(crate) fn keep_transient_floor(&mut self) -> Result<()> {
        if transient_floor::bytes() == 0 {
            return Ok(());
        }
        let mut devices: Vec<i32> = self.devices.keys().copied().collect();
        devices.sort_unstable();
        for device in devices {
            if let Some(cache) = self.devices.get_mut(&device) {
                cache.keep_floor("prompt-chunk", 0, u64::MAX)?;
            }
        }
        Ok(())
    }
    /// Make room before an uncached dense projection uploads its resident
    /// weight and conversion buffers. Freeing a slot waits for pending uses.
    pub fn reserve(&mut self, device: i32, bytes: usize) -> Result<()> {
        self.reserve_storage(device, bytes, false, None)
    }

    /// ds_alloc_f32 uses the default CUDA pool when async transients are enabled.
    pub(crate) fn reserve_transient(&mut self, device: i32, bytes: usize) -> Result<()> {
        self.reserve_storage(device, bytes, crate::runtime::async_transients(), None)
    }

    pub(crate) fn reserve_plain_scratch(&mut self, device: i32, bytes: usize, target: usize) -> Result<()> {
        self.reserve_storage(device, bytes, false, Some(target))
    }

    /// A plain scratch growth's cudaMalloc was refused (src/scratch_recovery.rs):
    /// run the allocation pressure pass until `target` bytes are physically
    /// free on `device` (idle pools first, then LFU expert slots, each freed
    /// behind its slot-lifetime fence; pinned and peer-protected slots stay).
    /// The pass invalidates the meminfo estimate. Returns the slots evicted.
    pub(crate) fn recover_scratch(&mut self, device: i32, target: usize, resource: &'static str) -> Result<usize> {
        let cache = self.device(device)?;
        let before = cache.slots.len();
        cache.release_pressure(resource, target, Pressure::Plain { reclaim: target }, u64::MAX)?;
        Ok(before.saturating_sub(cache.slots.len()))
    }

    pub(crate) fn recover_plain_scratch(&mut self, device: i32, target: usize) -> Result<()> {
        self.device(device)?
            .release_pressure("pooled-scratch", target, Pressure::Plain { reclaim: 0 }, u64::MAX)
            .map(|_| ())
    }

    /// Resident (and promoting) expert slots on `device` (recovery accounting).
    pub(crate) fn resident_slots(&self, device: i32) -> usize {
        self.devices.get(&device).map_or(0, |c| c.slots.len() + c.promoting.len())
    }

    pub(crate) fn scratch_expert_usage(&self, device: i32) -> (usize, usize, usize, usize) {
        let Some(cache) = self.devices.get(&device) else { return (0, 0, 0, 0) };
        let mut evictable_slots = 0;
        let mut evictable_bytes = 0;
        for &(_, _, key) in &cache.eviction_order {
            if cache.can_evict_key(key) {
                evictable_slots += 1;
                evictable_bytes += key.2.bytes();
            }
        }
        let resident_slots = cache.slots.len() + cache.promoting.len();
        (resident_slots, cache.resident_bytes, evictable_slots, evictable_bytes)
    }

    fn reserve_storage(&mut self, device: i32, bytes: usize, pooled: bool, scratch_oom_target: Option<usize>) -> Result<()> {
        ensure!(!crate::decode_graph::capturing(), "memory reservation inside a decode graph recording");
        let target = reservation_target(bytes, scratch_oom_target, transient_floor::bytes());
        let pool = self.reclaimable.get(&device).and_then(|p| p.upgrade());
        let cache = self.devices.get_mut(&device);
        if pool.is_none() && cache.as_ref().is_none_or(|c| c.slots.is_empty()) {
            return Ok(());
        }
        let mut free = 0;
        cuda(unsafe {
            if pooled { ds_moe_transient_bytes(device, &mut free) }
            else { ds_moe_free_bytes(device, &mut free) }
        })?;
        let missing = reservation_shortfall(bytes, target, free, pooled);
        if missing > 0 && !pooled && crate::runtime::async_transients() {
            // Slot frees can remain in the CUDA pool. Only measured physical
            // bytes can satisfy a caller that subsequently uses cudaMalloc.
            return self.device(device)?.release_pressure(
                "plain-reservation", target, Pressure::Plain { reclaim: missing }, u64::MAX,
            ).map(|_| ());
        }
        let mut released = 0;
        if missing > 0 {
            if let Some(pool) = pool {
                released = pool
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .reclaim(missing);
            }
        }
        let Some(cache) = cache else {
            return Ok(());
        };
        let mut evicted = 0usize;
        while released < missing && cache.has_evictable() {
            let Some((slot, size)) = cache.evict_reservation_slot(scratch_oom_target.is_some())? else {
                break;
            };
            released += size;
            evicted += 1;
            unsafe { ds_slot_free(device, slot as *mut c_void) };
        }
        if evicted > 0 && reserve_log() {
            eprintln!(
                "reserve device={device} bytes={bytes} free={free} missing={missing} released={released} evicted={evicted} slots_left={}",
                cache.slots.len()
            );
        }
        Ok(())
    }


}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Layer {
    Backbone(usize),
    Draft(usize),
}

impl Layer {
    fn full(self, expert: usize) -> Key {
        Key(self, expert, SlotFormat::Full)
    }
    fn base(self) -> String {
        match self {
            Self::Backbone(n) => format!("layers.{n}.ffn"),
            Self::Draft(n) => format!("mtp.{n}.ffn"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SlotFormat {
    Full,
    #[cfg(feature = "recipe-prefill")]
    Rank(u8),
}
impl SlotFormat {
    fn bytes(self) -> usize {
        match self {
            Self::Full => SLOT_BYTES,
            #[cfg(feature = "recipe-prefill")]
            Self::Rank(_) => RANK_SLOT_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key(Layer, usize, SlotFormat);

/// Hasher for the expert cache's `Key` maps. The keys are internal (layer,
/// expert, format), so std's DoS-resistant SipHash buys nothing, and every
/// routed expert costs several lookups per decode layer (`touch`: the slot,
/// its pinned check and both sibling formats). A multiply-rotate hash (the
/// rustc `FxHasher` step) is several times cheaper. Only the iteration order
/// of these maps changes (std's was randomized per process); no decision
/// depends on it: eviction follows `eviction_order`, a `BTreeSet`.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);
impl KeyHasher {
    #[inline]
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}
impl std::hash::Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.add(u64::from(b));
        }
    }
    #[inline]
    fn write_u8(&mut self, n: u8) {
        self.add(u64::from(n));
    }
    #[inline]
    fn write_u32(&mut self, n: u32) {
        self.add(u64::from(n));
    }
    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.add(n);
    }
    #[inline]
    fn write_usize(&mut self, n: usize) {
        self.add(n as u64);
    }
    #[inline]
    fn write_isize(&mut self, n: isize) {
        self.add(n as u64);
    }
}
type KeyBuild = std::hash::BuildHasherDefault<KeyHasher>;
type KeyMap<V> = HashMap<Key, V, KeyBuild>;
type KeySet = std::collections::HashSet<Key, KeyBuild>;
const EXPERT_KEYS: usize = 40 * EXPERTS + 3 * DRAFT_EXPERTS;

fn frequency_index(Key(layer, expert, _): Key) -> usize {
    match layer {
        Layer::Backbone(n) => n * EXPERTS + expert,
        Layer::Draft(n) => 40 * EXPERTS + n * DRAFT_EXPERTS + expert,
    }
}
pub(crate) fn recipe_prefill_enabled() -> Result<bool> {
    let enabled = switch("WW_RECIPE_PREFILL", false)?;
    ensure!(
        !enabled || cfg!(feature = "recipe-prefill"),
        "WW_RECIPE_PREFILL requires the recipe-prefill build feature"
    );
    Ok(enabled)
}

pub(crate) fn tp2_prefill_enabled() -> Result<bool> {
    let enabled = switch("WW_TP2_PREFILL", false)?;
    ensure!(
        !enabled || cfg!(feature = "recipe-prefill"),
        "WW_TP2_PREFILL requires the recipe-prefill build feature"
    );
    Ok(enabled)
}

pub(crate) fn encoder_preload_layers(
    value: Result<String, std::env::VarError>,
    tp2: bool,
) -> Result<usize> {
    let layers = match value {
        Ok(v) => v
            .parse::<usize>()
            .context("invalid WW_TP2_PRELOAD_LAYERS")?,
        Err(std::env::VarError::NotPresent) => 0,
        Err(e) => return Err(e.into()),
    };
    ensure!(layers <= 20, "WW_TP2_PRELOAD_LAYERS must be in 0..=20");
    ensure!(
        layers == 0 || tp2,
        "WW_TP2_PRELOAD_LAYERS requires WW_TP2_PREFILL=1"
    );
    Ok(layers)
}

#[cfg(feature = "recipe-prefill")]
pub(crate) use tp2::preload_encoder;

pub(crate) fn switch(name: &str, default: bool) -> Result<bool> {
    match crate::env::var(name).as_deref() {
        Err(std::env::VarError::NotPresent) => Ok(default),
        Ok("0") => Ok(false),
        Ok("1") => Ok(true),
        _ => bail!("{name} must be 0 or 1"),
    }
}

#[derive(Default)]
struct RouterRead {
    host: *mut f32,
    capacity: usize,
    ready: *mut c_void,
    /// `WW_UPLOAD_STREAM=attn,route`: the last read went to the copy stream.
    on_up: i32,
}

impl RouterRead {
    /// `decode`: a resident decode layer's read, which `WW_UPLOAD_STREAM=
    /// attn,route` moves to the copy stream (prompt, graph and two-home reads
    /// stay on the legacy stream).
    fn start(&mut self, logits: &Dev, decode: bool) -> Result<()> {
        self.start_ptr(logits.as_ptr(), logits.len(), decode)
    }

    fn start_ptr(&mut self, logits: *const f32, len: usize, decode: bool) -> Result<()> {
        if crate::upload_stream::route() {
            return cuda(unsafe {
                ds_moe_router_start_up(
                    &mut self.host,
                    &mut self.capacity,
                    &mut self.ready,
                    logits,
                    len,
                    &mut self.on_up,
                    i32::from(decode),
                )
            });
        }
        cuda(unsafe {
            ds_moe_router_start(
                &mut self.host,
                &mut self.capacity,
                &mut self.ready,
                logits,
                len,
            )
        })
    }

    fn scores(&self, len: usize) -> Result<&[f32]> {
        ensure!(
            len <= self.capacity && !self.host.is_null(),
            "uninitialized router read"
        );
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::RouteReadBack)?;
        cuda(unsafe { ds_moe_router_wait(self.ready) })?;
        Ok(unsafe { std::slice::from_raw_parts(self.host, len) })
    }
}

/// `WW_UPLOAD_STREAM=attn,route`, `forward`'s decode branches: the read-back
/// of an arena slice (`packed` / `logits`) runs on the copy stream, so a
/// return between its start and the host wait (`scores`) must not let the
/// slice go back to the arena while the copy may still read it. Armed only
/// when the read went to the copy stream; disarmed after `scores`; on any
/// other exit its drop waits for the read (declared after the slice, so it
/// drops first).
struct RouterDrain(*mut c_void);
impl RouterDrain {
    fn arm(read: &RouterRead) -> Option<Self> {
        (read.on_up != 0).then_some(Self(read.ready))
    }
    fn disarm(drain: Option<Self>) {
        if let Some(d) = drain {
            std::mem::forget(d);
        }
    }
}
impl Drop for RouterDrain {
    fn drop(&mut self) {
        crate::decode_graph::note_host_sync(crate::decode_graph::HostSync::RouteReadBack);
        unsafe { ds_moe_router_wait(self.0) };
    }
}

// Keeps the peer's default stream ordered with the primary activation pool.
// Finish the join on every error path, before the borrowed GPU tensors drop.
struct PeerWork(*mut c_void);
impl PeerWork {
    fn begin(cache: &mut DeviceCache, peer: i32) -> Result<Self> {
        let fresh = cache.peer_link.is_null();
        cuda(unsafe { ds_moe_peer_begin(&mut cache.peer_link, cache.device, peer) })
            .context("enabling CUDA peer access for expert parallelism")?;
        if fresh {
            // `WW_PROMPT_LANES=2`: the link belongs to the lane that created it.
            unsafe { ds_moe_peer_tag(cache.peer_link, crate::runtime::lanes::tag()) };
        }
        Ok(Self(cache.peer_link))
    }

    /// `WW_HOP_FUSION=staging`: the link without the `ready` pair (a fused
    /// layer's peer reads only its own landing, ordered by the staging flag).
    /// Ends like `begin` (the `done` join on drop or `finish`).
    fn open(cache: &mut DeviceCache, peer: i32) -> Result<Self> {
        let fresh = cache.peer_link.is_null();
        cuda(unsafe { ds_moe_peer_open(&mut cache.peer_link, cache.device, peer) })
            .context("enabling CUDA peer access for expert parallelism")?;
        if fresh {
            unsafe { ds_moe_peer_tag(cache.peer_link, crate::runtime::lanes::tag()) };
        }
        Ok(Self(cache.peer_link))
    }

    /// A link opened by `open` whose layer falls back after all: record the
    /// `ready` pair now (later on the primary's stream than `begin` would
    /// have: a superset of the legacy ordering).
    fn arm(&self, primary: i32, peer: i32) -> Result<()> {
        let mut link = self.0;
        cuda(unsafe { ds_moe_peer_begin(&mut link, primary, peer) })
    }

    fn finish(mut self) -> Result<()> {
        let link = std::mem::replace(&mut self.0, ptr::null_mut());
        cuda(unsafe { ds_moe_peer_end(link) })
    }

    /// R4-9 stage 2: a fully fused layer (staging and collect both fused,
    /// `hop::skip_done_pairs`) ends its link without the `done` pair, on the
    /// success path only. Every error path still drops the `PeerWork`
    /// normally and records/waits `done`.
    fn release_fused(mut self) {
        self.0 = ptr::null_mut();
    }
}
impl Drop for PeerWork {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { ds_moe_peer_end(self.0) };
        }
    }
}

struct PublishedCpuJob<F: FnOnce()> {
    slot: i32,
    discard: Option<F>,
}

fn published_cpu_job(device: i32, slot: i32) -> PublishedCpuJob<impl FnOnce()> {
    PublishedCpuJob {
        slot,
        discard: Some(move || unsafe { ds_cpuexp_discard(device, slot) }),
    }
}

impl<F: FnOnce()> PublishedCpuJob<F> {
    fn complete(mut self) {
        self.discard = None;
    }
}

impl<F: FnOnce()> Drop for PublishedCpuJob<F> {
    fn drop(&mut self) {
        if let Some(discard) = self.discard.take() {
            discard();
        }
    }
}

struct PendingSlot {
    device: i32,
    ptr: *mut c_void,
}

impl PendingSlot {
    fn commit(mut self) -> usize {
        std::mem::replace(&mut self.ptr, ptr::null_mut()) as usize
    }
}
impl Drop for PendingSlot {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ds_slot_free(self.device, self.ptr) };
        }
    }
}

// Exclusive mutable access to one device's cache moves to a scoped launch
// thread. The thread selects that CUDA device before accessing any allocation.
// CUDA resources are owned by the device/context, not the creating OS thread.
unsafe impl Send for DeviceCache {}

struct DeviceCache {
    execution_devices: Vec<i32>,
    idle_pool: Option<IdlePool>,
    device: i32,
    limit_bytes: usize,
    #[cfg(feature = "recipe-prefill")]
    prefill_limit_bytes: Option<usize>,
    slots: KeyMap<(usize, u64)>,
    resident_bytes: usize,
    eviction_order: BTreeSet<(u64, u64, Key)>,
    // Static hot set (`WW_HOT_PIN=1`): never evicted.
    pinned: KeySet,
    frequencies: Option<Box<[u64]>>,
    // Full-format (decode) misses evict prefill rank shards before any full
    // slot. Shards inherit their expert's decode count, so LFU alone keeps
    // the unused shards of decode-hot experts after a long prompt.
    rank_first: bool,
    decoding: bool,
    // While a prompt streams rank shards, they may displace full (decode)
    // slots until shards hold this share of resident bytes. Plain LFU keeps
    // decode-hot full slots and makes the prompt's shards evict each other.
    prefill_shard_share: f64,
    rank_bytes: usize,
    // Displacement applies only in scheduler steps without decoding
    // requests; with decoders active the two formats would thrash.
    decoders_active: bool,
    // Short prompts need the displaced decode experts again for their tail
    // and first decode step; only prompts with this much left displace.
    prompt_remaining: usize,
    prompt_full_path: bool,
    prefill_shard_min_remaining: usize,
    // The staged peer-to-primary collect is executed by the peer's copy
    // engine. Freeing its destination on the primary does not wait for that
    // copy, so the buffer lives until this device's next router read.
    retired_collect: Option<Dev>,
    /// `WW_PEER_OUTPUT_RING`: persistent decode peer-collect destinations
    /// (they replace `retired_collect` for ring-served collects).
    peer_ring: Option<peer_ring::PeerRing>,
    /// `WW_MEMINFO_CACHE=1`: the free-VRAM estimator for `capacity()`.
    meminfo: meminfo::Model,
    /// The routed rows a deferred finish (`WW_DEFER_FINISH`) still reads.
    retired_weighted: Option<Dev>,
    clock: u64,
    scratch: usize,
    scratch_bytes: usize,
    router: RouterRead,
    /// A router launched ahead of `forward()` (two-chunk prompt pipelining):
    /// `forward()` for the same layer, input and batch skips the logits GEMM,
    /// the top-k and the read-back start and only waits.
    prelaunched: Option<Prelaunched>,
    uploads: usize,
    overlap_router: bool,
    parallel_prefill_router: bool,
    cached_capacity: bool,
    packed_upload: bool,
    inline_metadata: bool,
    recipe_prefill: bool,
    cuda_graph: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_prefill: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_packed_input: bool,
    #[cfg(feature = "recipe-prefill")]
    tp2_peer_dma: bool,
    #[cfg(feature = "recipe-prefill")]
    stage_rank_weights: bool,
    #[cfg(feature = "recipe-prefill")]
    upload_workspace: *mut c_void,
    // Pinned double buffer for full-slot uploads during wide prompt groups.
    full_uploads: *mut c_void,
    // Side stream (+ its own scratch) for the pinned cold experts of prompt groups.
    cold_stream: *mut c_void,
    // `WW_CPU_EXPERTS`: cold experts being copied into slots on a side
    // stream while the CPU serves them (key, slot, completion event).
    promote_stream: *mut c_void,
    promoting: Vec<(Key, usize, usize)>,
    // `WW_PREFETCH`: the lookahead routes of the current layer (pinned host
    // copy, ready event, the routed buffer kept alive) and the event that
    // orders this device's prefetch copies (recorded before attention).
    look_host: usize,
    look: Option<(usize, usize, usize, Dev)>,
    look_pre: usize,
    #[cfg(feature = "recipe-prefill")]
    rank_workspace: tp2::Workspace,
    // Prompt rank shards cut from full slots: the layer's source pointers and
    // the eviction guard that keeps them valid while the rank threads run.
    #[cfg(feature = "recipe-prefill")]
    shard_sources: Option<tp2::ShardSources>,
    #[cfg(feature = "recipe-prefill")]
    protect_full_layer: Option<usize>,
    #[cfg(feature = "recipe-prefill")]
    shard_builder: *mut c_void,
    // Device mirror of the full-slot pointers (`WW_GPU_SLOT_TABLE=1`).
    slot_table: *mut c_void,
    // `WW_SLOT_TABLE_BATCH=1`: while set, `mirror_slot` queues its updates
    // (index, value) in order; `end_table_batch` launches them at once.
    table_batch: bool,
    table_pending: Vec<(i32, u64)>,
    /// `WW_FETCH_SPLIT=1`: set around a resident decode layer's acquires;
    /// cold misses then copy on the device's fetch stream (`ds_fetch_copy_h2d`).
    fetch_split: bool,
    /// `WW_FETCH_EARLY=1`, set with `fetch_split` when the layer marked this
    /// device's stream at its start (`ds_fetch_mark`): a miss refilled in
    /// place copies after the mark (`ds_fetch_copy_h2d_early`).
    fetch_early: bool,
    /// `WW_FETCH_SPLIT=1`: persistent `EXPERTS`-entry slot-table view the
    /// split builders read (one layer's slice with half of it zeroed).
    fetch_view: *mut c_void,
    // Persistent storage for the resident decode descriptors (`WW_GPU_DISPATCH=1`).
    desc: *mut c_void,
    desc_bytes: usize,
    fused: bool,
    packed_decode: bool,
    parallel: bool,
    parallel_draft: bool,
    staged: bool,
    peer_link: *mut c_void,
    metrics: bool,
    /// `WW_RES_ACQUIRE_LITE=1`: the cheaper residency bookkeeping of a
    /// decode layer's acquires (see `res_acquire_lite`). Every decision is
    /// the same as without it.
    lite: bool,
    /// Pinned keys are known to be out of `eviction_order` (set once the hot
    /// set's load removed them; pins are only ever added during that load).
    order_excludes_pinned: bool,
    /// `WW_COLD_RESIDENT_FIRST=1`: the cold-plan full slots the current wide
    /// prompt group runs from without an LFU stamp (`group_lists`). They are
    /// not evictable until `run_group` has issued its kernels (cleared at the
    /// start and the end of every `run_group`).
    borrowed: KeySet,
}

fn expert_budget_bytes(raw: &str, name: &str) -> Result<usize> {
    let gib: f64 = raw
        .parse()
        .with_context(|| format!("{name} must be a number"))?;
    ensure!(gib.is_finite() && gib >= 0.0, "invalid {name}");
    let configured = (gib * 1073741824.0) as usize;
    Ok(configured.min((configured / SLOT_BYTES).max(1) * SLOT_BYTES))
}

impl DeviceCache {
    fn new(device: i32) -> Result<Self> {
        let limit_bytes = expert_budget_bytes(
            &crate::env::var("WW_MOE_CACHE_GIB").unwrap_or_else(|_| "78".into()),
            "WW_MOE_CACHE_GIB",
        )?;
        #[cfg(feature = "recipe-prefill")]
        let prefill_limit_bytes = match crate::env::var("WW_TP2_PREFILL_EXPERT_GIB") {
            Ok(raw) => Some(expert_budget_bytes(&raw, "WW_TP2_PREFILL_EXPERT_GIB")?),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.into()),
        };
        let recipe_prefill = recipe_prefill_enabled()?;
        expert_cache::capacity(device, limit_bytes / SLOT_BYTES);
        Ok(Self {
            execution_devices: vec![device],
            idle_pool: None,
            recipe_prefill,
            cuda_graph: switch("WW_MOE_CUDA_GRAPH", false)?,
            #[cfg(feature = "recipe-prefill")]
            tp2_prefill: tp2_prefill_enabled()?,
            #[cfg(feature = "recipe-prefill")]
            tp2_packed_input: switch("WW_TP2_PACKED_INPUT", false)?,
            #[cfg(feature = "recipe-prefill")]
            stage_rank_weights: switch("WW_TP2_STAGE_WEIGHTS", false)?,
            #[cfg(feature = "recipe-prefill")]
            upload_workspace: ptr::null_mut(),
            full_uploads: ptr::null_mut(),
            cold_stream: ptr::null_mut(),
            promote_stream: ptr::null_mut(),
            promoting: Vec::new(),
            look_host: 0,
            look: None,
            look_pre: 0,
            #[cfg(feature = "recipe-prefill")]
            tp2_peer_dma: switch("WW_TP2_PEER_DMA", false)?,
            #[cfg(feature = "recipe-prefill")]
            rank_workspace: tp2::Workspace::default(),
            #[cfg(feature = "recipe-prefill")]
            shard_sources: None,
            #[cfg(feature = "recipe-prefill")]
            protect_full_layer: None,
            #[cfg(feature = "recipe-prefill")]
            shard_builder: ptr::null_mut(),
            slot_table: ptr::null_mut(),
            table_batch: false,
            table_pending: Vec::new(),
            fetch_split: false,
            fetch_early: false,
            fetch_view: ptr::null_mut(),
            desc: ptr::null_mut(),
            desc_bytes: 0,
            device,
            limit_bytes,
            #[cfg(feature = "recipe-prefill")]
            prefill_limit_bytes,
            slots: KeyMap::default(),
            resident_bytes: 0,
            eviction_order: BTreeSet::new(),
            pinned: KeySet::default(),
            frequencies: match crate::env::var("WW_EXPERT_EVICTION").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("lru") => None,
                Ok("lfu") => Some(vec![0; EXPERT_KEYS].into_boxed_slice()),
                _ => bail!("WW_EXPERT_EVICTION must be lru or lfu"),
            },
            rank_first: switch("WW_EVICT_RANK_FIRST", true)?,
            prefill_shard_share: match crate::env::var("WW_PREFILL_SHARD_SHARE") {
                Ok(v) => v
                    .parse::<f64>()
                    .ok()
                    .filter(|f| (0.0..=1.0).contains(f))
                    .context("WW_PREFILL_SHARD_SHARE must be in 0..=1")?,
                Err(_) => 0.0,
            },
            rank_bytes: 0,
            decoders_active: false,
            prompt_remaining: 0,
            prompt_full_path: false,
            prefill_shard_min_remaining: crate::env::int_or("WW_PREFILL_SHARD_MIN_REMAINING", 16384) as usize,
            retired_collect: None,
            peer_ring: peer_ring::config().map(peer_ring::PeerRing::new),
            meminfo: meminfo::Model::default(),
            retired_weighted: None,
            decoding: false,
            clock: 0,
            scratch: 0,
            scratch_bytes: 0,
            router: RouterRead::default(),
            prelaunched: None,
            uploads: 0,
            parallel_prefill_router: switch("WW_PARALLEL_PREFILL_ROUTER", false)?,
            overlap_router: switch("WW_MOE_OVERLAP_ROUTER", true)?,
            cached_capacity: switch("WW_MOE_CACHED_CAPACITY", true)?,
            packed_upload: switch("WW_MOE_PACKED_UPLOAD", true)?,
            inline_metadata: switch("WW_MOE_INLINE_METADATA", true)?,
            fused: switch("WW_MOE_FUSED", false)?,
            packed_decode: switch("WW_MOE_PACKED_DECODE", false)?,
            parallel: switch("WW_EXPERT_PARALLEL", false)?,
            parallel_draft: switch("WW_EXPERT_PARALLEL_DRAFT", false)?,
            staged: switch("WW_EXPERT_STAGED", true)?,
            peer_link: ptr::null_mut(),
            metrics: switch("WW_MOE_STATS", false)?,
            lite: res_acquire_lite(),
            order_excludes_pinned: false,
            borrowed: KeySet::default(),
        })
    }

    // Only allocation attempts enter this path. Never retry a dispatch: its
    // uploads or kernels may already have modified device state.
    fn recover_allocation(
        &mut self,
        resource: &'static str,
        bytes: usize,
        group_start: u64,
    ) -> Result<()> {
        let target = recovery_target(bytes, transient_floor::bytes());
        self.release_pressure(resource, target, Pressure::Plain { reclaim: bytes }, group_start).map(|_| ())
    }

    /// `WW_TRANSIENT_FLOOR_MIB` for a growth that reserved nothing (kernel
    /// scratch before its cudaMalloc with `bytes` = the request; peer buffers
    /// after native growth with `bytes` = 0): when free VRAM cannot hold
    /// `bytes` and the floor, run the pressure pass (idle pooled buffers up to
    /// the shortfall, then LFU slots outside the current group) toward it.
    /// Leaves the caller's current device selected.
    fn keep_floor(&mut self, resource: &'static str, bytes: usize, group_start: u64) -> Result<()> {
        let floor = transient_floor::bytes();
        if floor == 0 {
            return Ok(());
        }
        let device = self.device;
        let mut original = 0;
        cuda(unsafe { cudaGetDevice(&mut original) })?;
        let result = floor_check(
            floor,
            bytes,
            || {
                let mut free = 0;
                cuda(unsafe { ds_moe_free_bytes(device, &mut free) })?;
                Ok(free)
            },
            |target, shortfall| {
                // One line per pass, naming the site; the pass's own line
                // reads `MoE allocation floor resource=transient-floor`.
                eprintln!("transient floor: {resource} device={device} target_bytes={target} shortfall_bytes={shortfall}");
                self.release_pressure(TRANSIENT_FLOOR_RESOURCE, target, Pressure::Plain { reclaim: shortfall }, group_start)
                    .map(|_| ())
            },
        );
        let restore = cuda(unsafe { cudaSetDevice(original) });
        result.and(restore).map(|_| ())
    }

    fn release_pressure(
        &mut self,
        resource: &'static str,
        bytes: usize,
        pressure: Pressure,
        group_start: u64,
    ) -> Result<bool> {
        let before = self.slots.len();
        self.meminfo_invalidate();
        if let (Pressure::Plain { .. }, Some(ring)) = (pressure, self.peer_ring.as_mut()) {
            // Idle ring slots go back to the transient pool, which this pass
            // reclaims below; the next decode collect re-grows them.
            ring.release_idle(self.device);
        }
        let mut original = 0;
        cuda(unsafe { cudaGetDevice(&mut original) })?;
        let mut first_free = None;
        let mut final_free = 0;
        let result = (|| {
            cuda(unsafe { cudaSetDevice(self.device) })?;
            let mut idle_pool = self.idle_pool.as_ref().and_then(|p| p.upgrade());
            // `WW_DECODE_ARENA=1`: the arena's idle buffers are released only
            // once no expert slot is left to evict.
            let arena_idle = idle_pool.clone();
            if let Pressure::Plain { reclaim } = pressure {
                if let Some(pool) = idle_pool.take() {
                    // The pressure pass drains every device and collects all
                    // deferred frees before it measures: no poll window.
                    pool.lock().unwrap_or_else(|p| p.into_inner()).reclaim_no_wait(reclaim);
                }
            }
            let idle_scratch = idle_pool.clone();
            // The pool may hold fragmented chunks. Re-measure physical bytes
            // after each batch. The initial slot count bounds the whole pass.
            let remaining = self.slots.len();
            let mut steps = DevicePressure {
                cache: self,
                idle_scratch,
                idle_pool,
                arena_idle,
                group_start,
            };
            let floor = transient_floor::bytes();
            run_pressure(&mut steps, remaining, |first| pressure.target(bytes, first, floor), &mut first_free, &mut final_free)
        })();
        let restore = cuda(unsafe { cudaSetDevice(original) });
        let result = result.and(restore);
        let trigger = match resource {
            "plain-reservation" => "reservation",
            TRANSIENT_FLOOR_RESOURCE => "floor",
            _ => "OOM",
        };
        let retry = !matches!(pressure, Pressure::Pool { retry_failed: true }) || first_free.is_some_and(|n| final_free > n);
        let outcome = if result.is_err() { "failed" } else if retry { "retry" } else { "exhausted" };
        eprintln!("MoE allocation {trigger} resource={resource} device={} requested_bytes={bytes} physical_free={final_free} evicted_slots={} recovery={outcome}",
            self.device, before - self.slots.len());
        result.map(|_| retry)
    }

    fn allocation(
        &mut self,
        resource: &'static str,
        bytes: usize,
        group_start: u64,
        allocate: impl FnMut() -> i32,
    ) -> Result<()> {
        let mut evicted = None;
        let result = retry_allocation(allocate, || {
            let before = self.slots.len();
            let recovered = self.recover_allocation(resource, bytes, group_start);
            evicted = Some(before.saturating_sub(self.slots.len()));
            recovered
        });
        if let Some(n) = evicted {
            crate::scratch_recovery::note(resource, self.device, bytes, n, result.is_ok());
        }
        result.with_context(|| format!("allocating {resource} on device {} ({bytes} bytes)", self.device))
    }

    fn take_slot_after_oom(
        &mut self, bytes: usize, group_start: u64, wait: impl FnOnce(i32) -> Result<()>,
    ) -> Result<Option<usize>> {
        let victim = self.eviction_candidate_matching(group_start, |key| key.2.bytes() == bytes);
        let Some(victim) = victim else { return Ok(None) };
        wait(self.device)?;
        Ok(Some(self.remove_victim(victim)?.0))
    }

    // An allocator can reject a slot even when aggregate pool/driver bytes
    // fit. Replacing an equal-size resident slot needs no new allocation.
    fn allocate_slot(&mut self, resource: &'static str, bytes: usize, group_start: u64) -> Result<*mut c_void> {
        let device = self.device;
        let mut raw = ptr::null_mut();
        let mut malloc_oom = false;
        let mut status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
        if malloc_oom {
            if crate::runtime::async_transients() {
                if let Some(slot) = self.take_slot_after_oom(bytes, group_start, crate::runtime::ScratchFence::wait)
                    .with_context(|| format!("retiring {resource} victim on device {device} ({bytes} bytes)"))? {
                    static REUSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    let n = REUSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        eprintln!("MoE allocation OOM resource={resource} device={device} requested_bytes={bytes} recovery=reused-victim reuse_count={n}");
                    }
                    return Ok(slot as *mut c_void);
                }
            }
            if crate::runtime::async_transients() {
                self.release_pressure(resource, bytes, Pressure::Pool { retry_failed: false }, group_start)?;
            } else {
                self.recover_allocation(resource, bytes, group_start)?;
            }
            status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
            if malloc_oom && crate::runtime::async_transients()
                && self.release_pressure(resource, bytes, Pressure::Pool { retry_failed: true }, group_start)? {
                status = unsafe { ds_slot_try_alloc(device, &mut raw, bytes, &mut malloc_oom) };
            }
            eprintln!("MoE allocation retry resource={resource} device={device} requested_bytes={bytes} status={status}");
        }
        slot_result(status, malloc_oom, resource, device, bytes)?;
        Ok(raw)
    }

    fn ensure_scratch(&mut self, bytes: usize, group_start: u64) -> Result<()> {
        if self.scratch_bytes >= bytes {
            return Ok(());
        }
        // Callers select this cache's device before growth.
        if self.scratch != 0 {
            unsafe {
                ds_moe_graph_release(self.scratch as *mut c_void);
                ds_free(self.device, self.scratch as *mut c_void);
            }
            self.scratch = 0;
            self.scratch_bytes = 0;
        }
        self.keep_floor("kernel-scratch", bytes, group_start)?;
        let mut raw = ptr::null_mut();
        self.allocation("kernel-scratch", bytes, group_start, || unsafe {
            ds_trace_cuda_malloc(&mut raw, bytes, c"src/moe.rs:kernel-scratch".as_ptr())
        })?;
        self.scratch = raw as usize;
        self.scratch_bytes = bytes;
        Ok(())
    }

    /// `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): free this device's grow-only
    /// MoE buffers that a prompt sized and that hold more than `floor` bytes:
    /// the expert-kernel scratch, the tensor-parallel prompt rank I/O, the
    /// cold-group scratch and the expert-parallel peer link's buffers. Each
    /// takes its growth's free (or a stricter one): the kernel scratch and
    /// the rank I/O `ds_free` (all-stream fence), the cold scratch a stream
    /// drain plus `ds_free`, the peer link a drain of both GPUs. The next use
    /// regrows them as after boot. Callers hold no open link or prompt group.
    fn release_prompt_buffers(&mut self, floor: usize) -> Result<PromptMoeRelease> {
        cuda(unsafe { cudaSetDevice(self.device) })?;
        let mut out = PromptMoeRelease {
            kernel_scratch: self.release_kernel_scratch_with(floor, |device, ptr| unsafe {
                ds_moe_graph_release(ptr);
                ds_free(device, ptr);
            }),
            ..Default::default()
        };
        #[cfg(feature = "recipe-prefill")]
        {
            out.rank_io = self
                .rank_workspace
                .release_io_above(self.device, floor, |device, ptr| unsafe { ds_moe_free(device, ptr) });
            if !self.cold_stream.is_null() {
                let mut bytes = 0;
                cuda(unsafe { ds_cold_scratch_release(self.cold_stream, floor, &mut bytes) })?;
                out.cold_scratch = bytes;
            }
        }
        if !self.peer_link.is_null() {
            let mut bytes = 0;
            let rc = unsafe { ds_moe_peer_release(self.peer_link, floor, &mut bytes) };
            out.peer_link = bytes;
            cuda(rc)?;
        }
        if out.total() > 0 {
            // Freed memory reaches the driver behind fences; the next
            // capacity check must ask it (as after any reclaim).
            self.meminfo_invalidate();
        }
        Ok(out)
    }

    fn release_kernel_scratch_with(&mut self, floor: usize, free: impl FnOnce(i32, *mut c_void)) -> usize {
        if self.scratch == 0 || !crate::runtime::prompt_release::above(self.scratch_bytes, floor) {
            return 0;
        }
        let bytes = std::mem::take(&mut self.scratch_bytes);
        let ptr = std::mem::take(&mut self.scratch) as *mut c_void;
        free(self.device, ptr);
        bytes
    }

    fn ensure_cold_stream(&mut self, group_start: u64) -> Result<()> {
        if !self.cold_stream.is_null() {
            return Ok(());
        }
        ensure!(
            cfg!(feature = "recipe-prefill"),
            "cold-expert prompt groups require the recipe-prefill build feature"
        );
        let count = cold_ring();
        let mut stream = ptr::null_mut();
        cuda(unsafe { ds_cold_stream_create(self.device, &mut stream) })?;
        let status = self.allocation(
            "cold-ring",
            count as usize * SLOT_BYTES,
            group_start,
            || unsafe { ds_cold_ring_init(stream, count) },
        );
        if let Err(error) = status {
            unsafe { ds_cold_stream_destroy(stream) };
            return Err(error);
        }
        // `WW_PROMPT_LANES=2`: shared by both lanes (untagged; see `LaneMoe`).
        self.cold_stream = stream;
        Ok(())
    }

    #[cfg(feature = "recipe-prefill")]
    fn prepare_cold_scratch(&mut self, jobs: usize, rows: usize, group_start: u64) -> Result<()> {
        let bytes = unsafe { ds_recipe_scratch_bytes(jobs as i32, rows as i32, false) };
        let stream = self.cold_stream;
        self.allocation("cold-scratch", bytes, group_start, || unsafe {
            ds_cold_scratch_prepare(stream, bytes)
        })
    }

    fn ensure_resident_scratch(&mut self, rows: usize) -> Result<()> {
        let bytes = rows * ((8 * HIDDEN + 2 * INTER) * size_of::<f32>() + HIDDEN * 2);
        self.ensure_scratch(bytes, self.clock)
    }

    /// `WW_FETCH_SPLIT=1`: allocate the split builders' slot-table view once.
    /// Called before a layer's acquires (like `ensure_resident_scratch`), so
    /// its allocation recovery can only evict slots this layer has not
    /// touched yet; afterwards it could evict a slot the first pass reads.
    fn ensure_fetch_view(&mut self) -> Result<()> {
        if !self.fetch_view.is_null() {
            return Ok(());
        }
        let device = self.device;
        let mut view = ptr::null_mut();
        self.allocation("fetch-split-view", EXPERTS * size_of::<u64>(), self.clock, || unsafe {
            ds_slot_table_alloc(device, EXPERTS as i32, &mut view)
        })?;
        self.fetch_view = view;
        Ok(())
    }

    fn evict_reservation_slot(&mut self, scratch_oom: bool) -> Result<Option<(usize, usize)>> {
        let Some(victim) = self.eviction_candidate(u64::MAX) else { return Ok(None) };
        let removed = self.remove_victim(victim);
        // Eager reservations historically stop on an eviction failure. Once
        // malloc has failed, a failed mirror update or broken LRU must reach
        // the caller before another malloc can run.
        if scratch_oom { removed.map(Some) } else { Ok(removed.ok()) }
    }

    fn evict_slot(&mut self, group_start: u64) -> Result<(usize, usize)> {
        let victim = self
            .eviction_candidate(group_start)
            .context("no evictable expert slot")?;
        self.remove_victim(victim)
    }

    fn eviction_candidate(&self, group_start: u64) -> Option<(u64, u64, Key)> {
        self.eviction_candidate_matching(group_start, |_| true)
    }

    fn can_evict_key(&self, key: Key) -> bool {
        // A full slot can still supply a peer's rank thread until the layer finishes.
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && matches!(key.0, Layer::Backbone(l) if Some(l) == self.protect_full_layer) {
            return false;
        }
        !self.pinned.contains(&key) && (self.borrowed.is_empty() || !self.borrowed.contains(&key))
    }

    /// The slot of a resident full key, without any LFU or stamp change
    /// (`WW_COLD_RESIDENT_FIRST`).
    fn peek_full(&self, key: Key) -> Option<usize> {
        debug_assert!(key.2 == SlotFormat::Full);
        self.slots.get(&key).map(|&(slot, _)| slot)
    }

    /// Run `issue` (a wide prompt group's cold and hot launches) with `keys`
    /// unevictable, then release them on every exit, an error included. Once
    /// the hot group is issued, later evictions are ordered after it like any
    /// stamped slot's (`WW_COLD_RESIDENT_FIRST`).
    fn with_borrowed<T>(&mut self, keys: Vec<Key>, issue: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.borrowed.extend(keys);
        let out = issue(self);
        self.borrowed.clear();
        out
    }

    fn eviction_candidate_matching(&self, group_start: u64, matches: impl Fn(Key) -> bool) -> Option<(u64, u64, Key)> {
        // Most entries predate this CUDA group. Skip its pinned slots even
        // when their frequency is lower than every evictable slot.
        let evictable = |&&(_, age, key): &&(u64, u64, Key)| {
            age <= group_start && matches(key) && self.can_evict_key(key)
        };
        // `lite`: with no rank shard resident (`rank_bytes == 0`, which counts
        // exactly the resident rank keys) this pass finds nothing; skip its
        // scan over the whole order (~3 ns per evictable entry per eviction).
        #[cfg(feature = "recipe-prefill")]
        let shard = (self.rank_first && self.decoding && !(self.lite && self.rank_bytes == 0))
            .then(|| {
                self.eviction_order
                    .iter()
                    .filter(evictable)
                    .find(|(_, _, key)| matches!(key.2, SlotFormat::Rank(_)))
                    .copied()
            })
            .flatten()
            .or_else(|| {
                (!self.decoding
                    && !self.decoders_active
                    && self.prompt_remaining >= self.prefill_shard_min_remaining
                    && (self.rank_bytes as f64)
                        < self.prefill_shard_share * self.resident_bytes as f64)
                    .then(|| {
                        self.eviction_order
                            .iter()
                            .filter(evictable)
                            .find(|(_, _, key)| key.2 == SlotFormat::Full)
                            .copied()
                    })
                    .flatten()
            });
        #[cfg(not(feature = "recipe-prefill"))]
        let shard = None;
        shard.or_else(|| self.eviction_order.iter().find(evictable).copied())
    }

    fn remove_victim(&mut self, victim: (u64, u64, Key)) -> Result<(usize, usize)> {
        let key = victim.2;
        let slot = self.slots.get(&key).context("missing LRU slot")?.0;
        self.mirror_slot(key, 0)?;
        self.slots.remove(&key);
        self.eviction_order.remove(&victim);
        expert_cache::evicted(self.device);
        let bytes = key.2.bytes();
        self.resident_bytes -= bytes;
        expert_cache::resident(self.device, self.resident_bytes);
        if key.2 != SlotFormat::Full {
            self.rank_bytes = self.rank_bytes.saturating_sub(bytes);
        }
        Ok((slot, bytes))
    }

    fn available_slots(
        resident_bytes: usize,
        free: usize,
        limit_bytes: usize,
        slot_bytes: usize,
    ) -> usize {
        let available = (resident_bytes + free).saturating_sub(expert_headroom());
        (available.min(limit_bytes) / slot_bytes).max(1)
    }

    fn budget_for(&self, slot_bytes: usize) -> usize {
        #[cfg(feature = "recipe-prefill")]
        if slot_bytes == RANK_SLOT_BYTES {
            return self
                .prefill_limit_bytes
                .unwrap_or(self.limit_bytes)
                .min(self.limit_bytes);
        }
        let _ = slot_bytes;
        self.limit_bytes
    }

    /// Free VRAM as `capacity()` budgets it: a driver query, or with
    /// `WW_MEMINFO_CACHE=1` inside a decode step the accounting estimate
    /// (see `meminfo`).
    fn cache_free_bytes(&mut self) -> Result<usize> {
        let query = |device| -> Result<usize> {
            let mut free = 0;
            cuda(unsafe { ds_moe_cache_bytes(device, &mut free) })?;
            Ok(free)
        };
        let Some(config) = meminfo::config() else { return query(self.device) };
        let sample = meminfo_sample;
        let Some(before) = sample(self.device) else {
            // No accounting this time: the driver answers, the anchor goes.
            meminfo::count_real(meminfo::Reason::SampleFailed);
            self.meminfo.invalidate();
            return query(self.device);
        };
        let step = crate::runtime::decode_arena::scope_step();
        match self.meminfo.decide(&config, before, step, expert_headroom() / 2) {
            meminfo::Decision::Estimate(free) => {
                meminfo::count_estimate();
                Ok(free)
            }
            meminfo::Decision::Verify(estimate) => {
                meminfo::count_real(meminfo::Reason::Verify);
                let free = query(self.device)?;
                let discrepancy = estimate - free as i64;
                meminfo::record_discrepancy(self.device, meminfo::Comparison { discrepancy, in_step: true });
                Ok(free)
            }
            meminfo::Decision::Real(reason) => {
                meminfo::count_real(reason);
                let free = query(self.device)?;
                // Anchor only if nothing allocated during the driver query
                // (e.g. another thread on this device).
                if sample(self.device) == Some(before) {
                    if let Some(c) = self.meminfo.resync(free, before, step) {
                        meminfo::record_discrepancy(self.device, c);
                    }
                } else {
                    meminfo::count_race();
                    self.meminfo.invalidate();
                }
                Ok(free)
            }
        }
    }

    /// `WW_MEMINFO_CACHE=2` with `WW_MEMINFO_CACHE_PREQUERY=1`: called in
    /// the route-wait window (the router of this layer has not finished, so
    /// the host would block anyway). If the next capacity check could not be
    /// served from the current anchor, take a real query now and anchor on
    /// it; the check in `res_acquire` then needs no driver call. Changes no
    /// residency state. Leaves `self.device` selected; callers restore.
    fn meminfo_prequery(&mut self, config: &meminfo::Config, step: u64) -> Result<()> {
        let Some(before) = meminfo_sample(self.device) else { return Ok(()) };
        if self.meminfo.servable(config, before, step, expert_headroom() / 2) {
            meminfo::count_prequery_skipped(false);
            return Ok(());
        }
        meminfo::count_real(meminfo::Reason::Prequery);
        let mut free = 0;
        cuda(unsafe { ds_moe_cache_bytes(self.device, &mut free) })?;
        if meminfo_sample(self.device) == Some(before) {
            if let Some(c) = self.meminfo.resync(free, before, Some(step)) {
                meminfo::record_discrepancy(self.device, c);
            }
        } else {
            meminfo::count_race();
            self.meminfo.invalidate();
        }
        Ok(())
    }

    /// The estimator cannot follow what just happened (reclaimed or released
    /// buffers behind fences, a pressure pass): the next check is real.
    fn meminfo_invalidate(&mut self) {
        if meminfo::config().is_some() {
            self.meminfo.invalidate();
            meminfo::count_invalidate();
        }
    }

    fn capacity(&mut self, slot_bytes: usize) -> Result<usize> {
        let t = crate::runtime::phase::start();
        let mut free = self.cache_free_bytes()?;
        crate::runtime::phase::add(crate::runtime::phase::CAP_FREE, t);
        let t = crate::runtime::phase::start();
        let before = free;
        // `WW_MOE_CACHE_ADAPTIVE` (src/moe/adaptive_cap.rs): full slots may grow
        // above the budget into VRAM free beyond headroom + reserve, measured
        // before any reclaim; while such slots are resident they are evicted
        // before pooled transients are reclaimed.
        let adaptive = (slot_bytes == SLOT_BYTES).then(adaptive_cap::settings);
        if slot_bytes == SLOT_BYTES {
            expert_cache::free_seen(self.device, free);
        }
        // Prompt rank shards do not reclaim pooled transient buffers: the cache
        // then grows into that memory, the pool re-allocates next layer, and
        // the following check frees it again (one device sync per layer).
        // Shortfalls evict a shard instead. Decode keeps the reclaim.
        // `WW_FULL_RECLAIM=0`: full (decode) slots do not reclaim pooled
        // transients either. At long context the cache sits at its headroom,
        // so each layer's check freed the pool and the next layer's attention
        // re-allocated it (~0.7 ms of cudaFree/cudaMalloc/cudaMemGetInfo per
        // layer at 6 x 400k); a shortfall now evicts a slot instead.
        #[cfg(feature = "recipe-prefill")]
        let reclaim = if slot_bytes == RANK_SLOT_BYTES { rank_reclaim() } else { full_reclaim() };
        #[cfg(not(feature = "recipe-prefill"))]
        let reclaim = true;
        let reclaim = reclaim
            && adaptive.is_none_or(|a| adaptive_cap::reclaim_allowed(a, self.resident_bytes, self.limit_bytes));
        if reclaim {
            free = reclaim_rank_headroom(self.device, self.idle_pool.as_ref(), free, slot_bytes)?;
        }
        if free != before {
            crate::runtime::phase::count(crate::runtime::phase::CAP_RECLAIMED);
            self.meminfo_invalidate();
        }
        crate::runtime::phase::add(crate::runtime::phase::CAP_RECLAIM, t);
        let t = crate::runtime::phase::start();
        // Leave room for scratch, dense projections and the CUDA context. If
        // another allocation consumes the reserve, later groups shrink again.
        let mut capacity = Self::available_slots(
            self.resident_bytes,
            free,
            self.budget_for(slot_bytes),
            slot_bytes,
        );
        if let Some(above) = adaptive.and_then(|a| {
            adaptive_cap::slots_above_budget(a, self.resident_bytes, before, expert_headroom(), self.limit_bytes, slot_bytes)
        }) {
            capacity = capacity.max(above);
        }
        while self.resident_bytes > capacity * slot_bytes && self.has_evictable() {
            let Ok((slot, _)) = self.evict_slot(u64::MAX) else {
                break;
            };
            crate::runtime::phase::count(crate::runtime::phase::SLOT_EVICTIONS);
            unsafe { ds_slot_free(self.device, slot as *mut c_void) };
        }
        crate::runtime::phase::add(crate::runtime::phase::CAP_EVICT, t);
        Ok(capacity)
    }

    fn can_reuse_capacity(&self, layer: Layer, routes: &[Route]) -> bool {
        // Even in the most expensive split (8) and with one job per row, this
        // group needs no new device allocation. External VRAM consumers cannot
        // change that. A miss or larger scratch request uses a fresh query.
        let max_rows = routes.len().min(MAX_GROUP_ROWS);
        let row_bytes = (8 * HIDDEN + 2 * INTER) * size_of::<f32>()
            + HIDDEN * size_of::<half::f16>()
            + size_of::<Job>()
            + size_of::<RoutedRow>();
        self.cached_capacity
            && self.scratch_bytes >= max_rows * row_bytes
            && routes
                .chunk_by(|a, b| a.expert == b.expert)
                .all(|group| self.slots.contains_key(&layer.full(group[0].expert)))
    }

    /// Device storage for the resident decode descriptors, grown on demand.
    /// Pooled buffers are not safe here: the expert kernels read the
    /// descriptors on this device's null stream while other streams on the
    /// same device may already be handed recycled pool memory. Growth is rare
    /// (the decode batch widens) and drains both devices before freeing.
    fn desc_storage(&mut self, bytes: usize, peer: i32) -> Result<*mut c_void> {
        if self.desc_bytes < bytes {
            if !self.desc.is_null() {
                for dev in [self.device, peer] {
                    cuda(unsafe { cudaSetDevice(dev) })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                }
                cuda(unsafe { cudaSetDevice(self.device) })?;
                unsafe { ds_free(self.device, self.desc) };
                self.desc = ptr::null_mut();
                self.desc_bytes = 0;
            }
            let mut raw: *mut f32 = ptr::null_mut();
            let device = self.device;
            self.allocation("decode-descriptors", bytes, self.clock, || unsafe {
                ds_alloc_f32(device, &mut raw, bytes.div_ceil(4))
            })?;
            self.desc = raw as *mut c_void;
            self.desc_bytes = bytes;
        }
        Ok(self.desc)
    }

    /// Whether any slot may still be evicted (the pinned hot set never is).
    /// Start copying a CPU-served cold expert into a slot on the promotion
    /// stream (evicting like a miss upload). No-op if resident or in flight.
    fn promote(&mut self, key: Key, capacity: usize, group_start: u64) -> Result<()> {
        self.promote_after(key, capacity, group_start, ptr::null_mut())
    }

    /// `promote` with the copy ordered after `before` (prefetch: an event
    /// recorded before this layer's attention) instead of all queued work.
    fn promote_after(&mut self, key: Key, capacity: usize, group_start: u64, before: *mut c_void) -> Result<()> {
        if self.slots.contains_key(&key)
            || self.promoting.len() >= promote_limit()
            || self.promoting.iter().any(|p| p.0 == key)
        {
            return Ok(());
        }
        let Some(&src) = cold_experts().get(&key) else {
            return Ok(());
        };
        let mut reuse = None;
        while self.resident_bytes + SLOT_BYTES > capacity * SLOT_BYTES && self.has_evictable() {
            let Ok((old, bytes)) = self.evict_slot(group_start) else {
                break;
            };
            crate::runtime::phase::count(crate::runtime::phase::SLOT_EVICTIONS);
            if bytes == SLOT_BYTES
                && reuse.is_none()
                && !crate::runtime::async_transients()
                && crate::runtime::lanes::current() < 0
            {
                reuse = Some(old);
            } else {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
        }
        if self.resident_bytes + SLOT_BYTES > capacity * SLOT_BYTES {
            if let Some(old) = reuse {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
            return Ok(());
        }
        let slot = if let Some(slot) = reuse {
            slot as *mut c_void
        } else {
            self.allocate_slot("promotion-slot", SLOT_BYTES, group_start)?
        };
        let pending = PendingSlot {
            device: self.device,
            ptr: slot,
        };
        let mut done = ptr::null_mut();
        cuda(unsafe {
            if before.is_null() {
                ds_promote_copy(slot, src as *const c_void, SLOT_BYTES, &mut self.promote_stream, &mut done)
            } else {
                ds_promote_copy_after(slot, src as *const c_void, SLOT_BYTES, &mut self.promote_stream, &mut done, before)
            }
        })?;
        self.resident_bytes += SLOT_BYTES;
        expert_cache::resident(self.device, self.resident_bytes);
        self.uploads += 1;
        crate::runtime::decode_arena::note_expert_fill();
        self.promoting.push((key, pending.commit(), done as usize));
        Ok(())
    }

    /// A routed expert still being copied: order this device's stream after
    /// the copy (no host wait) and insert its slot.
    fn land_wait(&mut self, key: Key) -> Result<bool> {
        let Some(i) = self.promoting.iter().position(|p| p.0 == key) else {
            return Ok(false);
        };
        let (_, _, done) = self.promoting[i];
        cuda(unsafe { ds_stream_wait_event(done as *mut c_void) })?;
        self.land(i, Self::mirror_slot)?;
        Ok(true)
    }

    /// Insert the promoted experts whose copies have landed.
    fn land_promoted(&mut self) -> Result<()> {
        if self.promoting.is_empty() {
            return Ok(());
        }
        let mut i = 0;
        while i < self.promoting.len() {
            let (_, _, done) = self.promoting[i];
            let status = unsafe { ds_promote_done(done as *mut c_void) };
            ensure!(status >= 0, "promotion copy failed ({})", -status);
            if status == 0 {
                i += 1;
                continue;
            }
            self.land(i, Self::mirror_slot)?;
        }
        Ok(())
    }

    fn land(
        &mut self,
        index: usize,
        mirror: impl FnOnce(&mut Self, Key, usize) -> Result<()>,
    ) -> Result<()> {
        let (key, slot, done) = self.promoting[index];
        self.clock += 1;
        self.publish_slot(key, slot, self.clock, mirror)?;
        self.promoting.swap_remove(index);
        unsafe { ds_event_free(done as *mut c_void) };
        Ok(())
    }

    fn publish_slot(
        &mut self,
        key: Key,
        slot: usize,
        stamp: u64,
        mirror: impl FnOnce(&mut Self, Key, usize) -> Result<()>,
    ) -> Result<()> {
        mirror(self, key, slot)?;
        self.record_access(key, None, stamp);
        self.slots.insert(key, (slot, stamp));
        Ok(())
    }

    fn has_evictable(&self) -> bool {
        self.slots.len() > self.pinned.len()
    }

    /// Mirror a full-slot insert or removal into the device slot table.
    fn mirror_slot(&mut self, key: Key, slot: usize) -> Result<()> {
        if key.2 != SlotFormat::Full || !gpu_slot_table() {
            return Ok(());
        }
        if self.slot_table.is_null() {
            let mut table = ptr::null_mut();
            if slot == 0 {
                return Ok(());
            }
            let device = self.device;
            // First publication may already have group-owned slots. Only
            // reclaim idle allocations here, without evicting any slot.
            self.allocation("slot-table", EXPERT_KEYS * size_of::<u64>(), 0, || unsafe {
                ds_slot_table_alloc(device, EXPERT_KEYS as i32, &mut table)
            })?;
            self.slot_table = table;
        }
        self.table_update(frequency_index(key) as i32, slot as u64)
    }

    fn table_update(&mut self, index: i32, value: u64) -> Result<()> {
        if self.table_batch {
            self.table_pending.push((index, value));
            return Ok(());
        }
        cuda(unsafe { ds_slot_table_set(self.slot_table, index, value) })?;
        // `WW_PROMPT_LANES=2`: the table is shared and each update runs on
        // the issuing lane's stream. A fill is published by its caller
        // (`acquire_for_group`); an eviction's clear must be published too, or
        // the other lane's later refill of the same entry is unordered with it
        // and the table can end at 0 for a resident expert (the decode
        // builders then skip its rows while the host plan counts it
        // resident). No-op outside a pair.
        if value == 0 {
            crate::runtime::lanes::publish(self.device)?;
        }
        Ok(())
    }

    /// Start queueing slot-table updates (`WW_SLOT_TABLE_BATCH=1`). Every
    /// call must be paired with `end_table_batch` before anything reads the
    /// device table (the descriptor builders, `verify_slot_table`).
    fn begin_table_batch(&mut self) {
        debug_assert!(self.table_pending.is_empty());
        self.table_batch = slot_table_batch();
    }

    /// Launch the queued updates in order (one launch per 30) on the current
    /// device's stream, the stream the single updates used; stop queueing.
    ///
    /// Unlike the immediate path (which mirrors before touching the host map,
    /// so a failed launch leaves both unchanged), the queued updates belong to
    /// host-map changes and slot frees that already happened. A table left
    /// behind could hand a descriptor builder a freed slot (the Xid 31
    /// pattern), so a failed launch is retried once and a second failure is
    /// fatal, like a failed allocator retirement.
    fn end_table_batch(&mut self) -> Result<()> {
        self.table_batch = false;
        if self.table_pending.is_empty() {
            return Ok(());
        }
        let (index, value): (Vec<i32>, Vec<u64>) = self.table_pending.drain(..).unzip();
        let n: i32 = index.len().try_into()?;
        let mut status = table_set_many(self.slot_table, &index, &value, n);
        if status != 0 {
            // Launch errors are not sticky: clear this one and retry (all
            // updates again; reapplying the ones that landed is idempotent).
            if unsafe { cudaPeekAtLastError() } == status {
                unsafe { cudaGetLastError() };
            }
            eprintln!(
                "slot table batch: launch of {n} updates on device {} failed ({status}), retrying",
                self.device
            );
            status = table_set_many(self.slot_table, &index, &value, n);
        }
        if status != 0 {
            table_divergence_fatal(&format!(
                "slot table batch: {n} updates on device {} failed twice ({status}); the device table no longer matches the expert cache",
                self.device
            ));
        }
        // `WW_PROMPT_LANES=2`: the queued updates landed on this lane's
        // stream after the fills' own publish; order the other lane's later
        // table writes after them (see `table_update`). No-op outside a pair.
        crate::runtime::lanes::publish(self.device)
    }

    /// `WW_SLOT_TABLE_VERIFY=1`: compare the device table with the host map.
    pub(crate) fn verify_slot_table(&self) -> Result<()> {
        if self.slot_table.is_null() {
            return Ok(());
        }
        let (resident, mismatched) = self.slot_table_mismatches()?;
        eprintln!(
            "slot table verify: device {} {resident} full slots, {mismatched} mismatched entries",
            self.device
        );
        Ok(())
    }

    /// (resident full slots, device table entries that differ from the host map).
    fn slot_table_mismatches(&self) -> Result<(usize, usize)> {
        let mut host = vec![0u64; EXPERT_KEYS];
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::SlotTableRead)?;
        cuda(unsafe {
            ds_slot_table_read(
                self.device,
                self.slot_table,
                EXPERT_KEYS as i32,
                host.as_mut_ptr(),
            )
        })?;
        let mut expected = vec![0u64; EXPERT_KEYS];
        for (key, (slot, _)) in &self.slots {
            if key.2 == SlotFormat::Full {
                expected[frequency_index(*key)] = *slot as u64;
            }
        }
        let mismatched = host.iter().zip(&expected).filter(|(a, b)| a != b).count();
        let resident = expected.iter().filter(|v| **v != 0).count();
        Ok((resident, mismatched))
    }

    fn touch(&mut self, key: Key, stamp: u64) -> Option<usize> {
        if self.lite && self.touch_lite_applies(key) {
            return self.touch_lite(key, stamp);
        }
        let (slot, age) = *self.slots.get(&key)?;
        self.record_access(key, Some(age), stamp);
        self.slots.insert(key, (slot, stamp));
        Some(slot)
    }

    /// `touch_lite` is exact for this key: its format siblings (the rank
    /// shards of a full key) cannot be resident, so `record_access`'s sibling
    /// pass would change nothing.
    fn touch_lite_applies(&self, key: Key) -> bool {
        key.2 == SlotFormat::Full && self.rank_bytes == 0
    }

    /// `WW_RES_ACQUIRE_LITE=1` hit path: the same state change as `touch`
    /// (`record_access` + the stamp update) with fewer lookups. One mutable
    /// slot lookup instead of a get and an insert; no sibling lookups (none
    /// can be resident, `touch_lite_applies`); and for a pinned key, once the
    /// hot-set load has taken pinned keys out of the order, no order removal
    /// (the original's removal of an absent entry is a no-op). Tested
    /// against `touch` in `touch_lite_matches_touch`.
    fn touch_lite(&mut self, key: Key, stamp: u64) -> Option<usize> {
        let (slot, age) = {
            let entry = self.slots.get_mut(&key)?;
            let previous = *entry;
            entry.1 = stamp;
            previous
        };
        let (old, new) = if let Some(frequencies) = &mut self.frequencies {
            let counter = &mut frequencies[frequency_index(key)];
            let old = *counter;
            *counter = old.saturating_add(1);
            (old, *counter)
        } else {
            (0, 0)
        };
        let pinned = self.pinned.contains(&key);
        if !(pinned && self.order_excludes_pinned) {
            self.eviction_order.remove(&(old, age, key));
        }
        if !pinned {
            self.eviction_order.insert((new, stamp, key));
        }
        Some(slot)
    }

    fn record_access(&mut self, key: Key, old_age: Option<u64>, stamp: u64) {
        let (old, new) = if let Some(frequencies) = &mut self.frequencies {
            let counter = &mut frequencies[frequency_index(key)];
            let old = *counter;
            *counter = old.saturating_add(1);
            (old, *counter)
        } else {
            (0, 0)
        };
        if let Some(age) = old_age {
            self.eviction_order.remove(&(old, age, key));
        }
        // Decode and both prefill shards share the expert's request history.
        #[cfg(feature = "recipe-prefill")]
        if old != new {
            for format in [SlotFormat::Full, SlotFormat::Rank(0), SlotFormat::Rank(1)] {
                let sibling = Key(key.0, key.1, format);
                if sibling != key && !self.pinned.contains(&sibling) {
                    if let Some(&(_, age)) = self.slots.get(&sibling) {
                        self.eviction_order.remove(&(old, age, sibling));
                        self.eviction_order.insert((new, age, sibling));
                    }
                }
            }
        }
        // Pinned slots never leave: keeping them out of the order spares every
        // eviction a scan (and a SipHash per entry) past ~5k pinned experts,
        // ~8 % of the host thread at 6 x 400k.
        if !self.pinned.contains(&key) {
            self.eviction_order.insert((new, stamp, key));
        }
    }

    fn acquire(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
    ) -> Result<usize> {
        ensure!(!crate::decode_graph::capturing(), "expert acquire inside a decode graph recording");
        self.acquire_for_group(weights, key, capacity, group_start, false)
    }

    /// One resident decode layer's residency bookkeeping on this device: its
    /// distinct routed experts (ascending) are acquired as one group, i.e. one
    /// LFU touch for every resident expert and an upload for every missing
    /// one. Both resident paths call it with the same experts (the waiting
    /// path before its builds, the no-wait path after its kernels), so counts,
    /// stamps, evictions and fills stay the same. `WW_LAZY_CAPACITY=1`
    /// (`lazy`): query free memory (and reclaim pooled transients) only when
    /// an expert must be uploaded. At 6 x 400k the per-layer query sat below
    /// the headroom every layer, freed the idle transients and the next layer
    /// re-allocated them (cudaMemGetInfo, cudaFree and cudaMalloc ~27 % of
    /// the host thread's time). Returns whether the capacity was queried.
    fn acquire_routed(
        &mut self,
        layer: Layer,
        experts: &[usize],
        lazy: bool,
        capacity: impl FnOnce(&mut Self) -> Result<usize>,
        mut acquire: impl FnMut(&mut Self, Key, usize, u64) -> Result<usize>,
    ) -> Result<bool> {
        let all_resident = lazy && experts.iter().all(|&e| self.slots.contains_key(&layer.full(e)));
        let capacity = if all_resident { usize::MAX } else { capacity(self)? };
        ensure!(
            experts.len() <= capacity,
            "resident dispatch: {} experts exceed slot capacity {capacity}",
            experts.len()
        );
        let group_start = self.clock;
        for &expert in experts {
            acquire(self, layer.full(expert), capacity, group_start)?;
        }
        Ok(!all_resident)
    }

    fn acquire_for_group(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
        stage_prompt_weights: bool,
    ) -> Result<usize> {
        // Cold experts of the static plan never reach here from a wide prompt
        // group: `group_lists` takes them from pinned host memory (the ring)
        // or, under `WW_COLD_RESIDENT_FIRST=1`, from a resident slot, instead
        // of uploading them into a slot.
        debug_assert!(
            !(key.2 == SlotFormat::Full && stage_prompt_weights && cold_prompt() && cold_experts().contains_key(&key)),
            "cold-plan expert acquired by a wide prompt group"
        );
        // A promotion of this key still in flight (`WW_RESIDENT_DISPATCH`
        // starts them from its deferred bookkeeping; any path may acquire the
        // key before a dispatched layer lands it, e.g. after the flag went off):
        // land it first. Uploading a second slot instead would leave two
        // slots for one key; the later landing then overwrites the map entry,
        // leaks the first slot and leaves a stale eviction-order entry whose
        // eviction fails ("missing LRU slot") for good.
        if key.2 == SlotFormat::Full && !self.promoting.is_empty() && self.land_wait(key)? {
            crate::runtime::lanes::publish(self.device)?;
        }
        self.clock += 1;
        let stamp = self.clock;
        self.decoding = key.2 == SlotFormat::Full;
        let full = key.2 == SlotFormat::Full;
        if let Some(slot) = self.touch(key, stamp) {
            if full {
                expert_cache::hit(self.device);
            }
            return Ok(slot);
        }
        if full {
            expert_cache::miss(self.device);
        }
        let pending = self.upload_slot(weights, key, capacity, group_start, stage_prompt_weights)?;
        self.publish_slot(key, pending.ptr as usize, stamp, Self::mirror_slot)?;
        // `WW_PROMPT_LANES=2`: the slot is shared. The other lane may find it
        // resident from now on, so its stream on this device waits for the
        // upload and the slot-table entry (no-op outside a pair).
        crate::runtime::lanes::publish(self.device)?;
        self.resident_bytes += key.2.bytes();
        expert_cache::resident(self.device, self.resident_bytes);
        if key.2 != SlotFormat::Full {
            self.rank_bytes += key.2.bytes();
        } else {
            crate::runtime::decode_arena::note_expert_fill();
        }
        self.uploads += 1;
        Ok(pending.commit())
    }

    // Preloading and routed misses upload the same validated checkpoint bytes.
    fn upload_slot(
        &mut self,
        weights: &Weights,
        key: Key,
        capacity: usize,
        group_start: u64,
        stage_prompt_weights: bool,
    ) -> Result<PendingSlot> {
        // `lite`: a full slot filled from its pinned cold copy reads no
        // checkpoint page here (unless the wide-prompt pread warms them
        // first), so neither the checkpoint lookups (12 names, ~3 us) nor
        // the host-page release afterwards (9 madvise calls, ~5-8 us) have
        // anything to do. The pinned copies were validated against the same
        // checkpoint tensors when the cold plan loaded.
        #[cfg(feature = "recipe-prefill")]
        let warms = key.2 == SlotFormat::Full && stage_prompt_weights && full_pread();
        #[cfg(not(feature = "recipe-prefill"))]
        let warms = false;
        // The pinned copy of a cold-plan expert, or of a drafter expert of the
        // plan's `draft` list (`draft_pinned`).
        let pinned = if key.2 == SlotFormat::Full && cold_upload_pinned() { pinned_copy(key) } else { None };
        let pinned_source = self.lite && !warms && pinned.is_some();
        // Check all sizes before passing mmap pointers over FFI.
        let parts = if pinned_source { [ptr::null(); 9] } else { checkpoint_parts(weights, key)? };
        let slot_bytes = key.2.bytes();
        let mut reuse = None;
        let t = crate::runtime::phase::start();
        crate::runtime::phase::count(crate::runtime::phase::UPLOAD_COUNT);
        while self.resident_bytes + slot_bytes > capacity * slot_bytes && self.has_evictable() {
            let Ok((old, bytes)) = self.evict_slot(group_start) else {
                break;
            };
            crate::runtime::phase::count(crate::runtime::phase::SLOT_EVICTIONS);
            // `WW_PROMPT_LANES=2`: inside a pair the other lane's issued
            // groups may still read the evicted slot; never refill it in
            // place (ds_slot_free fences the free against every stream).
            if bytes == slot_bytes
                && reuse.is_none()
                && !crate::runtime::async_transients()
                && crate::runtime::lanes::current() < 0
            {
                reuse = Some(old);
            } else {
                unsafe { ds_slot_free(self.device, old as *mut c_void) };
            }
        }
        crate::runtime::phase::add(crate::runtime::phase::UPLOAD_EVICT, t);
        let t = crate::runtime::phase::start();
        let slot = if let Some(slot) = reuse {
            slot as *mut c_void
        } else {
            crate::runtime::phase::count(crate::runtime::phase::SLOT_MALLOCS);
            self.allocate_slot("expert-slot", slot_bytes, group_start)?
        };
        // `WW_FETCH_EARLY=1`: only a slot refilled in place may copy after the
        // layer-start mark (no stream-ordered allocation to wait for; see
        // `ds_fetch_copy_h2d_early`).
        let refilled = reuse.is_some();
        let pending = PendingSlot {
            device: self.device,
            ptr: slot,
        };
        crate::runtime::phase::add(crate::runtime::phase::UPLOAD_MALLOC, t);
        // Wide prompt groups: pull the expert's pages into the page cache with
        // parallel preads first, so the upload does not read NVMe serially.
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && stage_prompt_weights && full_pread() {
            tp2::warm_expert(weights, &parts);
        }
        let status = match key.2 {
            #[cfg(feature = "recipe-prefill")]
            SlotFormat::Rank(rank) => unsafe {
                if tp2::build_shard(self, key, slot)? {
                    tp2::verify_shard(weights, key, slot, self.device)?;
                    0
                } else if self.stage_rank_weights && tp2::parallel_stage() {
                    tp2::warm_expert(weights, &parts);
                    tp2::staged_rank_parallel(
                        &mut self.upload_workspace,
                        slot,
                        slot_bytes,
                        &parts,
                        rank,
                    )
                } else if self.stage_rank_weights {
                    tp2::warm_expert(weights, &parts);
                    tp2::ds_recipe_staged_rank(
                        &mut self.upload_workspace,
                        slot,
                        slot_bytes,
                        parts.as_ptr(),
                        rank.into(),
                    )
                } else {
                    tp2::ds_recipe_upload_rank(slot, slot_bytes, parts.as_ptr(), rank.into())
                }
            },
            SlotFormat::Full if pinned.is_some() => unsafe {
                let src = pinned.map_or(ptr::null(), |p| p as *const c_void);
                if self.fetch_split && self.fetch_early && refilled {
                    ds_fetch_copy_h2d_early(slot, src, slot_bytes)
                } else if self.fetch_split {
                    ds_fetch_copy_h2d(slot, src, slot_bytes)
                } else {
                    ds_moe_copy_h2d_async(slot, src, slot_bytes)
                }
            },
            SlotFormat::Full if stage_prompt_weights && stage_full() => unsafe {
                let mut slab = ptr::null_mut();
                let t = crate::runtime::phase::start();
                let status = ds_moe_stage_full_begin(&mut self.full_uploads, &mut slab);
                crate::runtime::phase::add(crate::runtime::phase::STAGE_WAIT, t);
                if status != 0 {
                    status
                } else {
                    let t = crate::runtime::phase::start();
                    let (slab_addr, parts_addr) = (slab as usize, parts.map(|p| p as usize));
                    (0..8i32).into_par_iter().for_each(|piece| {
                        let parts = parts_addr.map(|p| p as *const c_void);
                        ds_moe_stage_full_fill(slab_addr as *mut u8, parts.as_ptr(), piece, 8);
                    });
                    crate::runtime::phase::add(crate::runtime::phase::STAGE_FILL, t);
                    let t = crate::runtime::phase::start();
                    let status = ds_moe_stage_full_commit(self.full_uploads, slot);
                    crate::runtime::phase::add(crate::runtime::phase::STAGE_COMMIT, t);
                    status
                }
            },
            SlotFormat::Full => unsafe {
                ds_moe_upload_parts(slot, parts.as_ptr(), self.packed_upload.into())
            },
        };
        cuda(status).with_context(|| format!("uploading expert slot on device {} ({slot_bytes} bytes)", self.device))?;
        draft_pinned::note_upload(key, pinned.is_some());
        #[cfg(feature = "recipe-prefill")]
        if key.2 == SlotFormat::Full && matches!(key.0, Layer::Backbone(_)) && !pinned_source {
            // The synchronous upload above has finished reading the pages.
            tp2::release_host_pages(weights, &parts);
        }
        Ok(pending)
    }
}

impl Drop for DeviceCache {
    fn drop(&mut self) {
        unsafe { ds_moe_graph_release(self.scratch as *mut c_void) };
        #[cfg(feature = "recipe-prefill")]
        unsafe {
            tp2::ds_recipe_free_uploads(self.device, self.upload_workspace);
            tp2::ds_shard_builder_destroy(self.shard_builder);
        }
        if !self.promote_stream.is_null() {
            unsafe { ds_promote_stream_destroy(self.device, self.promote_stream) };
        }
        for (_, slot, done) in self.promoting.drain(..) {
            unsafe {
                ds_event_free(done as *mut c_void);
                ds_slot_free(self.device, slot as *mut c_void);
            }
        }
        unsafe { ds_slot_table_free(self.device, self.slot_table) };
        unsafe { ds_slot_table_free(self.device, self.fetch_view) };
        unsafe { ds_moe_free_full_uploads(self.device, self.full_uploads) };
        unsafe { ds_cold_stream_destroy(self.cold_stream) };
        if !self.desc.is_null() {
            unsafe { ds_free(self.device, self.desc) };
        }

        #[cfg(feature = "recipe-prefill")]
        self.rank_workspace.free(self.device);
        unsafe { ds_moe_peer_free(self.peer_link) };
        unsafe { ds_moe_router_free(self.device, self.router.host, self.router.ready) };
        for &(slot, _) in self.slots.values() {
            unsafe { ds_slot_free(self.device, slot as *mut c_void) };
        }
        unsafe { ds_moe_free(self.device, self.scratch as *mut c_void) };
    }
}

fn checkpoint_parts(weights: &Weights, Key(layer, expert, _): Key) -> Result<[*const c_void; 9]> {
    let mut parts = [ptr::null(); 9];
    let base = layer.base();
    let (codebook, multiplier) = match layer {
        Layer::Backbone(_) => ("mul1", 0x83dc_d12du32),
        Layer::Draft(_) => ("mcg", 0xcbac_1fedu32),
    };
    for (p, (name, k, n)) in [
        ("w1", HIDDEN, INTER),
        ("w3", HIDDEN, INTER),
        ("w2", INTER, HIDDEN),
    ]
    .into_iter()
    .enumerate()
    {
        let key = format!("{base}.experts.{expert}.{name}");
        let mul = weights.tensor(&format!("{key}.{codebook}"))?;
        ensure!(
            mul.dtype == "I32" && mul.data == multiplier.to_le_bytes(),
            "{key}: expected {codebook} multiplier"
        );
        let expected_tiles = [k / 16, n / 16, 48];
        for (suffix, dtype, shape, slot, bytes) in [
            (
                "trellis",
                "I16",
                expected_tiles.as_slice(),
                p,
                k * n * 3 / 8,
            ),
            ("suh", "F16", [k].as_slice(), 3 + p * 2, 2 * k),
            ("svh", "F16", [n].as_slice(), 4 + p * 2, 2 * n),
        ] {
            let t = weights.tensor(&format!("{key}.{suffix}"))?;
            ensure!(
                t.shape == shape && t.dtype == dtype && t.data.len() == bytes,
                "{key}.{suffix}: unexpected layout"
            );
            parts[slot] = t.data.as_ptr().cast();
        }
    }
    Ok(parts)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Route {
    expert: usize,
    token: usize,
    rank: usize,
    weight: f32,
}

// The upper 16 bits bound each finite logit between two adjacent BF16
// values. log1p(exp(-abs(x))) is at most ln(2) and at most exp(-abs(x)).
// Deliberately loose upper bounds let most experts skip both transcendental
// operations. Candidates that can still win use the original scalar formula.
fn router_upper_scores() -> &'static [f32] {
    static TABLE: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=u16::MAX)
            .map(|prefix| {
                let start = f32::from_bits(u32::from(prefix) << 16);
                let end = f32::from_bits((u32::from(prefix) << 16) | 65535);
                if !start.is_finite() || !end.is_finite() {
                    return f32::INFINITY;
                }
                let near = start.abs().min(end.abs());
                let tail = if near >= 8.0 {
                    0.001
                } else if near >= 4.0 {
                    0.02
                } else if near >= 2.0 {
                    0.14
                } else if near >= 1.0 {
                    0.37
                } else {
                    0.70
                };
                (start.max(end).max(0.0) + tail).sqrt().next_up()
            })
            .collect()
    })
}

fn routes<const E: usize, const K: usize>(
    logits: &[f32],
    bias: &[f32],
    batch: usize,
    parallel: bool,
) -> Result<Vec<Route>> {
    // `WW_PREFILL_ROUTER_BOUNDS` (boot-only), read once: this runs per prompt layer.
    static BOUNDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prune = parallel
        && batch >= 128
        && *BOUNDS.get_or_init(|| crate::env::var_os("WW_PREFILL_ROUTER_BOUNDS").is_some_and(|v| v == "1"));
    route_rows::<E, K>(logits, bias, batch, parallel, prune)
}

fn route_rows<const E: usize, const K: usize>(
    logits: &[f32],
    bias: &[f32],
    batch: usize,
    parallel: bool,
    prune: bool,
) -> Result<Vec<Route>> {
    let bounds = prune.then(router_upper_scores);
    ensure!(
        logits.len() == batch * E && bias.len() == E,
        "router shape mismatch"
    );
    let mut output = vec![Route::default(); batch * K];
    let assign = |(token, (scores, dest)): (usize, (&[f32; E], &mut [Route; K]))| {
        let mut top = [(f32::NEG_INFINITY, 0.0, 0); K];
        for (expert, &logit) in scores.iter().enumerate() {
            if let Some(table) = bounds {
                let upper = table[(logit.to_bits() >> 16) as usize];
                if upper + bias[expert] <= top[K - 1].0 {
                    continue;
                }
            }
            let score = (logit.max(0.0) + (-logit.abs()).exp().ln_1p()).sqrt();
            let corrected = score + bias[expert];
            if corrected > top[K - 1].0 {
                let mut i = K - 1;
                while i != 0 && corrected > top[i - 1].0 {
                    top[i] = top[i - 1];
                    i -= 1;
                }
                top[i] = (corrected, score, expert);
            }
        }
        let norm = top.iter().map(|t| t.1).sum::<f32>() + 1e-20;
        for (route, (_, score, expert)) in dest.iter_mut().zip(top) {
            *route = Route {
                expert,
                token,
                rank: 0,
                weight: 1.5 * score / norm,
            };
        }
    };
    let scores = logits.as_chunks::<E>().0;
    let dest = output.as_chunks_mut::<K>().0;
    if parallel && batch >= 32 {
        scores
            .par_iter()
            .zip(dest.par_iter_mut())
            .enumerate()
            .with_min_len(8)
            .for_each(assign);
    } else {
        scores
            .iter()
            .zip(dest.iter_mut())
            .enumerate()
            .for_each(assign);
    }
    Ok(order_routes::<E>(output, batch))
}

/// `WW_GPU_ROUTER=1`: prompt chunks of 128+ rows score and select experts on
/// the GPU and read back only the compact routes (per token K experts and
/// weights) instead of every logit. Scores use CUDA libm, so weights can
/// differ from the CPU path in the last bits.
fn gpu_router() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_ROUTER").as_deref() == Ok("1"))
}

/// `WW_RESERVE_LOG=1`: log every expert-cache eviction made to reserve VRAM
/// for a transient allocation (diagnostic).
fn reserve_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RESERVE_LOG").as_deref() == Ok("1"))
}

/// `WW_FULL_PREAD=1`: before a full-slot upload in a wide prompt group, read
/// the expert's non-resident pages with parallel 2 MiB preads
/// (`tp2::warm_expert`, as the rank shards do). Measured flat on tails after
/// decode, so off by default.
#[cfg(feature = "recipe-prefill")]
fn full_pread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FULL_PREAD").as_deref() == Ok("1"))
}

/// `WW_STAGE_FULL=1`: full-slot uploads of wide prompt batches go through a
/// pinned double buffer filled by eight rayon tasks and one async DMA instead
/// of a synchronous pageable `cudaMemcpy` per expert. Measured flat (the
/// uploads are not the tail's limiter), so off by default.
fn stage_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_STAGE_FULL").as_deref() == Ok("1"))
}

/// `WW_PROMPT_THREADS` (default 1): run the two devices' full-slot prompt
/// placements (acquires and launches) on separate host threads.
fn prompt_threads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_PROMPT_THREADS").as_deref() != Ok("0"))
}

/// `WW_WIDE_STAGE` (default 1): stage wide prompt batches (>128 rows) of
/// backbone layers through the peer's compact buffers instead of direct peer
/// reads and writes (the direct path faulted on the full-slot prompt tails).
fn wide_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_WIDE_STAGE").as_deref() != Ok("0"))
}

/// `WW_FULL_TAIL_ROWS` (default 8192): prompts with fewer new tokens run
/// their expert layers on full-format slots (see `set_prompt_full_path`).
/// 0 disables the full-slot prompt path.
/// `WW_PROMPT_LANES=2`: whether a prompt with `new_tokens` tokens to ingest
/// runs its expert layers on the full-format slots (the expert-parallel path;
/// no TP2 rank threads), as `MoeCache::set_prompt_full_path` decides.
pub(crate) fn prompt_full_path(new_tokens: usize) -> bool {
    !tp2_prefill_enabled().unwrap_or(true) || new_tokens < full_tail_rows()
}

pub(crate) fn full_tail_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        crate::env::int_or("WW_FULL_TAIL_ROWS", 8192) as usize
    })
}

/// `WW_GPU_SLOT_TABLE=1`: keep a device-resident mirror of the full-slot pointers.
fn table_set_many(table: *mut c_void, index: &[i32], value: &[u64], n: i32) -> i32 {
    #[cfg(test)]
    if let Some(status) = fake_table::launch(index, value) {
        return status;
    }
    unsafe { ds_slot_table_set_many(table, index.as_ptr(), value.as_ptr(), n) }
}

/// Terminate the worker (release trace dumped). Tests panic instead.
fn table_divergence_fatal(what: &str) -> ! {
    #[cfg(test)]
    panic!("{what}");
    #[cfg(not(test))]
    {
        let what = std::ffi::CString::new(what).unwrap_or_default();
        unsafe { ds_fatal_exit(what.as_ptr()) };
        std::process::abort()
    }
}

/// Test double for `ds_slot_table_set_many`: while enabled, launches are
/// logged on this thread and the next `fail` launches return an error.
#[cfg(test)]
mod fake_table {
    use std::cell::{Cell, RefCell};
    thread_local! {
        static ON: Cell<bool> = const { Cell::new(false) };
        static FAIL: Cell<usize> = const { Cell::new(0) };
        static LOG: RefCell<Vec<Vec<(i32, u64)>>> = const { RefCell::new(Vec::new()) };
    }
    pub(super) struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ON.with(|c| c.set(false));
        }
    }
    pub(super) fn enable(fail: usize) -> Guard {
        ON.with(|c| c.set(true));
        FAIL.with(|c| c.set(fail));
        LOG.with(|l| l.borrow_mut().clear());
        Guard
    }
    pub(super) fn launch(index: &[i32], value: &[u64]) -> Option<i32> {
        if !ON.with(Cell::get) {
            return None;
        }
        if FAIL.with(|f| {
            let n = f.get();
            f.set(n.saturating_sub(1));
            n > 0
        }) {
            return Some(719);
        }
        LOG.with(|l| l.borrow_mut().push(index.iter().copied().zip(value.iter().copied()).collect()));
        Some(0)
    }
    pub(super) fn launches() -> Vec<Vec<(i32, u64)>> {
        LOG.with(|l| l.borrow().clone())
    }
}

/// `WW_SLOT_TABLE_BATCH=1`: a resident decode layer's slot-table updates
/// (evictions and uploads during `capacity()` and the acquires) are queued
/// and launched as one kernel before the descriptor build, instead of one
/// `slot_table_set` launch each. The table the builders read is identical.
fn slot_table_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_SLOT_TABLE_BATCH").as_deref() == Ok("1"))
}

/// `WW_RES_ACQUIRE_LITE=1` (C6 host path, 2026-12-06): cheaper host
/// bookkeeping inside `res_acquire`, every residency decision unchanged:
/// the rank-first eviction pass and the LFU sibling updates are skipped while
/// no rank shard is resident (they find nothing then), a hit takes one
/// mutable slot lookup and no order removal for pinned keys, and a decode
/// miss filled from its pinned cold copy skips the checkpoint-name lookups
/// and the page-cache release of pages it never read.
fn res_acquire_lite() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RES_ACQUIRE_LITE").as_deref() == Ok("1"))
}

fn gpu_slot_table() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_SLOT_TABLE").as_deref() == Ok("1"))
}

pub(crate) fn slot_table_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_SLOT_TABLE_VERIFY").as_deref() == Ok("1"))
}

/// `WW_GPU_DISPATCH=1`: decode layers route, group and build their expert
/// descriptors on the GPU; the host reads back only the compact routes (for
/// LFU and misses) instead of every logit, and does no top-k or descriptor work.
pub(crate) fn gpu_dispatch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_DISPATCH").as_deref() == Ok("1"))
}

/// `WW_GPU_DISPATCH_SYNC=1`: synchronize both devices after each stage of the
/// resident dispatch and name the stage whose work faulted (diagnostic).
fn dispatch_sync_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_DISPATCH_SYNC").as_deref() == Ok("1"))
}

fn dispatch_sync(rt: &Runtime, stage: &str) -> Result<()> {
    if !dispatch_sync_on() {
        return Ok(());
    }
    static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let result = rt.debug_sync_force(stage);
    if n < 80 {
        eprintln!(
            "dispatch-sync {}: {stage}",
            if result.is_ok() { "ok" } else { "FAULT" }
        );
    }
    result
}

/// `WW_MOE_STATS=1`: accumulate one pass's routing and upload counts and
/// print them after the last layer.
fn report_pass(
    rt: &mut Runtime,
    layer: Layer,
    batch: usize,
    routes: &[Route],
    uploads: usize,
    queries: usize,
) {
    let m = &mut rt.moe_cache.metrics;
    if matches!(layer, Layer::Backbone(0) | Layer::Draft(0)) {
        *m = Metrics::default();
    }
    m.routes += routes.len();
    m.unique += routes.chunk_by(|a, b| a.expert == b.expert).count();
    m.uploads += uploads;
    m.capacity_queries += queries;
    if matches!(layer, Layer::Backbone(39) | Layer::Draft(2)) {
        let kind = match layer {
            Layer::Backbone(_) if rt.verification => "verify",
            Layer::Backbone(_) => "target",
            Layer::Draft(_) => "draft",
        };
        let census = |device: i32| {
            rt.moe_cache.devices.get(&device).map_or((0, 0, 0), |c| {
                let full = c.slots.keys().filter(|k| k.2 == SlotFormat::Full).count();
                // Resident drafter slots: their misses compete with the target's.
                let draft = c
                    .slots
                    .keys()
                    .filter(|k| k.2 == SlotFormat::Full && matches!(k.0, Layer::Draft(_)))
                    .count();
                (full, c.slots.len() - full, draft)
            })
        };
        let (full, shards, draft) = census(rt.device);
        let (peer_full, peer_shards, peer_draft) = census(rt.peer_device());
        let m = &rt.moe_cache.metrics;
        eprintln!("moe pass={kind} rows={batch} routes={} unique_layer_experts={} expert_uploads={} expert_h2d_bytes={} capacity_queries={} full_slots={full} rank_slots={shards} peer_full_slots={peer_full} peer_rank_slots={peer_shards} draft_slots={draft} peer_draft_slots={peer_draft}",
                  m.routes, m.unique, m.uploads, m.uploads * SLOT_BYTES, m.capacity_queries);
    }
}

/// `WW_EXPERT_STATS=<path>`: per (layer, expert) routing counts, split into
/// decode and prompt rows, written as JSON every 60 s. Input for a static
/// expert placement plan (`docs/notes/static-expert-placement.md`).
mod expert_stats {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
    const LAYERS: usize = 40;
    const E: usize = super::EXPERTS;
    static COUNTS: [AtomicU32; 2 * LAYERS * E] = [const { AtomicU32::new(0) }; 2 * LAYERS * E];
    /// Drafter slot uploads (misses) per (stage, expert), every phase: the
    /// input of the cold plan's `draft` list (`tools/make_plan.py`).
    const DS: usize = super::draft_pinned::STAGES;
    const DE: usize = super::DRAFT_EXPERTS;
    static DRAFT_MISSES: [AtomicU32; DS * DE] = [const { AtomicU32::new(0) }; DS * DE];
    pub(super) fn draft_miss(stage: usize, expert: usize) {
        if path().is_some() && stage < DS && expert < DE {
            DRAFT_MISSES[stage * DE + expert].fetch_add(1, Relaxed);
        }
    }
    static LAST_DUMP: AtomicU64 = AtomicU64::new(0);
    static PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    pub(super) fn path() -> Option<&'static str> {
        PATH.get_or_init(|| {
            crate::env::var("WW_EXPERT_STATS")
                .ok()
                .filter(|p| !p.is_empty())
        })
        .as_deref()
    }
    pub(super) fn record(layer: usize, experts: impl Iterator<Item = usize>, prompt: bool) {
        let Some(path) = path() else { return };
        if layer >= LAYERS {
            return;
        }
        let base = (usize::from(prompt) * LAYERS + layer) * E;
        for e in experts {
            if e < E {
                COUNTS[base + e].fetch_add(1, Relaxed);
            }
        }
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let last = LAST_DUMP.load(Relaxed);
        if now.saturating_sub(last) >= 60
            && LAST_DUMP
                .compare_exchange(last, now, Relaxed, Relaxed)
                .is_ok()
        {
            dump(path);
        }
    }
    fn dump(path: &str) {
        let mut out = String::from("{\"layers\":40,\"experts\":384,\"decode\":[");
        for kind in 0..2 {
            if kind == 1 {
                out.push_str("],\"prompt\":[");
            }
            for l in 0..LAYERS {
                if l > 0 {
                    out.push(',');
                }
                out.push('[');
                for e in 0..E {
                    if e > 0 {
                        out.push(',');
                    }
                    out.push_str(
                        &COUNTS[(kind * LAYERS + l) * E + e]
                            .load(Relaxed)
                            .to_string(),
                    );
                }
                out.push(']');
            }
        }
        out.push_str(&format!("],\"draft_stages\":{DS},\"draft_experts\":{DE},\"draft_misses\":["));
        for stage in 0..DS {
            if stage > 0 {
                out.push(',');
            }
            let row: Vec<String> =
                (0..DE).map(|e| DRAFT_MISSES[stage * DE + e].load(Relaxed).to_string()).collect();
            out.push_str(&format!("[{}]", row.join(",")));
        }
        out.push_str("]}\n");
        let tmp = format!("{path}.tmp");
        if std::fs::write(&tmp, out).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

/// Static cold-expert plan (`docs/notes/static-expert-placement.md`): the experts
/// listed in `WW_COLD_PLAN` (JSON `{"cold": {"<layer>": [expert ids]}}`) are
/// copied once at startup into pinned, portable host memory in the full-slot
/// layout. `WW_COLD_PROMPT=1` lets wide prompt groups run them from there.
/// An optional `"draft": {"<drafter stage>": [ids]}` pins drafter experts for
/// their slot uploads only (`draft_pinned`).
static COLD: std::sync::OnceLock<HashMap<Key, usize>> = std::sync::OnceLock::new();

fn cold_experts() -> &'static HashMap<Key, usize> {
    COLD.get_or_init(HashMap::new)
}

/// The pinned host copy a full-slot upload of `key` reads: a cold-plan
/// expert, or a drafter expert of the plan's optional `draft` list. Only
/// `upload_slot` reads the draft list (`draft_pinned`).
fn pinned_copy(key: Key) -> Option<usize> {
    draft_pinned::pick(cold_experts(), draft_pinned::table(), key)
}

/// `WW_PEER_REDUCE` (default 1): on the full-slot prompt path the peer sums
/// its expert outputs per token before the collect (batch x H floats cross
/// instead of rows x H). Deterministic; the K-way sum order differs from the
/// serial finish, so outputs are not bit-identical to the unreduced path.
fn peer_reduce() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_PEER_REDUCE").as_deref() != Ok("0"))
}

/// `WW_COLD_CTAS` (default 0 = no cap): CTA cap for the cold experts' S8B
/// GEMMs on the side stream.
fn cold_ctas() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_COLD_CTAS", 0) as i32
    })
}

/// `WW_COLD_RING` (default 256): VRAM staging slots per device for cold
/// experts (256 × 13.3 MB = 3.3 GiB).
fn cold_ring() -> i32 {
    static N: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_COLD_RING", 256) as i32
    })
}

/// `WW_HOT_PIN=1`: load every expert that is not in the cold plan into its
/// device's full slots at startup and pin it there (even experts on the
/// layer owner, odd on the peer, as the expert-parallel split routes them).
pub(crate) fn load_hot_set(rt: &mut Runtime) -> Result<()> {
    // 1 = load and pin; 2 = load only (diagnostic: the LFU may evict them).
    let mode = crate::env::var("WW_HOT_PIN").ok();
    let pin = match mode.as_deref() {
        Some("1") => true,
        Some("2") => false,
        _ => {
            let plan = crate::env::var("WW_BALANCE_PLAN").unwrap_or_default();
            ensure!(
                plan.is_empty(),
                "WW_BALANCE_PLAN needs WW_HOT_PIN=1 (the replicas are loaded with the pinned hot set)"
            );
            return Ok(());
        }
    };
    // `WW_HOT_VERIFY=N`: re-upload every Nth loaded expert and compare bytes.
    let verify_stride = crate::env::int_or("WW_HOT_VERIFY", 0) as usize;
    #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_mut))]
    let (mut verified, mut mismatched) = (0usize, 0usize);
    ensure!(
        !cold_experts().is_empty(),
        "WW_HOT_PIN needs WW_COLD_PLAN"
    );
    let started = std::time::Instant::now();
    let weights = rt.weights.clone();
    let devices = rt.devices;
    let mut loaded = 0usize;
    // Boot progress: every expert outside the cold plan, loaded here or already resident.
    let hot_total = (0..40usize)
        .flat_map(|layer| (0..EXPERTS).map(move |e| Key(Layer::Backbone(layer), e, SlotFormat::Full)))
        .filter(|k| !cold_experts().contains_key(k))
        .count() as u64;
    crate::boot_progress::begin(crate::boot_progress::Step::HotSet, hot_total);
    let mut hot_done = 0u64;
    for layer in 0..40 {
        let owner = if layer < 20 { devices[0] } else { devices[1] };
        let peer = if owner == devices[0] {
            devices[1]
        } else {
            devices[0]
        };
        for expert in 0..EXPERTS {
            let key = Key(Layer::Backbone(layer), expert, SlotFormat::Full);
            if cold_experts().contains_key(&key) {
                continue;
            }
            hot_done += 1;
            crate::boot_progress::set(crate::boot_progress::Step::HotSet, hot_done);
            let device = if on_primary(expert) { owner } else { peer };
            cuda(unsafe { cudaSetDevice(device) })?;
            let cache = rt.moe_cache.device(device)?;
            if cache.slots.contains_key(&key) {
                cache.pinned.insert(key);
                continue;
            }
            #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_variables))]
            let parts = checkpoint_parts(&weights, key)?;
            #[cfg(feature = "recipe-prefill")]
            tp2::warm_expert(&weights, &parts);
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_variables))]
            let slot = cache.acquire(&weights, key, capacity, group_start)?;
            if pin {
                cache.pinned.insert(key);
            }
            #[cfg(feature = "recipe-prefill")]
            if verify_stride > 0 && loaded % verify_stride == 0 {
                let bad = tp2::verify_full(&weights, key, slot, device)?;
                verified += 1;
                if bad != 0 {
                    mismatched += 1;
                    eprintln!("hot verify: layer {layer} expert {expert} device {device}: {bad} bytes differ");
                }
            }
            // The upload above is synchronous; these pages are never read again.
            #[cfg(feature = "recipe-prefill")]
            tp2::drop_host_pages(&weights, &parts);
            loaded += 1;
        }
    }
    // `WW_BALANCE_PLAN` (docs/notes/expert-balance-2026-12-12.md): each
    // replicated hot expert also on the device the parity rule does not give
    // it, pinned like the hot set. Cold-plan experts are not replicated.
    if let Some(plan) = balance::load()? {
        let (mut replicas, mut skipped) = (0usize, 0usize);
        for layer in 0..balance::LAYERS {
            let owner = if layer < 20 { devices[0] } else { devices[1] };
            let peer = if owner == devices[0] { devices[1] } else { devices[0] };
            for expert in plan.experts(layer) {
                let key = Key(Layer::Backbone(layer), expert, SlotFormat::Full);
                if cold_experts().contains_key(&key) {
                    skipped += 1;
                    continue;
                }
                let device = if on_primary(expert) { peer } else { owner };
                cuda(unsafe { cudaSetDevice(device) })?;
                let cache = rt.moe_cache.device(device)?;
                if !cache.slots.contains_key(&key) {
                    #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_variables))]
                    let parts = checkpoint_parts(&weights, key)?;
                    let capacity = cache.capacity(SLOT_BYTES)?;
                    let group_start = cache.clock;
                    cache.acquire(&weights, key, capacity, group_start)?;
                    #[cfg(feature = "recipe-prefill")]
                    tp2::drop_host_pages(&weights, &parts);
                }
                if pin {
                    cache.pinned.insert(key);
                }
                replicas += 1;
            }
        }
        eprintln!(
            "balance plan: {replicas} hot experts replicated on their second device{} ({:.1} GiB in total); \
             {skipped} cold-plan experts of the plan skipped",
            if pin { " and pinned" } else { "" },
            (replicas * SLOT_BYTES) as f64 / (1u64 << 30) as f64
        );
    }
    // `WW_PIN_DRAFTS=1`: also pin the drafter's experts (3 stages x 128,
    // 5 GiB) on both devices; otherwise the LFU remainder holds them as before.
    // `WW_PIN_DRAFTS=owner`: pin each drafter expert only where the draft
    // layers compute it: all 384 on layer 39's device; with
    // `WW_EXPERT_PARALLEL_DRAFT=1` the owner's share there and the rest on
    // the peer (`primary_has`); both devices in full with `WW_HOMES=2`.
    // Residency only: the arithmetic is unchanged.
    // Entries: (device, Some(on_primary share) or None for every expert).
    let draft_devices: Vec<(i32, Option<bool>)> =
        match crate::env::var("WW_PIN_DRAFTS").as_deref() {
            Ok("1") => devices.iter().map(|&d| (d, None)).collect(),
            Ok("owner") if crate::runtime::Runtime::homes() == 2 => {
                devices.iter().map(|&d| (d, None)).collect()
            }
            Ok("owner") => {
                let current = rt.device;
                rt.layer(39)?;
                let owner = rt.device;
                let peer = rt.peer_device();
                rt.device = current;
                let cache = rt.moe_cache.device(owner)?;
                if cache.parallel && cache.parallel_draft {
                    vec![(owner, Some(true)), (peer, Some(false))]
                } else {
                    vec![(owner, None)]
                }
            }
            _ => Vec::new(),
        };
    for &(device, share) in &draft_devices {
        cuda(unsafe { cudaSetDevice(device) })?;
        for stage in 0..3 {
            for expert in (0..DRAFT_EXPERTS).filter(|&e| share.is_none_or(|p| on_primary(e) == p)) {
                let key = Key(Layer::Draft(stage), expert, SlotFormat::Full);
                let cache = rt.moe_cache.device(device)?;
                if cache.slots.contains_key(&key) {
                    cache.pinned.insert(key);
                    continue;
                }
                #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_variables))]
                let parts = checkpoint_parts(&weights, key)?;
                let capacity = cache.capacity(SLOT_BYTES)?;
                let group_start = cache.clock;
                cache.acquire(&weights, key, capacity, group_start)?;
                cache.pinned.insert(key);
                #[cfg(feature = "recipe-prefill")]
                tp2::drop_host_pages(&weights, &parts);
                loaded += 1;
            }
        }
    }
    cuda(unsafe { cudaSetDevice(rt.device) })?;
    let mut per_device = Vec::new();
    for &d in &devices {
        let c = rt.moe_cache.device(d)?;
        per_device.push(format!(
            "device {d}: {} pinned ({:.1} GiB)",
            c.pinned.len(),
            (c.pinned.len() * SLOT_BYTES) as f64 / (1u64 << 30) as f64
        ));
    }
    for &device in devices.iter() {
        let cache = rt.moe_cache.device(device)?;
        let pinned = std::mem::take(&mut cache.pinned);
        cache.eviction_order.retain(|(_, _, k)| !pinned.contains(k));
        cache.pinned = pinned;
        cache.order_excludes_pinned = true;
    }
    eprintln!(
        "hot set: {loaded} experts loaded{} in {:.0} s; {}",
        if pin { " and pinned" } else { " (not pinned)" },
        started.elapsed().as_secs_f64(),
        per_device.join(", ")
    );
    if verify_stride > 0 {
        eprintln!("hot verify: {verified} slots checked, {mismatched} mismatched");
    }
    Ok(())
}

/// `WW_WHOLE_GROUPS` (default 1): one S8B group per device per layer on the
/// static layout (0 restores the 256-row groups; diagnostic).
fn whole_groups() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_WHOLE_GROUPS").as_deref() != Ok("0"))
}

/// `WW_COLD_UPLOAD_PINNED` (default 1): cold-expert slot uploads copy from the
/// pinned plan copies instead of the checkpoint mapping (0 = diagnostic).
fn cold_upload_pinned() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_COLD_UPLOAD_PINNED").as_deref() != Ok("0"))
}

/// `WW_GPU_ROUTER_FULL=1`: use the GPU router on the full-slot prompt path too
/// (default off: its read-back sat on the critical path of short tails).
fn gpu_router_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_ROUTER_FULL").as_deref() == Ok("1"))
}

/// `WW_GPU_PROMPT_DESC=1`: build the prompt descriptors on the GPUs (static
/// layout, GPU router, peer reduce); the host reads back only counts and the
/// cold rows, so a layer's expert kernels launch without the route read-back
/// and the host sort/hash/upload per layer.
fn gpu_prompt_desc() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_PROMPT_DESC").as_deref() == Ok("1"))
}

/// The static layout's prompt layer with device-built descriptors. `packed`
/// holds the GPU router's (expert bits, weight) pairs on the primary.
#[allow(clippy::too_many_arguments)]
fn forward_prompt_device<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    base: &str,
    x: &Dev,
    batch: usize,
    packed: &Dev,
    x_half: Option<&Dev>,
    work: PeerWork,
    weighted: &mut Dev,
    peer_id: i32,
) -> Result<Dev> {
    let primary_id = rt.device;
    let link = work.0;
    let layer_base = frequency_index(Key(layer, 0, SlotFormat::Full));
    let div = device_div();
    let table = |rt: &mut Runtime, dev: i32| -> Result<*const c_void> {
        let t = rt.moe_cache.device(dev)?.slot_table;
        ensure!(
            !t.is_null(),
            "prompt descriptors: slot table missing on device {dev}"
        );
        Ok(unsafe { (t as *const u64).add(layer_base) } as *const c_void)
    };
    let primary_table = table(rt, primary_id)?;
    let peer_table = table(rt, peer_id)?;
    // 1. Routes to the peer (its null stream, after the primary's ready event),
    //    then both builders; the counts read-backs start right after.
    let mut peer_packed: *mut f32 = ptr::null_mut();
    rt.moe_cache.device(peer_id)?.prepare_peer(
        link,
        PeerStorage::Routes,
        ptr::null(),
        batch * K * 2,
        0,
    )?;
    cuda(unsafe { ds_moe_peer_routes(link, packed.as_ptr(), batch * K * 2, &mut peer_packed) })?;
    // Upper bounds: every route could land on one device. Rows and jobs beyond
    // the real counts are dummies (weight 0, sink row), so the hot groups are
    // launched right away and the host never waits for this layer's routing
    // before the expert kernels are queued.
    let max_rows = batch * K;
    let max_jobs = 384 + max_rows / 128;
    let sink = max_rows as i32;
    ensure!(
        weighted.len() >= (max_rows + 1) * HIDDEN,
        "device prompt path needs the sink row in `weighted`"
    );
    for dev in [primary_id, peer_id] {
        cuda(unsafe { cudaSetDevice(dev) })?;
        let cache = rt.moe_cache.device(dev)?;
        #[cfg(feature = "recipe-prefill")]
        cache.ensure_scratch(
            unsafe { ds_recipe_scratch_bytes(max_jobs as i32, max_rows as i32, false) },
            cache.clock,
        )?;
        cache.prepare_storage("prompt-descriptors", |bytes| unsafe {
            ds_prompt_desc_prepare(dev, batch as i32, bytes)
        })?;
    }
    cuda(unsafe { cudaSetDevice(primary_id) })?;
    // 2. Stage the activation to the peer (upper-bound size: rows + sink + the
    //    per-token sums) and mark the compact buffer for the transfer-stream
    //    collect.
    let half = x_half.map_or(ptr::null(), |x| x.as_ptr().cast());
    rt.moe_cache.device(peer_id)?.prepare_peer(
        link,
        PeerStorage::Staging,
        half,
        if half.is_null() { x.len() } else { x.len() * 2 },
        max_rows + 1 + batch,
    )?;
    let mut buffers = PeerBuffers {
        x: ptr::null_mut(),
        output: ptr::null_mut(),
        half: x_half.is_some(),
    };
    if let Some(xh) = x_half {
        let mut staged_x: *mut c_void = ptr::null_mut();
        cuda(unsafe {
            ds_moe_peer_stage_bytes(
                link,
                xh.as_ptr().cast(),
                x.len() * 2,
                max_rows + 1 + batch,
                &mut staged_x,
                &mut buffers.output,
            )
        })?;
        buffers.x = staged_x.cast();
    } else {
        cuda(unsafe {
            ds_moe_peer_stage(
                link,
                x.as_ptr(),
                x.len(),
                max_rows + 1 + batch,
                &mut buffers.x,
                &mut buffers.output,
            )
        })?;
    }
    // Peer-collect destination: pooled, never in the decode arena.
    let mut compact = rt.pooled_buffer(batch * HIDDEN)?;
    cuda(unsafe { ds_moe_peer_mark_compact(link) })?;
    // All potentially evicting allocation work is complete. Take the slot
    // snapshots immediately before the kernels that consume their pointers.
    let (mut pdesc, mut rdesc) = (PromptDescOut::default(), PromptDescOut::default());
    cuda(unsafe {
        ds_prompt_desc_build(
            primary_id,
            packed.as_ptr(),
            batch as i32,
            primary_table,
            0,
            div,
            0,
            max_rows as i32,
            max_jobs as i32,
            sink,
            &mut pdesc,
        )
    })?;
    cuda(unsafe {
        ds_prompt_desc_build(
            peer_id,
            peer_packed,
            batch as i32,
            peer_table,
            1,
            div,
            1,
            max_rows as i32,
            max_jobs as i32,
            sink,
            &mut rdesc,
        )
    })?;
    cuda(unsafe { cudaSetDevice(primary_id) })?;
    // 5. Hot groups from the device descriptors.
    let (px, pxh): (*const c_void, i32) = match x_half {
        Some(xh) => (xh.as_ptr().cast(), 1),
        None => (x.as_ptr().cast(), 0),
    };
    {
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_recipe_group_dev(
                &mut scratch,
                &mut cache.scratch_bytes,
                pdesc.jobs,
                max_jobs as i32,
                pdesc.rows,
                max_rows as i32,
                px,
                pxh,
                weighted.as_mut_ptr(),
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    {
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_recipe_group_dev(
                &mut scratch,
                &mut cache.scratch_bytes,
                rdesc.jobs,
                max_jobs as i32,
                rdesc.rows,
                max_rows as i32,
                buffers.x.cast_const().cast(),
                i32::from(buffers.half),
                buffers.output,
            )
        };
        cache.scratch = scratch as usize;
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
    }
    // 4. Shared expert on the primary (queued behind its hot group).
    let t = crate::runtime::phase::start();
    let mut shared_out = shared(rt, base, x, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
    // 5. Counts and cold rows: the hot kernels are already running.
    let t = crate::runtime::phase::start();
    let (mut pc, mut rc) = ([0i32; 16], [0i32; 16]);
    cuda(unsafe { ds_prompt_desc_counts(primary_id, pc.as_mut_ptr()) })?;
    cuda(unsafe { ds_prompt_desc_counts(peer_id, rc.as_mut_ptr()) })?;
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    let remote_rows = rc[5] as usize;
    // 6. Cold rows (host RAM experts) through each device's ring.
    let weights = rt.weights.clone();
    for (dev, counts, out, cx, cxh, cout) in [
        (primary_id, &pc, &pdesc, px, pxh, weighted.as_mut_ptr()),
        (
            peer_id,
            &rc,
            &rdesc,
            buffers.x.cast_const().cast::<c_void>(),
            i32::from(buffers.half),
            buffers.output,
        ),
    ] {
        let n = counts[2] as usize;
        if n == 0 {
            continue;
        }
        let mut cold = vec![ColdRow::default(); n];
        cuda(unsafe { ds_prompt_desc_cold(dev, n as i32, cold.as_mut_ptr().cast()) })?;
        let _ = out;
        cuda(unsafe { cudaSetDevice(dev) })?;
        let result = launch_cold_rows(
            rt.moe_cache.device(dev)?,
            &weights,
            layer,
            &cold,
            cx,
            cxh,
            cout,
        );
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        result?;
    }
    // 7. Peer reduce on the peer, then the collect into the primary's slots.
    if remote_rows > 0 {
        let peer_sum = unsafe { buffers.output.add((max_rows + 1) * HIDDEN) };
        cuda(unsafe {
            ds_moe_peer_reduce_dev(
                link,
                buffers.output,
                peer_sum,
                batch as i32,
                rdesc.offsets,
                rdesc.ids,
            )
        })?;
        work.finish()?;
        cuda(unsafe {
            ds_moe_peer_collect_reduced_dev(
                link,
                peer_sum,
                batch as i32,
                compact.as_mut_ptr(),
                rdesc.slot,
                rdesc.zero,
                rc[4],
                weighted.as_mut_ptr(),
            )
        })?;
    } else {
        work.finish()?;
    }
    cuda(unsafe {
        ds_moe_finish(
            weighted.as_ptr(),
            shared_out.as_mut_ptr(),
            shared_out.len(),
            K as i32,
        )
    })?;
    drop(compact);
    Ok(shared_out)
}

/// Run device-built cold rows (expert-major, token-ascending, outputs already
/// assigned) the way `run_group` runs its cold experts: pinned plan copies go
/// through the ring on the side stream; anything else is uploaded and run as
/// a small host-descriptor group.
fn launch_cold_rows(
    device: &mut DeviceCache,
    weights: &Weights,
    layer: Layer,
    cold: &[ColdRow],
    x: *const c_void,
    x_half: i32,
    out: *mut f32,
) -> Result<()> {
    let group_start = device.clock;
    let mut capacity = None;
    let mut ring: Vec<(usize, Vec<Job>, Vec<RoutedRow>)> = Vec::new();
    let (mut jobs, mut rows): (Vec<Job>, Vec<RoutedRow>) = (Vec::new(), Vec::new());
    let mut begin = 0;
    while begin < cold.len() {
        let expert = cold[begin].expert as usize;
        let count = cold[begin..].partition_point(|r| r.expert as usize == expert);
        let key = layer.full(expert);
        let pinned = cold_experts().get(&key).copied();
        let slot = match pinned {
            Some(p) => p,
            None => {
                let cap = match capacity {
                    Some(c) => c,
                    None => {
                        let c = device.capacity(SLOT_BYTES)?;
                        capacity = Some(c);
                        c
                    }
                };
                device.acquire_for_group(weights, key, cap, group_start, true)?
            }
        };
        let (jobs_out, rows_out) = if pinned.is_some() {
            ring.push((slot, Vec::new(), Vec::new()));
            let last = ring.last_mut().unwrap();
            (&mut last.1, &mut last.2)
        } else {
            (&mut jobs, &mut rows)
        };
        let first = rows_out.len();
        for start in (0..count).step_by(128) {
            jobs_out.push(Job {
                expert: slot,
                begin: (first + start) as i32,
                count: (count - start).min(128) as i32,
            });
        }
        for r in &cold[begin..begin + count] {
            rows_out.push(RoutedRow {
                expert: slot,
                token: r.token,
                output: r.output,
                weight: half::f16::from_f32(r.weight).to_f32(),
            });
        }
        begin += count;
    }
    if !ring.is_empty() {
        device.ensure_cold_stream(group_start)?;
        for batch in ring.chunks(cold_ring() as usize) {
            let pinned: Vec<*const c_void> =
                batch.iter().map(|(p, _, _)| *p as *const c_void).collect();
            let mut slots: Vec<*mut c_void> = vec![ptr::null_mut(); batch.len()];
            cuda(unsafe {
                ds_cold_stage(
                    device.cold_stream,
                    pinned.as_ptr(),
                    batch.len() as i32,
                    slots.as_mut_ptr(),
                )
            })?;
            let mut bjobs = Vec::new();
            let mut brows = Vec::new();
            for ((_, ejobs, erows), slot) in batch.iter().zip(&slots) {
                let base = brows.len() as i32;
                let slot = *slot as usize;
                bjobs.extend(ejobs.iter().map(|j| Job {
                    expert: slot,
                    begin: j.begin + base,
                    count: j.count,
                }));
                brows.extend(erows.iter().map(|r| RoutedRow { expert: slot, ..*r }));
            }
            #[cfg(feature = "recipe-prefill")]
            device.prepare_cold_scratch(bjobs.len(), brows.len(), group_start)?;
            cuda(unsafe {
                ds_recipe_group_cold(
                    device.cold_stream,
                    bjobs.as_ptr(),
                    bjobs.len() as i32,
                    brows.as_ptr(),
                    brows.len() as i32,
                    x,
                    x_half,
                    out,
                    cold_ctas(),
                    batch.len() as i32,
                )
            })?;
        }
    }
    if !jobs.is_empty() {
        #[cfg(feature = "recipe-prefill")]
        device.ensure_scratch(
            unsafe { ds_recipe_scratch_bytes(jobs.len() as i32, rows.len() as i32, false) },
            group_start,
        )?;
        // Experts outside the plan and not resident: uploaded above, run as
        // one S8B group with host descriptors on the null stream.
        let mut scratch = device.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_dev(
                &mut scratch,
                &mut device.scratch_bytes,
                jobs.as_ptr(),
                jobs.len() as i32,
                rows.as_ptr(),
                rows.len() as i32,
                x as *const f32,
                out,
                0,
                8,
                device.inline_metadata.into(),
                3,
                0,
                x_half,
            )
        };
        device.scratch = scratch as usize;
        cuda(status)?;
    }
    Ok(())
}

/// `WW_HALF_STAGE=1`: stage S8B prompt activations to the peer as half.
fn half_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_HALF_STAGE").as_deref() == Ok("1"))
}

/// `WW_PROMPT_GROUPS` (default 1): slices per device per layer on the static
/// layout (1 = one whole-layer group).
fn prompt_groups() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_PROMPT_GROUPS", 1) as usize
    })
}

/// `WW_OWNER_DIV` (default 2): the layer owner runs the experts with
/// `expert % div == 0`, the peer the rest. 2 is the even/odd split; a larger
/// divisor moves expert work to the peer, which otherwise idles while the
/// owner alone runs attention tails, router, shared expert and residuals
/// (profile: peer idle 20 % of a prompt chunk while the owner computes). The
/// pinned hot set follows the same rule, so VRAM stays balanced across the
/// two owner halves (layers 0–19 / 20–39).
fn owner_div() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_OWNER_DIV", 2) as usize
    })
}
fn on_primary(expert: usize) -> bool {
    if owner_invert() {
        expert % owner_div() != 0
    } else {
        expert % owner_div() == 0
    }
}
/// `WW_OWNER_INVERT=1`: the owner keeps the experts with `expert % div != 0`
/// (div 3 = two thirds on the owner), the peer the rest; hot pin, prompt and
/// decode partitions and the device builders all follow it.
fn owner_invert() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_OWNER_INVERT").as_deref() == Ok("1"))
}
/// The divisor passed to device code: negative encodes the inverted rule.
fn device_div() -> i32 {
    if owner_invert() {
        -(owner_div() as i32)
    } else {
        owner_div() as i32
    }
}
/// Does the primary (current) device compute this expert? The pinned hot set
/// gives the even experts to the layer's stage owner; when a session home runs
/// a layer of the other stage the roles swap (odd on the primary, even on the
/// peer). Draft layers are not pinned and keep the plain rule.
fn primary_has(rt: &Runtime, layer: Layer, expert: usize) -> bool {
    match layer {
        Layer::Backbone(l) => on_primary(expert) != rt.swapped_roles(l),
        Layer::Draft(_) => on_primary(expert),
    }
}
/// Device-side parity codes for the primary and the peer (0 = even experts,
/// 1 = odd), following `primary_has`.
fn parities(rt: &Runtime, layer: Layer) -> (i32, i32) {
    let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
    if swapped {
        (1, 0)
    } else {
        (0, 1)
    }
}

fn cold_prompt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_COLD_PROMPT").as_deref() == Ok("1"))
}

/// `WW_COLD_RESIDENT_FIRST` (docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md
/// §1.3): where a wide prompt group (`run_group`, host descriptors, >= 128
/// rows) takes a cold-plan expert from. `Off` (unset, empty or `0`, today):
/// always the pinned host copy through the cold ring. `On` (`1`): the
/// expert's full slot when this device's LFU already holds one (a peek: no
/// LFU stamp or count, so decode's eviction order is unchanged), else the
/// ring. `Probe` (`probe`): `Off`'s dispatch, plus a count of the ring reads
/// whose expert had a resident slot copy (the share `On` would serve).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ColdResidentFirst {
    Off,
    On,
    Probe,
}

pub(crate) fn parse_cold_resident_first(v: Option<&str>) -> Result<ColdResidentFirst> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(ColdResidentFirst::Off),
        Some("1") => Ok(ColdResidentFirst::On),
        Some("probe") => Ok(ColdResidentFirst::Probe),
        Some(other) => bail!("WW_COLD_RESIDENT_FIRST must be 0, 1 or probe, got {other:?}"),
    }
}

/// `WW_EXPERT_BALANCE` counters since boot: (passes placed, movable jobs,
/// moved jobs), and whether a `WW_BALANCE_PLAN` is loaded.
#[cfg(test)]
pub(crate) fn balance_counters() -> (u64, u64, u64, bool) {
    let s = balance::stats();
    (s.expert_balance_passes, s.expert_balance_movable_jobs, s.expert_balance_moved_jobs, balance::plan().is_some())
}
#[cfg(test)]
pub(crate) const BALANCE_BIAS_DEFAULT: i64 = balance::BIAS_DEFAULT;

/// `WW_MOE_CACHE_ADAPTIVE*` parsers for the runtime-flag registry (src/moe/adaptive_cap.rs).
pub(crate) fn adaptive_cap_parse_enabled(v: Option<&str>) -> bool {
    adaptive_cap::parse_enabled(v)
}
pub(crate) fn adaptive_cap_valid_max_gib(v: &str) -> bool {
    adaptive_cap::valid_max_gib(v)
}
pub(crate) fn adaptive_cap_encode_max_gib(v: Option<&str>) -> u64 {
    adaptive_cap::encode_max_gib(v)
}
pub(crate) fn adaptive_cap_valid_reserve_mib(v: &str) -> bool {
    adaptive_cap::valid_reserve_mib(v)
}
pub(crate) fn adaptive_cap_encode_reserve_mib(v: Option<&str>) -> u64 {
    adaptive_cap::encode_reserve_mib(v)
}
/// `WW_RESIDENT_DISPATCH` (src/moe/dispatch.rs) for the runtime registry and
/// the boot.
pub(crate) fn resident_dispatch_parse(v: Option<&str>) -> bool {
    dispatch::parse(v)
}
/// The value in effect (runtime-flag tests).
#[cfg(test)]
pub(crate) fn resident_dispatch_enabled() -> bool {
    dispatch::enabled()
}
/// GPU identity test: (dispatched layers, routes served from host memory,
/// promotions started, unserved routes) since boot.
#[cfg(test)]
pub(crate) fn resident_dispatch_counters() -> (u64, u64, u64, u64) {
    let s = serde_json::to_value(dispatch::stats()).unwrap_or_default();
    let n = |k: &str| s.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    (
        n("resident_dispatch_layers"),
        n("resident_dispatch_miss_routes"),
        n("resident_dispatch_promotions"),
        n("resident_dispatch_unserved_routes"),
    )
}
/// GPU identity test (forced misses): evict up to `max` unpinned full slots
/// of backbone layers on `device` in LFU order, as a miss upload's evictions
/// do (table entry cleared on the stream, memory freed behind the queued
/// work). Returns how many were evicted.
#[cfg(test)]
pub(crate) fn evict_unpinned_for_test(rt: &mut Runtime, device: i32, max: usize) -> Result<usize> {
    let current = rt.device;
    cuda(unsafe { cudaSetDevice(device) })?;
    let result = (|| -> Result<usize> {
        let cache = rt.moe_cache.device(device)?;
        let mut n = 0;
        while n < max {
            let Some(victim) = cache.eviction_candidate_matching(u64::MAX, |k| {
                k.2 == SlotFormat::Full && matches!(k.0, Layer::Backbone(_))
            }) else {
                break;
            };
            let (old, _) = cache.remove_victim(victim)?;
            unsafe { ds_slot_free(device, old as *mut c_void) };
            n += 1;
        }
        Ok(n)
    })();
    cuda(unsafe { cudaSetDevice(current) })?;
    result
}
/// GPU identity test (review): the host residency map of `device` is
/// consistent: every unpinned resident key has exactly one eviction-order
/// entry at its stamp, no entry names a key without a slot, no key is both
/// resident and in flight. A promotion landed over an existing slot breaks it.
#[cfg(test)]
pub(crate) fn residency_consistent_for_test(rt: &mut Runtime, device: i32) -> Result<()> {
    let cache = rt.moe_cache.device(device)?;
    for &(_, age, key) in &cache.eviction_order {
        let slot = cache.slots.get(&key).with_context(|| format!("device {device}: order entry {key:?} has no slot"))?;
        ensure!(slot.1 == age, "device {device}: order entry {key:?} at {age}, slot stamped {}", slot.1);
    }
    let unpinned = cache.slots.keys().filter(|k| !cache.pinned.contains(k)).count();
    ensure!(
        unpinned == cache.eviction_order.len(),
        "device {device}: {unpinned} unpinned slots, {} order entries",
        cache.eviction_order.len()
    );
    for (key, _, _) in &cache.promoting {
        ensure!(!cache.slots.contains_key(key), "device {device}: {key:?} resident and in flight");
    }
    Ok(())
}
/// Boot: the dispatch path's tables, report rings and kernels (always with a
/// cold plan; the flag is runtime-switchable).
pub(crate) fn resident_dispatch_init(rt: &mut Runtime) -> Result<()> {
    dispatch::init(rt)
}
/// The adaptive-cap settings in effect (runtime-flag tests).
#[cfg(test)]
pub(crate) fn adaptive_cap_now() -> (bool, usize, usize) {
    let s = adaptive_cap::settings();
    (s.enabled, s.max_bytes, s.reserve_bytes)
}
/// `WW_EXPERT_BALANCE_BIAS` (src/moe/balance.rs) for the runtime registry.
pub(crate) fn valid_balance_bias(v: &str) -> bool {
    balance::valid_bias(v)
}
pub(crate) fn encode_balance_bias(v: Option<&str>) -> u64 {
    balance::encode_bias(v)
}
/// The per-layer readers of the balance switches (runtime-flag tests).
#[cfg(test)]
pub(crate) fn balance_flags_now() -> (bool, i64, bool) {
    (balance::enabled(), balance::bias(), balance::timing())
}

/// `/admin/flags` validator and cell code (src/runtime_flags.rs).
pub(crate) fn valid_cold_resident_first(v: &str) -> bool {
    matches!(v, "0" | "1" | "probe")
}
pub(crate) fn encode_cold_resident_first(v: Option<&str>) -> u64 {
    match parse_cold_resident_first(v).unwrap_or(ColdResidentFirst::Off) {
        ColdResidentFirst::Off => 0,
        ColdResidentFirst::On => 1,
        ColdResidentFirst::Probe => 2,
    }
}
fn decode_cold_resident_first(code: u64) -> ColdResidentFirst {
    match code {
        1 => ColdResidentFirst::On,
        2 => ColdResidentFirst::Probe,
        _ => ColdResidentFirst::Off,
    }
}

/// Fail the boot on a bad value (`Model::open`).
pub(crate) fn validate_cold_resident_first() -> Result<()> {
    parse_cold_resident_first(crate::env::var("WW_COLD_RESIDENT_FIRST").ok().as_deref()).map(|_| ())
}

/// The value in effect: a runtime override, else the boot environment.
/// Read once per wide prompt group (one prompt layer on one device); the
/// cell changes only between engine calls, so a prompt step sees one value.
pub(crate) fn cold_resident_first() -> ColdResidentFirst {
    if let Some(code) = crate::runtime_flags::COLD_RESIDENT_FIRST.get() {
        return decode_cold_resident_first(code);
    }
    static BOOT: std::sync::OnceLock<ColdResidentFirst> = std::sync::OnceLock::new();
    *BOOT.get_or_init(|| {
        let v = crate::env::var("WW_COLD_RESIDENT_FIRST").ok();
        decode_cold_resident_first(encode_cold_resident_first(v.as_deref()))
    })
}

/// Where one expert of a wide prompt group runs from (`group_lists`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertSource {
    /// A VRAM slot (hot pinned, LFU hit or fresh upload; or, under
    /// `WW_COLD_RESIDENT_FIRST=1`, a cold-plan expert's resident slot copy):
    /// the main-stream hot group.
    Slot(usize),
    /// The pinned host copy of a cold-plan expert: the ring on the side stream.
    Ring(usize),
}

/// The descriptor lists of one wide (or narrow) prompt group, see `group_lists`.
#[derive(Debug, Default, PartialEq)]
struct GroupLists {
    jobs: Vec<Job>,
    rows: Vec<RoutedRow>,
    /// (pinned host source, jobs with begins relative to the expert's rows, rows).
    cold: Vec<(usize, Vec<Job>, Vec<RoutedRow>)>,
    /// Cold-plan experts served from a resident slot (`On`).
    cold_from_cache: usize,
    /// Cold-plan experts read from the pinned host copy (the ring).
    cold_from_host: usize,
    /// Of `cold_from_host`, those whose slot copy was resident (`Probe`).
    cold_host_resident: usize,
    /// The keys `On` took from a slot without an LFU stamp: they must not be
    /// evicted until the group's kernels are issued (`DeviceCache::borrowed`).
    borrowed: Vec<Key>,
}

/// Build one prompt group's descriptors from its expert-sorted routes.
///
/// Pass 1 acquires every non-cold expert in route order (`acquire`: LFU
/// touch, else upload); cold-plan experts (`cold_pinned`, only with
/// `split_cold`) are deferred. Deferring them changes nothing: their old
/// in-order acquire returned the pinned pointer before touching any cache
/// state. Pass 2 picks each deferred expert's source by `mode` and `peek`
/// (the slot a full key holds, no state change), after every upload and
/// eviction of the group, so a peeked slot can not be evicted by this
/// group's own uploads. Pass 3 writes the lists in route order: an expert's
/// jobs (`job_size` rows each) and rows are the same whichever list they
/// land in, only the expert pointer differs (slot vs ring slot).
#[allow(clippy::too_many_arguments)]
fn group_lists<C>(
    ctx: &mut C,
    layer: Layer,
    routes: &[Route],
    top_k: usize,
    compact_outputs: bool,
    job_size: usize,
    split_cold: bool,
    mode: ColdResidentFirst,
    cold_pinned: impl Fn(Key) -> Option<usize>,
    peek: impl Fn(&C, Key) -> Option<usize>,
    mut acquire: impl FnMut(&mut C, Key) -> Result<usize>,
) -> Result<GroupLists> {
    let mut out = GroupLists { rows: Vec::with_capacity(routes.len()), ..GroupLists::default() };
    // Pass 1: (begin, count, key, slot or deferred pinned source).
    let mut groups: Vec<(usize, usize, Key, Result<usize, usize>)> = Vec::new();
    let mut begin = 0;
    while begin < routes.len() {
        let expert = routes[begin].expert;
        let count = routes[begin..].partition_point(|r| r.expert == expert);
        let key = layer.full(expert);
        let source = match split_cold.then(|| cold_pinned(key)).flatten() {
            Some(pinned) => Err(pinned),
            None => Ok(acquire(ctx, key)?),
        };
        groups.push((begin, count, key, source));
        begin += count;
    }
    // Pass 2 + 3.
    let mut compact = 0usize;
    for (begin, count, key, source) in groups {
        let source = match source {
            Ok(slot) => ExpertSource::Slot(slot),
            Err(pinned) => {
                let resident = match mode {
                    ColdResidentFirst::Off => None,
                    ColdResidentFirst::On | ColdResidentFirst::Probe => peek(&*ctx, key),
                };
                match (mode, resident) {
                    (ColdResidentFirst::On, Some(slot)) => {
                        out.cold_from_cache += 1;
                        out.borrowed.push(key);
                        ExpertSource::Slot(slot)
                    }
                    _ => {
                        out.cold_from_host += 1;
                        out.cold_host_resident += usize::from(resident.is_some());
                        ExpertSource::Ring(pinned)
                    }
                }
            }
        };
        let (slot, jobs_out, rows_out) = match source {
            ExpertSource::Slot(slot) => (slot, &mut out.jobs, &mut out.rows),
            ExpertSource::Ring(pinned) => {
                out.cold.push((pinned, Vec::new(), Vec::new()));
                let last = out.cold.last_mut().unwrap();
                (pinned, &mut last.1, &mut last.2)
            }
        };
        let first = rows_out.len();
        for start in (0..count).step_by(job_size) {
            jobs_out.push(Job {
                expert: slot,
                begin: (first + start) as i32,
                count: (count - start).min(job_size) as i32,
            });
        }
        for route in &routes[begin..begin + count] {
            let output = if compact_outputs {
                compact
            } else {
                route.token * top_k + route.rank
            };
            compact += 1;
            rows_out.push(RoutedRow {
                expert: slot,
                token: route.token.try_into()?,
                output: output.try_into()?,
                weight: half::f16::from_f32(route.weight).to_f32(),
            });
        }
    }
    Ok(out)
}

/// Load the cold plan into pinned host memory (one allocation per layer).
pub(crate) fn load_cold_plan(weights: &Weights, path: &str) -> Result<()> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let plan: serde_json::Value = serde_json::from_str(&text).context("parsing the cold plan")?;
    let cold = plan
        .get("cold")
        .and_then(|c| c.as_object())
        .context("cold plan: missing \"cold\" object")?;
    let draft = draft_pinned::parse(&plan)?;
    let started = std::time::Instant::now();
    let planned = cold
        .values()
        .filter_map(|ids| ids.as_array())
        .flatten()
        .filter(|v| v.as_u64().is_some_and(|e| (e as usize) < EXPERTS))
        .count();
    crate::boot_progress::begin(crate::boot_progress::Step::ColdPlan, planned as u64);
    let mut table = HashMap::new();
    let mut total = 0usize;
    for (layer_text, ids) in cold {
        let layer: usize = layer_text.parse().context("cold plan: layer key")?;
        let ids: Vec<usize> = ids
            .as_array()
            .context("cold plan: expert list")?
            .iter()
            .filter_map(|v| v.as_u64().map(|v| v as usize))
            .filter(|&e| e < EXPERTS)
            .collect();
        if ids.is_empty() {
            continue;
        }
        let mut base = ptr::null_mut();
        cuda(unsafe { ds_cold_alloc(ids.len() * SLOT_BYTES, &mut base) })
            .with_context(|| format!("pinning {} cold experts of layer {layer}", ids.len()))?;
        let keys: Vec<Key> = ids
            .iter()
            .map(|&e| Key(Layer::Backbone(layer), e, SlotFormat::Full))
            .collect();
        let parts: Vec<[usize; 9]> = keys
            .iter()
            .map(|&k| checkpoint_parts(weights, k).map(|p| p.map(|q| q as usize)))
            .collect::<Result<_>>()?;
        let base_addr = base as usize;
        parts.par_iter().enumerate().for_each(|(i, p)| {
            let parts = p.map(|q| q as *const c_void);
            unsafe {
                ds_moe_stage_full_fill(
                    (base_addr + i * SLOT_BYTES) as *mut u8,
                    parts.as_ptr(),
                    0,
                    1,
                );
            }
        });
        #[cfg(feature = "recipe-prefill")]
        for p in &parts {
            tp2::drop_host_pages(weights, &p.map(|q| q as *const c_void));
        }
        for (i, &k) in keys.iter().enumerate() {
            table.insert(k, base_addr + i * SLOT_BYTES);
        }
        total += ids.len();
        crate::boot_progress::set(crate::boot_progress::Step::ColdPlan, total as u64);
    }
    eprintln!(
        "cold plan: {total} experts ({:.1} GiB) pinned in {:.0} s from {path}",
        (total * SLOT_BYTES) as f64 / (1u64 << 30) as f64,
        started.elapsed().as_secs_f64()
    );
    COLD.set(table)
        .map_err(|_| anyhow::anyhow!("cold plan loaded twice"))?;
    // Optional `draft` object: pinned copies of drafter experts for their
    // slot uploads only (absent = none).
    draft_pinned::load(weights, &draft, path)
}

/// `WW_CPU_EXPERTS=1`: decode routes whose expert has no VRAM slot but a
/// pinned cold-plan copy run on a CPU pool (the recipe's expert runtime,
/// `WW_CPU_EXPERTS_LIB`, dlopened) instead of being uploaded. Set by
/// `init_cpu_experts` once the runtime is up.
static CPU_EXPERTS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// `WW_CPU_PROMOTE`: cold-expert copies in flight per device while the CPU
/// serves them (0 = never promote; default 4).
fn promote_limit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::env::int_or("WW_CPU_PROMOTE", 4) as usize
    })
}

/// Tokens per CPU job when the CPU expert runtime is up (0 = off).
fn cpu_experts_max_t() -> usize {
    CPU_EXPERTS.get().copied().unwrap_or(0)
}

fn parse_cpus(text: &str) -> Result<Vec<i32>> {
    let mut cpus = Vec::new();
    for part in text.split(',').filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            cpus.extend(a.trim().parse::<i32>()?..=b.trim().parse::<i32>()?);
        } else {
            cpus.push(part.trim().parse()?);
        }
    }
    Ok(cpus)
}

/// One logical CPU per physical core of `allowed` (a CPU is kept when it is the lowest ALLOWED CPU among
/// its SMT siblings, so a cpuset holding only the second threads still yields every core), then every
/// sixth core is left free for the engine's own host threads. The "every sixth" rule mirrors the 9965WX
/// (24 cores in four CCDs of six, SMT siblings 24-47: the measured layout 0-4,6-10,12-16,18-22, one core
/// per CCD free); on other CPUs it is only a heuristic, set `WW_CPU_EXPERTS_CPUS` to tune.
fn derive_cpu_pool(allowed: &[i32], siblings: impl Fn(i32) -> Vec<i32>) -> Vec<i32> {
    let mut cores: Vec<i32> = allowed
        .iter()
        .copied()
        .filter(|&c| {
            let lowest = siblings(c).into_iter().filter(|s| allowed.contains(s)).min();
            lowest.unwrap_or(c) == c
        })
        .collect();
    cores.sort_unstable();
    cores.dedup();
    cores.into_iter().enumerate().filter(|(i, _)| i % 6 != 5).map(|(_, c)| c).collect()
}

/// The CPU expert pool when `WW_CPU_EXPERTS_CPUS` is unset: derived from this process's allowed CPUs
/// (`/proc/self/status`) and the SMT topology (`/sys/devices/system/cpu`), not from one host's layout.
fn host_cpu_pool() -> Result<Vec<i32>> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let allowed = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .context("no Cpus_allowed_list in /proc/self/status")?;
    let allowed = parse_cpus(allowed.trim())?;
    let siblings = |c: i32| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"))
            .ok()
            .and_then(|t| parse_cpus(t.trim()).ok())
            .unwrap_or_else(|| vec![c])
    };
    let pool = derive_cpu_pool(&allowed, siblings);
    ensure!(
        pool.len() >= 2,
        "cpu experts: could not derive a CPU pool (got {pool:?}); set WW_CPU_EXPERTS_CPUS (e.g. 0-4,6-10,12-16,18-22)"
    );
    Ok(pool)
}

/// Start the CPU expert runtime and register every backbone layer's cold
/// experts (pointers into the pinned full-slot copies).
pub(crate) fn init_cpu_experts() -> Result<()> {
    if crate::env::var("WW_CPU_EXPERTS").as_deref() != Ok("1") {
        return Ok(());
    }
    let lib = crate::env::var("WW_CPU_EXPERTS_LIB")
        .unwrap_or_else(|_| "/cpuexp/libcpuexp_rt.so".into());
    let cpus = match crate::env::var("WW_CPU_EXPERTS_CPUS") {
        Ok(list) => parse_cpus(&list)?,
        Err(_) => {
            let pool = host_cpu_pool()?;
            eprintln!("cpu experts: WW_CPU_EXPERTS_CPUS unset, derived pool {pool:?}");
            pool
        }
    };
    let max_t = crate::env::int_or("WW_CPU_EXPERTS_MAX_T", 128) as i32;
    let prec = crate::env::int_or("WW_CPU_EXPERTS_PREC", 2) as i32;
    let path = std::ffi::CString::new(lib.clone())?;
    let status =
        unsafe { ds_cpuexp_init(path.as_ptr(), cpus.as_ptr(), cpus.len() as i32, max_t, prec) };
    ensure!(status == 0, "cpu experts: init failed ({status}) from {lib}");
    let cold = cold_experts();
    const T: usize = HIDDEN * INTER * 3 / 8;
    let mut layers = 0;
    let mut experts = 0;
    for layer in 0..64 {
        let mut table = vec![ptr::null::<c_void>(); EXPERTS * 9];
        let mut any = false;
        for e in 0..EXPERTS {
            let Some(&base) = cold.get(&Key(Layer::Backbone(layer), e, SlotFormat::Full)) else {
                continue;
            };
            any = true;
            // Full-slot layout: w1, w2, w3 trellis, then w1.suh (H), w1.svh (I),
            // w2.suh (I), w2.svh (H), w3.suh (H), w3.svh (I).
            let o = [
                0,
                2 * T,
                T,
                3 * T,
                3 * T + 2 * HIDDEN,
                3 * T + 2 * HIDDEN + 2 * INTER + 2 * INTER + 2 * HIDDEN,
                3 * T + 4 * HIDDEN + 4 * INTER + 2 * HIDDEN,
                3 * T + 2 * HIDDEN + 2 * INTER,
                3 * T + 2 * HIDDEN + 4 * INTER,
            ];
            for (i, off) in o.into_iter().enumerate() {
                table[e * 9 + i] = (base + off) as *const c_void;
            }
        }
        if !any {
            continue;
        }
        let n = unsafe { ds_cpuexp_register(layer as i32, EXPERTS as i32, table.as_ptr()) };
        ensure!(n > 0, "cpu experts: registering layer {layer} failed ({n})");
        layers += 1;
        experts += n as usize;
    }
    eprintln!(
        "cpu experts: runtime up on {} cpus, prec {prec}, max T {max_t}; {experts} experts in {layers} layers",
        cpus.len()
    );
    CPU_EXPERTS
        .set(max_t as usize)
        .map_err(|_| anyhow::anyhow!("cpu experts initialised twice"))?;
    Ok(())
}

/// Log the CPU expert runtime counters (jobs, rescues, rows, experts, busy,
/// max, errors, degraded) at most every 30 s.
fn cpu_experts_report() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = START.get_or_init(std::time::Instant::now).elapsed().as_secs();
    let last = LAST.load(Relaxed);
    if now < last + 30 || LAST.compare_exchange(last, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let mut s = [0u64; 8];
    if unsafe { ds_cpuexp_stats(s.as_mut_ptr(), 8) } == 0 {
        eprintln!(
            "cpu experts: jobs {} rescues {} rows {} experts {} mean {:.0} us max {:.0} us errors {} degraded {}",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4] as f64 / s[0].max(1) as f64 / 1e3,
            s[5] as f64 / 1e3,
            s[6],
            s[7]
        );
    }
}

/// Byte layout of one device's resident decode descriptors.
struct DescLayout {
    packed: usize,
    jobs: usize,
    rows: usize,
    counts: usize,
    dest: usize,
    total: usize,
}
impl DescLayout {
    fn new(batch: usize, k: usize) -> Self {
        let align = |n: usize| n.div_ceil(16) * 16;
        let max_rows = batch * k;
        let packed = 0;
        let jobs = packed + align(batch * k * 2 * size_of::<f32>());
        let rows = jobs + align(max_rows * size_of::<Job>());
        let counts = rows + align(max_rows * size_of::<RoutedRow>());
        let dest = counts + 64;
        let total = dest + align(max_rows * size_of::<i32>());
        Self {
            packed,
            jobs,
            rows,
            counts,
            dest,
            total,
        }
    }
    fn dest_ptr(&self, base: *mut c_void) -> *mut i32 {
        unsafe { base.add(self.dest) as *mut i32 }
    }
    fn pointers(&self, base: *mut c_void) -> (*mut c_void, *mut c_void, *mut i32) {
        unsafe {
            (
                base.add(self.jobs),
                base.add(self.rows),
                base.add(self.counts) as *mut i32,
            )
        }
    }
}

/// A decode peer-collect destination: a ring slot (`WW_PEER_OUTPUT_RING`)
/// or, as before, a pooled buffer that `retired_collect` keeps until this
/// device's next MoE call.
enum CollectDest {
    Pooled(Dev),
    Ring { index: usize, dev: Dev },
}

impl CollectDest {
    fn as_mut_ptr(&mut self) -> *mut f32 {
        match self {
            Self::Pooled(dev) | Self::Ring { dev, .. } => dev.as_mut_ptr(),
        }
    }

    /// Right before the collect call. A ring slot's copy must run on the
    /// primary's legacy stream, behind the slot's earlier readers: clear any
    /// transfer-stream mark left on the link (see `ds_moe_peer_unmark_compact`).
    fn prepare(&self, link: *mut c_void) -> Result<()> {
        if let Self::Ring { .. } = self {
            let mut cleared = 0;
            cuda(unsafe { ds_moe_peer_unmark_compact(link, &mut cleared) })?;
            if cleared != 0 {
                peer_ring::stale_mark_cleared();
            }
        }
        Ok(())
    }
}

/// The destination for `rows` peer rows on `primary` (the current device).
/// Prompt layers, and every layer without `WW_PEER_OUTPUT_RING`, take the
/// pooled path exactly as before.
fn collect_dest(rt: &mut Runtime, primary: i32, rows: usize) -> Result<CollectDest> {
    let len = rows.max(1) * HIDDEN;
    let plan = match rt.moe_cache.device(primary)?.peer_ring.as_mut() {
        Some(ring) if !rt.target_prefill => ring.book.plan(len * size_of::<f32>(), peer_ring::StreamTag::Legacy),
        _ => return Ok(CollectDest::Pooled(rt.pooled_buffer(len)?)),
    };
    let peer_ring::Plan::Slot { index, grow_to, join_from } = plan else {
        peer_ring::fallback();
        return Ok(CollectDest::Pooled(rt.pooled_buffer(len)?));
    };
    let ring = rt.moe_cache.device(primary)?.peer_ring.as_mut().context("peer ring")?;
    let mut dev = ring.bufs[index].take();
    if let Some(from) = join_from {
        // The slot's last reader ran on another stream than this write: order
        // the write after it. Not reached while every collect and every
        // scatter run on the legacy stream (counted as a slot wait).
        let reader = match from {
            peer_ring::StreamTag::Legacy => ptr::null_mut(),
            peer_ring::StreamTag::Side(stream) => stream as *mut c_void,
        };
        let mut event = ring.events[index] as *mut c_void;
        let status = unsafe { ds_peer_ring_join(primary, reader, ptr::null_mut(), &mut event) };
        ring.events[index] = event as usize;
        peer_ring::slot_wait();
        if status != 0 {
            ring.bufs[index] = dev;
            return cuda(status).and_then(|_| unreachable!("nonzero CUDA status"));
        }
        ring.book.consumed(index, peer_ring::StreamTag::Legacy);
    }
    // A slot whose buffer was lost on an error path (dropped with its
    // `CollectDest`) re-grows at its recorded size.
    let regrow = grow_to.or_else(|| dev.is_none().then(|| ring.book.slot_bytes(index)));
    if let Some(bytes) = regrow {
        // The old buffer is parked in `retired_collect` like a pre-ring
        // destination: it returns to the pool at this device's next router
        // read, after every use enqueued so far.
        let old = dev.take();
        ring.book.released(index);
        peer_ring::set_bytes(primary, ring.book.bytes());
        if let Some(old) = old {
            rt.moe_cache.device(primary)?.retired_collect = Some(old);
        }
        let grown = rt.pooled_buffer(bytes / size_of::<f32>())?;
        let ring = rt.moe_cache.device(primary)?.peer_ring.as_mut().context("peer ring")?;
        ring.book.grown(index, bytes);
        peer_ring::set_bytes(primary, ring.book.bytes());
        peer_ring::grew();
        dev = Some(grown);
    }
    peer_ring::hit();
    Ok(CollectDest::Ring { index, dev: dev.context("peer ring slot")? })
}

/// After the collect call enqueued its copy and readers (all on the primary's
/// legacy stream): a ring slot goes back to its ring, a pooled destination is
/// parked in `retired_collect` as before.
fn retire_collect(rt: &mut Runtime, primary: i32, dest: CollectDest) -> Result<()> {
    let cache = rt.moe_cache.device(primary)?;
    match dest {
        CollectDest::Pooled(dev) => cache.retired_collect = Some(dev),
        CollectDest::Ring { index, dev } => {
            let ring = cache.peer_ring.as_mut().context("peer ring")?;
            ring.bufs[index] = Some(dev);
            ring.book.consumed(index, peer_ring::StreamTag::Legacy);
        }
    }
    Ok(())
}

/// A destination taken but not used: a pooled one is dropped (as before), a
/// ring slot goes back unchanged.
fn give_back_collect(rt: &mut Runtime, primary: i32, dest: CollectDest) -> Result<()> {
    if let CollectDest::Ring { index, dev } = dest {
        let ring = rt.moe_cache.device(primary)?.peer_ring.as_mut().context("peer ring")?;
        ring.bufs[index] = Some(dev);
    }
    Ok(())
}

/// The preconditions `forward_resident` checks before it stages anything
/// (its `skip` returns), for the hop-fusion decision made before the link
/// opens.
fn resident_ready(rt: &mut Runtime, peer_id: i32, parallel: bool, batch: usize) -> Result<bool> {
    let cache = rt.moe_cache.device(rt.device)?;
    if cache.slot_table.is_null() || !cache.fused || cache.cuda_graph || (parallel && !cache.staged) {
        return Ok(false);
    }
    if parallel && rt.moe_cache.device(peer_id)?.slot_table.is_null() {
        return Ok(false);
    }
    Ok(rt.verification || batch == 1)
}

/// `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): when the group is armed and
/// `forward_resident` will run its Router step for this layer, register the
/// router top-k as the tail of the coming gate projection's split sum, into
/// the packed routes that step uses (the same persistent descriptor storage,
/// sized here exactly as there, so the second sizing is a no-op). Returns the
/// tail and the packed-routes address; `None` when not armed or not ready
/// (nothing is sized then, so the unfused path is unchanged).
fn route_tail(
    rt: &mut Runtime,
    base: &str,
    batch: usize,
    peer_id: i32,
    parallel: bool,
) -> Result<Option<(crate::decode_fuse::Tail, usize)>> {
    if !crate::decode_fuse::armed(crate::decode_fuse::ENTRY)
        || crate::decode_graph::capturing()
        || !resident_ready(rt, peer_id, parallel, batch)?
    {
        return Ok(None);
    }
    let primary_id = rt.device;
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let layout = DescLayout::new(batch, TOP_K);
    rt.moe_cache.device(primary_id)?.ensure_resident_scratch(batch * TOP_K)?;
    let desc = rt.moe_cache.device(primary_id)?.desc_storage(layout.total, peer_id)?;
    let packed = unsafe { desc.add(layout.packed) as *mut f32 };
    let registered = unsafe {
        ds_moe_route_tail(primary_id, bias_dev, batch as i32, EXPERTS as i32, TOP_K as i32, packed, ptr::null_mut())
    };
    Ok(Some((crate::decode_fuse::Tail::new(registered), packed as usize)))
}

/// Decode FFN with device-built descriptors. Returns `Ok(None)` when this
/// layer must take the host path (no slot table yet, too many experts for the
/// slot capacity, or an unsupported mode).
#[allow(clippy::too_many_arguments)]
fn forward_resident<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    base: &str,
    x: &Dev,
    batch: usize,
    logits: &Dev,
    weighted: &mut Dev,
    peer_id: i32,
    parallel: bool,
    graph_entry: &mut Option<crate::decode_graph::FfnEntry>,
    fuse_staging: bool,
    direct_x: Option<bool>,
    skip_ends: &mut bool,
    // `WW_DECODE_FUSE=entry`: the packed-routes address the gate projection's
    // split sum already wrote the top-k into (`route_tail`); the Router step
    // then launches no top-k of its own.
    routes_done: Option<usize>,
) -> Result<Option<Dev>> {
    *skip_ends = false;
    let primary_id = rt.device;
    let skip = |why: &str| {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 40 {
            eprintln!(
                "resident skip: {why} (batch {batch}, verification {})",
                rt.verification
            );
        }
        Ok(None)
    };
    {
        let cache = rt.moe_cache.device(primary_id)?;
        if cache.slot_table.is_null() {
            return skip("primary slot table null");
        }
        if !cache.fused {
            return skip("not fused");
        }
        if cache.cuda_graph {
            return skip("cuda graph decode");
        }
        if parallel && !cache.staged {
            return skip("peer not staged");
        }
        if parallel && rt.moe_cache.device(peer_id)?.slot_table.is_null() {
            return skip("peer slot table null");
        }
    }
    // Decode always verifies several rows or routes fewer than 32 jobs: the
    // host rule gives 8 splits. Keep the host path for anything else.
    if !rt.verification && batch > 1 {
        return skip("plain decode batch > 1");
    }
    dispatch_sync(rt, "resident: entry")?;
    // `WW_RESIDENT_DISPATCH=1` (src/moe/dispatch.rs): decided before the
    // entry, whose router then starts no read-back. A waiting layer first
    // does the bookkeeping of the dispatched layers before it (published
    // reports only), so the LFU sees the layers in order.
    let dispatched = dispatch::decide(rt, layer, batch, parallel, peer_id, graph_entry.is_some())?;
    if !dispatched && dispatch::pending() {
        dispatch::drain(rt, false)?;
    }
    let splits = 8;
    let fused = {
        let cache = rt.moe_cache.device(primary_id)?;
        1 + i32::from(cache.packed_decode)
    };
    let layer_base = frequency_index(Key(layer, 0, SlotFormat::Full));
    let max_rows = batch * K;
    let max_jobs = max_rows;
    // 1. Router and top-k on the GPU; start the compact read-back.
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
    // Descriptors live in persistent per-device storage:
    // [packed routes][jobs][rows][counts].
    let layout = DescLayout::new(batch, K);
    rt.moe_cache
        .device(primary_id)?
        .ensure_resident_scratch(max_rows)?;
    let primary_desc = rt
        .moe_cache
        .device(primary_id)?
        .desc_storage(layout.total, peer_id)?;
    // A decode graph segment already routed (into its arena, with at least
    // `batch` rows), started the read-back and ran the shared expert.
    let entry = graph_entry.take();
    let packed = match &entry {
        Some(e) => e.packed,
        None => unsafe { primary_desc.add(layout.packed) as *mut f32 },
    };
    // The MoE entry: router + top-k (and the read-back start), the shared
    // expert, and the peer link with its route/x staging copies, in the order
    // `moe_entry_plan` gives. Default: router, shared expert, staging.
    // `WW_EARLY_STAGING=1`: router, staging, shared expert (the shared
    // expert reads x and writes only its own pooled output, so the staged
    // bytes are the same), with the copies on the link's own peer stream
    // (`ds_moe_peer_stage_decode`) so neither legacy stream waits for them.
    // docs/notes/early-staging-2026-12-06.md.
    let staging = early_staging()?;
    // `WW_HOP_FUSION=staging` (R4-9 stage 1, decided by the caller before the
    // outer link opened): the staging is one fused hop issued right after the
    // top-k (N1's order, whatever `WW_EARLY_STAGING` says), and no `ready`
    // pair is recorded. The decode graph is refused with fusion, so there is
    // no graph entry here.
    ensure!(
        !(fuse_staging && entry.is_some()),
        "hop fusion: fused staging with a decode-graph entry"
    );
    let mut shared_out = entry
        .as_ref()
        .map(|e| rt.borrow_dev(primary_id, e.shared, batch * HIDDEN));
    let mut peer_work = None;
    let mut peer_desc = None;
    // Joins the hop side stream (the push read `x`) into the primary's legacy
    // stream when this function returns, on every path.
    let mut _side_join: Option<crate::hop::SideJoin> = None;
    // `WW_HOP_FUSION_STAGING=direct` (§10.13; `direct_x` is `Some` only in
    // that mode, for a fused staging): the top-k kernel also stores the
    // packed routes into the peer's staging landing, and when `direct_x` is
    // `Some(true)` the FFN-input kernel already stored `x` there (matching
    // record, taken by `forward`). The signal then replaces the push and no
    // side stream is used. A null landing (cannot happen after `plan` fused;
    // checked anyway) keeps today's push of both.
    let routes_remote = match direct_x {
        Some(_) if fuse_staging && parallel => crate::hop::staging_routes_target(peer_id, batch),
        _ => ptr::null_mut(),
    };
    let staging_direct = !routes_remote.is_null();
    let x_direct = staging_direct && direct_x == Some(true);
    let plan_staging = if fuse_staging { EarlyStaging::Stream } else { staging };
    // `WW_FETCH_EARLY=1` (with the fetch split): mark each device's legacy
    // stream at the layer start, before the router, shared expert and
    // staging are enqueued. A miss refilled in place then copies after the
    // mark instead of behind this layer's entry work (`ds_fetch_copy_h2d_early`),
    // and both devices acquire before either builds (below). Read once per
    // layer; the flag only changes between scheduler steps.
    // A dispatched layer acquires nothing, so it marks nothing (the mark would
    // only cost an event record and count the layer in `fetch_early_layers`).
    let early_marked = !dispatched && fetch_split() && !prefetch() && fetch_early() && fetch_early_allowed();
    if early_marked {
        cuda(unsafe { ds_fetch_mark(primary_id) })?;
        if parallel {
            cuda(unsafe { ds_fetch_mark(peer_id) })?;
        }
        FETCH_EARLY_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    for &step in moe_entry_plan(plan_staging, entry.is_some()) {
        match step {
            EntryStep::Router => {
                // `routes_done`: written by the fused split sum into this
                // very `packed` (same layout and storage; any other address
                // recomputes, which gives the same values).
                if routes_done != Some(packed as usize) || !routes_remote.is_null() {
                    cuda(unsafe {
                        ds_moe_route_topk_to(
                            logits.as_ptr(),
                            bias_dev,
                            batch as i32,
                            E as i32,
                            K as i32,
                            packed,
                            routes_remote,
                        )
                    })?;
                }
                dispatch_sync(rt, "resident: router top-k")?;
                // `packed` is persistent descriptor storage (not an arena
                // slice); the next writer of it, the next layer's top-k, is
                // enqueued after this layer's host wait.
                let decode = !rt.target_prefill;
                if !dispatched {
                    rt.moe_cache
                        .device(primary_id)?
                        .router
                        .start_ptr(packed, batch * K * 2, decode)?;
                }
            }
            EntryStep::Shared => {
                let t = crate::runtime::phase::start();
                shared_out = Some(shared(rt, base, x, batch)?);
                crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
                dispatch_sync(rt, "resident: shared expert")?;
            }
            // 2''. Direct staging (R4-9 §10.13): the routes (and, with a
            //      matching record, `x`) are already in the peer's landing,
            //      stored by their producers on the primary's legacy stream;
            //      a signal there publishes (or the x push alone, on the side
            //      stream), then the peer's poller.
            EntryStep::Staging if parallel && fuse_staging && staging_direct => {
                let work = PeerWork::open(rt.moe_cache.device(primary_id)?, peer_id)?;
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    work.0,
                    PeerStorage::Staging,
                    ptr::null(),
                    x.len(),
                    max_rows,
                )?;
                let mut peer_packed = ptr::null_mut();
                let mut buffers = PeerBuffers {
                    x: ptr::null_mut(),
                    output: ptr::null_mut(),
                    half: false,
                };
                let status = unsafe {
                    ds_moe_peer_stage_direct(
                        work.0,
                        batch * K * 2,
                        x.as_ptr(),
                        x.len(),
                        max_rows,
                        i32::from(x_direct),
                        &mut peer_packed,
                        &mut buffers.x,
                        &mut buffers.output,
                    )
                };
                // Only the x push uses the side stream (it read `x`); a direct
                // layer has nothing to join.
                if !x_direct {
                    _side_join = Some(crate::hop::SideJoin(primary_id));
                }
                if status != 0 {
                    crate::hop::disable("direct staging failed");
                }
                cuda(status)?;
                crate::hop::fused(crate::hop::Channel::Staging);
                crate::hop::staging_direct_done(x_direct);
                cuda(unsafe { cudaSetDevice(peer_id) })?;
                rt.moe_cache
                    .device(peer_id)?
                    .ensure_resident_scratch(max_rows)?;
                let desc = rt
                    .moe_cache
                    .device(peer_id)?
                    .desc_storage(layout.total, primary_id);
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                let desc = desc?;
                let (jobs, rows, counts) = layout.pointers(desc);
                let dest = layout.dest_ptr(desc);
                peer_work = Some(work);
                peer_desc = Some((peer_packed, buffers, jobs, rows, counts, dest));
                dispatch_sync(rt, "resident: peer routes and staging (direct)")?;
            }
            // 2'. Fused staging (R4-9 stage 1): push on the primary's hop side
            //     stream, poller on the peer's legacy stream; no copy, no event.
            EntryStep::Staging if parallel && fuse_staging => {
                let work = PeerWork::open(rt.moe_cache.device(primary_id)?, peer_id)?;
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    work.0,
                    PeerStorage::Staging,
                    ptr::null(),
                    x.len(),
                    max_rows,
                )?;
                let mut peer_packed = ptr::null_mut();
                let mut buffers = PeerBuffers {
                    x: ptr::null_mut(),
                    output: ptr::null_mut(),
                    half: false,
                };
                let status = unsafe {
                    ds_moe_peer_stage_fused(
                        work.0,
                        packed,
                        batch * K * 2,
                        x.as_ptr(),
                        x.len(),
                        max_rows,
                        &mut peer_packed,
                        &mut buffers.x,
                        &mut buffers.output,
                    )
                };
                // Before the status check: a push may be in flight on the side stream.
                _side_join = Some(crate::hop::SideJoin(primary_id));
                if status != 0 {
                    crate::hop::disable("fused staging failed");
                }
                cuda(status)?;
                crate::hop::fused(crate::hop::Channel::Staging);
                cuda(unsafe { cudaSetDevice(peer_id) })?;
                rt.moe_cache
                    .device(peer_id)?
                    .ensure_resident_scratch(max_rows)?;
                let desc = rt
                    .moe_cache
                    .device(peer_id)?
                    .desc_storage(layout.total, primary_id);
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                let desc = desc?;
                let (jobs, rows, counts) = layout.pointers(desc);
                let dest = layout.dest_ptr(desc);
                peer_work = Some(work);
                peer_desc = Some((peer_packed, buffers, jobs, rows, counts, dest));
                dispatch_sync(rt, "resident: peer routes and staging copies")?;
            }
            // 2. Peer link: ready after the router kernels; the peer copies the
            //    routes and the activation, then builds its descriptors.
            EntryStep::Staging if parallel => {
                let work = PeerWork::begin(rt.moe_cache.device(primary_id)?, peer_id)?;
                let mut peer_packed = ptr::null_mut();
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    work.0,
                    PeerStorage::Routes,
                    ptr::null(),
                    batch * K * 2,
                    0,
                )?;
                if staging != EarlyStaging::Stream {
                    cuda(unsafe {
                        ds_moe_peer_routes(work.0, packed, batch * K * 2, &mut peer_packed)
                    })?;
                }
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    work.0,
                    PeerStorage::Staging,
                    ptr::null(),
                    x.len(),
                    max_rows,
                )?;
                let mut buffers = PeerBuffers {
                    x: ptr::null_mut(),
                    output: ptr::null_mut(),
                    half: false,
                };
                if staging == EarlyStaging::Stream {
                    cuda(unsafe {
                        ds_moe_peer_stage_decode(
                            work.0,
                            packed,
                            batch * K * 2,
                            x.as_ptr(),
                            x.len(),
                            max_rows,
                            &mut peer_packed,
                            &mut buffers.x,
                            &mut buffers.output,
                        )
                    })?;
                } else {
                    cuda(unsafe {
                        ds_moe_peer_stage(
                            work.0,
                            x.as_ptr(),
                            x.len(),
                            max_rows,
                            &mut buffers.x,
                            &mut buffers.output,
                        )
                    })?;
                }
                cuda(unsafe { cudaSetDevice(peer_id) })?;
                rt.moe_cache
                    .device(peer_id)?
                    .ensure_resident_scratch(max_rows)?;
                let desc = rt
                    .moe_cache
                    .device(peer_id)?
                    .desc_storage(layout.total, primary_id);
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                let desc = desc?;
                let (jobs, rows, counts) = layout.pointers(desc);
                let dest = layout.dest_ptr(desc);
                peer_work = Some(work);
                peer_desc = Some((peer_packed, buffers, jobs, rows, counts, dest));
                dispatch_sync(rt, "resident: peer routes and staging copies")?;
            }
            EntryStep::Staging => {}
        }
    }
    let mut shared_out = shared_out.context("shared expert output")?;
    let (jobs, rows, counts) = layout.pointers(primary_desc);
    let primary_dest = layout.dest_ptr(primary_desc);
    let build = |rt: &mut Runtime,
                 device: i32,
                 packed_ptr: *const f32,
                 parity: i32,
                 staged: bool,
                 jobs: *mut c_void,
                 rows: *mut c_void,
                 counts: *mut i32,
                 skip_missing: i32,
                 dest: *mut i32|
     -> Result<()> {
        let table = rt.moe_cache.device(device)?.slot_table as *const u64;
        cuda(unsafe { cudaSetDevice(device) })?;
        let status = unsafe {
            ds_moe_build_decode(
                packed_ptr,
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
                skip_missing,
                dest,
            )
        };
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)
    };
    // `WW_RESIDENT_DISPATCH=1`: no host wait at all (src/moe/dispatch.rs).
    // Its collect reads the peer's rows in place; a fused collect is not
    // planned (counted as a fallback, as on the no-wait path).
    if dispatched {
        if fuse_staging && crate::hop::channel_enabled(crate::hop::Channel::Collect) {
            crate::hop::fallback_other(crate::hop::Channel::Collect);
        }
        return dispatch::layer::<E, K>(
            rt,
            layer,
            x,
            batch,
            packed,
            peer_work,
            peer_desc,
            (jobs, rows, counts),
            (max_jobs, max_rows, splits, fused),
            weighted,
            shared_out,
            peer_id,
            parallel,
        );
    }
    // `WW_RESIDENT_NOWAIT=1`: build both devices' descriptors on the GPUs,
    // launch the expert kernels, and only then look at the counts (mirrored
    // right after the builders): with the pinned hot set a layer rarely has a
    // missing expert, so the host no longer drains the GPU for the route
    // read-back and the acquire loop every layer. Misses are fixed up after
    // the kernels: the builder left those routes out, the host uploads the
    // experts and runs the few rows, then the collect and finish run. The
    // host still reads every layer's routes after the launch and acquires
    // every routed expert like step 3 below (LFU touches), so residency
    // evolves as on the waiting path.
    if (resident_nowait() || sync_free_layer(layer, batch))
        && !gpu_dispatch_verify()
        && expert_stats::path().is_none()
        && !rt.moe_cache.device(primary_id)?.metrics
    {
        RESIDENT_NOWAIT_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // R4-9 stage 2: the no-wait layer's collect is not audited with
        // fusion; it keeps its event path (counted per fused-staging layer).
        if fuse_staging && crate::hop::channel_enabled(crate::hop::Channel::Collect) {
            crate::hop::fallback_other(crate::hop::Channel::Collect);
        }
        return resident_nowait_layer::<E, K>(
            rt,
            layer,
            x,
            batch,
            packed,
            peer_work,
            peer_desc,
            (jobs, rows, counts, primary_dest),
            (max_jobs, max_rows, splits, fused),
            weighted,
            shared_out,
            peer_id,
            parallel,
            &build,
        );
    }
    RESIDENT_WAIT_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // `WW_FETCH_SPLIT=1`: the split builders' views are allocated before any
    // acquire of this layer (`ensure_fetch_view`).
    let split_on = fetch_split() && !prefetch();
    if split_on {
        for device in [primary_id, peer_id] {
            if device == primary_id || peer_desc.is_some() {
                cuda(unsafe { cudaSetDevice(device) })?;
                let ensured = rt.moe_cache.device(device)?.ensure_fetch_view();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                ensured?;
            }
        }
    }
    let (primary_code, peer_code) = parities(rt, layer);
    let primary_parity = if parallel { primary_code } else { -1 };
    // 3. Host side: compact routes for LFU touches and misses; the builds
    //    follow the acquires so no descriptor can hold an evicted slot.
    let t = crate::runtime::phase::start();
    let wait_range = crate::runtime::phase::range(c"res_wait");
    {
        let ready = rt.moe_cache.device(primary_id)?.router.ready;
        let devices = [primary_id, peer_id];
        meminfo_route_wait_prequery(rt, ready, &devices[..if parallel { 2 } else { 1 }], primary_id)?;
    }
    let packed_host = rt
        .moe_cache
        .device(primary_id)?
        .router
        .scores(batch * K * 2)?
        .to_vec();
    drop(wait_range);
    if let (Some(_), Layer::Backbone(index)) = (&entry, layer) {
        if crate::decode_graph::verify() {
            // Synchronous copy on the legacy stream, behind the replay.
            let view = rt.borrow_dev(primary_id, packed, batch * K * 2);
            let synchronous = rt.to_host(&view)?;
            crate::decode_graph::verify_routes(index, &packed_host, &synchronous);
        }
    }
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    let acquire_range = crate::runtime::phase::range(c"res_acquire");
    let t = crate::runtime::phase::start();
    let routes = routes_from_gpu::<E, K>(&packed_host, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
    if let Layer::Backbone(index) = layer {
        expert_stats::record(index, routes.iter().map(|r| r.expert), false);
    }
    drop(rt.moe_cache.device(primary_id)?.retired_collect.take());
    let report = rt.moe_cache.device(primary_id)?.metrics;
    let uploads_before =
        rt.moe_cache.device(primary_id)?.uploads + rt.moe_cache.device(peer_id)?.uploads;
    let mut queries = 0;
    if prefetch() {
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        for r in &routes {
            let device = if !parallel || (on_primary(r.expert) != swapped) { primary_id } else { peer_id };
            let key = layer.full(r.expert);
            if rt.moe_cache.device(device)?.promoting.iter().any(|p| p.0 == key) {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_wait(key);
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
        for device in [primary_id, peer_id] {
            if parallel || device == primary_id {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_promoted();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
    }
    if lookahead_probe() {
        if let Layer::Backbone(index) = layer {
            let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
            let mut missing = Vec::new();
            for r in &routes {
                let device = if !parallel || (on_primary(r.expert) != swapped) { primary_id } else { peer_id };
                if !rt.moe_cache.device(device)?.slots.contains_key(&layer.full(r.expert)) {
                    missing.push(r.expert);
                }
            }
            missing.sort_unstable();
            missing.dedup();
            lookahead_report(index, &routes, &missing);
        }
    }
    // `WW_CPU_EXPERTS`: routes whose expert has no slot on its device but a
    // pinned cold copy go to the CPU pool; the builders skip them (no slot).
    let cpu_slot = match layer {
        Layer::Backbone(index) if batch <= cpu_experts_max_t() => Some(index),
        _ => None,
    };
    let mut cpu_routes: Vec<&Route> = Vec::new();
    if cpu_slot.is_some() {
        // Recovery may evict slots. Prepare the publisher before taking
        // the residency snapshot that partitions CPU and GPU routes.
        let cache = rt.moe_cache.device(primary_id)?;
        cache.allocation("host-cpu-arrival", size_of::<u32>(), cache.clock, || unsafe {
            ds_cpuexp_prepare_host(primary_id)
        })?;
        for device in [primary_id, peer_id] {
            if parallel || device == primary_id {
                cuda(unsafe { cudaSetDevice(device) })?;
                let landed = rt.moe_cache.device(device)?.land_promoted();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                landed?;
            }
        }
        let cold = cold_experts();
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        for r in &routes {
            let device = if !parallel || (on_primary(r.expert) != swapped) {
                primary_id
            } else {
                peer_id
            };
            let key = layer.full(r.expert);
            if !rt.moe_cache.device(device)?.slots.contains_key(&key) && cold.contains_key(&key) {
                cpu_routes.push(r);
            }
        }
    }
    let published = if let (Some(slot), false) = (cpu_slot, cpu_routes.is_empty()) {
        let mut ordered = cpu_routes.clone();
        ordered.sort_by_key(|r| (r.expert, r.token));
        let mut jobs = Vec::new();
        let mut tok = Vec::with_capacity(ordered.len());
        let mut w = Vec::with_capacity(ordered.len());
        for (i, r) in ordered.iter().enumerate() {
            if i == 0 || ordered[i - 1].expert != r.expert {
                jobs.extend([r.expert as i32, i as i32, 0]);
            }
            let n = jobs.len();
            jobs[n - 1] += 1;
            tok.push(r.token as i32);
            w.push(half::f16::from_f32(r.weight).to_f32());
        }
        cuda(unsafe {
            ds_cpuexp_submit(
                slot as i32,
                batch as i32,
                jobs.as_ptr(),
                (jobs.len() / 3) as i32,
                tok.as_ptr(),
                w.as_ptr(),
                tok.len() as i32,
                x.as_ptr(),
                primary_id,
            )
        })?;
        let job = published_cpu_job(primary_id, slot as i32);
        cpu_experts_report();
        Some(job)
    } else {
        None
    };
    // Promotions run after this layer's kernels are queued and may only evict
    // slots this layer did not touch (stamps up to these clocks).
    let promote_starts = (
        rt.moe_cache.device(primary_id)?.clock,
        if parallel { rt.moe_cache.device(peer_id)?.clock } else { 0 },
    );
    // `WW_EXPERT_BALANCE=1` with a `WW_BALANCE_PLAN`: the replicated experts
    // of this pass go to the device with fewer jobs; both builders take the
    // sides from the armed mask until `_side_masks` drops (after the late
    // passes' builds). docs/notes/expert-balance-2026-12-12.md.
    let balanced = if parallel && peer_desc.is_some() && cpu_routes.is_empty() {
        balance_pass(rt, layer, &routes, primary_id, peer_id)?
    } else {
        None
    };
    let (local, remote): (Vec<&Route>, Vec<&Route>) = routes
        .iter()
        .filter(|r| !cpu_routes.iter().any(|c| std::ptr::eq(*c, *r)))
        .partition(|r| {
            !parallel
                || match &balanced {
                    Some((pass, _)) => balance::bit(&pass.primary, r.expert),
                    None => primary_has(rt, layer, r.expert),
                }
        });
    let _side_masks = match &balanced {
        Some((pass, items)) => {
            let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
            let bits = balance::side_mask(pass, items, swapped, on_primary);
            Some(SideMaskGuard::arm([primary_id, peer_id], &bits)?)
        }
        None => None,
    };
    if parallel && peer_desc.is_some() && (balanced.is_some() || step_timing_on()) {
        for (device, part) in [(primary_id, &local), (peer_id, &remote)] {
            if let Some(index) = rt.devices.iter().position(|&d| d == device) {
                balance::record_jobs(index, decode_job_count(part.iter().map(|r| r.expert)));
            }
        }
    }
    // `WW_EXPERT_BALANCE_TIMING=1`: event spans around both expert chains
    // and the primary's collect wait; earlier passes' spans are harvested.
    let timed = parallel && peer_desc.is_some() && balance::timing();
    if timed {
        harvest_balance_spans(rt);
    }
    let skip_cold = i32::from(!cpu_routes.is_empty());
    // R4-9 stage 2 (`WW_HOP_FUSION=...,collect`): decided once the routes
    // are known and before anything of the peer's passes is enqueued (the
    // direct variant points their output at the owner's landing). A target is
    // a layer with peer rows; it fuses only behind a fused staging.
    let collect = if crate::hop::channel_enabled(crate::hop::Channel::Collect)
        && peer_desc.is_some()
        && !remote.is_empty()
    {
        crate::hop::plan_collect(batch, fuse_staging, !cpu_routes.is_empty())
    } else {
        None
    };
    let collect_fused = collect == Some(crate::hop::Decision::Fuse);
    let collect_direct = collect_fused && crate::hop::collect_direct();
    if collect_direct {
        // In bounds: remote.len() <= batch * K rows, and the landing holds
        // bound * K rows with batch <= bound (the staging fused).
        let landing = crate::hop::collect_landing(primary_id, max_rows);
        ensure!(!landing.is_null(), "hop fusion: collect landing below {max_rows} rows");
        if let Some((_, buffers, ..)) = peer_desc.as_mut() {
            buffers.output = landing;
        }
    }
    // `WW_FETCH_SPLIT=1` (not with CPU experts: their routes already use the
    // builder's skip): per device (0 primary, 1 peer), the plan of a split
    // layer; `None` runs the single pass exactly as before.
    let split = split_on && cpu_routes.is_empty();
    let mut plans: [Option<FetchPlan>; 2] = [None, None];
    let split_started = (split && step_timing_on()).then(std::time::Instant::now);
    let _fetch_guard = split.then(|| FetchJoinGuard([primary_id, if peer_desc.is_some() { peer_id } else { -1 }]));
    let sides: Vec<(i32, &Vec<&Route>, i32, bool, *mut c_void, *mut c_void, *mut i32)> = [(
        primary_id,
        &local,
        primary_parity,
        false,
        jobs,
        rows,
        counts,
    )]
    .into_iter()
    .chain(
        peer_desc
            .as_ref()
            .map(|(_, _, pj, pr, pc, _)| (peer_id, &remote, peer_code, true, *pj, *pr, *pc)),
    )
    .collect();
    // One side's acquires: `None` when it routes nothing, else the experts
    // it fetched (split) and whether one took the fetch stream.
    let acquire_side = |rt: &mut Runtime, device: i32, part: &[&Route], queries: &mut usize| -> Result<Option<(Vec<usize>, bool)>> {
        let unique = unique_experts(part.iter().copied());
        if unique.is_empty() {
            return Ok(None);
        }
        cuda(unsafe { cudaSetDevice(device) })?;
        let weights = rt.weights.clone();
        let cache = rt.moe_cache.device(device)?;
        // `WW_SLOT_TABLE_BATCH=1`: this device's table updates (capacity
        // evictions, miss evictions and uploads) go out as one launch below,
        // before the build reads the table, whatever the outcome.
        cache.begin_table_batch();
        // Split: the experts without a slot when their acquire runs are the
        // fetched ones. A touched expert is never evicted later in the group
        // (stamp > group_start), so the others keep their slots.
        let mut fetched: Vec<usize> = Vec::new();
        cache.fetch_split = split;
        cache.fetch_early = split && early_marked;
        let acquired = cache
            .acquire_routed(
                layer,
                &unique,
                lazy_capacity(),
                |c| c.capacity(SLOT_BYTES),
                |c, key, capacity, group_start| {
                    if split && !c.slots.contains_key(&key) {
                        fetched.push(key.1);
                    }
                    c.acquire(&weights, key, capacity, group_start)
                },
            )
            .map(|queried| *queries += usize::from(queried));
        cache.fetch_split = false;
        cache.fetch_early = false;
        let flushed = cache.end_table_batch();
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        acquired?;
        flushed?;
        // Split only if a copy actually took the fetch stream: without a
        // fork there is nothing to overlap (fetch_split_mode).
        let forked = !fetched.is_empty() && unsafe { ds_fetch_pending(device) } != 0;
        Ok(Some((fetched, forked)))
    };
    // One side's descriptor build(s), after its acquires: every slot the
    // descriptors reference is resident and protected from eviction for
    // this layer.
    let build_side = |rt: &mut Runtime,
                      (device, part, parity, staged, jb, rw, ct): (i32, &Vec<&Route>, i32, bool, *mut c_void, *mut c_void, *mut i32),
                      (fetched, forked): (Vec<usize>, bool),
                      plans: &mut [Option<FetchPlan>; 2]|
     -> Result<()> {
        let packed_ptr = if device == primary_id {
            packed as *const f32
        } else {
            peer_desc.as_ref().unwrap().0 as *const f32
        };
        let mode = fetch_split_mode(!fetched.is_empty(), forked);
        if mode == FetchSplitMode::SkippedNoFork {
            FETCH_SPLIT_SKIPPED_NO_FORK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if mode == FetchSplitMode::Split {
            // First half: the resident experts only; the late pass builds
            // the fetched ones after the join.
            let plan = FetchPlan::new(part, &fetched)?;
            if plan.resident_routes > 0 {
                fetch_split_build::<E, K>(
                    rt,
                    device,
                    primary_id,
                    layer_base,
                    &plan,
                    false,
                    packed_ptr,
                    batch,
                    parity,
                    staged,
                    (jb, rw, ct),
                    (max_jobs, max_rows),
                )?;
            }
            plans[usize::from(device != primary_id)] = Some(plan);
        } else {
            build(
                rt,
                device,
                packed_ptr,
                parity,
                staged,
                jb,
                rw,
                ct,
                skip_cold,
                ptr::null_mut(),
            )?;
        }
        if dispatch_sync_on() {
            dispatch_sync(rt, &format!("resident: build on device {device}"))?;
        }
        Ok(())
    };
    if early_marked && split {
        // `WW_FETCH_EARLY=1`: both devices' acquires (and so their miss
        // copies) before either build. Each device's cache sees the same
        // acquires in the same order as below (the builds touch no cache
        // state), so stamps, evictions and fills are unchanged.
        let mut acquired = Vec::with_capacity(sides.len());
        for side in &sides {
            acquired.push(acquire_side(rt, side.0, side.1, &mut queries)?);
        }
        for (side, got) in sides.iter().zip(acquired) {
            if let Some(got) = got {
                build_side(rt, *side, got, &mut plans)?;
            }
        }
    } else {
        for side in &sides {
            if let Some(got) = acquire_side(rt, side.0, side.1, &mut queries)? {
                build_side(rt, *side, got, &mut plans)?;
            }
        }
    }
    // The marks cover this layer's acquires only (the join clears them too).
    if early_marked {
        unsafe { ds_fetch_unmark(primary_id) };
        if parallel {
            unsafe { ds_fetch_unmark(peer_id) };
        }
    }
    drop(acquire_range);
    if report {
        let uploads = rt.moe_cache.device(primary_id)?.uploads
            + rt.moe_cache.device(peer_id)?.uploads
            - uploads_before;
        report_pass(rt, layer, batch, &routes, uploads, queries);
    }
    // 4. Expert kernels over the device descriptors. A side without routes
    //    built nothing this layer: its persistent descriptors still describe
    //    the previous layer (or, right after a growth, nothing at all), so it
    //    must not launch. A freshly grown peer storage running garbage
    //    descriptors faulted (Xid 31) after a 7.3k-token prompt.
    let launch_range = crate::runtime::phase::range(c"res_launch");
    // Split devices launch their first pass only over resident experts (none
    // if every routed expert was fetched); the late passes follow below.
    let [primary_plan, peer_plan] = plans;
    if primary_plan.is_some() || peer_plan.is_some() {
        FETCH_SPLIT_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let first_pass = |plan: &Option<FetchPlan>, routes: &[&Route]| {
        let first = plan.as_ref().map_or(!routes.is_empty(), |p| p.resident_routes > 0);
        if first && plan.is_some() {
            FETCH_SPLIT_FIRST_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        first
    };
    // `WW_EXPERT_GRID_FIT=1`: each pass's `project` grid is its exact job
    // count from the host routes (`pass_jobs`), not the padded bound.
    let grid_fit = expert_grid_fit();
    if first_pass(&primary_plan, &local) {
        let grid = expert_grid(grid_fit, max_jobs, || pass_jobs(&local, primary_plan.as_ref(), false), splits);
        let span = if timed { balance_span_begin(primary_id) } else { None };
        let cache = rt.moe_cache.device(primary_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident_grid(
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
                grid as i32,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
        balance_span_end(primary_id, span, 0)?;
        dispatch_sync(rt, "resident: primary expert kernels")?;
    }
    // The primary's wait: from its chain's end to the landed peer collect.
    let wait_span = if timed { balance_span_begin(primary_id) } else { None };
    // No peer routes this layer: nothing was built for the peer, and the
    // link's drop still ends it.
    if let (Some(_), Some((_, buffers, pj, pr, _, _))) = (
        &peer_work,
        peer_desc.as_ref().filter(|_| !remote.is_empty() && first_pass(&peer_plan, &remote)),
    ) {
        let grid = expert_grid(grid_fit, max_jobs, || pass_jobs(&remote, peer_plan.as_ref(), false), splits);
        cuda(unsafe { cudaSetDevice(peer_id) })?;
        let span = if timed { balance_span_begin(peer_id) } else { None };
        let cache = rt.moe_cache.device(peer_id)?;
        let mut scratch = cache.scratch as *mut c_void;
        let status = unsafe {
            ds_moe_run_resident_grid(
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
                grid as i32,
            )
        };
        cache.scratch = scratch as usize;
        let ended = if status == 0 { balance_span_end(peer_id, span, 0) } else { Ok(()) };
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        cuda(status)?;
        ended?;
        dispatch_sync(rt, "resident: peer expert kernels")?;
    }
    // Late passes: each split device's legacy stream waits for its fetch
    // stream, then builds and runs only the fetched experts. The primary's
    // rows land in their rank slots of `weighted`; the peer's follow its
    // first-pass rows in its staged output.
    // `WW_EXPERT_EPILOGUE_FUSE=1`: the collected peer rows and their rank
    // slots, read by the fused finish below instead of being scattered.
    let mut gathered: Option<(CollectDest, Vec<i32>)> = None;
    let late_started = split_started.filter(|_| primary_plan.is_some() || peer_plan.is_some()).map(|t| {
        FETCH_SPLIT_FIRST_LAUNCH_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        std::time::Instant::now()
    });
    if let Some(plan) = &primary_plan {
        fetch_join(primary_id)?;
        let one = late_one_try::<K>(
            rt,
            (primary_id, primary_id),
            layer,
            (&local, plan, false),
            (splits, fused),
            x.as_ptr(),
            weighted.as_mut_ptr(),
        )?;
        if !one {
            let late = late_rows(&routes, plan);
            fetch_split_build::<E, K>(
                rt,
                primary_id,
                primary_id,
                layer_base,
                plan,
                true,
                packed as *const f32,
                batch,
                primary_parity,
                false,
                (jobs, rows, counts),
                (late, late),
            )?;
            fetch_split_pass(
                rt,
                primary_id,
                primary_id,
                (jobs, rows),
                (late, late, splits, fused),
                expert_grid(grid_fit, late, || pass_jobs(&local, Some(plan), true), splits),
                x.as_ptr(),
                weighted.as_mut_ptr(),
            )?;
        }
        FETCH_SPLIT_LATE_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        FETCH_SPLIT_LATE_EXPERTS.fetch_add(plan.late_experts() as u64, std::sync::atomic::Ordering::Relaxed);
        dispatch_sync(rt, "resident: primary late expert kernels")?;
    }
    if let (Some(work), Some((peer_packed, buffers, pj, pr, pc, _))) = (
        &peer_work,
        peer_desc.as_ref().filter(|_| !remote.is_empty()),
    ) {
        if let Some(plan) = &peer_plan {
            fetch_join(peer_id)?;
            // In bounds: resident + fetched routes = remote.len() <= max_rows.
            let late_out = unsafe { buffers.output.add(plan.resident_routes * HIDDEN) };
            let one = late_one_try::<K>(
                rt,
                (peer_id, primary_id),
                layer,
                (&remote, plan, true),
                (splits, fused),
                buffers.x,
                late_out,
            )?;
            if !one {
                let late = late_rows(&routes, plan);
                fetch_split_build::<E, K>(
                    rt,
                    peer_id,
                    primary_id,
                    layer_base,
                    plan,
                    true,
                    *peer_packed as *const f32,
                    batch,
                    peer_code,
                    true,
                    (*pj, *pr, *pc),
                    (late, late),
                )?;
                fetch_split_pass(
                    rt,
                    peer_id,
                    primary_id,
                    (*pj, *pr),
                    (late, late, splits, fused),
                    expert_grid(grid_fit, late, || pass_jobs(&remote, Some(plan), true), splits),
                    buffers.x,
                    late_out,
                )?;
            }
            FETCH_SPLIT_LATE_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            FETCH_SPLIT_LATE_EXPERTS.fetch_add(plan.late_experts() as u64, std::sync::atomic::Ordering::Relaxed);
            dispatch_sync(rt, "resident: peer late expert kernels")?;
        }
        let link = work.0;
        // Peer rows are numbered in expert-major, token-ascending order
        // (per pass when split: resident experts first, then fetched).
        let ordered: Vec<&Route> = if peer_plan.is_some() {
            split_collect_order(&remote, peer_plan.as_ref())
        } else {
            let mut ordered: Vec<&Route> = remote.clone();
            ordered.sort_by_key(|r| (r.expert, r.token));
            ordered
        };
        let destinations: Vec<i32> = ordered
            .iter()
            .map(|r| (r.token * K + r.rank) as i32)
            .collect();
        peer_work.as_ref().unwrap();
        if collect_fused {
            // R4-9 stage 2: at the position of the `done` record below, on the
            // peer's legacy stream (after its late pass): push (or signal) into
            // the owner's persistent collect landing, owner poller, scatter
            // from the landing. No `done`, no copy, no pooled destination.
            let status = unsafe {
                ds_moe_peer_collect_fused(
                    link,
                    buffers.output,
                    destinations.as_ptr(),
                    remote.len().try_into()?,
                    weighted.as_mut_ptr(),
                    i32::from(collect_direct),
                )
            };
            if status != 0 {
                crate::hop::disable("fused collect failed");
            }
            cuda(status)?;
            crate::hop::fused(crate::hop::Channel::Collect);
        } else {
            // Peer-collect destination (written by the peer's copy engine):
            // pooled, never in the decode arena; a ring slot with
            // `WW_PEER_OUTPUT_RING`.
            let mut compact = collect_dest(rt, primary_id, remote.len())?;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            // `WW_EXPERT_EPILOGUE_FUSE=1`: copy only; the finish below reads
            // the compact rows (CPU-expert layers keep the scatter: their
            // combine writes `weighted` between the collect and the finish).
            let fuse = expert_epilogue_fuse();
            let map = if fuse && published.is_none() && !remote.is_empty() {
                gather_map::<K>(batch, &ordered, unsafe { ds_moe_gather_slots() } as usize)
            } else {
                None
            };
            let steps = collect_finish_plan(fuse, published.is_some(), remote.len(), map.is_some());
            if !remote.is_empty() {
                compact.prepare(link)?;
                if steps[0] == CollectStep::CollectCopy {
                    cuda(unsafe {
                        ds_moe_peer_collect_copy(link, buffers.output, compact.as_mut_ptr(), remote.len().try_into()?)
                    })?;
                } else {
                    cuda(unsafe {
                        ds_moe_peer_collect(
                            link,
                            buffers.output,
                            compact.as_mut_ptr(),
                            destinations.as_ptr(),
                            remote.len().try_into()?,
                            weighted.as_mut_ptr(),
                        )
                    })?;
                }
            }
            match map {
                // Retired after the finish that reads it (all on the
                // primary's legacy stream).
                Some(map) => gathered = Some((compact, map)),
                None => retire_collect(rt, primary_id, compact)?,
            }
        }
        dispatch_sync(rt, "resident: peer collect")?;
    }
    if let Some(t) = late_started {
        FETCH_SPLIT_LATE_LAUNCH_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    }
    drop(launch_range);
    let _finish_range = crate::runtime::phase::range(c"res_finish");
    // A fully fused layer (staging + collect) ends the link without `done`;
    // the caller's outer link does the same (`skip_ends`).
    let fully_fused = crate::hop::skip_done_pairs(fuse_staging, collect);
    match peer_work {
        Some(work) if fully_fused => work.release_fused(),
        other => drop(other),
    }
    dispatch_sync(rt, "resident: peer end")?;
    if let Some(job) = published {
        let mut seen = vec![false; batch];
        let rows: Vec<i32> = cpu_routes
            .iter()
            .map(|r| {
                let first = !std::mem::replace(&mut seen[r.token], true);
                ((r.token * K + r.rank) as i32) | if first { i32::MIN } else { 0 }
            })
            .collect();
        cuda(unsafe {
            ds_cpuexp_combine(
                job.slot,
                rows.as_ptr(),
                rows.len() as i32,
                K as i32,
                weighted.as_mut_ptr(),
            )
        })?;
        job.complete();
        dispatch_sync(rt, "resident: cpu experts")?;
        if promote_limit() > 0 {
            let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
            for (device, group_start) in [(primary_id, promote_starts.0), (peer_id, promote_starts.1)] {
                if device == peer_id && !parallel {
                    continue;
                }
                let keys: Vec<Key> = {
                    let cache = rt.moe_cache.device(device)?;
                    let mut keys: Vec<Key> = cpu_routes
                        .iter()
                        .filter(|r| {
                            !parallel || (on_primary(r.expert) != swapped) == (device == primary_id)
                        })
                        .map(|r| layer.full(r.expert))
                        .filter(|k| !cache.promoting.iter().any(|p| p.0 == *k))
                        .collect();
                    keys.sort_unstable();
                    keys.dedup();
                    keys.truncate(promote_limit().saturating_sub(cache.promoting.len()));
                    keys
                };
                if keys.is_empty() {
                    continue;
                }
                cuda(unsafe { cudaSetDevice(device) })?;
                let result = (|| -> Result<()> {
                    let cache = rt.moe_cache.device(device)?;
                    let capacity = cache.capacity(SLOT_BYTES)?;
                    for key in keys {
                        cache.promote(key, capacity, group_start)?;
                    }
                    Ok(())
                })();
                cuda(unsafe { cudaSetDevice(primary_id) })?;
                result?;
            }
        }
    }
    balance_span_end(primary_id, wait_span, 1)?;
    if let Some((mut compact, map)) = gathered {
        let status = unsafe {
            ds_moe_finish_gather(
                weighted.as_ptr(),
                compact.as_mut_ptr(),
                map.as_ptr(),
                map.len() as i32,
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        };
        retire_collect(rt, primary_id, compact)?;
        cuda(status)?;
    } else {
        cuda(unsafe {
            ds_moe_finish(
                weighted.as_ptr(),
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        })?;
    }
    dispatch_sync(rt, "resident: finish")?;
    *skip_ends = fully_fused;
    Ok(Some(shared_out))
}

/// `WW_LAZY_CAPACITY=1`: decode layers whose experts are all resident skip
/// the expert cache's capacity query (see `forward_resident`).
fn lazy_capacity() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_LAZY_CAPACITY").as_deref() == Ok("1"))
}

/// `WW_SYNC_FREE=1` (needs `WW_CPU_EXPERTS=1`): backbone decode layers
/// never read routes back. Routes without a slot on their device go to the
/// CPU pool, published and combined on the GPU; the peer's rows are collected
/// at the upper bound with the count read on the device. No LFU updates.
fn sync_free_layer(layer: Layer, batch: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_SYNC_FREE").as_deref() == Ok("1"))
        && matches!(layer, Layer::Backbone(_))
        && batch <= cpu_experts_max_t()
}

/// Sync-free decode: land finished promotions, then start promotions for the
/// cold experts the GPUs logged as CPU-served (`ds_cpuexp_misses`).
fn sync_free_promote(rt: &mut Runtime, primary: i32, peer: Option<i32>) -> Result<()> {
    let mut wanted: HashMap<i32, Vec<Key>> = HashMap::new();
    let mut buf = [0u32; 512];
    for logger in [Some(primary), peer].into_iter().flatten() {
        loop {
            let n = unsafe { ds_cpuexp_misses(logger, buf.as_mut_ptr(), buf.len() as i32) };
            for &v in &buf[..n.max(0) as usize] {
                let (slot, device, expert) = ((v >> 16) as usize, ((v >> 10) & 0x3f) as i32, (v & 0x3ff) as usize);
                let key = Key(Layer::Backbone(slot), expert, SlotFormat::Full);
                let list = wanted.entry(device).or_default();
                if !list.contains(&key) {
                    list.push(key);
                }
            }
            if (n as usize) < buf.len() {
                break;
            }
        }
    }
    for device in [Some(primary), peer].into_iter().flatten() {
        cuda(unsafe { cudaSetDevice(device) })?;
        let result = (|| -> Result<()> {
            let cache = rt.moe_cache.device(device)?;
            cache.land_promoted()?;
            let Some(keys) = wanted.get(&device) else {
                return Ok(());
            };
            let keys: Vec<Key> = keys
                .iter()
                .copied()
                .filter(|k| !cache.slots.contains_key(k) && !cache.promoting.iter().any(|p| p.0 == *k))
                .take(promote_limit().saturating_sub(cache.promoting.len()))
                .collect();
            if keys.is_empty() {
                return Ok(());
            }
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            for key in keys {
                cache.promote(key, capacity, group_start)?;
            }
            Ok(())
        })();
        cuda(unsafe { cudaSetDevice(primary) })?;
        result?;
    }
    Ok(())
}

/// `WW_FETCH_SPLIT=1` (R4-7, `docs/notes/fetch-hiding-2026-12-06.md`): on the
/// waiting resident decode path, a layer whose acquires had to fetch experts
/// runs two expert passes per device: the experts that were already resident
/// right after the acquires, then (after the fetch stream joins) only the
/// fetched ones. Cold misses copy on a side fetch stream, so the first pass
/// overlaps the copies. Bit-identical: every route is computed by exactly one
/// pass with the same rows per expert, and its output lands in its own rank
/// slot (primary) or compact row (peer, collected by index).
fn fetch_split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FETCH_SPLIT").as_deref() == Ok("1"))
}

/// The boot parse of `WW_FETCH_EARLY` / `WW_FETCH_LATE_ONE` (and of their
/// runtime values, `runtime_flags`): `"1"` exactly.
pub(crate) fn parse_fetch_flag(v: Option<&str>) -> bool {
    crate::runtime_flags::one(v)
}

/// `WW_FETCH_EARLY=1` (with `WW_FETCH_SPLIT=1`; O2a of
/// docs/notes/verify-row-cost-2026-12-11.md): a waiting decode layer marks
/// each device's legacy stream at its start (`ds_fetch_mark`); a miss refilled
/// in place copies after that mark instead of after everything the layer
/// enqueued before its acquire (router, shared expert, staging), and both
/// devices acquire before either builds. Same bytes into the same slots with
/// the same cache decisions; only when the copies start changes. Read per
/// layer (the runtime cell changes only between steps).
pub(crate) fn fetch_early() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::FETCH_EARLY.flag() {
        return on;
    }
    *ON.get_or_init(|| parse_fetch_flag(crate::env::var("WW_FETCH_EARLY").ok().as_deref()))
}

/// Whether this boot may use the layer-start mark: one issuing thread per
/// device, so nothing but this layer's own entry work (which reads no slot)
/// is enqueued on a device's legacy stream between the mark and a copy.
/// Per-home issuing threads (`WW_HOMES_THREADS=1`) and the pipelined decode
/// (`WW_DECODE_PIPELINE=1`) could put another layer's expert pass there, so
/// `WW_FETCH_EARLY` is inert on such boots (neither is a production setting).
fn fetch_early_allowed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::env::var("WW_HOMES_THREADS").as_deref() != Ok("1")
            && crate::env::var("WW_DECODE_PIPELINE").as_deref() != Ok("1")
    })
}

/// `WW_FETCH_LATE_ONE=1` (with `WW_FETCH_SPLIT=1`; O2b): a late pass of at
/// most `LATE_ONE_JOBS` jobs and `LATE_ONE_ROWS` rows runs as one cooperative
/// launch (`ds_moe_late_one`) over host-built descriptors instead of the view,
/// the builder and the five pass kernels. Larger late passes keep today's
/// launches. Read per layer.
pub(crate) fn fetch_late_one() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::FETCH_LATE_ONE.flag() {
        return on;
    }
    *ON.get_or_init(|| parse_fetch_flag(crate::env::var("WW_FETCH_LATE_ONE").ok().as_deref()))
}

/// The one-launch late pass's bounds (native `LATE_ONE_JOBS` / `LATE_ONE_ROWS`).
const LATE_ONE_JOBS: usize = 2;
const LATE_ONE_ROWS: usize = 2 * JOB_ROWS;

/// The descriptors the late builder writes for one device of a split layer
/// (`fetch_split_build` with `late = true`), built on the host: the device's
/// routes whose expert was fetched, expert-major and token-ascending, each
/// row's output its rank slot (`token * K + rank`) or, staged (the peer's
/// compact output), its row index; the weight rounded to half and back as
/// the builder does; jobs of up to `JOB_ROWS` rows per expert. `slot` gives
/// the expert's slot pointer (the slot-table entry). `None` if a fetched
/// expert has no slot or the pass exceeds the one-launch bounds.
fn late_one_descriptors<const K: usize>(
    part: &[&Route],
    plan: &FetchPlan,
    staged: bool,
    slot: impl Fn(usize) -> Option<usize>,
) -> Option<(Vec<Job>, Vec<RoutedRow>)> {
    let mut late: Vec<&Route> = part.iter().copied().filter(|r| plan.fetched(r.expert)).collect();
    if late.is_empty() || late.len() > LATE_ONE_ROWS {
        return None;
    }
    late.sort_by_key(|r| (r.expert, r.token));
    let mut rows = Vec::with_capacity(late.len());
    let mut jobs: Vec<Job> = Vec::new();
    for (i, r) in late.iter().enumerate() {
        let expert = slot(r.expert).filter(|&s| s != 0)?;
        rows.push(RoutedRow {
            expert,
            token: r.token as i32,
            output: if staged { i as i32 } else { (r.token * K + r.rank) as i32 },
            weight: half::f16::from_f32(r.weight).to_f32(),
        });
        let extend = i > 0 && late[i - 1].expert == r.expert && jobs.last().is_some_and(|j| (j.count as usize) < JOB_ROWS);
        if extend {
            jobs.last_mut().unwrap().count += 1;
        } else {
            jobs.push(Job { expert, begin: i as i32, count: 1 });
        }
    }
    (jobs.len() <= LATE_ONE_JOBS).then_some((jobs, rows))
}

/// `WW_FETCH_LATE_ONE=1`: run one device's late pass as one launch if it
/// fits; `false` (nothing launched) means the caller runs today's late pass.
/// `(device, primary)`: the pass's device and the device to restore.
#[allow(clippy::too_many_arguments)]
fn late_one_try<const K: usize>(
    rt: &mut Runtime,
    (device, primary): (i32, i32),
    layer: Layer,
    (part, plan, staged): (&[&Route], &FetchPlan, bool),
    (splits, fused): (i32, i32),
    x: *const f32,
    out: *mut f32,
) -> Result<bool> {
    use std::sync::atomic::Ordering::Relaxed;
    if !fetch_late_one() {
        return Ok(false);
    }
    let descriptors = {
        let cache = rt.moe_cache.device(device)?;
        late_one_descriptors::<K>(part, plan, staged, |e| cache.slots.get(&layer.full(e)).map(|&(s, _)| s))
    };
    let Some((jobs, rows)) = descriptors else {
        FETCH_LATE_ONE_FALLBACKS.fetch_add(1, Relaxed);
        return Ok(false);
    };
    cuda(unsafe { cudaSetDevice(device) })?;
    let cache = rt.moe_cache.device(device)?;
    let mut scratch = cache.scratch as *mut c_void;
    let status = unsafe {
        ds_moe_late_one(
            &mut scratch,
            &mut cache.scratch_bytes,
            jobs.as_ptr() as *const c_void,
            jobs.len() as i32,
            rows.as_ptr() as *const c_void,
            rows.len() as i32,
            x,
            out,
            splits,
            fused,
        )
    };
    cache.scratch = scratch as usize;
    cuda(unsafe { cudaSetDevice(primary) })?;
    if status == CUDA_ERROR_NOT_SUPPORTED {
        FETCH_LATE_ONE_FALLBACKS.fetch_add(1, Relaxed);
        return Ok(false);
    }
    cuda(status)?;
    FETCH_LATE_ONE_PASSES.fetch_add(1, Relaxed);
    Ok(true)
}

/// `cudaErrorNotSupported`: `ds_moe_late_one` launched nothing.
const CUDA_ERROR_NOT_SUPPORTED: i32 = 801;

/// One device's split of a resident decode layer (`WW_FETCH_SPLIT=1`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct FetchPlan {
    /// Bit `e`: expert `e` had no slot when its acquire ran (fetched; late pass).
    mask: [u64; 6],
    /// Routes of the device whose expert was resident (first pass).
    resident_routes: usize,
    /// Routes of the device whose expert was fetched (late pass).
    fetched_routes: usize,
}

impl FetchPlan {
    /// `routes`: one device's routes; `fetched`: the experts its acquires
    /// uploaded (each routed on this device).
    fn new(routes: &[&Route], fetched: &[usize]) -> Result<Self> {
        let mut mask = [0u64; 6];
        for &expert in fetched {
            ensure!(expert < 64 * mask.len(), "fetch split: expert {expert} outside the view");
            mask[expert / 64] |= 1 << (expert % 64);
        }
        let plan = Self { mask, resident_routes: 0, fetched_routes: 0 };
        let fetched_routes = routes.iter().filter(|r| plan.fetched(r.expert)).count();
        Ok(Self { fetched_routes, resident_routes: routes.len() - fetched_routes, ..plan })
    }

    fn fetched(&self, expert: usize) -> bool {
        expert < 64 * self.mask.len() && self.mask[expert / 64] >> (expert % 64) & 1 == 1
    }

    /// Distinct fetched experts.
    fn late_experts(&self) -> usize {
        self.mask.iter().map(|w| w.count_ones() as usize).sum()
    }
}

/// The peer's compact rows in the order its passes write them: the builder
/// numbers rows expert-major, token-ascending within a pass; the first pass
/// writes rows `0..resident_routes`, the late pass the rest. Without a plan
/// this is the single pass's order, `(expert, token)`.
fn split_collect_order<'a>(routes: &[&'a Route], plan: Option<&FetchPlan>) -> Vec<&'a Route> {
    let mut ordered = routes.to_vec();
    ordered.sort_by_key(|r| (plan.is_some_and(|p| p.fetched(r.expert)), r.expert, r.token));
    ordered
}

/// What one device of a waiting layer runs with `WW_FETCH_SPLIT=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FetchSplitMode {
    /// Nothing fetched: the single pass.
    Single,
    /// Fetched, but no copy took the fetch stream (synchronous uploads, or
    /// the fetch-stream fallback): nothing to overlap, so the single pass.
    SkippedNoFork,
    /// Fetched with at least one fetch-stream copy: first and late passes.
    Split,
}

/// `fetched`: the device's acquires uploaded something; `forked`: at least
/// one of those copies went to the fetch stream (`ds_fetch_pending`). Every
/// split device therefore has a join: `fetch_split_joins` equals
/// `fetch_split_late_launches`.
fn fetch_split_mode(fetched: bool, forked: bool) -> FetchSplitMode {
    match (fetched, forked) {
        (false, _) => FetchSplitMode::Single,
        (true, false) => FetchSplitMode::SkippedNoFork,
        (true, true) => FetchSplitMode::Split,
    }
}

/// Row (and job) bound of a late pass: the layer's routes, on any device,
/// whose expert is in the plan's fetched mask. The late view holds only those
/// experts, so its builder emits at most this many rows and jobs (a job has at
/// least one row), whatever the parity filter. The fused kernels launch over
/// the bound (`project` one block per job, the row kernels one per row), and
/// the bound only sets the scratch stride, so per-row results do not depend on
/// it; with `max_rows` (batch * K) the late pass paid the whole padded grid on
/// the critical path after the copies.
fn late_rows(routes: &[Route], plan: &FetchPlan) -> usize {
    routes.iter().filter(|r| plan.fetched(r.expert)).count()
}

/// Joins every listed device's fetch stream into its legacy stream on drop,
/// so an error between the copies and the late pass cannot leave a copy that
/// a later slot free or reuse would not be ordered after.
struct FetchJoinGuard([i32; 2]);
impl Drop for FetchJoinGuard {
    fn drop(&mut self) {
        for device in self.0 {
            if device >= 0 {
                unsafe { ds_fetch_join(device, ptr::null_mut()) };
            }
        }
    }
}

/// Order `device`'s legacy stream after its fetch copies (no host wait).
fn fetch_join(device: i32) -> Result<()> {
    let mut joined = 0;
    cuda(unsafe { ds_fetch_join(device, &mut joined) })?;
    if joined != 0 {
        FETCH_SPLIT_JOINS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    Ok(())
}

/// Build one half of a split layer's descriptors on `device` (current device
/// restored to `primary`): the layer's slot-table slice is copied into the
/// view with the fetched experts zeroed (`late = false`) or with only them
/// kept (`late = true`); the builder skips routes without a slot.
#[allow(clippy::too_many_arguments)]
fn fetch_split_build<const E: usize, const K: usize>(
    rt: &mut Runtime,
    device: i32,
    primary: i32,
    layer_base: usize,
    plan: &FetchPlan,
    late: bool,
    packed: *const f32,
    batch: usize,
    parity: i32,
    staged: bool,
    (jobs, rows, counts): (*mut c_void, *mut c_void, *mut i32),
    (max_jobs, max_rows): (usize, usize),
) -> Result<()> {
    ensure!(E <= 64 * plan.mask.len(), "fetch split: {E} experts exceed the view");
    let (table, view) = {
        let cache = rt.moe_cache.device(device)?;
        (cache.slot_table as *const u64, cache.fetch_view)
    };
    ensure!(!view.is_null(), "fetch split: no view on device {device}");
    cuda(unsafe { cudaSetDevice(device) })?;
    let mut status = unsafe {
        ds_fetch_split_view(table.add(layer_base) as *const c_void, view, E as i32, plan.mask.as_ptr(), late.into())
    };
    if status == 0 {
        status = unsafe {
            ds_moe_build_decode(
                packed,
                batch as i32,
                E as i32,
                K as i32,
                view,
                parity,
                device_div(),
                staged.into(),
                JOB_ROWS as i32,
                jobs,
                rows,
                counts,
                max_jobs as i32,
                max_rows as i32,
                1,
                ptr::null_mut(),
            )
        };
    }
    cuda(unsafe { cudaSetDevice(primary) })?;
    cuda(status)
}

/// Rows per expert job in the decode descriptors (the builders' `job_size`).
const JOB_ROWS: usize = 16;

/// `WW_EXPERT_GRID_FIT=1`: the waiting path's expert passes launch `project`
/// with grid.y = the pass's exact job count, computed on the host from the
/// routes it already read back, instead of the descriptor bound (batch * K,
/// or the late pass's fetched routes). docs/notes/expert-grid-fit-2026-12-07.md.
fn expert_grid_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::EXPERT_GRID_FIT.flag() {
        return on;
    }
    *ON.get_or_init(|| crate::env::var("WW_EXPERT_GRID_FIT").as_deref() == Ok("1"))
}

/// `WW_EXPERT_BALANCE=1` on a waiting expert-parallel backbone pass with a
/// `WW_BALANCE_PLAN`: the placement of this pass's distinct experts
/// (`balance::place`), or `None` (flag off, no plan, a drafter layer, or
/// `WW_GPU_DISPATCH_VERIFY`). An expert is movable only when it is a plan
/// replica and both devices hold its slot now, so a moved expert never
/// fetches.
fn balance_pass(
    rt: &mut Runtime,
    layer: Layer,
    routes: &[Route],
    primary_id: i32,
    peer_id: i32,
) -> Result<Option<(balance::Pass, Vec<balance::Item>)>> {
    let Layer::Backbone(index) = layer else { return Ok(None) };
    if !balance::enabled() || gpu_dispatch_verify() {
        return Ok(None);
    }
    let Some(plan) = balance::plan() else { return Ok(None) };
    let mut experts: Vec<usize> = routes.iter().map(|r| r.expert).collect();
    experts.sort_unstable();
    let mut items = Vec::new();
    for run in experts.chunk_by(|a, b| a == b) {
        let expert = run[0];
        let key = layer.full(expert);
        let movable = plan.contains(index, expert)
            && rt.moe_cache.device(primary_id)?.slots.contains_key(&key)
            && rt.moe_cache.device(peer_id)?.slots.contains_key(&key);
        items.push(balance::Item {
            expert,
            jobs: run.len().div_ceil(JOB_ROWS),
            primary: primary_has(rt, layer, expert),
            movable,
        });
    }
    let pass = balance::place(&items, balance::bias());
    balance::record_pass(&pass);
    Ok(Some((pass, items)))
}

/// The builders' side masks of one balanced pass, armed on both devices for
/// this thread; disarmed on drop.
struct SideMaskGuard([i32; 2]);
impl SideMaskGuard {
    fn arm(devices: [i32; 2], bits: &balance::Bits) -> Result<Self> {
        let guard = SideMaskGuard(devices);
        for device in devices {
            cuda(unsafe { ds_moe_side_mask_arm(device, bits.as_ptr(), balance::WORDS as i32) })?;
        }
        Ok(guard)
    }
}
impl Drop for SideMaskGuard {
    fn drop(&mut self) {
        for device in self.0 {
            unsafe { ds_moe_side_mask_disarm(device) };
        }
    }
}

/// `WW_EXPERT_BALANCE_TIMING=1`: open a timing span on `device` (the
/// current device); `None` when the ring is full.
fn balance_span_begin(device: i32) -> Option<i32> {
    let slot = unsafe { ds_balance_span_begin(device) };
    (slot >= 0).then_some(slot)
}

fn balance_span_end(device: i32, slot: Option<i32>, kind: i32) -> Result<()> {
    match slot {
        Some(slot) => cuda(unsafe { ds_balance_span_end(device, slot, kind) }),
        None => Ok(()),
    }
}

/// Completed timing spans of both devices into the `decode_moe` counters
/// (non-blocking event queries).
fn harvest_balance_spans(rt: &Runtime) {
    let (mut kinds, mut ms) = ([0i32; 64], [0f32; 64]);
    for (index, &device) in rt.devices.iter().enumerate() {
        loop {
            let mut dropped = 0u64;
            let n = unsafe { ds_balance_spans_harvest(device, kinds.as_mut_ptr(), ms.as_mut_ptr(), 64, &mut dropped) };
            if n <= 0 {
                break;
            }
            for i in 0..n as usize {
                balance::record_span(index, kinds[i], f64::from(ms[i]));
            }
            if n < 64 {
                break;
            }
        }
    }
}

/// The jobs `build_decode_descriptors{,_fast}` emits for a pass over these
/// routes' experts: per distinct expert, ceil(routes / JOB_ROWS). Duplicates
/// (several tokens on one expert) count once per route, as in the builder.
fn decode_job_count(experts: impl IntoIterator<Item = usize>) -> usize {
    let mut experts: Vec<usize> = experts.into_iter().collect();
    experts.sort_unstable();
    experts.chunk_by(|a, b| a == b).map(|run| run.len().div_ceil(JOB_ROWS)).sum()
}

/// One device's pass of a waiting layer: the jobs its builder emits. `part`
/// is the device's routes (the builder's parity filter, CPU routes already
/// removed, which the builder skips as slot-less); with a fetch-split `plan`
/// the first pass (`late = false`) keeps the resident experts and the late
/// pass the fetched ones, as `ds_fetch_split_view` does for the builder.
fn pass_jobs(part: &[&Route], plan: Option<&FetchPlan>, late: bool) -> usize {
    decode_job_count(
        part.iter()
            .filter(|r| plan.is_none_or(|p| p.fetched(r.expert) == late))
            .map(|r| r.expert),
    )
}

/// `project` CTAs per job: gate and up (paired, I/64 column blocks each)
/// plus down (H/64), each over `splits` K-splits.
fn blocks_per_job(splits: i32) -> u64 {
    ((2 * INTER / 64 + HIDDEN / 64) * splits.max(0) as usize) as u64
}

fn record_expert_grid(launched_jobs: usize, needed_jobs: usize, splits: i32) {
    use std::sync::atomic::Ordering::Relaxed;
    EXPERT_GRID_PASSES.fetch_add(1, Relaxed);
    EXPERT_GRID_BLOCKS_LAUNCHED.fetch_add(launched_jobs as u64 * blocks_per_job(splits), Relaxed);
    EXPERT_GRID_BLOCKS_NEEDED.fetch_add(needed_jobs as u64 * blocks_per_job(splits), Relaxed);
}

/// The `project` grid.y for one pass whose descriptors are padded to `bound`
/// jobs: `bound` by default, the exact count with `WW_EXPERT_GRID_FIT=1`.
/// `needed` is only evaluated when the flag or `WW_STEP_TIMING=1` (the
/// launched/needed counters) asks for it.
fn expert_grid(fit: bool, bound: usize, needed: impl FnOnce() -> usize, splits: i32) -> usize {
    let timing = step_timing_on();
    if !fit && !timing {
        return bound;
    }
    let needed = needed();
    let grid = if fit { needed.clamp(1, bound) } else { bound };
    if timing {
        record_expert_grid(grid, needed, splits);
    }
    grid
}

/// `WW_EXPERT_EPILOGUE_FUSE=1` (read once by the native side, which also
/// fuses the expert passes' split-K epilogues into their projections): the
/// waiting path's peer collect copies the peer rows only, and the finish
/// reads them in place of the scattered rank slots (`ds_moe_finish_gather`,
/// one kernel instead of `scatter_peer` + `finish`).
/// docs/notes/expert-epilogue-2026-12-07.md.
fn expert_epilogue_fuse() -> bool {
    unsafe { ds_expert_epilogue_on() != 0 }
}

/// The fused finish's source per rank slot (`ds_moe_finish_gather`): -1 for
/// a slot this device wrote, else the compact row `scatter_peer` would have
/// copied into it. `ordered` is the peer's collect order (compact row i is
/// `ordered[i]`, written to slot token * K + rank by the scatter). `None` when
/// a slot would receive two rows (never, for top-k routes), or the map does
/// not fit the kernel parameter.
fn gather_map<const K: usize>(batch: usize, ordered: &[&Route], max_slots: usize) -> Option<Vec<i32>> {
    let slots = batch.checked_mul(K)?;
    if slots == 0 || slots > max_slots || ordered.len() > i16::MAX as usize {
        return None;
    }
    let mut src = vec![-1i32; slots];
    for (i, r) in ordered.iter().enumerate() {
        let slot = r.token.checked_mul(K)?.checked_add(r.rank)?;
        if r.rank >= K || slot >= slots || src[slot] >= 0 {
            return None;
        }
        src[slot] = i as i32;
    }
    Some(src)
}

/// One step of the waiting decode layer's peer collect and finish.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CollectStep {
    /// `ds_moe_peer_collect`: copy + `scatter_peer` into the rank slots.
    CollectScatter,
    /// `ds_moe_peer_collect_copy`: the copy alone.
    CollectCopy,
    /// `ds_moe_finish`: rank-slot sum + shared output.
    Finish,
    /// `ds_moe_finish_gather`: the same sum reading peer slots from the copy.
    FinishGather,
}

/// The waiting layer's collect/finish sequence. `fuse`: the epilogue flag;
/// `cpu_combine`: CPU-expert rows are combined into `weighted` between the
/// collect and the finish (they need the scattered slots); `peer_rows`: rows
/// the peer computed; `map_fits`: `gather_map` accepted the slots.
fn collect_finish_plan(fuse: bool, cpu_combine: bool, peer_rows: usize, map_fits: bool) -> &'static [CollectStep] {
    use CollectStep::*;
    match (peer_rows > 0, fuse && !cpu_combine && map_fits) {
        (false, _) => &[Finish],
        (true, true) => &[CollectCopy, FinishGather],
        (true, false) => &[CollectScatter, Finish],
    }
}

/// Launches of one waiting decode layer's expert work on the critical
/// stream(s), for the accounting in docs/notes/expert-epilogue-2026-12-07.md and
/// its CPU test. `passes`: expert passes (primary + peer first passes, plus
/// a late pass per fetch-split device); `builds`: descriptor builds (with a
/// fetch split also the `fetch_split_view` per pass); `peer_rows`: whether
/// the peer produced rows (one `scatter_peer` per 256 rows).
#[cfg_attr(not(test), allow(dead_code))]
fn resident_layer_launches(fuse: bool, passes: usize, builds: usize, peer_rows: usize) -> usize {
    let per_pass = if fuse { 3 } else { 5 };
    let scatter = if fuse { 0 } else { peer_rows.div_ceil(256) };
    builds + passes * per_pass + scatter + 1
}

/// One resident expert pass on `device` over its descriptors (current device
/// restored to `primary`), as the waiting path launches it.
#[allow(clippy::too_many_arguments)]
fn fetch_split_pass(
    rt: &mut Runtime,
    device: i32,
    primary: i32,
    (jobs, rows): (*mut c_void, *mut c_void),
    (max_jobs, max_rows, splits, fused): (usize, usize, i32, i32),
    grid_jobs: usize,
    x: *const f32,
    out: *mut f32,
) -> Result<()> {
    cuda(unsafe { cudaSetDevice(device) })?;
    let cache = rt.moe_cache.device(device)?;
    let mut scratch = cache.scratch as *mut c_void;
    let status = unsafe {
        ds_moe_run_resident_grid(
            &mut scratch,
            &mut cache.scratch_bytes,
            jobs as *const c_void,
            max_jobs as i32,
            rows as *const c_void,
            max_rows as i32,
            x,
            out,
            0,
            splits,
            fused,
            grid_jobs as i32,
        )
    };
    cache.scratch = scratch as usize;
    cuda(unsafe { cudaSetDevice(primary) })?;
    cuda(status)
}

/// The distinct experts of a layer's routes, ascending: the acquire order of
/// both resident decode paths (`DeviceCache::acquire_routed`).
fn unique_experts<'a>(routes: impl IntoIterator<Item = &'a Route>) -> Vec<usize> {
    let mut experts: Vec<usize> = routes.into_iter().map(|r| r.expert).collect();
    experts.sort_unstable();
    experts.dedup();
    experts
}

/// One device's share of a no-wait layer (`WW_RESIDENT_NOWAIT=1`), planned
/// from the host routes before anything is acquired: the distinct experts the
/// device acquires (the waiting path's set for this device) and the routes the
/// device builder left out because their expert had no slot when it ran (the
/// fix-up computes those). `routes` is expert-major (`routes_from_gpu`), and
/// so is the returned miss list, which the fix-up's job builder relies on.
fn nowait_side_plan(
    routes: &[Route],
    owned: impl Fn(usize) -> bool,
    resident: impl Fn(usize) -> bool,
) -> (Vec<usize>, Vec<Route>) {
    let side: Vec<&Route> = routes.iter().filter(|r| owned(r.expert)).collect();
    let missing = side.iter().filter(|r| !resident(r.expert)).map(|r| **r).collect();
    (unique_experts(side), missing)
}

/// `WW_EARLY_STAGING` (decode resident MoE entry, idle-ledger lever N1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EarlyStaging {
    /// Unset or `0`: router, shared expert, then the staging copies on the
    /// peer's legacy null stream (the historical order).
    Off,
    /// `1`: router, staging copies on the link's own non-blocking peer stream
    /// (`ds_moe_peer_stage_decode`), then the shared expert. The copies on the
    /// peer's legacy stream would also hold the owner's legacy stream, so the
    /// shared expert would queue behind them: the order alone is not offered.
    Stream,
}

fn parse_early_staging(value: Option<&str>) -> Option<EarlyStaging> {
    match value {
        None | Some("0") => Some(EarlyStaging::Off),
        Some("1") => Some(EarlyStaging::Stream),
        Some(_) => None,
    }
}

fn early_staging() -> Result<EarlyStaging> {
    static MODE: std::sync::OnceLock<Option<EarlyStaging>> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = parse_early_staging(crate::env::var("WW_EARLY_STAGING").ok().as_deref());
        if mode == Some(EarlyStaging::Stream) {
            eprintln!("decode MoE entry: route/x staging before the shared expert, on the link's stage stream (WW_EARLY_STAGING=1)");
        }
        mode
    });
    mode.context("WW_EARLY_STAGING must be 0 or 1")
}

/// One step of the resident decode MoE entry (`forward_resident`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryStep {
    /// Router top-k into the persistent packed routes, then the read-back start.
    Router,
    /// The shared expert (reads x, writes a fresh pooled output).
    Shared,
    /// Peer link and the route + x staging copies (no-op without a peer).
    Staging,
}

/// The MoE entry issue order. A decode graph segment (`graph_entry`) already
/// ran the router and the shared expert, so only the staging is left.
fn moe_entry_plan(staging: EarlyStaging, graph_entry: bool) -> &'static [EntryStep] {
    use EntryStep::*;
    match (graph_entry, staging) {
        (true, _) => &[Staging],
        (false, EarlyStaging::Off) => &[Router, Shared, Staging],
        (false, EarlyStaging::Stream) => &[Router, Staging, Shared],
    }
}

/// `WW_RESIDENT_NOWAIT=1`: decode layers launch their expert kernels from
/// device-built descriptors before the host has seen the routes (see
/// `forward_resident`).
fn resident_nowait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RESIDENT_NOWAIT").as_deref() == Ok("1"))
}

/// Resident decode layers per branch of `forward_resident`, for `/metrics`
/// (`decode_moe`): whether the no-wait path actually ran.
static RESIDENT_NOWAIT_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RESIDENT_NOWAIT_FIXUPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// No-wait layers that read their routes back for the LFU touches (every
/// no-wait layer since the touch fix; the read follows the counts wait, which
/// already covers the router's read-back, so it adds no wait).
static RESIDENT_NOWAIT_ROUTE_READS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// No-wait sides whose host plan (routes without a slot in the host map)
/// disagreed with the device builder's count (`counts[2]`, from the slot
/// table): must stay 0.
static RESIDENT_NOWAIT_PLAN_MISMATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RESIDENT_WAIT_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `WW_FETCH_SPLIT=1`: waiting layers that split at least one device.
static FETCH_SPLIT_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Distinct experts computed in late passes (fetched by their acquires).
static FETCH_SPLIT_LATE_EXPERTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// First (resident) passes launched on split devices; a device whose routed
/// experts were all fetched launches none.
static FETCH_SPLIT_FIRST_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FETCH_SPLIT_LATE_LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Late passes whose device had fetch-stream copies to join (always, since a
/// device splits only when it forked: equals `FETCH_SPLIT_LATE_LAUNCHES`).
static FETCH_SPLIT_JOINS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Devices that fetched but issued no fetch-stream copy, run as one pass.
static FETCH_SPLIT_SKIPPED_NO_FORK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `WW_FETCH_EARLY=1`: layers that marked their devices' streams (the native
/// `ds_fetch_early_copies` counts the copies that started after a mark).
static FETCH_EARLY_LAYERS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `WW_FETCH_LATE_ONE=1`: late passes run as one launch, and late passes
/// that did not fit it (more than two jobs or 32 rows, or no cooperative
/// launch) and ran today's launches. Both are included in
/// `FETCH_SPLIT_LATE_LAUNCHES`.
static FETCH_LATE_ONE_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FETCH_LATE_ONE_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `WW_STEP_TIMING=1`: host ns on split layers from the start of the
/// acquires to the last first-pass enqueue, and to enqueue the late passes.
static FETCH_SPLIT_FIRST_LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FETCH_SPLIT_LATE_LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `WW_STEP_TIMING=1`: resident expert passes and their `project` CTAs,
/// launched (the grid) and needed (the builder's real jobs). Waiting passes
/// count at launch from the host routes, no-wait passes after the counts
/// mirror (they always launch the bound). Divide by the decode steps for a
/// per-step figure; launched == needed with `WW_EXPERT_GRID_FIT=1`.
static EXPERT_GRID_PASSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXPERT_GRID_BLOCKS_LAUNCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static EXPERT_GRID_BLOCKS_NEEDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `WW_STEP_TIMING=1` (read here for the fetch-split host timers only).
fn step_timing_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(on) = crate::runtime_flags::STEP_TIMING.flag() {
        return on;
    }
    *ON.get_or_init(|| crate::env::var("WW_STEP_TIMING").as_deref() == Ok("1"))
}

/// `/metrics` `expert_cache` (docs/dashboard.md), in full-expert units throughout: lookups of
/// full (decode-format) slots in `acquire_for_group` (resident = hit, upload = miss; rank shards of
/// a TP2 prompt and cold-plan experts served from pinned host memory count as neither), slots
/// evicted (`remove_victim`, any format), resident bytes as full-slot equivalents
/// (`resident_bytes / SLOT_BYTES`, rank shards included by size) and the `WW_MOE_CACHE_GIB` budget
/// in full slots, summed over devices; the budget keeps resident <= capacity unless
/// `WW_MOE_CACHE_ADAPTIVE=1` grew it (`above_budget`). Hit/miss counters are
/// per device on their own cache line (each TP2 rank thread writes its own), relaxed host atomics:
/// no device sync.
pub(crate) mod expert_cache {
    use super::SLOT_BYTES;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    const DEVICES: usize = 8;
    #[repr(align(128))]
    struct Line([AtomicU64; 2]);
    static LOOKUPS: [Line; DEVICES] = [const { Line([const { AtomicU64::new(0) }; 2]) }; DEVICES];
    static EVICTIONS: AtomicU64 = AtomicU64::new(0);
    static RESIDENT: [AtomicU64; DEVICES] = [const { AtomicU64::new(0) }; DEVICES];
    static CAPACITY: [AtomicU64; DEVICES] = [const { AtomicU64::new(0) }; DEVICES];
    fn slot(device: i32) -> Option<usize> {
        usize::try_from(device).ok().filter(|&d| d < DEVICES)
    }
    pub(super) fn hit(device: i32) {
        if let Some(d) = slot(device) {
            LOOKUPS[d].0[0].fetch_add(1, Relaxed);
        }
    }
    pub(super) fn miss(device: i32) {
        if let Some(d) = slot(device) {
            LOOKUPS[d].0[1].fetch_add(1, Relaxed);
        }
    }
    pub(super) fn resident(device: i32, resident_bytes: usize) {
        if let Some(d) = slot(device) {
            RESIDENT[d].store((resident_bytes / SLOT_BYTES) as u64, Relaxed);
        }
    }
    pub(super) fn evicted(_device: i32) {
        EVICTIONS.fetch_add(1, Relaxed);
    }
    pub(super) fn capacity(device: i32, slots: usize) {
        if let Some(d) = slot(device) {
            CAPACITY[d].store(slots as u64, Relaxed);
        }
    }
    /// Free VRAM (MiB) the last full-slot capacity check measured, before any
    /// reclaim: the room `WW_MOE_CACHE_ADAPTIVE` can grow into.
    static FREE_MIB: [AtomicU64; DEVICES] = [const { AtomicU64::new(0) }; DEVICES];
    pub(super) fn free_seen(device: i32, bytes: usize) {
        if let Some(d) = slot(device) {
            FREE_MIB[d].store((bytes >> 20) as u64, Relaxed);
        }
    }
    /// Cold-plan experts of wide prompt groups (`WW_COLD_RESIDENT_FIRST`,
    /// `group_lists`): from a resident slot, from the pinned host copy, and
    /// host reads whose slot copy was resident (`probe`).
    #[repr(align(128))]
    struct ColdLine([AtomicU64; 3]);
    static COLD: [ColdLine; DEVICES] = [const { ColdLine([const { AtomicU64::new(0) }; 3]) }; DEVICES];
    pub(super) fn cold(device: i32, from_cache: usize, from_host: usize, host_resident: usize) {
        if let Some(d) = slot(device) {
            for (cell, n) in COLD[d].0.iter().zip([from_cache, from_host, host_resident]) {
                if n > 0 {
                    cell.fetch_add(n as u64, Relaxed);
                }
            }
        }
    }
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
    pub(crate) struct Stats {
        pub hits: u64,
        pub misses: u64,
        pub evictions: u64,
        pub resident_experts: u64,
        pub capacity: u64,
        pub cold_from_cache: u64,
        pub cold_from_host: u64,
        pub cold_host_resident: u64,
        pub above_budget: u64,
        pub capacity_free_mib: u64,
    }
    pub(crate) fn stats() -> Stats {
        let sum = |a: &[AtomicU64; DEVICES]| a.iter().map(|v| v.load(Relaxed)).sum();
        let cold = |i: usize| COLD.iter().map(|l| l.0[i].load(Relaxed)).sum();
        Stats {
            hits: LOOKUPS.iter().map(|l| l.0[0].load(Relaxed)).sum(),
            misses: LOOKUPS.iter().map(|l| l.0[1].load(Relaxed)).sum(),
            evictions: EVICTIONS.load(Relaxed),
            resident_experts: sum(&RESIDENT),
            capacity: sum(&CAPACITY),
            cold_from_cache: cold(0),
            cold_from_host: cold(1),
            cold_host_resident: cold(2),
            above_budget: (0..DEVICES)
                .map(|d| RESIDENT[d].load(Relaxed).saturating_sub(CAPACITY[d].load(Relaxed)))
                .sum(),
            capacity_free_mib: sum(&FREE_MIB),
        }
    }
}
pub(crate) use expert_cache::Stats as ExpertCacheStats;
pub(crate) fn expert_cache_stats() -> ExpertCacheStats {
    expert_cache::stats()
}

/// `/metrics` `decode_moe`: the decode MoE path chosen at boot and the resident
/// layers that ran each branch since then.
#[derive(Clone, Default, serde::Serialize)]
pub(crate) struct DecodeMoeStats {
    path: &'static str,
    resident_nowait_layers: u64,
    resident_nowait_fixup_layers: u64,
    resident_nowait_route_reads: u64,
    resident_nowait_plan_mismatches: u64,
    resident_wait_layers: u64,
    fetch_split: bool,
    fetch_split_layers: u64,
    fetch_split_late_experts: u64,
    fetch_split_first_launches: u64,
    fetch_split_late_launches: u64,
    fetch_split_joins: u64,
    fetch_split_skipped_no_fork: u64,
    /// Host time, only with `WW_STEP_TIMING=1` (0 otherwise).
    fetch_split_first_launch_ms: f64,
    fetch_split_late_launch_ms: f64,
    /// `WW_FETCH_EARLY=1` (in effect with the fetch split): marked layers and
    /// fetch copies that started after a mark.
    fetch_early: bool,
    fetch_early_layers: u64,
    fetch_early_copies: u64,
    /// `WW_FETCH_LATE_ONE=1`: one-launch late passes and late passes that
    /// fell back to today's launches.
    fetch_late_one: bool,
    fetch_late_one_passes: u64,
    fetch_late_one_fallbacks: u64,
    /// `WW_EXPERT_FLAT=1`: looping `project_flat` launches (up to two per resident
    /// pass; a projection within one wave launches `project` and is not counted).
    expert_flat: bool,
    expert_flat_launches: u64,
    /// `WW_EXPERT_GRID_FIT=1`.
    expert_grid_fit: bool,
    /// Only with `WW_STEP_TIMING=1` (0 otherwise).
    expert_grid_passes: u64,
    expert_grid_blocks_launched: u64,
    expert_grid_blocks_needed: u64,
    /// `WW_EXPERT_BALANCE` / `WW_BALANCE_PLAN` and the per-device expert
    /// counters (docs/notes/expert-balance-2026-12-12.md).
    #[serde(flatten)]
    balance: balance::Stats,
    /// `WW_RESIDENT_DISPATCH` (src/moe/dispatch.rs).
    #[serde(flatten)]
    dispatch: dispatch::Stats,
    /// The cold plan's `draft` list (`draft_pinned`).
    #[serde(flatten)]
    draft_pinned: draft_pinned::Stats,
}

pub(crate) fn decode_moe_stats() -> DecodeMoeStats {
    DecodeMoeStats {
        path: decode_moe_path().0,
        resident_nowait_layers: RESIDENT_NOWAIT_LAYERS.load(std::sync::atomic::Ordering::Relaxed),
        resident_nowait_fixup_layers: RESIDENT_NOWAIT_FIXUPS.load(std::sync::atomic::Ordering::Relaxed),
        resident_nowait_route_reads: RESIDENT_NOWAIT_ROUTE_READS.load(std::sync::atomic::Ordering::Relaxed),
        resident_nowait_plan_mismatches: RESIDENT_NOWAIT_PLAN_MISMATCHES.load(std::sync::atomic::Ordering::Relaxed),
        resident_wait_layers: RESIDENT_WAIT_LAYERS.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split: fetch_split(),
        fetch_split_layers: FETCH_SPLIT_LAYERS.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_late_experts: FETCH_SPLIT_LATE_EXPERTS.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_first_launches: FETCH_SPLIT_FIRST_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_late_launches: FETCH_SPLIT_LATE_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_joins: FETCH_SPLIT_JOINS.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_skipped_no_fork: FETCH_SPLIT_SKIPPED_NO_FORK.load(std::sync::atomic::Ordering::Relaxed),
        fetch_split_first_launch_ms: FETCH_SPLIT_FIRST_LAUNCH_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
        fetch_split_late_launch_ms: FETCH_SPLIT_LATE_LAUNCH_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6,
        fetch_early: fetch_early(),
        fetch_early_layers: FETCH_EARLY_LAYERS.load(std::sync::atomic::Ordering::Relaxed),
        fetch_early_copies: unsafe { ds_fetch_early_copies() },
        fetch_late_one: fetch_late_one(),
        fetch_late_one_passes: FETCH_LATE_ONE_PASSES.load(std::sync::atomic::Ordering::Relaxed),
        fetch_late_one_fallbacks: FETCH_LATE_ONE_FALLBACKS.load(std::sync::atomic::Ordering::Relaxed),
        expert_flat: unsafe { ds_expert_flat_on() != 0 },
        expert_flat_launches: unsafe { ds_expert_flat_launches() },
        expert_grid_fit: expert_grid_fit(),
        expert_grid_passes: EXPERT_GRID_PASSES.load(std::sync::atomic::Ordering::Relaxed),
        expert_grid_blocks_launched: EXPERT_GRID_BLOCKS_LAUNCHED.load(std::sync::atomic::Ordering::Relaxed),
        expert_grid_blocks_needed: EXPERT_GRID_BLOCKS_NEEDED.load(std::sync::atomic::Ordering::Relaxed),
        balance: balance::stats(),
        dispatch: dispatch::stats(),
        draft_pinned: draft_pinned::stats(),
    }
}

/// The decode MoE path the flags select, and the boot log line. The no-wait
/// branch has three silent vetoes (`forward_resident`): `WW_GPU_DISPATCH_VERIFY`,
/// `WW_EXPERT_STATS` and `WW_MOE_STATS`.
fn decode_moe_path_text(
    nowait: bool,
    device_dispatch: bool,
    verify: bool,
    expert_stats: bool,
    moe_stats: bool,
) -> (&'static str, String) {
    if !device_dispatch {
        let why = if nowait { "; WW_RESIDENT_NOWAIT=1 has no effect" } else { "" };
        return (
            "host",
            format!("decode MoE path: host dispatch (needs WW_GPU_DISPATCH=1 and WW_GPU_SLOT_TABLE=1 for the resident path){why}"),
        );
    }
    let vetoes: Vec<&str> = [
        (verify, "WW_GPU_DISPATCH_VERIFY=1"),
        (expert_stats, "WW_EXPERT_STATS"),
        (moe_stats, "WW_MOE_STATS=1"),
    ]
    .into_iter()
    .filter_map(|(on, flag)| on.then_some(flag))
    .collect();
    match (nowait, vetoes.is_empty()) {
        (true, true) => ("resident-nowait", "decode MoE path: resident no-wait (WW_RESIDENT_NOWAIT=1)".into()),
        (true, false) => (
            "resident-wait",
            format!(
                "decode MoE path: resident waiting; WW_RESIDENT_NOWAIT=1 is disabled by {}",
                vetoes.join(", ")
            ),
        ),
        (false, _) => ("resident-wait", "decode MoE path: resident waiting (WW_RESIDENT_NOWAIT unset)".into()),
    }
}

fn decode_moe_path() -> &'static (&'static str, String) {
    static PATH: std::sync::OnceLock<(&'static str, String)> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        decode_moe_path_text(
            resident_nowait(),
            gpu_dispatch() && gpu_slot_table(),
            gpu_dispatch_verify(),
            expert_stats::path().is_some(),
            crate::env::var("WW_MOE_STATS").as_deref() == Ok("1"),
        )
    })
}

/// Boot log: which decode MoE path the flags select (`Runtime::open`).
pub(crate) fn log_decode_moe_path() {
    eprintln!("{}", decode_moe_path().1);
    if expert_epilogue_fuse() {
        eprintln!("expert passes: split-K epilogues fused into the target projections, peer collect gathered by the finish (WW_EXPERT_EPILOGUE_FUSE=1)");
    }
    if crate::env::var("WW_DRAFT_EXPERT_GROUP").as_deref() == Ok("1") {
        eprintln!("drafter experts: descriptor write folded into the input rotation, split-K epilogues fused (WW_DRAFT_EXPERT_GROUP=1)");
    }
}

type BuildFn<'a> = dyn Fn(
        &mut Runtime,
        i32,
        *const f32,
        i32,
        bool,
        *mut c_void,
        *mut c_void,
        *mut i32,
        i32,
        *mut i32,
    ) -> Result<()>
    + 'a;

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn resident_nowait_layer<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    x: &Dev,
    batch: usize,
    packed: *mut f32,
    peer_work: Option<PeerWork>,
    peer_desc: Option<(
        *mut f32,
        PeerBuffers,
        *mut c_void,
        *mut c_void,
        *mut i32,
        *mut i32,
    )>,
    primary: (*mut c_void, *mut c_void, *mut i32, *mut i32),
    shape: (usize, usize, i32, i32),
    weighted: &mut Dev,
    mut shared_out: Dev,
    peer_id: i32,
    parallel: bool,
    build: &BuildFn<'_>,
) -> Result<Option<Dev>> {
    let primary_id = rt.device;
    let (jobs, rows, counts, dest) = primary;
    let (max_jobs, max_rows, splits, fused) = shape;
    let sync_free = sync_free_layer(layer, batch);
    let mut compact = if sync_free && peer_desc.is_some() {
        Some(collect_dest(rt, primary_id, max_rows)?)
    } else { None };
    if sync_free {
        let cache = rt.moe_cache.device(primary_id)?;
        let peer = if parallel { peer_id } else { -1 };
        cache.prepare_storage("cpu-publisher", |bytes| unsafe {
            ds_cpuexp_prepare_dev(primary_id, peer, bytes)
        })?;
    }
    // 1. Device builds (missing experts left out) and the counts mirrors.
    build(
        rt,
        primary_id,
        packed,
        if parallel { 0 } else { -1 },
        false,
        jobs,
        rows,
        counts,
        1,
        dest,
    )?;
    if !sync_free {
        cuda(unsafe { ds_desc_counts_begin(primary_id, counts) })?;
    }
    if let Some((pp, _, pj, pr, pc, pd)) = &peer_desc {
        build(rt, peer_id, *pp, 1, true, *pj, *pr, *pc, 1, *pd)?;
        if !sync_free {
            cuda(unsafe { ds_desc_counts_begin(peer_id, *pc) })?;
        }
    }
    // Sync-free: publish the slot-less routes to the CPU pool right away, so
    // it computes them while the GPUs run the resident experts.
    let cpu_slot = match layer {
        Layer::Backbone(index) if sync_free => Some(index as i32),
        _ => None,
    };
    let published = if let Some(slot) = cpu_slot {
        let base = frequency_index(Key(layer, 0, SlotFormat::Full));
        let table_p = unsafe { (rt.moe_cache.device(primary_id)?.slot_table as *const u64).add(base) };
        let table_q = if parallel {
            unsafe { (rt.moe_cache.device(peer_id)?.slot_table as *const u64).add(base) }
        } else {
            ptr::null()
        };
        cuda(unsafe {
            ds_cpuexp_publish_dev(
                slot,
                packed,
                batch as i32,
                E as i32,
                K as i32,
                table_p.cast(),
                table_q.cast(),
                if parallel { 0 } else { -1 },
                device_div(),
                x.as_ptr(),
                primary_id,
                peer_id,
            )
        })?;
        Some(published_cpu_job(primary_id, slot))
    } else { None };
    // 2. Expert kernels on both devices at the upper bounds.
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
    // Promotion may evict slots. Both devices must have submitted the
    // kernels that consume this layer's descriptor snapshot first.
    if cpu_slot.is_some() && promote_limit() > 0 {
        sync_free_promote(rt, primary_id, if parallel { Some(peer_id) } else { None })?;
    }
    if let Some(job) = published {
        if let (Some(work), Some((_, buffers, _, _, pc, pd))) = (&peer_work, &peer_desc) {
            let link = work.0;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            let mut compact = compact.take().unwrap();
            compact.prepare(link)?;
            cuda(unsafe {
                ds_moe_peer_collect_dev_n(
                    link,
                    buffers.output,
                    compact.as_mut_ptr(),
                    *pd,
                    *pc,
                    max_rows as i32,
                    weighted.as_mut_ptr(),
                )
            })?;
            retire_collect(rt, primary_id, compact)?;
        }
        drop(peer_work);
        cuda(unsafe {
            ds_cpuexp_combine_dev(job.slot, max_rows as i32, K as i32, weighted.as_mut_ptr(), primary_id)
        })?;
        job.complete();
        cpu_experts_report();
        cuda(unsafe {
            ds_moe_finish(
                weighted.as_ptr(),
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        })?;
        return Ok(Some(shared_out));
    }
    // The upper-bound destination serves only the CPU-published collect above.
    if let Some(unused) = compact.take() {
        give_back_collect(rt, primary_id, unused)?;
    }
    // 3. Counts: ready as soon as the builders ran, long before the kernels end.
    let t = crate::runtime::phase::start();
    let mut pcnt = [0i32; 4];
    crate::decode_graph::host_sync(crate::decode_graph::HostSync::BuilderCounts)?;
    cuda(unsafe { ds_desc_counts_wait(primary_id, pcnt.as_mut_ptr()) })?;
    let mut rcnt = [0i32; 4];
    if peer_desc.is_some() {
        crate::decode_graph::host_sync(crate::decode_graph::HostSync::BuilderCounts)?;
        cuda(unsafe { ds_desc_counts_wait(peer_id, rcnt.as_mut_ptr()) })?;
    }
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    // No-wait passes launch the bound (the host has no routes before the
    // launch); count them against the builders' real jobs (`counts[1]`).
    if step_timing_on() {
        record_expert_grid(max_jobs, pcnt[1].max(0) as usize, splits);
        if peer_desc.is_some() {
            record_expert_grid(max_jobs, rcnt[1].max(0) as usize, splits);
        }
    }
    let mut peer_rows = rcnt[0] as usize;
    // 4. Routes on the host, every layer, for the same LFU bookkeeping as the
    //    waiting path: one touch per resident routed expert and an upload per
    //    missing one (`acquire_routed`). F2 touched only the missing experts:
    //    resident hits were never counted, LFU evicted hot experts and coding
    //    fills rose x1.6. The counts above sit behind the builders, which sit
    //    behind the router read-back on the same stream, so this read does not
    //    wait again, and the expert kernels are already queued: the touches
    //    run while the GPUs compute. Then the fix-up for the routes whose
    //    expert had no slot: upload, run the rows.
    let t = crate::runtime::phase::start();
    let packed_host = rt
        .moe_cache
        .device(primary_id)?
        .router
        .scores(batch * K * 2)?
        .to_vec();
    RESIDENT_NOWAIT_ROUTE_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let routes = routes_from_gpu::<E, K>(&packed_host, batch)?;
    crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
    if pcnt[2] > 0 || rcnt[2] > 0 {
        RESIDENT_NOWAIT_FIXUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        crate::runtime::phase::count(crate::runtime::phase::ACQ_MISS);
    }
    {
        let weights = rt.weights.clone();
        let swapped = matches!(layer, Layer::Backbone(l) if rt.swapped_roles(l));
        let sides: Vec<(i32, bool, bool)> = if parallel {
            vec![(primary_id, true, false), (peer_id, false, true)]
        } else {
            vec![(primary_id, true, false)]
        };
        for (device, primary_side, staged) in sides {
            // Planned before the acquires change the residency: `missing` is
            // what the builder (which read the slot table) left out.
            let (experts, missing) = {
                let cache = rt.moe_cache.device(device)?;
                nowait_side_plan(
                    &routes,
                    |e| !parallel || (on_primary(e) != swapped) == primary_side,
                    |e| cache.slots.contains_key(&layer.full(e)),
                )
            };
            // The fix-up runs from this host plan; the builder counted the
            // routes it left out from the device slot table (`counts[2]`).
            // They must agree, or the host map and the table disagree.
            let device_missing = if primary_side { pcnt[2] } else { rcnt[2] };
            if missing.len() as i64 != i64::from(device_missing) {
                let n = RESIDENT_NOWAIT_PLAN_MISMATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if n < 20 {
                    eprintln!(
                        "resident no-wait: plan mismatch on device {device} (backbone layer {}): host plan {} slot-less routes, device builder {device_missing}",
                        match layer {
                            Layer::Backbone(index) => index as i64,
                            _ => -1,
                        },
                        missing.len()
                    );
                }
            }
            if experts.is_empty() {
                continue;
            }
            cuda(unsafe { cudaSetDevice(device) })?;
            let result = (|| -> Result<()> {
                let cache = rt.moe_cache.device(device)?;
                let group_start = cache.clock;
                cache.acquire_routed(
                    layer,
                    &experts,
                    lazy_capacity(),
                    |c| c.capacity(SLOT_BYTES),
                    |c, key, capacity, group_start| c.acquire(&weights, key, capacity, group_start),
                )?;
                if missing.is_empty() {
                    return Ok(());
                }
                let mut fjobs = Vec::new();
                let mut frows = Vec::with_capacity(missing.len());
                let mut dests = Vec::new();
                let mut begin = 0;
                while begin < missing.len() {
                    let expert = missing[begin].expert;
                    let count = missing[begin..].partition_point(|r| r.expert == expert);
                    let slot = cache.slots[&layer.full(expert)].0;
                    for start in (0..count).step_by(16) {
                        fjobs.push(Job {
                            expert: slot,
                            begin: (frows.len() + start) as i32,
                            count: (count - start).min(16) as i32,
                        });
                    }
                    for r in &missing[begin..begin + count] {
                        let output = if staged {
                            let o = peer_rows + frows.len();
                            dests.push((r.token * K + r.rank) as i32);
                            o
                        } else {
                            r.token * K + r.rank
                        };
                        frows.push(RoutedRow {
                            expert: slot,
                            token: r.token as i32,
                            output: output as i32,
                            weight: half::f16::from_f32(r.weight).to_f32(),
                        });
                    }
                    begin += count;
                }
                let (xp, out) = match &peer_desc {
                    Some((_, b, ..)) if staged => (b.x.cast_const(), b.output),
                    _ => (x.as_ptr(), weighted.as_mut_ptr()),
                };
                let bytes = frows.len()
                    * ((splits as usize * HIDDEN + 2 * INTER) * size_of::<f32>()
                        + HIDDEN * 2
                        + size_of::<RoutedRow>())
                    + fjobs.len() * size_of::<Job>();
                cache.ensure_scratch(bytes, group_start)?;
                let mut scratch = cache.scratch as *mut c_void;
                let status = unsafe {
                    ds_moe_run_dev(
                        &mut scratch,
                        &mut cache.scratch_bytes,
                        fjobs.as_ptr(),
                        fjobs.len() as i32,
                        frows.as_ptr(),
                        frows.len() as i32,
                        xp,
                        out,
                        0,
                        splits,
                        cache.inline_metadata.into(),
                        fused,
                        0,
                        0,
                    )
                };
                cache.scratch = scratch as usize;
                cuda(status)?;
                if staged {
                    if let Some((_, _, _, _, _, pd)) = &peer_desc {
                        cuda(unsafe {
                            ds_moe_copy_h2d_async(
                                pd.add(peer_rows) as *mut c_void,
                                dests.as_ptr().cast(),
                                dests.len() * size_of::<i32>(),
                            )
                        })?;
                        // The pageable source is consumed when the async copy returns.
                        peer_rows += dests.len();
                    }
                }
                Ok(())
            })();
            cuda(unsafe { cudaSetDevice(primary_id) })?;
            result?;
        }
    }
    // 5. Collect the peer's rows into their slots, then finish.
    if let (Some(work), Some((_, buffers, _, _, _, pd))) = (&peer_work, &peer_desc) {
        let link = work.0;
        cuda(unsafe { ds_moe_peer_end(link) })?;
        if peer_rows > 0 {
            let mut compact = collect_dest(rt, primary_id, peer_rows)?;
            compact.prepare(link)?;
            cuda(unsafe {
                ds_moe_peer_collect_dev(
                    link,
                    buffers.output,
                    compact.as_mut_ptr(),
                    *pd,
                    peer_rows as i32,
                    weighted.as_mut_ptr(),
                )
            })?;
            retire_collect(rt, primary_id, compact)?;
        }
    }
    drop(peer_work);
    cuda(unsafe {
        ds_moe_finish(
            weighted.as_ptr(),
            shared_out.as_mut_ptr(),
            shared_out.len(),
            K as i32,
        )
    })?;
    Ok(Some(shared_out))
}

/// `WW_GPU_DISPATCH_VERIFY=1`: build the decode descriptors on the GPU from
/// the host routes and the slot table, and compare them with the host build.
pub(crate) fn gpu_dispatch_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_GPU_DISPATCH_VERIFY").as_deref() == Ok("1"))
}

/// Upload the host routes as (expert bits, weight) pairs in token order, run
/// the device build for one device's partition and compare it with what the
/// host dispatch would build for the same routes.
fn verify_device_build<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    routes: &[Route],
    batch: usize,
    parity: i32,
    staged: bool,
) -> Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static CHECKS: AtomicU64 = AtomicU64::new(0);
    static BAD: AtomicU64 = AtomicU64::new(0);
    let device = rt.device;
    let cache = rt.moe_cache.device(device)?;
    if cache.slot_table.is_null() {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED
            .call_once(|| eprintln!("gpu dispatch verify: device {device} has no slot table yet"));
        return Ok(());
    }
    // The kernel indexes the table by expert within this layer.
    let table = unsafe {
        (cache.slot_table as *const u64).add(frequency_index(Key(layer, 0, SlotFormat::Full)))
    } as *const c_void;
    // Packed host routes, token-major with the token's K experts in ascending order.
    let mut packed = vec![0f32; batch * K * 2];
    let mut per_token: Vec<Vec<&Route>> = vec![Vec::new(); batch];
    for r in routes {
        per_token[r.token].push(r);
    }
    for (t, list) in per_token.iter_mut().enumerate() {
        list.sort_by_key(|r| r.expert);
        for (k, r) in list.iter().enumerate() {
            packed[(t * K + k) * 2] = f32::from_bits(r.expert as u32);
            packed[(t * K + k) * 2 + 1] = r.weight;
        }
    }
    let packed_dev = rt.to_device(&packed)?;
    let max_rows = batch * K;
    let job_size = 16;
    let jobs_dev = rt.buffer((max_rows * size_of::<Job>()).div_ceil(4))?;
    let rows_dev = rt.buffer((max_rows * size_of::<RoutedRow>()).div_ceil(4))?;
    let mut counts_dev = rt.buffer(4)?;
    cuda(unsafe {
        ds_moe_build_decode(
            packed_dev.as_ptr(),
            batch as i32,
            E as i32,
            K as i32,
            table,
            parity,
            device_div(),
            staged.into(),
            job_size,
            jobs_dev.as_ptr() as *mut c_void,
            rows_dev.as_ptr() as *mut c_void,
            counts_dev.as_mut_ptr() as *mut i32,
            0,
            0,
            0,
            ptr::null_mut(),
        )
    })?;
    let counts = rt.to_host(&counts_dev)?;
    let (n_rows, n_jobs, missing) = (
        counts[0].to_bits() as i32,
        counts[1].to_bits() as i32,
        counts[2].to_bits() as i32,
    );
    // Expected rows: the host's partition in expert-major, token-ascending order.
    let mut expected: Vec<&Route> = routes
        .iter()
        .filter(|r| parity < 0 || on_primary(r.expert) == (parity == 0))
        .collect();
    expected.sort_by_key(|r| (r.expert, r.token));
    let rows_host = rt.to_host(&rows_dev)?;
    let rows_bytes: &[u8] =
        unsafe { std::slice::from_raw_parts(rows_host.as_ptr().cast(), rows_host.len() * 4) };
    let mut bad = 0u64;
    if n_rows as usize != expected.len() {
        bad += 1;
    } else {
        let cache = rt.moe_cache.device(device)?;
        for (i, r) in expected.iter().enumerate() {
            let off = i * size_of::<RoutedRow>();
            let rec = &rows_bytes[off..off + size_of::<RoutedRow>()];
            let expert_ptr = u64::from_ne_bytes(rec[0..8].try_into().unwrap());
            let token = i32::from_ne_bytes(rec[8..12].try_into().unwrap());
            let output = i32::from_ne_bytes(rec[12..16].try_into().unwrap());
            let weight = f32::from_ne_bytes(rec[16..20].try_into().unwrap());
            let slot = cache
                .slots
                .get(&layer.full(r.expert))
                .map_or(0, |(s, _)| *s as u64);
            let want_output = if staged {
                i as i32
            } else {
                (r.token * K + r.rank) as i32
            };
            let want_weight = half::f16::from_f32(r.weight).to_f32();
            if expert_ptr != slot
                || token != r.token as i32
                || output != want_output
                || weight.to_bits() != want_weight.to_bits()
            {
                if bad == 0 {
                    eprintln!(
                        "gpu dispatch verify mismatch: row {i} expert {} got ptr {expert_ptr:#x} token {token} output {output} weight {weight:e}; want ptr {slot:#x} token {} output {want_output} weight {want_weight:e}",
                        r.expert, r.token
                    );
                }
                bad += 1;
            }
        }
    }
    let expected_jobs: usize = {
        let mut n = 0;
        let mut i = 0;
        while i < expected.len() {
            let e = expected[i].expert;
            let mut j = i;
            while j < expected.len() && expected[j].expert == e {
                j += 1;
            }
            n += (j - i).div_ceil(job_size as usize);
            i = j;
        }
        n
    };
    if n_jobs as usize != expected_jobs {
        bad += 1;
    }
    let checks = CHECKS.fetch_add(1, Relaxed) + 1;
    let total_bad = BAD.fetch_add(bad, Relaxed) + bad;
    if bad > 0 || checks == 1 || checks % 400 == 0 {
        eprintln!(
            "gpu dispatch verify: layer {:?} parity {parity} rows {n_rows}/{} jobs {n_jobs}/{expected_jobs} missing {missing} bad {bad}; cumulative checks {checks} bad {total_bad}",
            frequency_index(Key(layer, 0, SlotFormat::Full)) / EXPERTS,
            expected.len()
        );
    }
    Ok(())
}

/// `WW_ROUTER_VERIFY=1`: also run the CPU router and log how the GPU routes differ.
fn router_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_ROUTER_VERIFY").as_deref() == Ok("1"))
}

fn compare_routes(gpu: &[Route], cpu: &[Route], layer: Layer, batch: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static TOKENS: AtomicU64 = AtomicU64::new(0);
    static SET_DIFF: AtomicU64 = AtomicU64::new(0);
    static ORDER_DIFF: AtomicU64 = AtomicU64::new(0);
    static MAX_DW: std::sync::Mutex<f32> = std::sync::Mutex::new(0.0);
    let per_token = |routes: &[Route]| {
        let mut by_token: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); batch];
        for r in routes {
            by_token[r.token].push((r.rank, r.expert, r.weight));
        }
        for t in &mut by_token {
            t.sort_unstable_by_key(|v| v.0);
        }
        by_token
    };
    let (g, c) = (per_token(gpu), per_token(cpu));
    let mut set_diff = 0;
    let mut order_diff = 0;
    let mut max_dw = 0.0f32;
    for (gt, ct) in g.iter().zip(&c) {
        let mut ge: Vec<usize> = gt.iter().map(|v| v.1).collect();
        let mut ce: Vec<usize> = ct.iter().map(|v| v.1).collect();
        if gt.iter().map(|v| v.1).ne(ct.iter().map(|v| v.1)) {
            order_diff += 1;
        }
        ge.sort_unstable();
        ce.sort_unstable();
        if ge != ce {
            set_diff += 1;
        } else {
            for (a, b) in gt.iter().zip(ct) {
                // Same expert set: compare weights expert by expert.
                if let Some(bw) = ct.iter().find(|v| v.1 == a.1) {
                    max_dw = max_dw.max((a.2 - bw.2).abs());
                }
                let _ = b;
            }
        }
    }
    let tokens = TOKENS.fetch_add(batch as u64, Relaxed) + batch as u64;
    let sets = SET_DIFF.fetch_add(set_diff, Relaxed) + set_diff;
    let orders = ORDER_DIFF.fetch_add(order_diff, Relaxed) + order_diff;
    let mut dw = MAX_DW.lock().unwrap();
    *dw = dw.max(max_dw);
    if set_diff > 0 || matches!(layer, Layer::Backbone(39)) {
        eprintln!(
            "router verify: layer {:?} tokens {batch} set_diff {set_diff} order_diff {order_diff} max_dw {max_dw:.3e}; cumulative tokens {tokens} set_diff {sets} order_diff {orders} max_dw {:.3e}",
            frequency_index(Key(layer, 0, SlotFormat::Full)) / EXPERTS,
            *dw
        );
    }
}

/// Expert-major order plus per-token rank, shared by the CPU and GPU routers.
fn order_routes<const E: usize>(output: Vec<Route>, batch: usize) -> Vec<Route> {
    // Expert-major, token-ascending order. Each token selects distinct
    // experts, so a stable counting sort by expert equals sorting by
    // (expert, token) and avoids a serial comparison sort of every prompt row.
    let mut output = sort_by_expert::<E>(output);
    // Match the original expert-major sequential accumulation, including when
    // a token's routes span multiple groups or its expert slot is evicted.
    let mut counts = vec![0; batch];
    for route in &mut output {
        route.rank = counts[route.token];
        counts[route.token] += 1;
    }
    output
}

/// Decode the GPU router's (expert bits, weight) pairs.
fn routes_from_gpu<const E: usize, const K: usize>(
    packed: &[f32],
    batch: usize,
) -> Result<Vec<Route>> {
    ensure!(packed.len() == batch * K * 2, "GPU router shape mismatch");
    let mut output = Vec::with_capacity(batch * K);
    for (token, row) in packed.chunks_exact(K * 2).enumerate() {
        for pair in row.chunks_exact(2) {
            let expert = pair[0].to_bits() as usize;
            ensure!(expert < E, "GPU router produced expert {expert}");
            output.push(Route {
                expert,
                token,
                rank: 0,
                weight: pair[1],
            });
        }
    }
    Ok(order_routes::<E>(output, batch))
}

fn sort_by_expert<const E: usize>(routes: Vec<Route>) -> Vec<Route> {
    let mut starts = vec![0usize; E + 1];
    for r in &routes {
        starts[r.expert + 1] += 1;
    }
    for e in 0..E {
        starts[e + 1] += starts[e];
    }
    let mut sorted = vec![Route::default(); routes.len()];
    for r in routes {
        sorted[starts[r.expert]] = r;
        starts[r.expert] += 1;
    }
    sorted
}

fn shared(rt: &mut Runtime, base: &str, x: &Dev, batch: usize) -> Result<Dev> {
    let mut gate = rt.linear_dev(&format!("{base}.shared_experts.w1.weight"), x, batch, 1)?;
    let up = rt.linear_dev_reuse(&format!("{base}.shared_experts.w3.weight"), x, batch, 1)?;
    ensure!(
        gate.len() == batch * INTER && gate.len() == up.len(),
        "shared expert shape mismatch"
    );
    cuda(unsafe { ds_moe_shared_swiglu(gate.as_mut_ptr(), up.as_ptr(), gate.len()) })?;
    rt.linear_dev(&format!("{base}.shared_experts.w2.weight"), &gate, batch, 1)
}

/// The decode graph segment of backbone `layer` (`WW_DECODE_GRAPH=1`, see
/// `decode_graph`): exactly the eager sequence of `forward_layers` and
/// `forward_resident` from the attention-branch expand to the shared expert,
/// over `batch` (bucket) rows: expand and FFN prepare (fused or not, as
/// `WW_FUSE_RESIDUAL` selects), router GEMM, top-k,
/// read-back start, shared expert. Returns the FFN input, logits, packed
/// routes and shared-expert output pointers (all arena transients).
pub(crate) fn graph_ffn_segment(
    rt: &mut Runtime,
    layer: usize,
    h: &mut Dev,
    y: &Dev,
    mix: &mut Dev,
    batch: usize,
) -> Result<[*mut f32; 4]> {
    use crate::model::residual;
    let stem = format!("layers.{layer}");
    let mut x = if residual::fuse_residual() {
        residual::expand_prepare(rt, &stem, "ffn", h, y, mix, batch)?
    } else {
        residual::expand(rt, h, y, mix, batch)?;
        residual::prepare(rt, &stem, "ffn", h, mix, batch)?
    };
    let base = Layer::Backbone(layer).base();
    let mut logits = rt.linear_dev(&format!("{base}.gate.weight"), &x, batch, 1)?;
    let bias = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let mut packed = rt.buffer(batch * TOP_K * 2)?;
    cuda(unsafe {
        ds_moe_route_topk(
            logits.as_ptr(),
            bias,
            batch as i32,
            EXPERTS as i32,
            TOP_K as i32,
            packed.as_mut_ptr(),
        )
    })?;
    rt.moe_cache
        .device(rt.device)?
        .router
        .start_ptr(packed.as_ptr(), batch * TOP_K * 2, false)?;
    let mut shared_out = shared(rt, &base, &x, batch)?;
    Ok([
        x.as_mut_ptr(),
        logits.as_mut_ptr(),
        packed.as_mut_ptr(),
        shared_out.as_mut_ptr(),
    ])
}

/// Whether backbone decode layers take the resident path that consumes a
/// decode graph entry (the static half of `forward_resident`'s gate).
pub(crate) fn decode_graph_eligible(rt: &mut Runtime) -> Result<bool> {
    if !(gpu_dispatch() && gpu_slot_table()) {
        return Ok(false);
    }
    let device = rt.device;
    let cache = rt.moe_cache.device(device)?;
    Ok(!cache.cuda_graph && cache.fused && (!cache.parallel || cache.staged))
}

/// Address of `device`'s pinned router read-back buffer (a decode graph
/// captures it as its copy destination).
pub(crate) fn router_host(rt: &mut Runtime, device: i32) -> Result<usize> {
    Ok(rt.moe_cache.device(device)?.router.host as usize)
}

#[derive(Clone, Copy)]
struct PeerBuffers {
    x: *mut f32,
    output: *mut f32,
    /// `x` holds half values (an S8B prompt activation staged at half width).
    half: bool,
}

#[repr(i32)]
#[derive(Clone, Copy)]
pub(crate) enum PeerStorage {
    Routes,
    EarlyInput,
    Staging,
    PeerMetadata,
    PrimaryMetadata,
}

impl DeviceCache {
    fn prepare_storage(
        &mut self,
        resource: &'static str,
        mut prepare: impl FnMut(&mut usize) -> i32,
    ) -> Result<()> {
        let mut bytes = 0;
        let code = prepare(&mut bytes);
        if code != CUDA_ERROR_MEMORY_ALLOCATION {
            cuda(code)?;
            // Native growth sets `bytes`; the size was not known before it.
            return if bytes > 0 { self.keep_floor(resource, 0, self.clock) } else { Ok(()) };
        }
        let _ = cuda(code);
        let before = self.slots.len();
        let recovered = self.recover_allocation(resource, bytes, self.clock);
        let evicted = before.saturating_sub(self.slots.len());
        if let Err(e) = recovered {
            crate::scratch_recovery::note(resource, self.device, bytes, evicted, false);
            return Err(e);
        }
        let result = cuda(prepare(&mut bytes));
        crate::scratch_recovery::note(resource, self.device, bytes, evicted, result.is_ok());
        result?;
        self.keep_floor(resource, 0, self.clock)
    }

    fn prepare_peer(
        &mut self,
        link: *mut c_void,
        kind: PeerStorage,
        half: *const c_void,
        count: usize,
        rows: usize,
    ) -> Result<()> {
        let resource = match kind {
            PeerStorage::Routes => "peer-routes",
            PeerStorage::EarlyInput => "peer-early-input",
            PeerStorage::Staging => "peer-staging",
            PeerStorage::PeerMetadata => "peer-reduction-metadata",
            PeerStorage::PrimaryMetadata => "primary-collect-metadata",
        };
        self.prepare_storage(resource, |bytes| unsafe {
            ds_moe_peer_prepare(link, kind, half, count, rows, bytes)
        })
    }
}

struct Dispatch<'a> {
    weights: &'a Weights,
    layer: Layer,
    x: *const f32,
    /// The owner's activation already rounded to half (S8B prompt groups
    /// round it anyway); null when the layer does not stage at half width.
    x_half: *const c_void,
    weighted: *mut f32,
    top_k: usize,
    recipe_eligible: bool,
    cuda_graph: bool,
}
// The pointers address buffers that outlive the dispatch; the two device
// placements only read them (kernel arguments), so one dispatch can drive
// both devices' threads.
unsafe impl Sync for Dispatch<'_> {}

impl Dispatch<'_> {
    fn run_group(
        &self,
        device: &mut DeviceCache,
        routes: &[Route],
        capacity: usize,
        splits: i32,
        staged: Option<PeerBuffers>,
    ) -> Result<()> {
        // Pinned cold experts of a wide prompt group get their own descriptor
        // lists and run on the device's side stream next to the hot group;
        // `WW_COLD_RESIDENT_FIRST=1` runs those with a resident slot copy in
        // the hot group instead (`group_lists`).
        let recipe = self.recipe_eligible && device.recipe_prefill;
        let job_size = if recipe { 128 } else { 16 };
        let split_cold = recipe && cold_prompt() && !cold_experts().is_empty();
        let mode = if split_cold { cold_resident_first() } else { ColdResidentFirst::Off };
        let group_start = device.clock;
        // Keys borrowed by an earlier group that failed before its end.
        device.borrowed.clear();
        let GroupLists {
            jobs,
            rows,
            cold,
            cold_from_cache,
            cold_from_host,
            cold_host_resident,
            borrowed,
        } = group_lists(
            device,
            self.layer,
            routes,
            self.top_k,
            staged.is_some(),
            job_size,
            split_cold,
            mode,
            |key| cold_experts().get(&key).copied(),
            DeviceCache::peek_full,
            |device, key| device.acquire_for_group(self.weights, key, capacity, group_start, recipe),
        )?;
        if split_cold {
            for _ in 0..cold_from_host {
                crate::runtime::phase::count(crate::runtime::phase::COLD_HITS);
            }
            crate::runtime::phase::count_cold(cold_from_cache, cold_from_host, cold_host_resident);
            expert_cache::cold(device.device, cold_from_cache, cold_from_host, cold_host_resident);
        }
        // Until the kernels below are issued, nothing may evict the slots
        // taken without an LFU stamp (scratch / cold-stream recovery evicts
        // slots older than `group_start`).
        // On every exit, errors included: a failed group must not leave its
        // slots unevictable for the decode steps until the next wide group.
        device.with_borrowed(borrowed, |device| {
            let _cold_range = crate::runtime::phase::range(c"ep_cold");
            if !cold.is_empty() {
                device.ensure_cold_stream(group_start)?;
                let (x_ptr, x_half) = self.input(staged, recipe);
                let out_ptr = staged.map_or(self.weighted, |p| p.output);
                // Batches of at most a ring's worth of experts: DMA them into the
                // ring on the copy stream, then run their S8B group from VRAM on
                // the side stream; the next batch's copies overlap this batch's kernels.
                for batch in cold.chunks(cold_ring() as usize) {
                    let pinned: Vec<*const c_void> =
                        batch.iter().map(|(p, _, _)| *p as *const c_void).collect();
                    let mut slots: Vec<*mut c_void> = vec![ptr::null_mut(); batch.len()];
                    cuda(unsafe {
                        ds_cold_stage(
                            device.cold_stream,
                            pinned.as_ptr(),
                            batch.len() as i32,
                            slots.as_mut_ptr(),
                        )
                    })?;
                    let mut bjobs = Vec::new();
                    let mut brows = Vec::new();
                    for ((_, ejobs, erows), slot) in batch.iter().zip(&slots) {
                        let base = brows.len() as i32;
                        let slot = *slot as usize;
                        bjobs.extend(ejobs.iter().map(|j| Job {
                            expert: slot,
                            begin: j.begin + base,
                            count: j.count,
                        }));
                        brows.extend(erows.iter().map(|r| RoutedRow { expert: slot, ..*r }));
                    }
                    #[cfg(feature = "recipe-prefill")]
                    device.prepare_cold_scratch(bjobs.len(), brows.len(), group_start)?;
                    cuda(unsafe {
                        ds_recipe_group_cold(
                            device.cold_stream,
                            bjobs.as_ptr(),
                            bjobs.len() as i32,
                            brows.as_ptr(),
                            brows.len() as i32,
                            x_ptr,
                            x_half,
                            out_ptr,
                            cold_ctas(),
                            batch.len() as i32,
                        )
                    })?;
                }
                if jobs.is_empty() {
                    return Ok(());
                }
            }
            drop(_cold_range);
            #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_mut))]
            let mut bytes = rows.len()
                * ((splits as usize * HIDDEN + 2 * INTER) * size_of::<f32>()
                    + HIDDEN * 2
                    + size_of::<RoutedRow>())
                + jobs.len() * size_of::<Job>();
            #[cfg(feature = "recipe-prefill")]
            if recipe {
                bytes = unsafe { ds_recipe_scratch_bytes(jobs.len() as i32, rows.len() as i32, false) };
            }
            device.ensure_scratch(bytes, group_start)?;
            let _hot_range = crate::runtime::phase::range(c"ep_hot");
            if crate::runtime::act_trace_on() {
                eprintln!(
                    "moe-group {} device {} jobs {} rows {} splits {splits} job_size {job_size} recipe {recipe} fused {} packed {} mcg {} inline {} graph {} staged {} capacity {capacity}",
                    match self.layer {
                        Layer::Backbone(l) => format!("backbone {l}"),
                        Layer::Draft(s) => format!("draft {s}"),
                    },
                    device.device,
                    jobs.len(),
                    rows.len(),
                    device.fused,
                    device.packed_decode,
                    matches!(self.layer, Layer::Draft(_)),
                    device.inline_metadata,
                    self.cuda_graph && !recipe,
                    staged.is_some(),
                );
            }
            let mut scratch = device.scratch as *mut c_void;
            let (hot_x, hot_x_half) = self.input(staged, recipe);
            let status = unsafe {
                ds_moe_run_dev(
                    &mut scratch,
                    &mut device.scratch_bytes,
                    jobs.as_ptr(),
                    jobs.len() as i32,
                    rows.as_ptr(),
                    rows.len() as i32,
                    hot_x as *const f32,
                    staged.map_or(self.weighted, |p| p.output),
                    i32::from(matches!(self.layer, Layer::Draft(_))),
                    splits,
                    device.inline_metadata.into(),
                    if recipe {
                        3
                    } else if device.fused {
                        1 + i32::from(device.packed_decode)
                    } else {
                        0
                    },
                    (self.cuda_graph && !recipe).into(),
                    hot_x_half,
                )
            };
            device.scratch = scratch as usize;
            cuda(status)
        })
    }

    /// The activation a group reads and whether it is half: the peer's staged
    /// copy as staged, the owner's half copy for S8B groups when present.
    fn input(&self, staged: Option<PeerBuffers>, recipe: bool) -> (*const c_void, i32) {
        match staged {
            Some(p) => (p.x.cast_const().cast(), i32::from(p.half)),
            None if recipe && !self.x_half.is_null() => (self.x_half, 1),
            None => (self.x.cast(), 0),
        }
    }
}

// Each group respects the slot capacity and contains at most 16 rows per MMA
// job. Compute its split-K once before distributing jobs across the cards.
fn group_shape(routes: &[Route], max_experts: usize) -> (usize, usize) {
    routes[..routes.len().min(MAX_GROUP_ROWS)]
        .chunk_by(|a, b| a.expert == b.expert)
        .take(max_experts)
        .fold((0, 0), |(rows, jobs), group| {
            (rows + group.len(), jobs + group.len().div_ceil(16))
        })
}

// Prefix snapshots must reproduce the same arithmetic at any physical slot limit.
fn logical_plan(routes: &[Route], verification: bool) -> (usize, i32) {
    let (rows, jobs) = group_shape(routes, MAX_GROUP_EXPERTS);
    let splits = if verification || jobs < 32 { 8 } else { 2 };
    (rows, splits)
}

// The staged peer buffers are device pointers owned by the peer link; a
// placement is driven by exactly one thread at a time.
unsafe impl Send for Placement {}

struct Placement {
    device: i32,
    capacity: usize,
    queried: usize,
    uploads_before: usize,
    staged: Option<PeerBuffers>,
    completed_rows: usize,
}

impl Placement {
    fn prepare(
        cache: &mut DeviceCache,
        layer: Layer,
        owned: &[Route],
        select: bool,
    ) -> Result<Self> {
        if select {
            cuda(unsafe { cudaSetDevice(cache.device) })?;
        }
        let query = !owned.is_empty() && !cache.can_reuse_capacity(layer, owned);
        Ok(Self {
            device: cache.device,
            capacity: if query {
                cache.capacity(SLOT_BYTES)?
            } else {
                cache.slots.len().max(1)
            },
            queried: usize::from(query),
            uploads_before: cache.uploads,
            staged: None,
            completed_rows: 0,
        })
    }

    fn run(
        &mut self,
        device: &mut DeviceCache,
        dispatch: &Dispatch<'_>,
        mut rows: &[Route],
        splits: i32,
        select: bool,
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        if select {
            cuda(unsafe { cudaSetDevice(self.device) })?;
        }
        let whole = dispatch.recipe_eligible
            && device.recipe_prefill
            && cold_prompt()
            && !cold_experts().is_empty()
            && whole_groups();
        // `WW_PROMPT_GROUPS=N` (default 1): split the whole-layer group into N
        // slices at expert boundaries so the GPU starts on the first slice
        // while the host still builds the rest.
        let slices = prompt_groups();
        let total = rows.len();
        while !rows.is_empty() {
            let n = if whole && slices > 1 {
                let target = total.div_ceil(slices).max(1);
                let mut n = 0;
                for group in rows.chunk_by(|a, b| a.expert == b.expert) {
                    if n > 0 && n + group.len() > target {
                        break;
                    }
                    n += group.len();
                }
                n.max(1)
            } else if whole {
                rows.len()
            } else {
                group_shape(rows, self.capacity).0
            };
            let staged = self.staged.map(|p| PeerBuffers {
                x: p.x,
                output: unsafe { p.output.add(self.completed_rows * HIDDEN) },
                half: p.half,
            });
            dispatch.run_group(device, &rows[..n], self.capacity, splits, staged)?;
            self.completed_rows += n;
            rows = &rows[n..];
        }
        Ok(())
    }
}

/// Router work launched before another chunk's attention (see `prelaunch_router`).
pub(crate) struct Prelaunched {
    layer: Layer,
    x_ptr: usize,
    batch: usize,
    logits: Dev,
    packed: Option<Dev>,
}

/// Launch this layer's router for `x` now (logits GEMM, GPU top-k when the
/// GPU router applies, and the read-back) without waiting, so a following
/// `forward_dev` with the same arguments finds the routes already on their
/// way. Lets the two-chunk prompt pipeline queue chunk B's attention between
/// chunk A's router and chunk A's experts.
/// `WW_LOOKAHEAD_PROBE=1` (diagnostic, adds a sync per layer): route the
/// attention input with this layer's router before attention runs and keep
/// the predicted experts, so `forward_resident` can report how many of its
/// expert misses a prefetch issued during attention would have covered.
static LOOKAHEAD: std::sync::Mutex<Option<HashMap<usize, Vec<usize>>>> = std::sync::Mutex::new(None);
static PREV_ROUTES: std::sync::Mutex<Option<HashMap<usize, Vec<usize>>>> = std::sync::Mutex::new(None);
pub(crate) fn lookahead_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_LOOKAHEAD_PROBE").as_deref() == Ok("1"))
}
pub fn lookahead_route(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    if !lookahead_probe() || rt.target_prefill {
        return Ok(());
    }
    let base = Layer::Backbone(layer).base();
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let mut packed = rt.buffer(batch * TOP_K * 2)?;
    cuda(unsafe {
        ds_moe_route_topk(logits.as_ptr(), bias_dev, batch as i32, EXPERTS as i32, TOP_K as i32, packed.as_mut_ptr())
    })?;
    let host = rt.to_host(&packed)?;
    let mut experts: Vec<usize> = host.chunks(2).map(|p| p[0].to_bits() as usize).collect();
    experts.sort_unstable();
    experts.dedup();
    LOOKAHEAD.lock().unwrap().get_or_insert_with(HashMap::new).insert(layer, experts);
    Ok(())
}
fn lookahead_report(layer: usize, routes: &[Route], missing: &[usize]) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static C: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    static LAST: AtomicU64 = AtomicU64::new(0);
    let predicted = LOOKAHEAD.lock().unwrap().as_mut().and_then(|m| m.remove(&layer)).unwrap_or_default();
    let mut actual: Vec<usize> = routes.iter().map(|r| r.expert).collect();
    actual.sort_unstable();
    actual.dedup();
    let prev = {
        let mut g = PREV_ROUTES.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        m.insert(layer, actual.clone()).unwrap_or_default()
    };
    let hit = actual.iter().filter(|e| predicted.binary_search(e).is_ok()).count();
    let miss_cov = missing.iter().filter(|e| predicted.binary_search(e).is_ok()).count();
    let miss_prev = missing.iter().filter(|e| prev.binary_search(e).is_ok()).count();
    for (i, v) in [actual.len(), hit, predicted.len(), missing.len(), miss_cov, miss_prev, 1, 0].into_iter().enumerate() {
        C[i].fetch_add(v as u64, Relaxed);
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    if now >= LAST.load(Relaxed) + 20 {
        LAST.store(now, Relaxed);
        let g = |i: usize| C[i].load(Relaxed) as f64;
        eprintln!(
            "lookahead: layers {} experts/layer {:.1} predicted/layer {:.1} recall {:.3} misses/layer {:.2} misses covered by lookahead {:.3} by previous step {:.3}",
            g(6), g(0) / g(6), g(2) / g(6), g(1) / g(0).max(1.), g(3) / g(6), g(4) / g(3).max(1.), g(5) / g(3).max(1.)
        );
    }
}

/// `WW_PREFETCH=1`: route the attention input with the layer's router before
/// attention, read the routes back once attention is queued, and start
/// copying predicted cold experts into slots so they land before the MoE
/// (probe at 6 x 400k: 42 % of misses predicted). `WW_PREFETCH_MAX` caps the
/// copies per device and layer (default 2).
fn prefetch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_PREFETCH").as_deref() == Ok("1"))
}
fn prefetch_max() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::env::int_or("WW_PREFETCH_MAX", 2) as usize)
}
pub fn prefetch_start(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    if !prefetch() || rt.target_prefill || batch * TOP_K * 2 > 8192 {
        return Ok(());
    }
    let owner = rt.device;
    let peer = rt.peer_device();
    let base = Layer::Backbone(layer).base();
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
    let mut packed = rt.buffer(batch * TOP_K * 2)?;
    cuda(unsafe {
        ds_moe_route_topk(logits.as_ptr(), bias_dev, batch as i32, EXPERTS as i32, TOP_K as i32, packed.as_mut_ptr())
    })?;
    let cache = rt.moe_cache.device(owner)?;
    if cache.look_host == 0 {
        let mut p = ptr::null_mut();
        cuda(unsafe { ds_host_pinned(8192 * size_of::<f32>(), &mut p) })?;
        cache.look_host = p as usize;
    }
    let mut ready = ptr::null_mut();
    cuda(unsafe { ds_lookahead_start(packed.as_ptr(), batch * TOP_K * 2, cache.look_host as *mut f32, &mut ready) })?;
    let mut pre = ptr::null_mut();
    cuda(unsafe { ds_event_mark(&mut pre) })?;
    if let Some((_, r, _, _)) = cache.look.take() {
        unsafe { ds_event_free(r as *mut c_void) };
    }
    if cache.look_pre != 0 {
        unsafe { ds_event_free(cache.look_pre as *mut c_void) };
    }
    cache.look = Some((layer, ready as usize, batch * TOP_K * 2, packed));
    cache.look_pre = pre as usize;
    cuda(unsafe { cudaSetDevice(peer) })?;
    let mut ppre = ptr::null_mut();
    let marked = cuda(unsafe { ds_event_mark(&mut ppre) });
    cuda(unsafe { cudaSetDevice(owner) })?;
    marked?;
    let pc = rt.moe_cache.device(peer)?;
    if pc.look_pre != 0 {
        unsafe { ds_event_free(pc.look_pre as *mut c_void) };
    }
    pc.look_pre = ppre as usize;
    Ok(())
}
pub fn prefetch_issue(rt: &mut Runtime, layer: usize) -> Result<()> {
    if !prefetch() || rt.target_prefill {
        return Ok(());
    }
    let owner = rt.device;
    let peer = rt.peer_device();
    let Some((l, ready, n, packed)) = rt.moe_cache.device(owner)?.look.take() else {
        return Ok(());
    };
    if l != layer {
        unsafe { ds_event_free(ready as *mut c_void) };
        return Ok(());
    }
    crate::decode_graph::host_sync(crate::decode_graph::HostSync::LookaheadRoutes)?;
    cuda(unsafe { ds_event_wait_host(ready as *mut c_void) })?;
    unsafe { ds_event_free(ready as *mut c_void) };
    drop(packed);
    let host = rt.moe_cache.device(owner)?.look_host as *const f32;
    let routes = unsafe { std::slice::from_raw_parts(host, n) };
    let mut experts: Vec<usize> = routes.chunks(2).map(|p| p[0].to_bits() as usize).filter(|&e| e < EXPERTS).collect();
    experts.sort_unstable();
    experts.dedup();
    let swapped = rt.swapped_roles(layer);
    let cold = cold_experts();
    let mut want: [(i32, Vec<Key>); 2] = [(owner, Vec::new()), (peer, Vec::new())];
    for e in experts {
        let key = Layer::Backbone(layer).full(e);
        let d = usize::from(on_primary(e) == swapped);
        let cache = rt.moe_cache.device(want[d].0)?;
        if want[d].1.len() < prefetch_max()
            && cold.contains_key(&key)
            && !cache.slots.contains_key(&key)
            && !cache.promoting.iter().any(|p| p.0 == key)
        {
            want[d].1.push(key);
        }
    }
    for (device, keys) in want {
        if keys.is_empty() {
            continue;
        }
        cuda(unsafe { cudaSetDevice(device) })?;
        let result = (|| -> Result<()> {
            let cache = rt.moe_cache.device(device)?;
            let capacity = cache.capacity(SLOT_BYTES)?;
            let group_start = cache.clock;
            let before = cache.look_pre as *mut c_void;
            for key in keys {
                cache.promote_after(key, capacity, group_start, before)?;
            }
            Ok(())
        })();
        cuda(unsafe { cudaSetDevice(owner) })?;
        result?;
    }
    Ok(())
}

pub fn prelaunch_router(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<()> {
    let layer = Layer::Backbone(layer);
    let base = layer.base();
    let cache = rt.moe_cache.device(rt.device)?;
    if !cache.overlap_router || !rt.target_prefill || batch < 128 {
        return Ok(());
    }
    let parallel_router = cache.parallel_prefill_router && rt.target_prefill;
    let use_gpu_router =
        gpu_router() && parallel_router && (!cache.prompt_full_path || gpu_router_full());
    let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
    let packed = if use_gpu_router {
        let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), EXPERTS)?;
        let mut packed = rt.buffer(batch * TOP_K * 2)?;
        cuda(unsafe {
            ds_moe_route_topk(
                logits.as_ptr(),
                bias_dev,
                batch as i32,
                EXPERTS as i32,
                TOP_K as i32,
                packed.as_mut_ptr(),
            )
        })?;
        let cache = rt.moe_cache.device(rt.device)?;
        cache.router.start(&packed, false)?;
        Some(packed)
    } else {
        let cache = rt.moe_cache.device(rt.device)?;
        cache.router.start(&logits, false)?;
        None
    };
    rt.moe_cache.device(rt.device)?.prelaunched = Some(Prelaunched {
        layer,
        x_ptr: x.as_ptr() as usize,
        batch,
        logits,
        packed,
    });
    Ok(())
}

/// `WW_HOP_FUSION_STAGING=direct` (§10.13): where the FFN-input producer of
/// backbone `layer` (`residual::expand_prepare_to` / `prepare_to`, the last
/// writer of `x`) also stores its output: the x region of the peer's staging
/// landing, when this decode layer can take the fused resident staging (the
/// static gates of `forward`'s `fuse_staging` and `resident_ready`, and the
/// row bound / capture / disabled rules of `hop::plan`). Null otherwise; the
/// flag-unset path returns before any other work. A store for a layer that
/// later falls back is harmless: every earlier peer read of the landing is
/// ordered before this producer on the owner's legacy stream (§10.13.3), and
/// the layer's staging then does not read the landing.
pub(crate) fn staging_x_target(rt: &mut Runtime, rows: usize) -> Result<*mut f32> {
    if !crate::hop::staging_direct() || rt.target_prefill || !gpu_dispatch() || !gpu_slot_table() {
        return Ok(ptr::null_mut());
    }
    let peer_id = rt.peer_device();
    let parallel = {
        let cache = rt.moe_cache.device(rt.device)?;
        cache.parallel && cache.staged
    };
    if !parallel || peer_id == rt.device || !resident_ready(rt, peer_id, true, rows)? {
        return Ok(ptr::null_mut());
    }
    Ok(crate::hop::staging_x_target(peer_id, rows))
}

/// The FFN-input producer of backbone `layer` ran: record whether it stored
/// `x` into the peer's landing (`moe::forward` of the same layer takes it).
/// A no-op unless `WW_HOP_FUSION_STAGING=direct` is booted.
pub(crate) fn note_staging_x(rt: &Runtime, layer: usize, x: &Dev, rows: usize, stored: bool) {
    if !crate::hop::staging_direct() {
        return;
    }
    crate::hop::note_direct(
        crate::hop::DIRECT_STAGING_X,
        stored.then_some(crate::hop::DirectRecord {
            device: rt.device,
            key: layer,
            ptr: x.as_ptr() as usize,
            rows,
        }),
    );
}

pub fn forward_dev(rt: &mut Runtime, layer: usize, x: &Dev, batch: usize) -> Result<Dev> {
    flush_deferred_finish(rt)?;
    forward::<EXPERTS, TOP_K>(rt, Layer::Backbone(layer), x, batch)
}

/// `WW_HOMES_MERGE` (default 1): two-home decode steps run one merged expert
/// pass per layer instead of one per lane.
fn early_stage() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_EARLY_STAGE").as_deref() == Ok("1"))
}

/// `WW_FUSED_FINISH=1`: on the host-descriptor prompt path the peer's
/// per-token sums are added inside `finish` (no slot zeroing / scatter).
fn fused_finish() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_FUSED_FINISH").as_deref() == Ok("1"))
}

pub(crate) fn homes_merge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_HOMES_MERGE").as_deref() != Ok("0"))
}

fn homes_link(devs: [i32; 2]) -> Result<*mut c_void> {
    static LINK: std::sync::Mutex<usize> = std::sync::Mutex::new(0);
    let mut guard = LINK.lock().unwrap();
    if *guard == 0 {
        let mut link: *mut c_void = ptr::null_mut();
        cuda(unsafe { ds_homes_begin(&mut link, devs[0], devs[1]) })
            .context("enabling peer access between the two homes")?;
        *guard = link as usize;
    }
    Ok(*guard as *mut c_void)
}

/// Decode FFN for one layer with the step's rows split across two homes:
/// `x_a` lives on one GPU, `x_b` on the other. Each side pulls the other's
/// packed routes and activation, runs the experts of its pinned parity over
/// all rows (one expert pass per device per layer), and the sides exchange
/// the rank-slot blocks of the foreign tokens; zero-initialised slots make
/// `own += received` exact, so every row's arithmetic equals the one-home
/// path. Returns `Ok(None)` when the resident path's preconditions fail and
/// the caller must run the lanes separately.
pub fn forward_two_homes(
    rt: &mut Runtime,
    layer: usize,
    x_a: &Dev,
    x_b: &Dev,
) -> Result<Option<(Dev, Dev)>> {
    const E: usize = EXPERTS;
    const K: usize = TOP_K;
    let layer_id = Layer::Backbone(layer);
    let devs = [x_a.device(), x_b.device()];
    let xs = [x_a, x_b];
    let rows = [x_a.len() / HIDDEN, x_b.len() / HIDDEN];
    let total = rows[0] + rows[1];
    ensure!(
        devs[0] != devs[1] && rows[0] * HIDDEN == x_a.len() && rows[1] * HIDDEN == x_b.len(),
        "two-home FFN expects one activation per device"
    );
    if !(gpu_dispatch() && gpu_slot_table() && rt.verification && total <= 512) {
        return Ok(None);
    }
    for &d in &devs {
        let c = rt.moe_cache.device(d)?;
        if c.slot_table.is_null() || !c.fused || c.cuda_graph {
            return Ok(None);
        }
    }
    let link = homes_link(devs)?;
    let base = layer_id.base();
    let layout = DescLayout::new(total, K);
    let max_rows = total * K;
    let max_jobs = max_rows;
    let layer_base = frequency_index(Key(layer_id, 0, SlotFormat::Full));
    // 1. Per side: router top-k on its own rows, shared expert, zeroed rank
    //    slots for all rows, own activation at the head of the concatenation.
    let mut weighted = Vec::with_capacity(2);
    let mut shared_out = Vec::with_capacity(2);
    let mut xc = Vec::with_capacity(2);
    let mut desc = Vec::with_capacity(2);
    let mut packed: Vec<*mut f32> = Vec::with_capacity(2);
    for s in 0..2 {
        rt.set_home(Some(devs[s]));
        rt.layer(layer)?;
        let logits = rt.linear_dev(&format!("{base}.gate.weight"), xs[s], rows[s], 1)?;
        let bias = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
        rt.moe_cache
            .device(devs[s])?
            .ensure_resident_scratch(max_rows)?;
        let d = rt
            .moe_cache
            .device(devs[s])?
            .desc_storage(layout.total, devs[1 - s])?;
        let p = unsafe { d.add(layout.packed) } as *mut f32;
        cuda(unsafe {
            ds_moe_route_topk(logits.as_ptr(), bias, rows[s] as i32, E as i32, K as i32, p)
        })?;
        rt.moe_cache
            .device(devs[s])?
            .router
            .start_ptr(p, rows[s] * K * 2, false)?;
        let so = shared(rt, &base, xs[s], rows[s])?;
        // Two-home exchange buffers cross the link: pooled, never in the arena.
        let mut w = rt.pooled_buffer(total * K * HIDDEN)?;
        cuda(unsafe { ds_homes_zero(devs[s], w.as_mut_ptr(), w.len()) })?;
        let mut x = rt.pooled_buffer(total * HIDDEN)?;
        cuda(unsafe { ds_homes_copy(devs[s], x.as_mut_ptr(), xs[s].as_ptr(), xs[s].len()) })?;
        weighted.push(w);
        shared_out.push(so);
        xc.push(x);
        desc.push(d);
        packed.push(p);
    }
    // 2. Each side pulls the other's packed routes and activation into its
    //    tails (consumer pulls on its null stream; slot 0).
    for s in 0..2 {
        let o = 1 - s;
        cuda(unsafe {
            ds_homes_pull(
                link,
                0,
                devs[s],
                packed[s].add(rows[s] * K * 2).cast(),
                devs[o],
                packed[o].cast_const().cast(),
                rows[o] * K * 2 * size_of::<f32>(),
            )
        })?;
        cuda(unsafe {
            ds_homes_pull(
                link,
                0,
                devs[s],
                xc[s].as_mut_ptr().add(rows[s] * HIDDEN).cast(),
                devs[o],
                xs[o].as_ptr().cast(),
                rows[o] * HIDDEN * size_of::<f32>(),
            )
        })?;
    }
    // 3. Host: both sides' routes; acquire each side's parity experts over
    //    all rows, then build its descriptors over the concatenation.
    let t = crate::runtime::phase::start();
    let mut routes: [Vec<Route>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        let host = rt
            .moe_cache
            .device(devs[s])?
            .router
            .scores(rows[s] * K * 2)?
            .to_vec();
        routes[s] = routes_from_gpu::<E, K>(&host, rows[s])?;
    }
    crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
    expert_stats::record(
        layer,
        routes[0].iter().chain(routes[1].iter()).map(|r| r.expert),
        false,
    );
    let weights = rt.weights.clone();
    let mut has = [false, false];
    for s in 0..2 {
        let even = devs[s] == rt.stage_owner(layer);
        let code = i32::from(!even);
        let mut mine: Vec<usize> = routes[0]
            .iter()
            .chain(routes[1].iter())
            .filter(|r| on_primary(r.expert) == even)
            .map(|r| r.expert)
            .collect();
        mine.sort_unstable();
        mine.dedup();
        if mine.is_empty() {
            continue;
        }
        has[s] = true;
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        let cache = rt.moe_cache.device(devs[s])?;
        let capacity = cache.capacity(SLOT_BYTES)?;
        ensure!(
            mine.len() <= capacity,
            "two-home dispatch: {} experts exceed slot capacity {capacity}",
            mine.len()
        );
        let group_start = cache.clock;
        for &expert in &mine {
            cache.acquire(&weights, layer_id.full(expert), capacity, group_start)?;
        }
        let (jobs, rws, counts) = layout.pointers(desc[s]);
        let table = cache.slot_table as *const u64;
        cuda(unsafe {
            ds_moe_build_decode(
                packed[s],
                total as i32,
                E as i32,
                K as i32,
                table.add(layer_base) as *const c_void,
                code,
                device_div(),
                0,
                16,
                jobs,
                rws,
                counts,
                max_jobs as i32,
                max_rows as i32,
                0,
                ptr::null_mut(),
            )
        })?;
    }
    // 4. Expert kernels per side over the concatenated rows.
    for s in 0..2 {
        if !has[s] {
            continue;
        }
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        let cache = rt.moe_cache.device(devs[s])?;
        let fused = 1 + i32::from(cache.packed_decode);
        let mut scratch = cache.scratch as *mut c_void;
        let (jobs, rws, _) = layout.pointers(desc[s]);
        let status = unsafe {
            ds_moe_run_resident(
                &mut scratch,
                &mut cache.scratch_bytes,
                jobs as *const c_void,
                max_jobs as i32,
                rws as *const c_void,
                max_rows as i32,
                xc[s].as_ptr(),
                weighted[s].as_mut_ptr(),
                0,
                8,
                fused,
            )
        };
        cache.scratch = scratch as usize;
        cuda(status)?;
    }
    // 5. Exchange the foreign token blocks (slot 1) and fold them in.
    let mut recv = Vec::with_capacity(2);
    for s in 0..2 {
        rt.set_home(Some(devs[s]));
        recv.push(rt.pooled_buffer(rows[s] * K * HIDDEN)?);
    }
    for s in 0..2 {
        let o = 1 - s;
        cuda(unsafe {
            ds_homes_pull(
                link,
                1,
                devs[s],
                recv[s].as_mut_ptr().cast(),
                devs[o],
                weighted[o].as_ptr().add(rows[o] * K * HIDDEN).cast(),
                rows[s] * K * HIDDEN * size_of::<f32>(),
            )
        })?;
    }
    for s in 0..2 {
        cuda(unsafe {
            ds_homes_add(
                devs[s],
                weighted[s].as_mut_ptr(),
                recv[s].as_ptr(),
                rows[s] * K * HIDDEN,
            )
        })?;
    }
    // 6. Each side waits for the other's pulls before its buffers can be
    //    reused or freed (the pool frees behind this stream's events).
    for s in 0..2 {
        cuda(unsafe { ds_homes_release(link, 0, devs[s]) })?;
        cuda(unsafe { ds_homes_release(link, 1, devs[s]) })?;
    }
    // 7. Finish per side on its own rows.
    for s in 0..2 {
        cuda(unsafe { cudaSetDevice(devs[s]) })?;
        cuda(unsafe {
            ds_moe_finish(
                weighted[s].as_ptr(),
                shared_out[s].as_mut_ptr(),
                rows[s] * HIDDEN,
                K as i32,
            )
        })?;
    }
    rt.set_home(Some(devs[0]));
    rt.layer(layer)?;
    let y_b = shared_out.pop().unwrap();
    let y_a = shared_out.pop().unwrap();
    Ok(Some((y_a, y_b)))
}

pub fn draft_forward(rt: &mut Runtime, stage: usize, x: &Dev, batch: usize) -> Result<Dev> {
    ensure!(stage < 3, "invalid DSpark stage");
    forward::<DRAFT_EXPERTS, DRAFT_TOP_K>(rt, Layer::Draft(stage), x, batch)
}

/// `WW_PREFILL_COPY_HIDE=1`: the deferred early x staging of a prompt layer
/// (`forward`), at most once per layer (`pending` is cleared). Called right
/// after the router read-back is queued on the owner's legacy stream, so the
/// staging's source event (`x_src_ready`) follows the read-back and the copy
/// no longer holds the copy engine in front of it. Same buffer, bytes and
/// peer-side wait as `WW_EARLY_STAGE` + `WW_STAGE_STREAM`, in row slices.
fn stage_hidden(
    rt: &mut Runtime,
    work: &Option<PeerWork>,
    x_half: &Option<Dev>,
    rows: usize,
    peer_id: i32,
    pending: &mut bool,
) -> Result<()> {
    if !std::mem::take(pending) {
        return Ok(());
    }
    let (Some(work), Some(xh)) = (work, x_half) else {
        return Ok(());
    };
    // `x_half` holds rows x HIDDEN halves in `len()` f32 slots.
    let bytes = rows * HIDDEN * 2;
    ensure!(xh.len() * 4 >= bytes, "hidden x staging: short half activation");
    rt.moe_cache
        .device(peer_id)?
        .prepare_peer(work.0, PeerStorage::EarlyInput, ptr::null(), bytes, 0)?;
    cuda(unsafe {
        ds_moe_peer_stage_sliced(work.0, xh.as_ptr().cast(), bytes, rows, crate::copy_hide::slices())
    })
}

fn forward<const E: usize, const K: usize>(
    rt: &mut Runtime,
    layer: Layer,
    x: &Dev,
    batch: usize,
) -> Result<Dev> {
    ensure!(
        batch > 0 && batch.checked_mul(HIDDEN) == Some(x.len()),
        "invalid FFN input shape"
    );
    let base = layer.base();
    // Reserve the output before recording readiness: a pooled allocation may
    // still have ordered uses from the previous layer on the primary stream.
    let mut weighted = rt.buffer(
        x.len().checked_mul(K).context("routed output overflow")?
            + if gpu_prompt_desc() && rt.target_prefill && batch >= 128 {
                HIDDEN
            } else {
                0
            },
    )?;
    let peer_id = rt.peer_device();
    let cache = rt.moe_cache.device(rt.device)?;
    #[cfg(feature = "recipe-prefill")]
    let tp2 = tp2::eligible(
        cache.tp2_prefill,
        rt.target_prefill,
        rt.verification,
        layer,
        batch,
        cache.prompt_full_path,
    );
    #[cfg(not(feature = "recipe-prefill"))]
    let tp2 = false;
    let parallel =
        !tp2 && cache.parallel && (matches!(layer, Layer::Backbone(_)) || cache.parallel_draft);
    // Wide staged prompt batches triggered a copy-engine fault on the dual
    // RTX PRO 6000. Peer kernels can read and write the primary buffers
    // directly. Keep compact transfers for decode and smaller prompt batches.
    // `WW_WIDE_STAGE=1` keeps the compact staging copies for wide prompt
    // batches too (the direct peer reads/writes are the legacy wide path).
    let wide_prefill =
        rt.target_prefill && batch > 128 && !(wide_stage() && matches!(layer, Layer::Backbone(_)));
    let stage_copy = parallel && cache.staged && !wide_prefill;
    // `WW_HALF_STAGE=1`: S8B prompt layers stage the activation to the peer
    // as half (the S8B path rounds it to half first thing anyway): half the
    // bytes of the largest per-layer PCIe transfer. Converted before the peer
    // link starts so the peer's copy is ordered after it; declared before
    // `peer_work` so it outlives the peer's reads.
    let half_stage = half_stage()
        && rt.target_prefill
        && batch >= 128
        && matches!(layer, Layer::Backbone(_))
        && cache.recipe_prefill
        && stage_copy
        && !tp2;
    let x_half_dev = if half_stage {
        let mut buffer = rt.buffer(x.len().div_ceil(2))?;
        cuda(unsafe { ds_f32_to_half(x.as_ptr(), buffer.as_mut_ptr().cast(), x.len()) })?;
        Some(buffer)
    } else {
        None
    };
    // `WW_HOP_FUSION=staging` (R4-9 stage 1): decided here, before the link
    // opens, because a fused layer records no `ready` pair at all. Only a
    // call that would reach the resident decode staging is a target; rows
    // above the landing bound, a capture or a disabled process take the
    // event path (counted in `hop::plan`, which runs last).
    let fuse_staging = parallel
        && crate::hop::channel_enabled(crate::hop::Channel::Staging)
        && !rt.target_prefill
        && !tp2
        && E == EXPERTS
        && K == TOP_K
        && matches!(layer, Layer::Backbone(_))
        && gpu_dispatch()
        && gpu_slot_table()
        && resident_ready(rt, peer_id, parallel, batch)?
        && crate::hop::plan(crate::hop::Channel::Staging, batch) == Some(crate::hop::Decision::Fuse);
    // `WW_HOP_FUSION_STAGING=direct`: take the FFN-input producer's record
    // (always, so none outlives this layer) and use the stored `x` only on an
    // exact match (device, layer, buffer, rows); otherwise `x` is pushed.
    let direct_x = if crate::hop::staging_direct() {
        let matched = crate::hop::take_direct(
            crate::hop::DIRECT_STAGING_X,
            crate::hop::DirectRecord {
                device: rt.device,
                key: match layer {
                    Layer::Backbone(index) => index,
                    _ => usize::MAX,
                },
                ptr: x.as_ptr() as usize,
                rows: batch,
            },
        );
        fuse_staging.then_some(matched)
    } else {
        None
    };
    let cache = rt.moe_cache.device(rt.device)?;
    let mut peer_work = if parallel {
        Some(if fuse_staging {
            PeerWork::open(cache, peer_id)?
        } else {
            PeerWork::begin(cache, peer_id)?
        })
    } else {
        None
    };
    // `WW_PREFILL_COPY_HIDE=1`: the early staging below waits until the
    // router read-back is queued (`stage_hidden`), so that small D2H no longer
    // queues behind the 125.8 MB push on the copy engine (r78 capture).
    let mut hidden_stage = early_stage()
        && crate::copy_hide::enabled()
        && peer_work.is_some()
        && x_half_dev.is_some();
    // `WW_EARLY_STAGE=1`: send the half-precision activation to the peer now,
    // so the copy overlaps the router and shared expert instead of following them.
    if let (Some(work), Some(xh)) = (&peer_work, &x_half_dev) {
        if early_stage() && !hidden_stage {
            rt.moe_cache.device(peer_id)?.prepare_peer(
                work.0,
                PeerStorage::EarlyInput,
                ptr::null(),
                x.len() * 2,
                0,
            )?;
            cuda(unsafe { ds_moe_peer_stage_early(work.0, xh.as_ptr().cast(), x.len() * 2) })?;
        }
    }
    // A prelaunched router for exactly this call: reuse its logits (and
    // packed routes); its read-back is already in flight.
    let prelaunched = rt
        .moe_cache
        .device(rt.device)?
        .prelaunched
        .take()
        .filter(|p| p.layer == layer && p.x_ptr == x.as_ptr() as usize && p.batch == batch);
    let had_prelaunch = prelaunched.is_some();
    // `WW_DECODE_GRAPH=1`: the layer's router logits, routes, read-back and
    // shared expert already ran in the decode graph segment.
    let mut graph_entry = match layer {
        Layer::Backbone(index) if prelaunched.is_none() && crate::decode_graph::enabled() => {
            crate::decode_graph::take_entry(rt, index, x, batch)
        }
        _ => None,
    };
    let resident_path = gpu_dispatch()
        && !rt.target_prefill
        && !tp2
        && E == EXPERTS
        && K == TOP_K
        && matches!(layer, Layer::Backbone(_))
        && gpu_slot_table();
    // `WW_DECODE_FUSE=entry` (src/decode_fuse.rs): the router top-k runs in
    // the last CTA of the gate projection's split sum, into the same packed
    // routes the resident path's Router step would write (`routes_done`;
    // that step then skips its launch). Only where that step runs with no
    // remote store (not `WW_HOP_FUSION_STAGING=direct`).
    let mut routes_done = None;
    let (logits, mut pre_packed) = match (prelaunched, &graph_entry) {
        (Some(p), _) => (p.logits, p.packed),
        (None, Some(e)) => (rt.borrow_dev(rt.device, e.logits, batch * E), None),
        (None, None) => {
            let staging_remote = direct_x.is_some() && fuse_staging && parallel;
            let tail = if resident_path && !staging_remote {
                route_tail(rt, &base, batch, peer_id, parallel)?
            } else {
                None
            };
            let logits = rt.linear_dev(&format!("{base}.gate.weight"), x, batch, 1)?;
            routes_done = tail.and_then(|(tail, packed)| tail.finish().then_some(packed));
            (logits, None)
        }
    };
    if resident_path {
        let mut skip_ends = false;
        if let Some(out) = forward_resident::<E, K>(
            rt,
            layer,
            &base,
            x,
            batch,
            &logits,
            &mut weighted,
            peer_id,
            parallel,
            &mut graph_entry,
            fuse_staging,
            direct_x,
            &mut skip_ends,
            routes_done,
        )? {
            // R4-9 stage 2: a fully fused layer records no outer `done` either.
            match peer_work {
                Some(work) if skip_ends => work.release_fused(),
                other => drop(other),
            }
            dispatch_sync(rt, "resident: outer peer end")?;
            return Ok(out);
        }
    }
    if fuse_staging {
        // The resident path declined after all: give the host path the
        // `ready` pair the legacy begin would have recorded.
        crate::hop::fallback_other(crate::hop::Channel::Staging);
        if let Some(work) = &peer_work {
            work.arm(rt.device, peer_id)?;
        }
    }
    // Any other path recomputes the router read-back and the shared expert
    // (the logits above are the segment's and stay valid).
    crate::decode_graph::discard_entry(graph_entry);
    let bias = rt.weights.vector(&format!("{base}.gate.bias"))?;
    // Only router logits visit the CPU, which computes the checkpoint's top-k
    // and chooses mmap-backed expert weights for the GPU slot cache.
    let peer_table_ready = rt
        .moe_cache
        .device(peer_id)
        .map(|c| !c.slot_table.is_null())
        .unwrap_or(false);
    let cache = rt.moe_cache.device(rt.device)?;
    let parallel_router =
        cache.parallel_prefill_router && rt.target_prefill && matches!(layer, Layer::Backbone(_));
    // The GPU router pays off on TP2 chunks (−5% at 60k); on the full-slot
    // prompt path its read-back is on the critical path and tails got slower.
    let use_gpu_router = gpu_router()
        && parallel_router
        && (!cache.prompt_full_path || gpu_router_full())
        && batch >= 128
        && E == EXPERTS
        && K == TOP_K
        && cache.overlap_router;
    // Device-built descriptors: static layout (pinned hot set + cold plan),
    // GPU router, staged peer with per-token reduce, both slot tables present.
    let device_prompt = use_gpu_router
        && gpu_prompt_desc()
        && cache.prompt_full_path
        && cache.recipe_prefill
        && !tp2
        && stage_copy
        && peer_work.is_some()
        && peer_reduce()
        && cold_prompt()
        && !cold_experts().is_empty()
        && gpu_slot_table()
        && !cache.slot_table.is_null()
        && expert_stats::path().is_none()
        && peer_table_ready;
    let (routes, mut shared_out) = if use_gpu_router {
        let packed = match pre_packed.take() {
            Some(packed) => packed,
            None => {
                let bias_dev = rt.vector_ptr(&format!("{base}.gate.bias"), E)?;
                let mut packed = rt.buffer(batch * K * 2)?;
                cuda(unsafe {
                    ds_moe_route_topk(
                        logits.as_ptr(),
                        bias_dev,
                        batch as i32,
                        E as i32,
                        K as i32,
                        packed.as_mut_ptr(),
                    )
                })?;
                packed
            }
        };
        if device_prompt {
            stage_hidden(rt, &peer_work, &x_half_dev, batch, peer_id, &mut hidden_stage)?;
            let work = peer_work
                .take()
                .context("peer link for the device prompt path")?;
            return forward_prompt_device::<E, K>(
                rt,
                layer,
                &base,
                x,
                batch,
                &packed,
                x_half_dev.as_ref(),
                work,
                &mut weighted,
                peer_id,
            );
        }
        if !had_prelaunch {
            let decode = !rt.target_prefill;
            let cache = rt.moe_cache.device(rt.device)?;
            cache.router.start(&packed, decode)?;
        }
        // The read-back is queued: the x staging goes behind it.
        stage_hidden(rt, &peer_work, &x_half_dev, batch, peer_id, &mut hidden_stage)?;
        let drain = RouterDrain::arm(&rt.moe_cache.device(rt.device)?.router);
        let t = crate::runtime::phase::start();
        let shared_out = shared(rt, &base, x, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
        let read = &rt.moe_cache.device(rt.device)?.router;
        let t = crate::runtime::phase::start();
        let packed_host = read.scores(batch * K * 2)?;
        RouterDrain::disarm(drain);
        crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
        let t = crate::runtime::phase::start();
        let gpu_routes = routes_from_gpu::<E, K>(packed_host, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
        if router_verify() {
            let reference = routes::<E, K>(&rt.to_host(&logits)?, &bias, batch, parallel_router)?;
            compare_routes(&gpu_routes, &reference, layer, batch);
        }
        (gpu_routes, shared_out)
    } else if cache.overlap_router {
        if !had_prelaunch {
            cache.router.start(&logits, !rt.target_prefill)?;
        }
        stage_hidden(rt, &peer_work, &x_half_dev, batch, peer_id, &mut hidden_stage)?;
        let drain = RouterDrain::arm(&rt.moe_cache.device(rt.device)?.router);
        let t = crate::runtime::phase::start();
        let shared_out = shared(rt, &base, x, batch)?;
        crate::runtime::phase::add(crate::runtime::phase::SHARED, t);
        let read = &rt.moe_cache.device(rt.device)?.router;
        let t = crate::runtime::phase::start();
        let scores = {
            let _r = crate::runtime::phase::range(c"router_wait");
            read.scores(logits.len())?
        };
        RouterDrain::disarm(drain);
        crate::runtime::phase::add(crate::runtime::phase::ROUTER_WAIT, t);
        let t = crate::runtime::phase::start();
        let routes = {
            let _r = crate::runtime::phase::range(c"routes");
            routes::<E, K>(scores, &bias, batch, parallel_router)?
        };
        crate::runtime::phase::add(crate::runtime::phase::ROUTES, t);
        (routes, shared_out)
    } else {
        let logits_host = rt.to_host(&logits)?;
        stage_hidden(rt, &peer_work, &x_half_dev, batch, peer_id, &mut hidden_stage)?;
        let routes = routes::<E, K>(&logits_host, &bias, batch, parallel_router)?;
        (routes, shared(rt, &base, x, batch)?)
    };
    // Every branch above staged it; a path added later still stages before
    // the consumer below looks for the early copy.
    stage_hidden(rt, &peer_work, &x_half_dev, batch, peer_id, &mut hidden_stage)?;
    if let Layer::Backbone(index) = layer {
        expert_stats::record(index, routes.iter().map(|r| r.expert), rt.target_prefill);
    }
    // The router read above waited for this device's stream, which orders
    // the previous staged collect, so its destination can be released now.
    drop(rt.moe_cache.device(rt.device)?.retired_collect.take());
    drop(rt.moe_cache.device(rt.device)?.retired_weighted.take());
    ensure!(
        shared_out.len() == x.len(),
        "shared expert output shape mismatch"
    );
    #[cfg(feature = "recipe-prefill")]
    if tp2 {
        let Layer::Backbone(index) = layer else {
            unreachable!()
        };
        tp2::dispatch(rt, index, x, &mut weighted, &mut shared_out, &routes)?;
        return Ok(shared_out);
    }
    let peer_rows;
    let primary_rows;
    let (local, remote): (&[Route], &[Route]) = if parallel {
        (primary_rows, peer_rows) = routes
            .iter()
            .copied()
            .partition::<Vec<Route>, _>(|r| primary_has(rt, layer, r.expert));
        (&primary_rows, &peer_rows)
    } else {
        (&routes, &[])
    };
    // Wide prompt batches: the peer sums its rows per token before the
    // collect, so batch x H floats cross instead of rows x H (~3x fewer).
    let reduce = stage_copy && rt.target_prefill && batch >= 128 && peer_reduce();
    let mut compact = if stage_copy && !remote.is_empty() {
        Some(collect_dest(rt, rt.device, if reduce { batch } else { remote.len() })?)
    } else {
        None
    };
    // Prompt layers: let the collect copy run on the link's transfer stream
    // while this device's expert kernels still run (the buffer's earlier uses
    // are all behind the null stream at this point).
    if let (Some(work), Some(_)) = (&peer_work, &compact) {
        if rt.target_prefill && batch >= 128 {
            cuda(unsafe { ds_moe_peer_mark_compact(work.0) })?;
        }
    }
    if gpu_dispatch_verify() && !rt.target_prefill && E == EXPERTS && K == TOP_K && gpu_slot_table()
    {
        verify_device_build::<E, K>(
            rt,
            layer,
            &routes,
            batch,
            if parallel { 0 } else { -1 },
            false,
        )?;
    }
    let device = rt.moe_cache.device(rt.device)?;
    let cuda_graph = !rt.target_prefill && device.cuda_graph;
    let mut primary = Placement::prepare(device, layer, local, false)?;
    let report = device.metrics;
    let mut peer = if let Some(work) = &peer_work {
        let buffers = if compact.is_some() {
            let extra_rows = if reduce { batch } else { 0 };
            let half = x_half_dev
                .as_ref()
                .map_or(ptr::null(), |x| x.as_ptr().cast());
            rt.moe_cache.device(peer_id)?.prepare_peer(
                work.0,
                PeerStorage::Staging,
                half,
                if half.is_null() { x.len() } else { x.len() * 2 },
                remote.len() + extra_rows,
            )?;
            let mut buffers = PeerBuffers {
                x: ptr::null_mut(),
                output: ptr::null_mut(),
                half: x_half_dev.is_some(),
            };
            if let Some(xh) = &x_half_dev {
                let mut staged_x: *mut c_void = ptr::null_mut();
                cuda(unsafe {
                    ds_moe_peer_stage_bytes(
                        work.0,
                        xh.as_ptr().cast(),
                        x.len() * 2,
                        remote.len() + extra_rows,
                        &mut staged_x,
                        &mut buffers.output,
                    )
                })?;
                buffers.x = staged_x.cast();
            } else {
                cuda(unsafe {
                    ds_moe_peer_stage(
                        work.0,
                        x.as_ptr(),
                        x.len(),
                        remote.len() + extra_rows,
                        &mut buffers.x,
                        &mut buffers.output,
                    )
                })?;
            }
            Some(buffers)
        } else {
            None
        };
        // Staging already occupies its physical bytes before sizing expert slots.
        let mut placement = Placement::prepare(rt.moe_cache.device(peer_id)?, layer, remote, true)?;
        placement.staged = buffers;
        Some(placement)
    } else {
        None
    };
    let dispatch = Dispatch {
        weights: &rt.weights,
        layer,
        x: x.as_ptr(),
        x_half: x_half_dev
            .as_ref()
            .map_or(ptr::null(), |b| b.as_ptr().cast()),
        weighted: weighted.as_mut_ptr(),
        top_k: K,
        recipe_eligible: rt.target_prefill && batch >= 128 && matches!(layer, Layer::Backbone(_)),
        cuda_graph,
    };
    // Logical groups (fixed arithmetic boundaries) with each device's share.
    let verify = rt.verification && matches!(layer, Layer::Backbone(_));
    // Static layout + S8B: grouping does not change the arithmetic (each row's
    // expert output is one job), hot experts are pinned and cold ones go
    // through the ring, so one group per device per layer replaces ~100 small
    // ones (the profile showed the host launch-bound with the GPUs half idle).
    let whole_layer_groups = dispatch.recipe_eligible
        && rt.moe_cache.device(rt.device)?.recipe_prefill
        && cold_prompt()
        && !cold_experts().is_empty()
        && whole_groups();
    let mut plan: Vec<(usize, usize, usize, usize, i32)> = Vec::new();
    let (mut begin, mut ni, mut pi) = (0, 0, 0);
    while begin < routes.len() {
        let (count, splits) = if whole_layer_groups {
            (routes.len() - begin, 8)
        } else {
            logical_plan(&routes[begin..], verify)
        };
        let nr = if peer.is_some() {
            routes[begin..begin + count]
                .iter()
                .filter(|r| !primary_has(rt, layer, r.expert))
                .count()
        } else {
            0
        };
        plan.push((ni, count - nr, pi, nr, splits));
        ni += count - nr;
        pi += nr;
        begin += count;
    }
    let threaded = prompt_threads() && rt.target_prefill && batch >= 128 && peer.is_some();
    let _ep_range = crate::runtime::phase::range(c"ep_groups");
    if threaded {
        // Wide prompt batches on full slots: each device stages its misses
        // and launches its groups on its own thread, so the two uploads
        // streams overlap instead of alternating on one host thread.
        let primary_id = rt.device;
        let [Some(primary_cache), Some(peer_cache)] = rt
            .moe_cache
            .devices
            .get_disjoint_mut([&primary_id, &peer_id])
        else {
            bail!("missing MoE device cache");
        };
        let peer_place = peer.as_mut().unwrap();
        let dispatch_ref = &dispatch;
        let plan_ref = &plan;
        // `WW_PROMPT_LANES=2`: the worker issues for the same lane (its
        // thread-local streams are the lane's; -1 outside a pair).
        let lane = crate::runtime::lanes::current();
        let result = std::thread::scope(|scope| {
            let worker = std::thread::Builder::new()
                .spawn_scoped(scope, move || -> Result<()> {
                    let _lane = crate::runtime::lanes::ThreadLane::enter(lane)?;
                    for &(_, _, pi, nr, splits) in plan_ref {
                        peer_place.run(
                            peer_cache,
                            dispatch_ref,
                            &remote[pi..pi + nr],
                            splits,
                            true,
                        )?;
                    }
                    Ok(())
                })
                .context("starting the peer expert worker")?;
            let local_result = (|| -> Result<()> {
                for &(ni, nl, _, _, splits) in plan_ref {
                    primary.run(
                        primary_cache,
                        dispatch_ref,
                        &local[ni..ni + nl],
                        splits,
                        true,
                    )?;
                }
                Ok(())
            })();
            let peer_result = worker
                .join()
                .map_err(|_| anyhow::anyhow!("peer expert worker panicked"))?;
            local_result.and(peer_result)
        });
        cuda(unsafe { cudaSetDevice(primary_id) })?;
        result?;
    } else {
        for &(ni, nl, pi, nr, splits) in &plan {
            if let Some(peer) = &mut peer {
                peer.run(
                    rt.moe_cache.device(peer_id)?,
                    &dispatch,
                    &remote[pi..pi + nr],
                    splits,
                    true,
                )?;
            }
            primary.run(
                rt.moe_cache.device(rt.device)?,
                &dispatch,
                &local[ni..ni + nl],
                splits,
                parallel,
            )?;
        }
    }
    let mut finished = false;
    // `WW_Y_BF16`: the caller's fused residual expand reads a BF16 output.
    let want_y16 = std::mem::take(&mut rt.moe_y_b16);
    let mut y16: Option<Dev> = None;
    if let Some(work) = peer_work {
        let link = work.0;
        let staged_buffers = peer.as_ref().and_then(|p| p.staged);
        if reduce && !remote.is_empty() {
            if let Some(buffers) = staged_buffers {
                let _r = crate::runtime::phase::range(c"ep_reduce_collect");
                // Peer rows are in `remote` order; group them per token.
                let mut offsets = vec![0i32; batch + 1];
                for r in remote.iter() {
                    offsets[r.token + 1] += 1;
                }
                for t in 0..batch {
                    offsets[t + 1] += offsets[t];
                }
                let mut fill = offsets.clone();
                let mut ids = vec![0i32; remote.len()];
                let mut slot = vec![-1i32; batch];
                let mut zero = Vec::new();
                let fused = fused_finish();
                let mut codes = if fused { vec![0u8; batch * K] } else { Vec::new() };
                for (i, r) in remote.iter().enumerate() {
                    ids[fill[r.token] as usize] = i as i32;
                    fill[r.token] += 1;
                    let s = (r.token * K + r.rank) as i32;
                    if slot[r.token] < 0 {
                        slot[r.token] = s;
                        if fused {
                            codes[s as usize] = 1;
                        }
                    } else {
                        zero.push(s);
                        if fused {
                            codes[s as usize] = 2;
                        }
                    }
                }
                rt.moe_cache.device(peer_id)?.prepare_peer(
                    link,
                    PeerStorage::PeerMetadata,
                    ptr::null(),
                    batch + 1 + remote.len(),
                    0,
                )?;
                rt.moe_cache.device(rt.device)?.prepare_peer(
                    link,
                    PeerStorage::PrimaryMetadata,
                    ptr::null(),
                    if fused {
                        (batch * K).div_ceil(4)
                    } else {
                        batch + zero.len()
                    },
                    0,
                )?;
                let peer_sum = unsafe { buffers.output.add(remote.len() * HIDDEN) };
                cuda(unsafe {
                    ds_moe_peer_reduce(
                        link,
                        buffers.output,
                        peer_sum,
                        batch as i32,
                        offsets.as_ptr(),
                        ids.as_ptr(),
                        remote.len() as i32,
                    )
                })?;
                work.finish()?;
                let compact = compact.as_mut().unwrap();
                if fused {
                    if want_y16 {
                        y16 = Some(rt.buffer((shared_out.len()).div_ceil(2))?);
                    }
                    cuda(unsafe {
                        ds_moe_peer_collect_finish(
                            link,
                            peer_sum,
                            batch as i32,
                            compact.as_mut_ptr(),
                            codes.as_ptr(),
                            weighted.as_ptr(),
                            shared_out.as_mut_ptr(),
                            K as i32,
                            y16.as_mut()
                                .map_or(ptr::null_mut(), |y| y.as_mut_ptr().cast()),
                        )
                    })?;
                    finished = true;
                } else {
                cuda(unsafe {
                    ds_moe_peer_collect_reduced(
                        link,
                        peer_sum,
                        batch as i32,
                        compact.as_mut_ptr(),
                        slot.as_ptr(),
                        zero.as_ptr(),
                        zero.len() as i32,
                        weighted.as_mut_ptr(),
                    )
                })?;
                }
            } else {
                work.finish()?;
            }
        } else {
            work.finish()?;
            if let (Some(compact), Some(buffers)) = (compact.as_mut(), staged_buffers) {
                compact.prepare(link)?;
                let destinations: Vec<i32> = remote
                    .iter()
                    .map(|r| (r.token * K + r.rank) as i32)
                    .collect();
                cuda(unsafe {
                    ds_moe_peer_collect(
                        link,
                        buffers.output,
                        compact.as_mut_ptr(),
                        destinations.as_ptr(),
                        remote.len().try_into()?,
                        weighted.as_mut_ptr(),
                    )
                })?;
            }
        }
    }
    if let Some(compact) = compact {
        retire_collect(rt, primary.device, compact)?;
    }
    if !finished {
        cuda(unsafe {
            ds_moe_finish(
                weighted.as_ptr(),
                shared_out.as_mut_ptr(),
                shared_out.len(),
                K as i32,
            )
        })?;
    }
    if report {
        let mut uploads = rt.moe_cache.device(primary.device)?.uploads - primary.uploads_before;
        let mut queries = primary.queried;
        if let Some(peer) = peer {
            uploads += rt.moe_cache.device(peer.device)?.uploads - peer.uploads_before;
            queries += peer.queried;
        }
        report_pass(rt, layer, batch, &routes, uploads, queries);
    }
    if finished {
        rt.moe_cache.device(primary.device)?.retired_weighted = Some(weighted);
    }
    if let Some(y) = y16 {
        return Ok(y);
    }
    Ok(shared_out)
}

/// `WW_DEFER_FINISH=1`: the next sliced peer collect on this device leaves its
/// finish slices for the fused residual expand that reads the MoE output.
pub(crate) fn defer_finish() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_DEFER_FINISH").as_deref() == Ok("1"))
}
pub(crate) struct DeferredFinishGuard(i32);
impl DeferredFinishGuard {
    pub(crate) fn arm(device: i32) -> Self {
        unsafe { ds_moe_defer_finish_once(device) };
        Self(device)
    }
    pub(crate) fn disarm(&self) {
        unsafe { ds_moe_defer_disarm(self.0) };
    }
}
impl Drop for DeferredFinishGuard {
    fn drop(&mut self) {
        unsafe { ds_moe_deferred_cancel(self.0) };
    }
}
/// Queue any pending deferred finish (before another reader of the output).
pub(crate) fn flush_deferred_finish(rt: &Runtime) -> Result<()> {
    cuda(unsafe { ds_moe_deferred_flush(rt.device) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_cpu_pool_matches_the_9965wx_layout() {
        // SMT siblings c and c + 24, as on the 9965WX.
        let smt = |c: i32| vec![c % 24, c % 24 + 24];
        let allowed: Vec<i32> = (0..48).collect();
        assert_eq!(derive_cpu_pool(&allowed, smt), parse_cpus("0-4,6-10,12-16,18-22").unwrap());
        // Only the second threads allowed: each core is still taken once (its allowed sibling).
        let allowed = parse_cpus("24-47").unwrap();
        assert_eq!(derive_cpu_pool(&allowed, smt), parse_cpus("24-28,30-34,36-40,42-46").unwrap());
        // Mixed: cores 0-3 by their first thread, cores 4-7 by their second (28-31), none dropped.
        let allowed = parse_cpus("0-3,28-31").unwrap();
        assert_eq!(derive_cpu_pool(&allowed, smt), vec![0, 1, 2, 3, 28, 30, 31]);
        // No SMT, restricted cpuset: every sixth allowed core stays free.
        let pool = derive_cpu_pool(&[2, 3, 4, 5, 6, 7, 8, 9], |c| vec![c]);
        assert_eq!(pool, vec![2, 3, 4, 5, 6, 8, 9]);
    }
    use Layer::Backbone;
    #[test]
    fn encoder_preload_validates_bounds_and_tp2() {
        assert_eq!(
            encoder_preload_layers(Err(std::env::VarError::NotPresent), false).unwrap(),
            0
        );
        assert_eq!(encoder_preload_layers(Ok("0".into()), false).unwrap(), 0);
        for layers in 1..=20 {
            assert_eq!(
                encoder_preload_layers(Ok(layers.to_string()), true).unwrap(),
                layers
            );
        }
        assert!(encoder_preload_layers(Ok("1".into()), false).is_err());
        for bad in ["", "-1", "21", "all"] {
            assert!(encoder_preload_layers(Ok(bad.into()), true).is_err());
        }
    }

    #[test]
    fn cache_capacity_reclaims_headroom_and_honors_the_user_limit() {
        assert_eq!(
            DeviceCache::available_slots(5 * SLOT_BYTES, 512 << 20, 10 * SLOT_BYTES, SLOT_BYTES),
            5
        );
        assert_eq!(
            DeviceCache::available_slots(
                5 * SLOT_BYTES,
                (512 << 20) - SLOT_BYTES,
                10 * SLOT_BYTES,
                SLOT_BYTES
            ),
            4
        );
        assert_eq!(
            DeviceCache::available_slots(5 * SLOT_BYTES, 8192 << 20, 10 * SLOT_BYTES, SLOT_BYTES),
            10
        );
        assert_eq!(DeviceCache::available_slots(0, 0, 10, SLOT_BYTES), 1);
    }

    #[test]
    fn logical_job_count_survives_smaller_physical_cache_groups() {
        let routes: Vec<_> = (0..40)
            .map(|expert| Route {
                expert,
                token: expert,
                rank: 0,
                weight: 1.,
            })
            .collect();
        assert_eq!(logical_plan(&routes, false), (40, 2));
        assert_eq!(logical_plan(&routes, true), (40, 8));
        let owned: Vec<_> = routes
            .iter()
            .copied()
            .filter(|r| r.expert % 2 == 1)
            .collect();
        for limit in [1, 8, MAX_GROUP_EXPERTS] {
            let (n, _) = group_shape(&owned, limit);
            assert_eq!(n, limit.min(owned.len()));
            // An isolated physical subset would choose eight splits. Dispatch
            // uses the full group’s two splits at every VRAM/cache limit.
            assert_eq!(logical_plan(&owned[..n], false), (n, 8));
        }
    }

    #[test]
    fn prompt_release_frees_only_prompt_sized_kernel_scratch() {
        let mut cache = DeviceCache::new(0).unwrap();
        let mut fake = 0u8;
        let p = &mut fake as *mut u8 as usize;
        let floor = 128 << 20;
        let layer = Backbone(0);
        let routes = [Route { expert: 0, token: 0, rank: 0, weight: 1. }];
        cache.slots.insert(layer.full(0), (0, 1));
        cache.cached_capacity = true;
        // C6 decode scratch (~360 routed rows x 192,512 B) stays allocated.
        cache.scratch = p;
        cache.scratch_bytes = 360 * 192_512;
        assert_eq!(cache.release_kernel_scratch_with(floor, |_, _| panic!("decode scratch freed")), 0);
        assert_eq!((cache.scratch, cache.scratch_bytes), (p, 360 * 192_512));
        assert!(cache.can_reuse_capacity(layer, &routes));
        // R4-1 A1's prompt-group scratch (840,698,112 B): freed on its device.
        cache.scratch_bytes = 840_698_112;
        let mut freed = None;
        assert_eq!(
            cache.release_kernel_scratch_with(floor, |d, ptr| freed = Some((d, ptr as usize))),
            840_698_112
        );
        assert_eq!(freed, Some((0, p)));
        assert_eq!((cache.scratch, cache.scratch_bytes), (0, 0));
        // The next resident layer re-asks the driver (it sees the freed bytes)
        // and regrows the scratch through `ensure_scratch`.
        assert!(!cache.can_reuse_capacity(layer, &routes));
        assert_eq!(cache.release_kernel_scratch_with(floor, |_, _| panic!("double free")), 0);
    }

    #[test]
    fn cached_capacity_needs_both_resident_experts_and_sufficient_scratch() {
        let mut cache = DeviceCache::new(0).unwrap();
        let layer = Backbone(0);
        let routes = [Route {
            expert: 0,
            token: 0,
            rank: 0,
            weight: 1.,
        }];
        cache.cached_capacity = true;
        cache.scratch_bytes = usize::MAX;
        assert!(!cache.can_reuse_capacity(layer, &routes));
        cache.slots.insert(layer.full(0), (0, 1));
        assert!(cache.can_reuse_capacity(layer, &routes));
        cache.scratch_bytes = 0;
        assert!(!cache.can_reuse_capacity(layer, &routes));
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn rank_budget_only_limits_prefill_and_never_exceeds_the_shared_cap() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.limit_bytes = 4 * SLOT_BYTES;
        for limit in [
            None,
            Some(0),
            Some(RANK_SLOT_BYTES),
            Some(2 * SLOT_BYTES),
            Some(8 * SLOT_BYTES),
        ] {
            cache.prefill_limit_bytes = limit;
            assert_eq!(cache.budget_for(SLOT_BYTES), 4 * SLOT_BYTES);
            assert_eq!(
                cache.budget_for(RANK_SLOT_BYTES),
                limit.unwrap_or(4 * SLOT_BYTES).min(4 * SLOT_BYTES)
            );
        }
        assert!(expert_budget_bytes("nan", "test").is_err());
        assert!(expert_budget_bytes("-1", "test").is_err());
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn pressure_candidates_preserve_snapshot_pins_and_current_group() {
        let mut cache = DeviceCache::new(0).unwrap();
        let snapshot = Backbone(2).full(1);
        let pinned = Backbone(4).full(1);
        let current = Backbone(4).full(2);
        let idle = Backbone(6).full(1);
        cache.protect_full_layer = Some(2);
        cache.pinned.insert(pinned);
        for (age, key) in [(1, snapshot), (2, pinned), (3, idle), (5, current)] {
            cache.eviction_order.insert((0, age, key));
        }
        assert!(cache.eviction_candidate(3).map(|v| v.2) == Some(idle));
        cache.eviction_order.remove(&(0, 3, idle));
        assert!(cache.eviction_candidate(3).is_none());
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn slot_oom_reuses_only_a_fenced_matching_eligible_victim() -> Result<()> {
        let mut cache = DeviceCache::new(0)?;
        let snapshot = Backbone(2).full(0);
        let pinned = Backbone(4).full(0);
        let shard = Key(Backbone(4), 1, SlotFormat::Rank(0));
        let recent = Backbone(4).full(2);
        let old = Backbone(4).full(3);
        cache.protect_full_layer = Some(2);
        cache.pinned.insert(pinned);
        for (stamp, key) in [(1, snapshot), (2, pinned), (3, shard), (4, old), (5, recent)] {
            cache.slots.insert(key, (0, stamp));
            cache.eviction_order.insert((0, stamp, key));
            cache.resident_bytes += key.2.bytes();
        }
        let before = cache.resident_bytes;
        assert!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| anyhow::bail!("failed fence")).is_err());
        assert_eq!(cache.resident_bytes, before);
        assert!(cache.slots.contains_key(&old));
        assert_eq!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| Ok(()))?, Some(0));
        assert_eq!(cache.resident_bytes, before - SLOT_BYTES);
        assert!(!cache.slots.contains_key(&old));
        assert_eq!(cache.take_slot_after_oom(SLOT_BYTES, 4, |_| panic!("no compatible victim"))?, None);
        for key in [snapshot, pinned, recent, shard] { assert!(cache.slots.contains_key(&key)); }
        Ok(())
    }

    #[test]
    fn only_proven_malloc_exhaustion_can_end_preload_early() {
        let rejected = slot_result(2, true, "expert-slot", 1, SLOT_BYTES).unwrap_err();
        let publication = slot_result(2, false, "expert-slot", 1, SLOT_BYTES).unwrap_err();
        let upload = anyhow::Error::new(MoeCudaError(2, "upload failed".into())).context("uploading expert slot");
        assert!(rejected.is::<SlotExhausted>());
        assert!(!publication.is::<SlotExhausted>());
        assert!(!upload.is::<SlotExhausted>());
        assert!(publication.is::<MoeCudaError>());
    }

    #[test]
    fn pressure_remeasures_without_retrimming_replenished_idle_sources() -> Result<()> {
        let idle = std::cell::Cell::new(64);
        let index = std::cell::Cell::new(32);
        let (mut scratch_pass, mut index_pass) = (Some(&idle), Some(&index));
        let mut measured = 0;
        loop {
            measured += 1;
            assert!(measured <= 3);
            if reclaim_once(&mut scratch_pass, |v| Ok(v.replace(0)))? != 0 {
                idle.set(64); // Another thread returned a buffer before the next measurement.
                continue;
            }
            if reclaim_once(&mut index_pass, |v| Ok(v.replace(0)))? != 0 {
                index.set(32);
                continue;
            }
            break; // The pass can now evict eligible expert slots or return.
        }
        assert_eq!((measured, idle.get(), index.get()), (3, 64, 32));
        Ok(())
    }

    #[test]
    fn pool_growth_requires_margin_and_more_physical_bytes_after_rejected_retry() {
        let bytes = 251_658_240;
        let physical = 259_194_880;
        let first = Pressure::Pool { retry_failed: false }.target(bytes, physical, 0);
        assert!(first > physical);
        assert_eq!(first, bytes + (64 << 20));
        assert_eq!(Pressure::Pool { retry_failed: true }.target(bytes, first, 0), first + (64 << 20));
        assert_eq!(Pressure::Plain { reclaim: bytes }.target(bytes, physical, 0), bytes);
    }

    #[test]
    fn failed_slot_publication_does_not_create_a_hit() {
        let mut cache = DeviceCache::new(0).unwrap();
        let layer = Backbone(2);
        let first = layer.full(1);
        let second = layer.full(2);
        let mut mirrored = HashMap::new();
        assert!(cache
            .publish_slot(first, 0, 1, |_, _, _| anyhow::bail!("table OOM"))
            .is_err());
        assert!(cache.touch(first, 2).is_none());
        assert!(cache.eviction_order.is_empty());
        for (stamp, key) in [(3, second), (4, first)] {
            cache
                .publish_slot(key, 0, stamp, |_, key, slot| {
                    mirrored.insert(key, slot);
                    Ok(())
                })
                .unwrap();
        }
        assert!(cache
            .slots
            .iter()
            .all(|(key, (slot, _))| mirrored.get(key) == Some(slot)));
        assert_eq!(cache.slots.len(), 2);
    }

    #[test]
    fn failed_promotion_publication_retains_slot_until_retry() {
        let mut cache = DeviceCache::new(0).unwrap();
        let key = Backbone(2).full(3);
        cache.promoting.push((key, 0, 0));
        cache.resident_bytes = SLOT_BYTES;
        assert!(cache.land(0, |_, _, _| anyhow::bail!("table OOM")).is_err());
        assert!(cache.slots.is_empty() && cache.eviction_order.is_empty());
        assert_eq!(cache.promoting.len(), 1);
        cache.land(0, |_, _, _| Ok(())).unwrap();
        assert!(cache.promoting.is_empty() && cache.slots.contains_key(&key));
        assert_eq!(cache.resident_bytes, SLOT_BYTES);
    }

    #[test]
    fn published_cpu_job_is_discarded_on_promotion_oom() {
        let retired = std::cell::Cell::new(0);
        let run = |promotion: Result<()>| -> Result<()> {
            let job = PublishedCpuJob {
                slot: 3,
                discard: Some(|| retired.set(retired.get() + 1)),
            };
            promotion?;
            job.complete();
            Ok(())
        };
        assert!(run(Err(anyhow::anyhow!("promotion slot OOM"))).is_err());
        assert_eq!(retired.get(), 1);
        run(Ok(())).unwrap();
        assert_eq!(retired.get(), 1);
    }

    #[test]
    fn plain_scratch_reservation_uses_the_requested_recovery_target() {
        let mib = 1 << 20;
        let size = 512 * mib;
        assert_eq!(reservation_shortfall(size, size + 1024 * mib, 640 * mib, false), 896 * mib);
        assert_eq!(reservation_shortfall(size, size, 640 * mib, false), 0);
        assert_eq!(reservation_shortfall(size, size + TRANSIENT_MARGIN, 640 * mib, false), 0);
    }

    #[test]
    fn plain_scratch_oom_retries_on_clean_exhaustion_but_preserves_eviction_errors() {
        use crate::runtime::{allocate_plain_scratch, ScratchAttempt};
        for broken_lru in [false, true] {
            let mut cache = DeviceCache::new(0).unwrap();
            let pinned = Backbone(0).full(0);
            cache.slots.insert(pinned, (0, 0));
            cache.eviction_order.insert((0, 0, pinned));
            cache.pinned.insert(pinned);
            cache.resident_bytes = SLOT_BYTES;
            if broken_lru {
                // Inject a stale eviction entry for a missing resident slot.
                let resident = Backbone(1).full(1);
                cache.slots.insert(resident, (0, 0));
                cache.eviction_order.insert((0, 0, Backbone(2).full(2)));
                cache.resident_bytes += SLOT_BYTES;
            }
            let before = (cache.resident_bytes, cache.slots.len(), cache.eviction_order.len());
            let mut mallocs = 0;
            let result = allocate_plain_scratch(true, |attempt| {
                if attempt == ScratchAttempt::Reservation {
                    assert!(cache.evict_reservation_slot(true)?.is_none());
                }
                mallocs += 1;
                Ok(if attempt == ScratchAttempt::Initial { 2 } else { 0 })
            });
            if broken_lru {
                assert_eq!(result.unwrap_err().to_string(), "missing LRU slot");
                assert_eq!(mallocs, 1);
            } else {
                result.unwrap();
                assert_eq!(mallocs, 2);
            }
            assert_eq!((cache.resident_bytes, cache.slots.len(), cache.eviction_order.len()), before);
        }
    }

    #[test]
    fn scratch_trace_counts_only_evictable_resident_experts_on_the_target_device() {
        let mut moe = MoeCache::default();
        let cache = moe.device(0).unwrap();
        for i in 0..3 {
            let key = Backbone(i).full(i);
            cache.slots.insert(key, (0, 0));
            cache.eviction_order.insert((0, 0, key));
            cache.resident_bytes += SLOT_BYTES;
        }
        cache.pinned.insert(Backbone(0).full(0));
        #[cfg(feature = "recipe-prefill")]
        { cache.protect_full_layer = Some(1); }
        let evictable = if cfg!(feature = "recipe-prefill") { 1 } else { 2 };
        assert_eq!(moe.scratch_expert_usage(0), (3, 3 * SLOT_BYTES, evictable, evictable * SLOT_BYTES));
        // promote_after charges the allocated slot as soon as the copy is submitted.
        // land publishes the slot without charging those bytes a second time.
        let cache = moe.device(0).unwrap();
        cache.promoting.push((Backbone(3).full(3), 0, 0));
        cache.resident_bytes += SLOT_BYTES;
        assert_eq!(moe.scratch_expert_usage(0), (4, 4 * SLOT_BYTES, evictable, evictable * SLOT_BYTES));
        moe.device(0).unwrap().land(0, |_, _, _| Ok(())).unwrap();
        assert_eq!(moe.scratch_expert_usage(0), (4, 4 * SLOT_BYTES, evictable + 1, (evictable + 1) * SLOT_BYTES));
        assert_eq!(moe.scratch_expert_usage(1), (0, 0, 0, 0));
    }

    #[test]
    fn pooled_preallocation_uses_available_slack_without_a_physical_margin() {
        let mib = 1 << 20;
        let wanted = 64 * mib;
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, (32 + 512) * mib, true), 0);
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, wanted, true), 0);
        assert_eq!(reservation_shortfall(wanted, wanted + TRANSIENT_MARGIN, 32 * mib, false), 96 * mib);
    }

    #[test]
    fn failed_pressure_drain_suppresses_allocation_retry() {
        let mut attempts = 0;
        let result = retry_allocation(
            || {
                attempts += 1;
                CUDA_ERROR_MEMORY_ALLOCATION
            },
            || anyhow::bail!("deferred cudaFree failed"),
        );
        assert_eq!(result.unwrap_err().to_string(), "deferred cudaFree failed");
        assert_eq!(attempts, 1);
    }

    #[derive(Default)]
    struct FakePressure {
        free: usize,
        slots: usize,
        slot_bytes: usize,
        scratch: usize,
        arena: usize,
        log: Vec<&'static str>,
    }
    impl PressureSteps for FakePressure {
        fn measure(&mut self) -> Result<usize> {
            Ok(self.free)
        }
        fn trim_scratch(&mut self) -> Result<usize> {
            self.log.push("scratch");
            self.free += self.scratch;
            Ok(std::mem::take(&mut self.scratch))
        }
        fn trim_index(&mut self) -> Result<usize> {
            self.log.push("index");
            Ok(0)
        }
        fn release_arena(&mut self) -> Result<usize> {
            self.log.push("arena");
            self.free += self.arena;
            Ok(std::mem::take(&mut self.arena))
        }
        fn evict(&mut self, remaining: &mut usize, needed: usize) -> Result<()> {
            self.log.push("evict");
            let mut released = 0;
            for _ in 0..8.min(*remaining) {
                if self.slots == 0 {
                    *remaining = 0;
                    break;
                }
                self.slots -= 1;
                *remaining -= 1;
                self.free += self.slot_bytes;
                released += self.slot_bytes;
                if released >= needed {
                    break;
                }
            }
            Ok(())
        }
    }

    fn pressure(mut steps: FakePressure, target: usize) -> (FakePressure, usize) {
        let (mut first, mut last) = (None, 0);
        let remaining = steps.slots;
        run_pressure(&mut steps, remaining, |_| target, &mut first, &mut last).unwrap();
        (steps, last)
    }

    /// `WW_TRANSIENT_FLOOR_MIB` (docs/notes/transient-headroom-2026-12-15.md):
    /// off, every path keeps its own margin; on, every transient target is the
    /// request plus max(that margin, the floor).
    #[test]
    fn transient_targets_follow_the_floor() {
        let mib = 1 << 20;
        let (b, f) = (1_325_400_064usize, 1536 * mib);
        assert_eq!(reservation_target(b, None, 0), b + TRANSIENT_MARGIN);
        assert_eq!(reservation_target(b, Some(b + 512 * mib), 0), b + 512 * mib);
        assert_eq!(recovery_target(b, 0), b);
        assert_eq!(Pressure::Pool { retry_failed: false }.target(b, 0, 0), b + 64 * mib);
        assert_eq!(Pressure::Pool { retry_failed: true }.target(b, b + 10, 0), b + 10 + 64 * mib);
        assert_eq!(Pressure::Plain { reclaim: 0 }.target(b, 0, 0), b);
        assert_eq!(reservation_target(b, None, f), b + f);
        assert_eq!(reservation_target(b, Some(b + 2048 * mib), f), b + 2048 * mib, "a caller's own target stays");
        assert_eq!(recovery_target(b, f), b + f);
        assert_eq!(Pressure::Pool { retry_failed: false }.target(b, 0, f), b + f);
        assert_eq!(Pressure::Pool { retry_failed: true }.target(b, b + 10, f), b + 10 + f);
        assert_eq!(Pressure::Plain { reclaim: 0 }.target(b, 0, f), b, "a plain pass gets its target from the caller");
    }

    /// Fake allocator: session pack-1214-inv boot A1's TP staging event
    /// (1,325 MB requested with 1,350 MB free) through the reservation's
    /// pressure pass, then the allocation itself.
    #[test]
    fn reservation_with_a_floor_leaves_the_floor_free_after_the_allocation() {
        let mib = 1 << 20;
        let request = 1_325_400_064;
        for (floor, left) in [(0, TRANSIENT_MARGIN), (768 * mib, 768 * mib), (1536 * mib, 1536 * mib)] {
            let steps = FakePressure { free: 1_350_000_000, slots: 1000, slot_bytes: SLOT_BYTES, ..Default::default() };
            let (s, free) = pressure(steps, reservation_target(request, None, floor));
            let after = free - request;
            assert!(after >= left, "floor {floor}: {after} free after the allocation");
            assert!(after < left + SLOT_BYTES, "floor {floor}: evicts only what the target needs ({after})");
            assert_eq!(1000 - s.slots, (request + left - 1_350_000_000).div_ceil(SLOT_BYTES), "floor {floor}");
        }
    }

    #[test]
    fn floor_check_runs_the_pass_only_when_short() {
        let mib = 1 << 20;
        let f = 1536 * mib;
        assert!(!floor_check(0, 10, || panic!("measured with the floor off"), |_, _| panic!()).unwrap());
        assert!(!floor_check(f, 100 * mib, || Ok(f + 100 * mib), |_, _| panic!("no shortfall")).unwrap());
        // Before a 788 MB kernel scratch with 802 MB free (session pack-1214-inv boot B1).
        let mut calls = vec![];
        assert!(floor_check(f, 788_529_152, || Ok(802_422_784), |t, s| {
            calls.push((t, s));
            Ok(())
        })
        .unwrap());
        assert_eq!(calls, [(788_529_152 + f, 788_529_152 + f - 802_422_784)]);
        // After native growth or at a prompt chunk: the floor alone.
        calls.clear();
        assert!(floor_check(f, 0, || Ok(36 * mib), |t, s| {
            calls.push((t, s));
            Ok(())
        })
        .unwrap());
        assert_eq!(calls, [(f, f - 36 * mib)]);
        assert!(floor_check(f, 0, || Ok(0), |_, _| anyhow::bail!("drain failed")).is_err());
        assert!(floor_check(f, 0, || anyhow::bail!("query failed"), |_, _| panic!()).is_err());
    }

    #[test]
    fn pressure_releases_the_decode_arena_only_after_expert_slots_run_out() {
        // Slots cannot cover the target: every slot goes first, then the arena.
        let (s, free) = pressure(FakePressure { slots: 10, slot_bytes: 10, scratch: 5, arena: 1000, ..Default::default() }, 500);
        assert_eq!(s.slots, 0);
        let arena_at = s.log.iter().position(|&l| l == "arena").unwrap();
        assert!(s.log[..arena_at].iter().filter(|&&l| l == "evict").count() >= 2);
        assert!(!s.log[arena_at..].contains(&"evict"));
        assert_eq!(s.log.iter().filter(|&&l| l == "arena").count(), 1);
        assert_eq!(free, 5 + 100 + 1000);
        // Slots suffice: the arena is never touched.
        let (s, _) = pressure(FakePressure { slots: 50, slot_bytes: 10, arena: 1000, ..Default::default() }, 200);
        assert!(!s.log.contains(&"arena") && s.arena == 1000);
        // No slots at all: idle scratch and index first, then the arena.
        let (s, free) = pressure(FakePressure { scratch: 5, arena: 7, ..Default::default() }, 100);
        assert_eq!(s.log, ["scratch", "index", "arena"]);
        assert_eq!(free, 12, "still short: the pass ends after the single arena release");
        // Enough after the scratch trim: nothing else runs.
        let (s, _) = pressure(FakePressure { scratch: 100, arena: 7, slots: 3, slot_bytes: 1, ..Default::default() }, 50);
        assert_eq!(s.log, ["scratch"]);
    }

    #[test]
    fn early_staging_parses_its_values_and_rejects_others() {
        assert_eq!(parse_early_staging(None), Some(EarlyStaging::Off));
        assert_eq!(parse_early_staging(Some("0")), Some(EarlyStaging::Off));
        assert_eq!(parse_early_staging(Some("1")), Some(EarlyStaging::Stream));
        for bad in ["", "on", "true", "2", " 1"] {
            assert_eq!(parse_early_staging(Some(bad)), None, "{bad:?}");
        }
    }

    /// N1 issue order: the default keeps router, shared expert, staging; the
    /// flag moves the staging between the router and the shared expert. Every
    /// plan runs each step once and never stages before the router (the
    /// copies read its packed routes); a graph segment has already routed.
    #[test]
    fn early_staging_moves_only_the_staging_ahead_of_the_shared_expert() {
        use EntryStep::*;
        assert_eq!(moe_entry_plan(EarlyStaging::Off, false), [Router, Shared, Staging]);
        assert_eq!(moe_entry_plan(EarlyStaging::Stream, false), [Router, Staging, Shared]);
        for mode in [EarlyStaging::Off, EarlyStaging::Stream] {
            assert_eq!(moe_entry_plan(mode, true), [Staging]);
            let plan = moe_entry_plan(mode, false);
            for step in [Router, Shared, Staging] {
                assert_eq!(plan.iter().filter(|&&s| s == step).count(), 1, "{mode:?} {step:?}");
            }
            let at = |step| plan.iter().position(|&s| s == step).unwrap();
            assert!(at(Router) < at(Staging) && at(Router) < at(Shared), "{mode:?}");
        }
    }

    /// `WW_EARLY_STAGING=1` identity on the hardware: the stage-stream copies
    /// (`ds_moe_peer_stage_decode`) land exactly the bytes of the legacy
    /// `ds_moe_peer_routes` + `ds_moe_peer_stage` pair, at the same peer
    /// addresses. Each round writes the sources with an async device copy on
    /// the owner's legacy stream right before staging (the copies must wait
    /// for it) and poisons the peer destinations first. Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_early_staging_copies_match_legacy -- --ignored --nocapture
    #[test]
    #[ignore = "requires two peer-capable CUDA devices"]
    fn cuda_early_staging_copies_match_legacy() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemcpyAsync(
                dst: *mut c_void,
                src: *const c_void,
                bytes: usize,
                kind: i32,
                stream: *mut c_void,
            ) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const D2D: i32 = 3;
        let (owner, peer) = (0, 1);
        let (batch, k) = (6usize, TOP_K);
        let count = batch * k * 2;
        let nx = batch * HIDDEN;
        let max_rows = batch * k;
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut owned: Vec<(i32, *mut c_void)> = Vec::new();
        let mut link: *mut c_void = ptr::null_mut();
        let result = (|| -> Result<()> {
            cuda(unsafe { cudaSetDevice(owner) })?;
            let mut alloc = |bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push((owner, p));
                Ok(p)
            };
            let src_packed = alloc(count * 4)?;
            let src_x = alloc(nx * 4)?;
            let fresh_packed = alloc(count * 4)?;
            let fresh_x = alloc(nx * 4)?;
            cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
            let mut bytes = 0usize;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Routes, ptr::null(), count, 0, &mut bytes)
            })?;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Staging, ptr::null(), nx, max_rows, &mut bytes)
            })?;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            let mut first: Option<(*mut f32, *mut f32, *mut f32)> = None;
            for round in 0..4 {
                for stream in [false, true] {
                    let packed: Vec<u32> = (0..count).map(|_| next() as u32).collect();
                    let xs: Vec<u32> = (0..nx).map(|_| next() as u32).collect();
                    cuda(unsafe { cudaSetDevice(owner) })?;
                    cuda(unsafe { cudaMemcpy(fresh_packed, packed.as_ptr().cast(), count * 4, H2D) })?;
                    cuda(unsafe { cudaMemcpy(fresh_x, xs.as_ptr().cast(), nx * 4, H2D) })?;
                    cuda(unsafe { cudaMemset(src_packed, 0, count * 4) })?;
                    cuda(unsafe { cudaMemset(src_x, 0, nx * 4) })?;
                    if let Some((routes, x, _)) = first {
                        cuda(unsafe { cudaSetDevice(peer) })?;
                        cuda(unsafe { cudaMemset(routes.cast(), 0xff, count * 4) })?;
                        cuda(unsafe { cudaMemset(x.cast(), 0xff, nx * 4) })?;
                        cuda(unsafe { cudaDeviceSynchronize() })?;
                        cuda(unsafe { cudaSetDevice(owner) })?;
                    }
                    // The producers: async on the owner's legacy stream.
                    cuda(unsafe { cudaMemcpyAsync(src_packed, fresh_packed, count * 4, D2D, ptr::null_mut()) })?;
                    cuda(unsafe { cudaMemcpyAsync(src_x, fresh_x, nx * 4, D2D, ptr::null_mut()) })?;
                    cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
                    let (mut routes, mut x, mut output) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                    if stream {
                        cuda(unsafe {
                            ds_moe_peer_stage_decode(
                                link,
                                src_packed.cast(),
                                count,
                                src_x.cast(),
                                nx,
                                max_rows,
                                &mut routes,
                                &mut x,
                                &mut output,
                            )
                        })?;
                    } else {
                        cuda(unsafe { ds_moe_peer_routes(link, src_packed.cast(), count, &mut routes) })?;
                        cuda(unsafe {
                            ds_moe_peer_stage(link, src_x.cast(), nx, max_rows, &mut x, &mut output)
                        })?;
                    }
                    cuda(unsafe { ds_moe_peer_end(link) })?;
                    match first {
                        None => first = Some((routes, x, output)),
                        Some(expected) => ensure!(expected == (routes, x, output), "peer addresses moved"),
                    }
                    let mut got_packed = vec![0u32; count];
                    let mut got_x = vec![0u32; nx];
                    cuda(unsafe { cudaSetDevice(peer) })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                    cuda(unsafe { cudaMemcpy(got_packed.as_mut_ptr().cast(), routes.cast(), count * 4, D2H) })?;
                    cuda(unsafe { cudaMemcpy(got_x.as_mut_ptr().cast(), x.cast(), nx * 4, D2H) })?;
                    cuda(unsafe { cudaSetDevice(owner) })?;
                    ensure!(got_packed == packed, "round {round} stream {stream}: routes differ");
                    ensure!(got_x == xs, "round {round} stream {stream}: x differs");
                }
            }
            Ok(())
        })();
        for (device, p) in owned {
            unsafe {
                cudaSetDevice(device);
                cudaFree(p);
            }
        }
        if !link.is_null() {
            unsafe { ds_moe_peer_free(link) };
        }
        unsafe { cudaSetDevice(owner) };
        result
    }

    /// `WW_HOP_FUSION=...,collect` identity on the hardware (R4-9 stage 2):
    /// the fused collect (peer push + owner poller + `scatter_peer` from the
    /// owner's landing) gives bit-identical `weighted` and bit-identical final
    /// MoE outputs (`ds_moe_finish`, the rank-ordered K-slot sum + shared
    /// expert, BF16-rounded) to the event path (`ds_moe_peer_end` + copy into
    /// a separate destination + `scatter_peer`). Flag and event mode; push and
    /// direct (the direct "expert pass" is an async P2P copy into the landing
    /// on the peer's legacy stream, so it checks the protocol, not the
    /// visibility of SM stores before a separate kernel: stage 0's
    /// `store-signal-kernel` does that); 6 tokens with half their routes on
    /// the peer and 48 tokens with every route on the peer (288 rows: two
    /// scatter launches). The peer's rows are written by an async copy on its
    /// legacy stream behind a 20 ms spin (a late "late pass"), the landing is
    /// poisoned first, and the scatter is enqueued right after the call: only
    /// the poller (or event) orders it. Negative control: the same with the
    /// owner's wait skipped must scatter the poison into every peer slot.
    /// The fused, direct and negative-control paths run again with
    /// `WW_DECODE_FUSE=hop` armed (`+fuse`): the wait folded into the first
    /// scatter (6 tokens) or, above the residency bound (48 tokens), the plain
    /// poller.
    /// Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hop_fusion_collect_matches_copy -- --ignored --nocapture
    #[test]
    #[ignore = "requires two peer-capable CUDA devices"]
    fn cuda_hop_fusion_collect_matches_copy() -> Result<()> {
        use crate::hop::test_ffi::*;
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemcpyAsync(
                dst: *mut c_void,
                src: *const c_void,
                bytes: usize,
                kind: i32,
                stream: *mut c_void,
            ) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const DEFAULT: i32 = 4;
        const SPIN_NS: u64 = 20_000_000;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (owner, peer) = (0, 1);
        let bound = 48usize;
        let caps = crate::hop::capacities(
            crate::hop::Channels { staging: true, collect: true, ..Default::default() },
            bound,
        );
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Finite values in [-1, 1): exact bits survive every path or none.
        let mut value = move || (next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let mut owned: Vec<(i32, *mut c_void)> = Vec::new();
        let mut link: *mut c_void = ptr::null_mut();
        let mut booted = false;
        let result = (|| -> Result<()> {
            let mut alloc = |device: i32, bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaSetDevice(device) })?;
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push((device, p));
                cuda(unsafe { cudaSetDevice(owner) })?;
                Ok(p)
            };
            let max_rows = bound * TOP_K;
            let max_nx = bound * HIDDEN;
            let src_x = alloc(owner, max_nx * 4)?;
            let weighted = alloc(owner, max_rows * HIDDEN * 4)?;
            let shared = alloc(owner, max_nx * 4)?;
            let compact = alloc(owner, max_rows * HIDDEN * 4)?;
            let fresh = alloc(peer, max_rows * HIDDEN * 4)?;
            // The peer's expert-output region of the link (as forward_resident gets it).
            cuda(unsafe { cudaSetDevice(owner) })?;
            cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
            let mut bytes = 0usize;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Staging, ptr::null(), max_nx, max_rows, &mut bytes)
            })?;
            let (mut peer_x, mut peer_output): (*mut f32, *mut f32) = (ptr::null_mut(), ptr::null_mut());
            cuda(unsafe { ds_moe_peer_stage(link, src_x.cast(), max_nx, max_rows, &mut peer_x, &mut peer_output) })?;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            let mut skipped = 0u64;
            for flag_mode in [1, 0] {
                cuda(unsafe { ds_hop_init(owner, peer, caps.as_ptr(), 10_000_000_000, flag_mode, 0, 1) })?;
                booted = true;
                let landing = ds_hop_landing(owner, crate::hop::KIND_COLLECT);
                ensure!(!landing.is_null(), "no collect landing");
                for (batch, share) in [(6usize, 2usize), (bound, 1)] {
                    // Every `share`-th (token, rank) slot is the peer's.
                    let slots: Vec<i32> = (0..batch * TOP_K).filter(|i| i % share == 0).map(|i| i as i32).collect();
                    for round in 0..2 {
                        // A shuffled peer row order (the builder's expert-major order).
                        let mut ids = slots.clone();
                        for i in (1..ids.len()).rev() {
                            let j = (value().to_bits() as usize) % (i + 1);
                            ids.swap(i, j);
                        }
                        let rows = ids.len();
                        let peer_rows: Vec<f32> = (0..rows * HIDDEN).map(|_| value()).collect();
                        let own: Vec<f32> = (0..batch * TOP_K * HIDDEN).map(|_| value()).collect();
                        let base: Vec<f32> = (0..batch * HIDDEN).map(|_| value()).collect();
                        let mut reference: Option<(Vec<u32>, Vec<u32>)> = None;
                        // `+fuse`: `WW_DECODE_FUSE=hop` armed (the owner's wait spins inside the
                        // first scatter, or runs as the plain poller above the residency bound).
                        for full in ["copy", "fused", "direct", "no-wait", "fused+fuse", "direct+fuse", "no-wait+fuse"] {
                            let what = format!("mode {flag_mode} batch {batch} round {round} {full}");
                            let path = full.trim_end_matches("+fuse");
                            let _armed = crate::decode_fuse::arm_mask(if full.ends_with("+fuse") {
                                crate::decode_fuse::HOP
                            } else {
                                0
                            });
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemcpy(fresh, peer_rows.as_ptr().cast(), rows * HIDDEN * 4, H2D) })?;
                            cuda(unsafe { cudaMemset(peer_output.cast(), 0, rows * HIDDEN * 4) })?;
                            cuda(unsafe { cudaDeviceSynchronize() })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            cuda(unsafe { cudaMemcpy(weighted, own.as_ptr().cast(), own.len() * 4, H2D) })?;
                            cuda(unsafe { cudaMemcpy(shared, base.as_ptr().cast(), base.len() * 4, H2D) })?;
                            cuda(unsafe { cudaMemset(landing, 0xff, caps[3] as usize) })?;
                            cuda(unsafe { cudaMemset(compact, 0, max_rows * HIDDEN * 4) })?;
                            cuda(unsafe { cudaDeviceSynchronize() })?;
                            // The producer: late, async, on the peer's legacy stream.
                            let target = if path == "direct" { landing } else { peer_output.cast() };
                            cuda(unsafe { ds_hop_debug_spin(peer, SPIN_NS) })?;
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemcpyAsync(target, fresh, rows * HIDDEN * 4, DEFAULT, ptr::null_mut()) })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            match path {
                                "copy" => {
                                    cuda(unsafe { ds_moe_peer_end(link) })?;
                                    cuda(unsafe {
                                        ds_moe_peer_collect(
                                            link,
                                            peer_output,
                                            compact.cast(),
                                            ids.as_ptr(),
                                            rows as i32,
                                            weighted.cast(),
                                        )
                                    })?;
                                }
                                _ => {
                                    if path == "no-wait" {
                                        ds_hop_test_skip_next_wait(crate::hop::KIND_COLLECT);
                                        skipped += 1;
                                    }
                                    cuda(unsafe {
                                        ds_moe_peer_collect_fused(
                                            link,
                                            target.cast(),
                                            ids.as_ptr(),
                                            rows as i32,
                                            weighted.cast(),
                                            i32::from(path == "direct"),
                                        )
                                    })?;
                                }
                            }
                            cuda(unsafe { ds_moe_finish(weighted.cast(), shared.cast(), batch * HIDDEN, TOP_K as i32) })?;
                            for device in [owner, peer] {
                                cuda(unsafe { cudaSetDevice(device) })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                            }
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            let mut got_w = vec![0u32; batch * TOP_K * HIDDEN];
                            let mut got_y = vec![0u32; batch * HIDDEN];
                            cuda(unsafe { cudaMemcpy(got_w.as_mut_ptr().cast(), weighted, got_w.len() * 4, D2H) })?;
                            cuda(unsafe { cudaMemcpy(got_y.as_mut_ptr().cast(), shared, got_y.len() * 4, D2H) })?;
                            if path == "no-wait" {
                                // Unordered scatter: it ran before the late push
                                // landed, so every peer slot holds the poison.
                                ensure!(
                                    ids.iter().all(|&slot| got_w[slot as usize * HIDDEN..][..HIDDEN].iter().all(|&w| w == u32::MAX)),
                                    "{what}: the negative control saw landed data (the harness cannot see races)"
                                );
                                continue;
                            }
                            // Sanity: the peer rows landed in their slots.
                            for (row, &slot) in ids.iter().enumerate() {
                                let want: Vec<u32> = peer_rows[row * HIDDEN..][..HIDDEN].iter().map(|v| v.to_bits()).collect();
                                ensure!(got_w[slot as usize * HIDDEN..][..HIDDEN] == want[..], "{what}: row {row} -> slot {slot}");
                            }
                            match &reference {
                                None => reference = Some((got_w, got_y)),
                                Some((w, y)) => {
                                    ensure!(&got_w == w, "{what}: weighted differs from the copy path");
                                    ensure!(&got_y == y, "{what}: final output differs from the copy path");
                                }
                            }
                        }
                    }
                }
                let mut counters = [0u64; 5];
                cuda(unsafe { ds_hop_counters(counters.as_mut_ptr()) })?;
                ensure!(counters[0] == 0 && counters[1] == 0, "timeouts/violations {counters:?}");
                ensure!(unsafe { ds_hop_test_skipped_waits() } == skipped, "negative controls run");
                unsafe { ds_hop_shutdown() };
                booted = false;
                skipped = 0;
            }
            Ok(())
        })();
        if booted {
            unsafe { ds_hop_shutdown() };
        }
        for (device, p) in owned {
            unsafe {
                cudaSetDevice(device);
                cudaFree(p);
            }
        }
        if !link.is_null() {
            unsafe { ds_moe_peer_free(link) };
        }
        unsafe { cudaSetDevice(owner) };
        result
    }

    /// `WW_HOP_FUSION=staging` identity on the hardware (R4-9 stage 1): the
    /// fused staging (side-stream push + peer poller) lands exactly the bytes
    /// of the legacy `ds_moe_peer_routes` + `ds_moe_peer_stage` copies, and
    /// hands out the same expert-output region. Both modes (flag, event), at
    /// 6 rows and at the landing bound (48). The sources are written by an
    /// async device copy on the owner's legacy stream behind a 20 ms spin, the
    /// landing is poisoned first, and the peer reads it with an async copy
    /// on its legacy stream enqueued right after the staging: only the
    /// poller (or event) orders that read. Negative control: the same with the
    /// wait skipped must read the poison in every row. Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hop_fusion_staging_matches_copy -- --ignored --nocapture
    #[test]
    #[ignore = "requires two peer-capable CUDA devices"]
    fn cuda_hop_fusion_staging_matches_copy() -> Result<()> {
        use crate::hop::test_ffi::*;
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemcpyAsync(
                dst: *mut c_void,
                src: *const c_void,
                bytes: usize,
                kind: i32,
                stream: *mut c_void,
            ) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const D2D: i32 = 3;
        const SPIN_NS: u64 = 20_000_000;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (owner, peer) = (0, 1);
        let bound = 48usize;
        let caps = crate::hop::capacities(
            crate::hop::Channels { staging: true, ..Default::default() },
            bound,
        );
        let mut state = 0x1319_8a2e_0370_7344u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut owned: Vec<(i32, *mut c_void)> = Vec::new();
        let mut link: *mut c_void = ptr::null_mut();
        let mut booted = false;
        let result = (|| -> Result<()> {
            let mut alloc = |device: i32, bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaSetDevice(device) })?;
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push((device, p));
                cuda(unsafe { cudaSetDevice(owner) })?;
                Ok(p)
            };
            let max_count = bound * TOP_K * 2;
            let max_nx = bound * HIDDEN;
            let src_packed = alloc(owner, max_count * 4)?;
            let src_x = alloc(owner, max_nx * 4)?;
            let fresh_packed = alloc(owner, max_count * 4)?;
            let fresh_x = alloc(owner, max_nx * 4)?;
            let seen_packed = alloc(peer, max_count * 4)?;
            let seen_x = alloc(peer, max_nx * 4)?;
            cuda(unsafe { cudaSetDevice(owner) })?;
            cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
            let mut bytes = 0usize;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Routes, ptr::null(), max_count, 0, &mut bytes)
            })?;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Staging, ptr::null(), max_nx, bound * TOP_K, &mut bytes)
            })?;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            for flag_mode in [1, 0] {
                cuda(unsafe { ds_hop_init(owner, peer, caps.as_ptr(), 10_000_000_000, flag_mode, 0, 1) })?;
                booted = true;
                for batch in [6usize, bound] {
                    let count = batch * TOP_K * 2;
                    let nx = batch * HIDDEN;
                    let max_rows = batch * TOP_K;
                    for round in 0..3 {
                        for path in ["copy", "fused", "no-wait"] {
                            let packed: Vec<u32> = (0..count).map(|_| next() as u32).collect();
                            let xs: Vec<u32> = (0..nx).map(|_| next() as u32).collect();
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            cuda(unsafe { cudaMemcpy(fresh_packed, packed.as_ptr().cast(), count * 4, H2D) })?;
                            cuda(unsafe { cudaMemcpy(fresh_x, xs.as_ptr().cast(), nx * 4, H2D) })?;
                            cuda(unsafe { cudaMemset(src_packed, 0, count * 4) })?;
                            cuda(unsafe { cudaMemset(src_x, 0, nx * 4) })?;
                            // Poison the landing and the peer's read-back buffers.
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            let landing = ds_hop_landing(peer, crate::hop::KIND_STAGING);
                            cuda(unsafe { cudaMemset(landing, 0xff, caps[0] as usize) })?;
                            cuda(unsafe { cudaMemset(seen_packed, 0, count * 4) })?;
                            cuda(unsafe { cudaMemset(seen_x, 0, nx * 4) })?;
                            cuda(unsafe { cudaDeviceSynchronize() })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            // The producers: late, async, on the owner's legacy stream.
                            cuda(unsafe { ds_hop_debug_spin(owner, SPIN_NS) })?;
                            cuda(unsafe { cudaMemcpyAsync(src_packed, fresh_packed, count * 4, D2D, ptr::null_mut()) })?;
                            cuda(unsafe { cudaMemcpyAsync(src_x, fresh_x, nx * 4, D2D, ptr::null_mut()) })?;
                            let (mut routes, mut x, mut output) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                            if path == "copy" {
                                cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
                                cuda(unsafe { ds_moe_peer_routes(link, src_packed.cast(), count, &mut routes) })?;
                                cuda(unsafe {
                                    ds_moe_peer_stage(link, src_x.cast(), nx, max_rows, &mut x, &mut output)
                                })?;
                            } else {
                                cuda(unsafe { ds_moe_peer_open(&mut link, owner, peer) })?;
                                if path == "no-wait" {
                                    ds_hop_test_skip_next_wait(crate::hop::KIND_STAGING);
                                }
                                cuda(unsafe {
                                    ds_moe_peer_stage_fused(
                                        link,
                                        src_packed.cast(),
                                        count,
                                        src_x.cast(),
                                        nx,
                                        max_rows,
                                        &mut routes,
                                        &mut x,
                                        &mut output,
                                    )
                                })?;
                                ensure!(routes.cast() == landing, "routes not in the landing");
                            }
                            // The consumer: an async read on the peer's legacy stream.
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemcpyAsync(seen_packed, routes.cast(), count * 4, D2D, ptr::null_mut()) })?;
                            cuda(unsafe { cudaMemcpyAsync(seen_x, x.cast(), nx * 4, D2D, ptr::null_mut()) })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            cuda(unsafe { ds_hop_join_side(owner) })?;
                            cuda(unsafe { ds_moe_peer_end(link) })?;
                            for device in [owner, peer] {
                                cuda(unsafe { cudaSetDevice(device) })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                            }
                            let mut got_packed = vec![0u32; count];
                            let mut got_x = vec![0u32; nx];
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemcpy(got_packed.as_mut_ptr().cast(), seen_packed, count * 4, D2H) })?;
                            cuda(unsafe { cudaMemcpy(got_x.as_mut_ptr().cast(), seen_x, nx * 4, D2H) })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            let what = format!("mode {flag_mode} batch {batch} round {round} {path}");
                            if path == "no-wait" {
                                // Unordered read: it ran before the late push,
                                // so every row is still the poison.
                                ensure!(
                                    got_x.chunks_exact(HIDDEN).all(|row| row.iter().all(|&w| w == u32::MAX)),
                                    "{what}: the negative control saw landed data (the harness cannot see races)"
                                );
                                ensure!(got_packed.iter().all(|&w| w == u32::MAX), "{what}: routes");
                            } else {
                                ensure!(got_packed == packed, "{what}: routes differ");
                                ensure!(got_x == xs, "{what}: x differs");
                            }
                            if path != "no-wait" {
                                let (mut legacy_x, mut legacy_out): (*mut f32, *mut f32) =
                                    (ptr::null_mut(), ptr::null_mut());
                                cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
                                cuda(unsafe {
                                    ds_moe_peer_stage(link, src_x.cast(), nx, max_rows, &mut legacy_x, &mut legacy_out)
                                })?;
                                cuda(unsafe { ds_moe_peer_end(link) })?;
                                ensure!(legacy_out == output, "{what}: the expert output region moved");
                            }
                        }
                    }
                }
                let mut counters = [0u64; 5];
                cuda(unsafe { ds_hop_counters(counters.as_mut_ptr()) })?;
                ensure!(counters[0] == 0 && counters[1] == 0, "timeouts/violations {counters:?}");
                ensure!(unsafe { ds_hop_test_skipped_waits() } == 6, "negative controls run");
                unsafe { ds_hop_shutdown() };
                booted = false;
            }
            Ok(())
        })();
        if booted {
            unsafe { ds_hop_shutdown() };
        }
        for (device, p) in owned {
            unsafe {
                cudaSetDevice(device);
                cudaFree(p);
            }
        }
        if !link.is_null() {
            unsafe { ds_moe_peer_free(link) };
        }
        unsafe { cudaSetDevice(owner) };
        result
    }

    /// R4-9 direct staging (`WW_HOP_FUSION_STAGING=direct`, §10.13), two GPUs,
    /// model-free: the real producers (`ds_hc_expand_prepare_to`, the last
    /// writer of the FFN input, and `ds_moe_route_topk_to`) run late on the
    /// owner's legacy stream (behind a 20 ms spin) with the peer's staging
    /// landing as their remote pointer; `ds_moe_peer_stage_direct` signals and
    /// the peer's legacy stream reads the landing with async copies enqueued
    /// right after. Against the copy path (same inputs, producers without a
    /// remote pointer, `ds_moe_peer_routes` + `ds_moe_peer_stage`): the
    /// peer-side routes and x and the owner's own x and packed routes are
    /// bit-identical, and the expert-output region is the same. Arms: `direct`
    /// (both producers store, signal), `x-push` (the record-mismatch
    /// fallback: routes direct, x pushed on the side stream), `no-wait` (the
    /// negative control: direct with the poll skipped must read the poison in
    /// every row). Flag and event mode, 6 and 48 rows. Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_hop_fusion_staging_direct_matches_copy -- --ignored --nocapture
    #[test]
    #[ignore = "requires two peer-capable CUDA devices"]
    fn cuda_hop_fusion_staging_direct_matches_copy() -> Result<()> {
        use crate::hop::test_ffi::*;
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemcpyAsync(
                dst: *mut c_void,
                src: *const c_void,
                bytes: usize,
                kind: i32,
                stream: *mut c_void,
            ) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn ds_hc_expand_prepare_to(
                device: i32,
                h: *mut f32,
                x: *const f32,
                mix: *const f32,
                norm: *const f32,
                out: *mut f32,
                h_inv: *mut f32,
                batch: i32,
                fast: i32,
                remote: *mut f32,
            ) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const D2D: i32 = 3;
        const SPIN_NS: u64 = 20_000_000;
        const CONTROLS: usize = 24;
        let _lock = crate::hop::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (owner, peer) = (0, 1);
        let bound = 48usize;
        let caps = crate::hop::capacities(crate::hop::Channels { staging: true, ..Default::default() }, bound);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut owned: Vec<(i32, *mut c_void)> = Vec::new();
        let mut link: *mut c_void = ptr::null_mut();
        let mut booted = false;
        let result = (|| -> Result<()> {
            let mut alloc = |device: i32, bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaSetDevice(device) })?;
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push((device, p));
                cuda(unsafe { cudaSetDevice(owner) })?;
                Ok(p)
            };
            let max_count = bound * TOP_K * 2;
            let max_nx = bound * HIDDEN;
            // Owner: producer inputs and outputs.
            let h = alloc(owner, bound * 4 * HIDDEN * 4)?;
            let y = alloc(owner, max_nx * 4)?;
            let mix = alloc(owner, bound * CONTROLS * 4)?;
            let norm = alloc(owner, HIDDEN * 4)?;
            let logits = alloc(owner, bound * EXPERTS * 4)?;
            let bias = alloc(owner, EXPERTS * 4)?;
            let x_out = alloc(owner, max_nx * 4)?;
            let h_inv = alloc(owner, bound * 4)?;
            let packed = alloc(owner, max_count * 4)?;
            // Peer: what its legacy stream read.
            let seen_packed = alloc(peer, max_count * 4)?;
            let seen_x = alloc(peer, max_nx * 4)?;
            cuda(unsafe { cudaSetDevice(owner) })?;
            cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
            let mut bytes = 0usize;
            cuda(unsafe { ds_moe_peer_prepare(link, PeerStorage::Routes, ptr::null(), max_count, 0, &mut bytes) })?;
            cuda(unsafe {
                ds_moe_peer_prepare(link, PeerStorage::Staging, ptr::null(), max_nx, bound * TOP_K, &mut bytes)
            })?;
            cuda(unsafe { ds_moe_peer_end(link) })?;
            let upload = |dst: *mut c_void, words: &[f32]| -> Result<()> {
                cuda(unsafe { cudaMemcpy(dst, words.as_ptr().cast(), words.len() * 4, H2D) })
            };
            let download = |src: *const c_void, n: usize| -> Result<Vec<u32>> {
                let mut v = vec![0u32; n];
                cuda(unsafe { cudaMemcpy(v.as_mut_ptr().cast(), src, n * 4, D2H) })?;
                Ok(v)
            };
            for flag_mode in [1, 0] {
                cuda(unsafe { ds_hop_init(owner, peer, caps.as_ptr(), 10_000_000_000, flag_mode, 0, 1) })?;
                booted = true;
                let landing = ds_hop_landing(peer, crate::hop::KIND_STAGING);
                for batch in [6usize, bound] {
                    let count = batch * TOP_K * 2;
                    let nx = batch * HIDDEN;
                    let max_rows = batch * TOP_K;
                    let x_offset = crate::hop::staging_x_offset(batch);
                    let unit = |n: usize, scale: f32, next: &mut dyn FnMut() -> u64| -> Vec<f32> {
                        (0..n).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale).collect()
                    };
                    for round in 0..3 {
                        let h0 = unit(batch * 4 * HIDDEN, 1.0, &mut next);
                        let y0 = unit(nx, 1.0, &mut next);
                        let mix0: Vec<f32> = unit(batch * CONTROLS, 0.5, &mut next).iter().map(|v| v + 0.5).collect();
                        let norm0: Vec<f32> = unit(HIDDEN, 0.25, &mut next).iter().map(|v| v + 1.0).collect();
                        let logits0 = unit(batch * EXPERTS, 4.0, &mut next);
                        let bias0 = unit(EXPERTS, 0.1, &mut next);
                        let mut reference: Option<[Vec<u32>; 4]> = None;
                        for path in ["copy", "direct", "x-push", "no-wait"] {
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            upload(h, &h0)?;
                            upload(y, &y0)?;
                            upload(mix, &mix0)?;
                            upload(norm, &norm0)?;
                            upload(logits, &logits0)?;
                            upload(bias, &bias0)?;
                            cuda(unsafe { cudaMemset(x_out, 0, nx * 4) })?;
                            cuda(unsafe { cudaMemset(packed, 0, count * 4) })?;
                            // Poison the landing and the peer's read-back buffers.
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemset(landing, 0xff, caps[0] as usize) })?;
                            cuda(unsafe { cudaMemset(seen_packed, 0, count * 4) })?;
                            cuda(unsafe { cudaMemset(seen_x, 0, nx * 4) })?;
                            cuda(unsafe { cudaDeviceSynchronize() })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            cuda(unsafe { cudaDeviceSynchronize() })?;
                            // The producers: late, on the owner's legacy stream.
                            let direct_routes = path != "copy";
                            let direct_x = path == "direct" || path == "no-wait";
                            let routes_remote: *mut f32 = if direct_routes { landing.cast() } else { ptr::null_mut() };
                            let x_remote: *mut f32 = if direct_x {
                                unsafe { landing.cast::<u8>().add(x_offset).cast() }
                            } else {
                                ptr::null_mut()
                            };
                            cuda(unsafe { ds_hop_debug_spin(owner, SPIN_NS) })?;
                            cuda(unsafe {
                                ds_hc_expand_prepare_to(
                                    owner,
                                    h.cast(),
                                    y.cast(),
                                    mix.cast(),
                                    norm.cast(),
                                    x_out.cast(),
                                    h_inv.cast(),
                                    batch as i32,
                                    1,
                                    x_remote,
                                )
                            })?;
                            cuda(unsafe {
                                ds_moe_route_topk_to(
                                    logits.cast(),
                                    bias.cast(),
                                    batch as i32,
                                    EXPERTS as i32,
                                    TOP_K as i32,
                                    packed.cast(),
                                    routes_remote,
                                )
                            })?;
                            let (mut routes, mut px, mut output) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
                            if path == "copy" {
                                cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
                                cuda(unsafe { ds_moe_peer_routes(link, packed.cast(), count, &mut routes) })?;
                                cuda(unsafe { ds_moe_peer_stage(link, x_out.cast(), nx, max_rows, &mut px, &mut output) })?;
                            } else {
                                cuda(unsafe { ds_moe_peer_open(&mut link, owner, peer) })?;
                                if path == "no-wait" {
                                    ds_hop_test_skip_next_wait(crate::hop::KIND_STAGING);
                                }
                                cuda(unsafe {
                                    ds_moe_peer_stage_direct(
                                        link,
                                        count,
                                        x_out.cast(),
                                        nx,
                                        max_rows,
                                        i32::from(direct_x),
                                        &mut routes,
                                        &mut px,
                                        &mut output,
                                    )
                                })?;
                                ensure!(routes.cast() == landing, "routes not in the landing");
                                ensure!(px.cast::<u8>() == unsafe { landing.cast::<u8>().add(x_offset) }, "x offset");
                            }
                            // The consumer: async reads on the peer's legacy stream.
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            cuda(unsafe { cudaMemcpyAsync(seen_packed, routes.cast(), count * 4, D2D, ptr::null_mut()) })?;
                            cuda(unsafe { cudaMemcpyAsync(seen_x, px.cast(), nx * 4, D2D, ptr::null_mut()) })?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            cuda(unsafe { ds_hop_join_side(owner) })?;
                            cuda(unsafe { ds_moe_peer_end(link) })?;
                            for device in [owner, peer] {
                                cuda(unsafe { cudaSetDevice(device) })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                            }
                            cuda(unsafe { cudaSetDevice(peer) })?;
                            let got_packed = download(seen_packed, count)?;
                            let got_x = download(seen_x, nx)?;
                            // The landing itself after everything settled.
                            let landed_packed = download(routes.cast(), count)?;
                            let landed_x = download(px.cast(), nx)?;
                            cuda(unsafe { cudaSetDevice(owner) })?;
                            let own_x = download(x_out, nx)?;
                            let own_packed = download(packed, count)?;
                            let what = format!("mode {flag_mode} batch {batch} round {round} {path}");
                            match (&reference, path) {
                                (None, "copy") => {
                                    ensure!(got_packed == own_packed && got_x == own_x, "{what}: the copy path itself");
                                    reference = Some([got_packed, got_x, own_packed, own_x]);
                                }
                                (Some([ref_packed, ref_x, _, _]), "no-wait") => {
                                    // Unordered read: it ran before the late
                                    // producers, so every row is the poison.
                                    ensure!(
                                        got_x.chunks_exact(HIDDEN).all(|row| row.iter().all(|&w| w == u32::MAX)),
                                        "{what}: the negative control saw landed data (the harness cannot see races)"
                                    );
                                    ensure!(got_packed.iter().all(|&w| w == u32::MAX), "{what}: routes");
                                    // The stores did land (later): same bytes.
                                    ensure!(&landed_packed == ref_packed && &landed_x == ref_x, "{what}: landing");
                                }
                                (Some([ref_packed, ref_x, ref_own_packed, ref_own_x]), _) => {
                                    ensure!(&got_packed == ref_packed, "{what}: peer routes differ from the copy path");
                                    ensure!(&got_x == ref_x, "{what}: peer x differs from the copy path");
                                    ensure!(&landed_packed == ref_packed && &landed_x == ref_x, "{what}: landing");
                                    ensure!(&own_packed == ref_own_packed, "{what}: owner routes differ");
                                    ensure!(&own_x == ref_own_x, "{what}: owner x differs");
                                }
                                _ => bail!("{what}: no reference"),
                            }
                            if path != "copy" && path != "no-wait" {
                                let (mut legacy_x, mut legacy_out): (*mut f32, *mut f32) = (ptr::null_mut(), ptr::null_mut());
                                cuda(unsafe { ds_moe_peer_begin(&mut link, owner, peer) })?;
                                cuda(unsafe {
                                    ds_moe_peer_stage(link, x_out.cast(), nx, max_rows, &mut legacy_x, &mut legacy_out)
                                })?;
                                cuda(unsafe { ds_moe_peer_end(link) })?;
                                ensure!(legacy_out == output, "{what}: the expert output region moved");
                            }
                        }
                    }
                }
                let mut counters = [0u64; 5];
                cuda(unsafe { ds_hop_counters(counters.as_mut_ptr()) })?;
                ensure!(counters[0] == 0 && counters[1] == 0, "timeouts/violations {counters:?}");
                ensure!(unsafe { ds_hop_test_skipped_waits() } == 6, "negative controls run");
                unsafe { ds_hop_shutdown() };
                booted = false;
            }
            Ok(())
        })();
        if booted {
            unsafe { ds_hop_shutdown() };
        }
        for (device, p) in owned {
            unsafe {
                cudaSetDevice(device);
                cudaFree(p);
            }
        }
        if !link.is_null() {
            unsafe { ds_moe_peer_free(link) };
        }
        unsafe { cudaSetDevice(owner) };
        result
    }

    #[test]
    fn decode_moe_path_names_the_branch_and_its_vetoes() {
        let (path, line) = decode_moe_path_text(true, true, false, false, false);
        assert_eq!(path, "resident-nowait");
        assert!(line.contains("resident no-wait"), "{line}");
        let (path, line) = decode_moe_path_text(true, true, false, true, true);
        assert_eq!(path, "resident-wait");
        assert!(line.contains("disabled by WW_EXPERT_STATS, WW_MOE_STATS=1"), "{line}");
        let (path, line) = decode_moe_path_text(true, true, true, false, false);
        assert_eq!(path, "resident-wait");
        assert!(line.contains("WW_GPU_DISPATCH_VERIFY=1"), "{line}");
        assert_eq!(decode_moe_path_text(false, true, false, false, true).0, "resident-wait");
        let (path, line) = decode_moe_path_text(true, false, false, false, false);
        assert_eq!(path, "host");
        assert!(line.contains("no effect"), "{line}");
    }

    #[test]
    fn allocation_retry_only_handles_oom_once() {
        for (codes, calls, recoveries) in [
            ([0, 0], 1, 0),
            ([1, 0], 1, 0),
            ([2, 0], 2, 1),
            ([2, 2], 2, 1),
        ] {
            let (mut attempts, mut recovered) = (0, 0);
            let result = retry_allocation(
                || {
                    attempts += 1;
                    codes[attempts - 1]
                },
                || {
                    recovered += 1;
                    Ok(())
                },
            );
            assert_eq!((attempts, recovered), (calls, recoveries));
            assert_eq!(result.is_ok(), codes[calls - 1] == 0);
        }
    }

    #[test]
    fn cached_hits_protect_their_slot_during_eviction() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = None;
        cache.resident_bytes = 3 * SLOT_BYTES;
        // Null entries need no CUDA allocation. Exercise the same ordering
        // that protects experts collected for a pending group kernel.
        for i in 0..3 {
            cache.slots.insert(Backbone(2).full(i), (0, i as u64));
            cache
                .eviction_order
                .insert((0, i as u64, Backbone(2).full(i)));
        }
        assert_eq!(cache.touch(Backbone(2).full(0), 3), Some(0));
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&Backbone(2).full(1)));
        assert!(cache.slots.contains_key(&Backbone(2).full(0)));
        assert!(cache.slots.contains_key(&Backbone(2).full(2)));
    }

    #[test]
    fn lfu_preserves_group_slots_and_breaks_frequency_ties_by_recency() {
        let mut cache = DeviceCache::new(0).unwrap();
        let keys = [
            Backbone(39).full(383),
            Layer::Draft(0).full(0),
            Layer::Draft(2).full(127),
        ];
        let mut frequency = vec![0; EXPERT_KEYS].into_boxed_slice();
        for (i, key) in keys.iter().copied().enumerate() {
            cache.slots.insert(key, (0, i as u64 + 1));
            frequency[frequency_index(key)] = [8, 8, 1][i];
            cache
                .eviction_order
                .insert(([8, 8, 1][i], i as u64 + 1, key));
        }
        cache.frequencies = Some(frequency);
        cache.resident_bytes = 3 * SLOT_BYTES;
        assert_eq!(cache.touch(keys[2], 4), Some(0));
        cache.evict_slot(3).unwrap();
        assert!(!cache.slots.contains_key(&keys[0]));
        assert!(cache.slots.contains_key(&keys[2]));
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&keys[2]));
        assert_eq!(
            cache.frequencies.as_ref().unwrap()[frequency_index(keys[2])],
            2
        );
        assert!(cache.evict_slot(0).is_err());
        assert_eq!(cache.slots.len(), 1);
    }

    #[test]
    fn counting_sort_matches_expert_token_order() {
        use rand::{seq::index::sample, Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        for batch in [1, 31, 500, 8192] {
            // Token-major routes with distinct experts per token, as scored.
            let routes: Vec<Route> = (0..batch)
                .flat_map(|token| {
                    let experts = sample(&mut rng, EXPERTS, TOP_K).into_vec();
                    let weights: Vec<f32> = (0..TOP_K).map(|_| rng.gen()).collect();
                    experts
                        .into_iter()
                        .zip(weights)
                        .map(move |(expert, weight)| Route {
                            expert,
                            token,
                            rank: 0,
                            weight,
                        })
                })
                .collect();
            let mut reference = routes.clone();
            reference.sort_unstable_by_key(|r| (r.expert, r.token));
            assert_eq!(sort_by_expert::<EXPERTS>(routes), reference);
        }
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn prompt_shards_displace_full_slots_below_their_share() {
        let shard = Key(Backbone(3), 7, SlotFormat::Rank(0));
        let full = Backbone(3).full(9);
        let setup = |share: f64| {
            let mut cache = DeviceCache::new(0).unwrap();
            // The full slot is decode-hot; the prompt shard is cold.
            for (key, count, age) in [(shard, 1, 1), (full, 50, 2)] {
                cache.slots.insert(key, (0, age));
                cache.eviction_order.insert((count, age, key));
            }
            cache.resident_bytes = SLOT_BYTES + RANK_SLOT_BYTES;
            cache.rank_bytes = RANK_SLOT_BYTES;
            cache.decoding = false;
            cache.prefill_shard_share = share;
            cache.prompt_remaining = usize::MAX;
            cache
        };
        let mut below = setup(0.7);
        below.evict_slot(u64::MAX).unwrap();
        assert!(!below.slots.contains_key(&full) && below.slots.contains_key(&shard));
        assert_eq!(below.rank_bytes, RANK_SLOT_BYTES);
        let mut short = setup(0.7);
        short.prompt_remaining = 8192;
        short.evict_slot(u64::MAX).unwrap();
        assert!(!short.slots.contains_key(&shard) && short.slots.contains_key(&full));
        let mut busy = setup(0.7);
        busy.decoders_active = true;
        busy.evict_slot(u64::MAX).unwrap();
        assert!(!busy.slots.contains_key(&shard) && busy.slots.contains_key(&full));
        let mut plain = setup(0.0);
        plain.evict_slot(u64::MAX).unwrap();
        assert!(!plain.slots.contains_key(&shard) && plain.slots.contains_key(&full));
        assert_eq!(plain.rank_bytes, 0);
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn decode_misses_evict_prompt_shards_before_full_slots() {
        let mut cache = DeviceCache::new(0).unwrap();
        let shard = Key(Backbone(3), 7, SlotFormat::Rank(0));
        let full = Backbone(3).full(9);
        // The shard inherited a decode-hot count; the full slot is colder.
        for (key, count, age) in [(shard, 50, 1), (full, 2, 2)] {
            cache.slots.insert(key, (0, age));
            cache.eviction_order.insert((count, age, key));
        }
        cache.resident_bytes = SLOT_BYTES + RANK_SLOT_BYTES;
        cache.decoding = false;
        let mut prompt = DeviceCache::new(0).unwrap();
        prompt.slots = cache.slots.clone();
        prompt.eviction_order = cache.eviction_order.clone();
        prompt.resident_bytes = cache.resident_bytes;
        prompt.evict_slot(u64::MAX).unwrap();
        assert!(
            !prompt.slots.contains_key(&full),
            "prompt keeps plain LFU order"
        );
        cache.decoding = true;
        cache.evict_slot(u64::MAX).unwrap();
        assert!(!cache.slots.contains_key(&shard));
        assert!(cache.slots.contains_key(&full));
        // A shard pinned by the current group is skipped like any other slot.
        cache.slots.insert(shard, (0, 9));
        cache.eviction_order.insert((50, 9, shard));
        cache.evict_slot(5).unwrap();
        assert!(!cache.slots.contains_key(&full));
        assert!(cache.slots.contains_key(&shard));
    }

    #[cfg(feature = "recipe-prefill")]
    #[test]
    fn ranked_eviction_matches_reference_with_shared_expert_formats() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        let mut seed = 17_u32;
        for stamp in 1..=4000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let format = [SlotFormat::Full, SlotFormat::Rank(0), SlotFormat::Rank(1)]
                [(seed >> 16) as usize % 3];
            let key = Key(Backbone(2), (seed >> 8) as usize % 24, format);
            if cache.touch(key, stamp).is_none() {
                cache.record_access(key, None, stamp);
                cache.slots.insert(key, (0, stamp));
                cache.resident_bytes += format.bytes();
            }
            if stamp % 3 == 0 {
                let cutoff = stamp.saturating_sub(8);
                let reference = cache
                    .slots
                    .iter()
                    .filter(|(_, (_, age))| *age <= cutoff)
                    .min_by_key(|(k, (_, age))| {
                        (
                            cache.frequencies.as_ref().unwrap()[frequency_index(**k)],
                            *age,
                        )
                    })
                    .map(|(key, _)| *key);
                assert_eq!(cache.evict_slot(cutoff).is_ok(), reference.is_some());
                if let Some(key) = reference {
                    assert!(!cache.slots.contains_key(&key));
                }
            }
            assert_eq!(cache.slots.len(), cache.eviction_order.len());
        }
    }

    #[test]
    #[ignore = "needs WW_TEST_CUDA_DEVICE and the EXL3 checkpoint"]
    fn real_checkpoint_eviction_and_reload() -> Result<()> {
        unsafe extern "C" {
            fn ds_set_device(device: i32) -> i32;
        }
        let device = crate::env::var("WW_TEST_CUDA_DEVICE")?.parse()?;
        ensure!(
            unsafe { ds_set_device(device) } == 0,
            "cannot select test device"
        );
        let root = crate::env::var("WW_TEST_PACK")
            .unwrap_or_else(|_| "/mnt/models/dsv41-flash-1214-exl3".into());
        let weights = Weights::open(std::path::Path::new(&root))?;
        let x = (0..HIDDEN)
            .map(|i| (i as f32 * 0.3).sin())
            .collect::<Vec<_>>();
        let run = |cache: &mut DeviceCache, expert| -> Result<Vec<f32>> {
            let slot = cache.acquire(&weights, Backbone(0).full(expert), 2, u64::MAX)?;
            let mut y = vec![0.; HIDDEN];
            let job = Job {
                expert: slot,
                begin: 0,
                count: 1,
            };
            let mut scratch = cache.scratch as *mut c_void;
            let status = unsafe {
                ds_moe_run(
                    &mut scratch,
                    &mut cache.scratch_bytes,
                    &job,
                    1,
                    &slot,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                    1,
                )
            };
            cache.scratch = scratch as usize;
            cuda(status)?;
            Ok(y)
        };
        for lfu in [false, true] {
            let mut cache = DeviceCache::new(device)?;
            cache.frequencies = lfu.then(|| vec![0; EXPERT_KEYS].into_boxed_slice());
            let first = run(&mut cache, 0)?;
            let second = run(&mut cache, 1)?;
            let first_slot = cache.slots[&Backbone(0).full(0)].0;
            let second_slot = cache.slots[&Backbone(0).full(1)].0;
            assert_eq!(first, run(&mut cache, 0)?);
            let _ = run(&mut cache, 2)?;
            assert!(!cache.slots.contains_key(&Backbone(0).full(1)));
            assert_eq!(cache.slots[&Backbone(0).full(2)].0, second_slot);
            assert_eq!(second, run(&mut cache, 1)?);
            let expected = if lfu { second_slot } else { first_slot };
            assert_eq!(cache.slots[&Backbone(0).full(1)].0, expected);
            assert!(cache
                .slots
                .contains_key(&Backbone(0).full(if lfu { 0 } else { 2 })));
            assert_eq!(cache.slots.len(), 2);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs in CUDA_VISIBLE_DEVICES"]
    fn peer_experts_match_single_device_in_both_directions() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        let batch = 3;
        let input: Vec<_> = (0..batch * HIDDEN)
            .map(|i| (i as f32 * 0.057).cos())
            .collect();
        for layer in [Layer::Backbone(0), Layer::Draft(2)] {
            rt.layer(if matches!(layer, Layer::Backbone(_)) {
                0
            } else {
                39
            })?;
            let xs = [rt.to_device(&input[..HIDDEN])?, rt.to_device(&input)?];
            rt.verification = matches!(layer, Layer::Backbone(_));
            let mut baseline = vec![];
            for (parallel, staged) in [(false, false), (true, false), (true, true)] {
                rt.moe_cache = MoeCache::default();
                let cache = rt.moe_cache.device(rt.device)?;
                cache.parallel = parallel;
                cache.parallel_draft = true;
                cache.staged = staged;
                cache.fused = true;
                cache.limit_bytes = 2 * SLOT_BYTES; // force slot reuse while remote kernels hold the old data
                let peer = rt.peer_device();
                rt.moe_cache.device(peer)?.limit_bytes = 2 * SLOT_BYTES;
                for (index, x) in [&xs[0], &xs[1], &xs[1]].into_iter().enumerate() {
                    let batch = x.len() / HIDDEN;
                    let y = match layer {
                        Layer::Backbone(n) => forward_dev(&mut rt, n, x, batch)?,
                        Layer::Draft(n) => draft_forward(&mut rt, n, x, batch)?,
                    };
                    let actual: Vec<_> = rt.to_host(&y)?.into_iter().map(f32::to_bits).collect();
                    if parallel {
                        assert_eq!(actual, baseline[index]);
                    } else {
                        baseline.push(actual);
                    }
                }
                if parallel {
                    for (device, cache) in &rt.moe_cache.devices {
                        assert!(!cache.slots.is_empty());
                        assert!(cache
                            .slots
                            .keys()
                            .all(|&Key(_, e, _)| on_primary(e) == (*device == rt.device)));
                    }
                }
            }
        }
        Ok(())
    }

    /// Parallel (primary + peer) against serial expert passes at the peer staging boundary (128 / 129 rows, prompt
    /// and decode), layers 0 and 20. Two defaults of 2026-11-29 postdate the test (session pack-1214-inv,
    /// benchmarks/reports/session-pack-1214-inv-20261215.md): `WW_WIDE_STAGE` stages wide prompt batches of backbone
    /// layers too, and `WW_PEER_REDUCE` has the peer sum its experts per token on staged prompt batches of >= 128
    /// rows, a different K-way order than the serial finish (`reduce` in `forward_dev`): those passes are compared
    /// within one bf16 rounding step per element, all others bit for bit. `WW_PEER_REDUCE=0 WW_WIDE_STAGE=0` gives the
    /// original all-bitwise check.
    #[test]
    #[ignore = "requires WW_TEST_PACK and both inference GPUs in CUDA_VISIBLE_DEVICES"]
    fn peer_staging_boundary_preserves_expert_outputs() -> Result<()> {
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        let input: Vec<_> = (0..129 * HIDDEN)
            .map(|i| (i as f32 * 0.057).cos())
            .collect();
        for layer in [0, 20] {
            rt.layer(layer)?;
            for (batch, prefill) in [(128, true), (129, true), (129, false)] {
                // Unstaged: only wide prompt batches with `WW_WIDE_STAGE=0` (direct peer reads and writes).
                let expect_staged = !(prefill && batch > 128 && !wide_stage());
                let reduced = prefill && batch >= 128 && expect_staged && peer_reduce();
                rt.target_prefill = prefill;
                let x = rt.to_device(&input[..batch * HIDDEN])?;
                let mut expected = Vec::new();
                for parallel in [false, true] {
                    rt.moe_cache = MoeCache::default();
                    let primary = rt.device;
                    let peer = rt.peer_device();
                    {
                        let cache = rt.moe_cache.device(primary)?;
                        cache.parallel = parallel;
                        cache.staged = true;
                        cache.fused = true;
                    }
                    let y = forward_dev(&mut rt, layer, &x, batch)?;
                    let actual: Vec<_> = rt.to_host(&y)?.into_iter().map(f32::to_bits).collect();
                    if parallel {
                        assert!(!rt.moe_cache.device(peer)?.slots.is_empty());
                        let link = rt.moe_cache.device(primary)?.peer_link;
                        assert!(!link.is_null());
                        assert_eq!(unsafe { ds_moe_peer_capacity(link) } > 0, expect_staged);
                        if reduced {
                            // A K-way fp32 sum in another order: within one bf16 step of the element, or of the
                            // row's largest output / 32 (cancellation leaves small elements with the row's error).
                            let step = |v: f32| f32::from_bits((((v.to_bits() >> 23) & 0xff).max(8) - 7) << 23);
                            let mut differ = 0;
                            for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
                                if a != b {
                                    let row = &expected[i / HIDDEN * HIDDEN..][..HIDDEN];
                                    let scale = row.iter().map(|&v| f32::from_bits(v).abs()).fold(0f32, f32::max);
                                    let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                                    assert!(
                                        (a - b).abs() <= step(a.abs().max(b.abs()).max(scale / 32.)),
                                        "layer {layer} batch {batch}: {a} vs serial {b} beyond one bf16 step"
                                    );
                                    differ += 1;
                                }
                            }
                            assert!(
                                differ * 1000 <= actual.len(),
                                "layer {layer} batch {batch}: {differ} of {} elements differ",
                                actual.len()
                            );
                        } else {
                            assert_eq!(actual, expected);
                        }
                    } else {
                        expected = actual;
                    }
                }
            }
        }
        Ok(())
    }

    /// `WW_COLD_RESIDENT_FIRST` GPU identity (docs/notes/cold-resident-first-2026-12-11-review.md,
    /// "First GPU test"): one wide prompt layer with the layer's cold-plan experts read through the ring
    /// (`0`), then the same experts made resident in LFU slots and the layer re-run under `0`, `probe`
    /// and `1`. Every output must equal the ring output bit for bit, and `1` must serve cold experts
    /// from the slots (`cold_from_cache` grows), else the slot path did not run.
    /// Run: `WW_COLD_PLAN=$PWD/plans/cold-local.json WW_COLD_PROMPT=1 WW_RECIPE_PREFILL=1
    /// WW_RES_ACQUIRE_LITE=1 env -u SHELLOPTS bash tools/test_gpu.sh cold_resident_first_matches_ring
    /// -- --nocapture` (production's MoE prompt flags such as `WW_PROMPT_GROUPS=4` may be exported too).
    #[test]
    #[ignore = "requires WW_TEST_PACK, WW_COLD_PLAN, WW_COLD_PROMPT=1, WW_RECIPE_PREFILL=1 and both inference GPUs"]
    fn cold_resident_first_matches_ring() -> Result<()> {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        ensure!(
            cold_prompt() && recipe_prefill_enabled()?,
            "set WW_COLD_PROMPT=1 and WW_RECIPE_PREFILL=1"
        );
        let mut rt = Runtime::open(
            std::path::Path::new(&crate::env::var("WW_TEST_PACK")?),
            [0, 1],
        )?;
        ensure!(!cold_experts().is_empty(), "set WW_COLD_PLAN to a cold plan");
        let input: Vec<f32> = (0..512 * HIDDEN).map(|i| (i as f32 * 0.037).sin()).collect();
        let cell = &crate::runtime_flags::COLD_RESIDENT_FIRST;
        let result = (|| -> Result<()> {
            for layer in [3usize, 20] {
                let id = Layer::Backbone(layer);
                let cold: Vec<usize> = (0..EXPERTS)
                    .filter(|&e| cold_experts().contains_key(&id.full(e)))
                    .collect();
                ensure!(!cold.is_empty(), "layer {layer} has no cold-plan experts");
                for batch in [512usize, 128] {
                    for parallel in [false, true] {
                        rt.layer(layer)?;
                        rt.target_prefill = true;
                        rt.verification = false;
                        rt.moe_cache = MoeCache::default();
                        let primary = rt.device;
                        let peer = rt.peer_device();
                        {
                            let cache = rt.moe_cache.device(primary)?;
                            cache.parallel = parallel;
                            cache.fused = true;
                            cache.staged = true;
                        }
                        let x = rt.to_device(&input[..batch * HIDDEN])?;
                        let run = |rt: &mut Runtime, code: u64| -> Result<Vec<u32>> {
                            cell.set(Some(code));
                            rt.layer(layer)?;
                            let y = forward_dev(rt, layer, &x, batch)?;
                            Ok(rt.to_host(&y)?.into_iter().map(f32::to_bits).collect())
                        };
                        // 1. Ring: no cold expert resident yet (fresh cache).
                        let ring = run(&mut rt, 0)?;
                        // 2. The layer's cold experts into LFU slots on their home device (narrow acquire = upload).
                        for &e in &cold {
                            let home = if parallel && !primary_has(&rt, id, e) { peer } else { primary };
                            cuda(unsafe { cudaSetDevice(home) })?;
                            let weights = &rt.weights;
                            let cache = rt.moe_cache.device(home)?;
                            let capacity = cache.capacity(SLOT_BYTES)?;
                            let start = cache.clock;
                            cache.acquire_for_group(weights, id.full(e), capacity, start, false)?;
                        }
                        let resident = rt
                            .moe_cache
                            .devices
                            .values()
                            .map(|c| cold.iter().filter(|&&e| c.slots.contains_key(&id.full(e))).count())
                            .sum::<usize>();
                        ensure!(resident >= cold.len(), "only {resident} of {} cold experts resident", cold.len());
                        // 3. Residency alone changes nothing under `0`.
                        let s0 = expert_cache::stats();
                        let off = run(&mut rt, 0)?;
                        // 4. `probe`: same dispatch, counts the resident ring reads.
                        let s1 = expert_cache::stats();
                        let probe = run(&mut rt, 2)?;
                        let s2 = expert_cache::stats();
                        // 5. `1`: resident cold experts run from their slots.
                        let on = run(&mut rt, 1)?;
                        let s3 = expert_cache::stats();
                        let differ = |a: &[u32]| a.iter().zip(&ring).filter(|(p, q)| p != q).count();
                        eprintln!(
                            "cold_resident_first layer {layer} batch {batch} parallel {parallel}: {} cold experts, \
                             ring reads 0/probe/1 = {}/{}/{}, probe resident {}, from cache {}; \
                             elements differing from the ring: off {} probe {} on {} (of {})",
                            cold.len(),
                            s1.cold_from_host - s0.cold_from_host,
                            s2.cold_from_host - s1.cold_from_host,
                            s3.cold_from_host - s2.cold_from_host,
                            s2.cold_host_resident - s1.cold_host_resident,
                            s3.cold_from_cache - s2.cold_from_cache,
                            differ(&off),
                            differ(&probe),
                            differ(&on),
                            ring.len(),
                        );
                        assert!(off == ring, "layer {layer} batch {batch}: residency changed the ring output");
                        assert!(probe == ring, "layer {layer} batch {batch}: probe changed the output");
                        assert!(
                            s2.cold_host_resident > s1.cold_host_resident,
                            "probe counted no resident ring read"
                        );
                        assert!(
                            s3.cold_from_cache > s2.cold_from_cache,
                            "WW_COLD_RESIDENT_FIRST=1 served no cold expert from a slot"
                        );
                        assert!(on == ring, "layer {layer} batch {batch} parallel {parallel}: resident-first differs");
                    }
                }
            }
            Ok(())
        })();
        cell.set(None);
        result
    }

    #[test]
    fn draft_routes_keep_expert_major_sums_for_each_token() {
        let mut logits = vec![0.; 2 * DRAFT_EXPERTS];
        for (token, picked) in [[24, 78, 40], [78, 11, 91]].iter().enumerate() {
            for (rank, &expert) in picked.iter().enumerate() {
                logits[token * DRAFT_EXPERTS + expert] = 10. - rank as f32;
            }
        }
        let routes =
            routes::<DRAFT_EXPERTS, DRAFT_TOP_K>(&logits, &[0.; DRAFT_EXPERTS], 2, false).unwrap();
        let rows: Vec<_> = routes.iter().map(|r| (r.expert, r.token, r.rank)).collect();
        assert_eq!(
            rows,
            [
                (11, 1, 0),
                (24, 0, 0),
                (40, 0, 1),
                (78, 0, 2),
                (78, 1, 1),
                (91, 1, 2)
            ]
        );
    }

    #[test]
    fn parallel_prefill_router_preserves_every_assignment() {
        let rows = 131;
        let logits: Vec<f32> = (0..rows * EXPERTS)
            .map(|i| ((i * 29 + i / EXPERTS) % 37) as f32 / 5. - 3.)
            .collect();
        let bias: Vec<f32> = (0..EXPERTS).map(|i| (i % 7) as f32 * 0.01).collect();
        let serial = routes::<EXPERTS, TOP_K>(&logits, &bias, rows, false).unwrap();
        assert_eq!(
            serial,
            routes::<EXPERTS, TOP_K>(&logits, &bias, rows, true).unwrap()
        );
    }

    #[test]
    fn wide_router_upper_bounds_preserve_every_expert_and_weight() {
        let table = router_upper_scores();
        for prefix in 0..=u16::MAX {
            for tail in [0, 1, 127, 0x4000, 0x8000, 0xfffe, 0xffff] {
                let x = f32::from_bits((u32::from(prefix) << 16) | tail);
                if x.is_finite() {
                    let score = (x.max(0.) + (-x.abs()).exp().ln_1p()).sqrt();
                    assert!(score <= table[prefix as usize], "bound failed at {x}");
                }
            }
        }
        let mut seed = 19_u32;
        let input: Vec<_> = (0..EXPERTS * 257)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 13 == 0 {
                    0.
                } else {
                    (seed as i32 as f32) / 178329821.
                }
            })
            .collect();
        let bias: Vec<_> = (0..EXPERTS).map(|i| (i % 23) as f32 / 31. - 0.3).collect();
        let reference = route_rows::<EXPERTS, TOP_K>(&input, &bias, 257, false, false).unwrap();
        assert_eq!(
            reference,
            route_rows::<EXPERTS, TOP_K>(&input, &bias, 257, true, true).unwrap()
        );
    }

    #[test]
    fn correction_bias_selects_experts_but_does_not_weight_them() {
        let mut bias = vec![0.0; EXPERTS];
        bias[300] = 2.0;
        let mut logits = vec![0.0; EXPERTS];
        logits[42] = 2.0;
        let selected = routes::<EXPERTS, TOP_K>(&logits, &bias, 1, false).unwrap();
        assert_eq!(
            selected.iter().map(|r| r.expert).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 42, 300]
        );
        assert!((selected.iter().map(|r| r.weight).sum::<f32>() - 1.5).abs() < 1e-6);
        assert_eq!(selected[0].weight, selected[5].weight);
        assert!(selected[4].weight > selected[5].weight);
    }

    /// Eviction choices and slot assignments on a canned decode-like
    /// sequence (hits, misses with evictions under group protection, pinned
    /// keys, and with recipe-prefill rank siblings sharing the expert's
    /// count) follow an independent reference model of the LFU order:
    /// the victim is the evictable resident key with the smallest
    /// (count, stamp, key) whose stamp predates the group. Guards the
    /// `KeyMap` hasher swap and any later restructuring of the order.
    #[test]
    fn lfu_eviction_sequence_matches_reference_model() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        cache.rank_first = false;
        let mut counts = vec![0u64; EXPERT_KEYS];
        let mut model: std::collections::BTreeMap<Key, (usize, u64)> = Default::default();
        let mut pinned = std::collections::BTreeSet::new();
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let capacity = 48usize;
        let mut next_slot = 0x1000usize;
        let mut victims = Vec::new();
        let mut model_victims = Vec::new();
        for _ in 0..12 {
            let key = Backbone(next(4) as usize).full(next(64) as usize);
            if pinned.insert(key) {
                cache.pinned.insert(key);
            }
        }
        for step in 0..3000 {
            let layer = Backbone((step % 4) as usize);
            // One group per "layer": a handful of distinct routed experts.
            let mut experts: Vec<usize> = (0..6).map(|_| next(64) as usize).collect();
            experts.sort_unstable();
            experts.dedup();
            let group_start = cache.clock;
            for expert in experts {
                #[cfg(feature = "recipe-prefill")]
                let key = if step % 7 == 3 { Key(layer, expert, SlotFormat::Rank((step % 2) as u8)) } else { layer.full(expert) };
                #[cfg(not(feature = "recipe-prefill"))]
                let key = layer.full(expert);
                cache.clock += 1;
                let stamp = cache.clock;
                let hit = cache.touch(key, stamp);
                let model_hit = model.get_mut(&key).map(|e| {
                    e.1 = stamp;
                    e.0
                });
                assert_eq!(hit, model_hit, "hit/miss and slot of {step}");
                if hit.is_some() {
                    counts[frequency_index(key)] += 1;
                    continue;
                }
                let mut reuse = None;
                while model.len() >= capacity {
                    let victim = model
                        .iter()
                        .filter(|(k, &(_, age))| age <= group_start && !pinned.contains(*k))
                        .min_by_key(|(k, &(_, age))| (counts[frequency_index(**k)], age, **k))
                        .map(|(k, _)| *k);
                    let Some(victim) = victim else { break };
                    model_victims.push(victim);
                    let slot = model.remove(&victim).unwrap().0;
                    reuse.get_or_insert(slot);
                    let (got, _) = cache.evict_slot(group_start).unwrap();
                    assert_eq!(got, slot, "victim of {step}");
                    assert!(!cache.slots.contains_key(&victim), "victim of {step}");
                    victims.push(got);
                }
                // The miss counts once the slot is published.
                counts[frequency_index(key)] += 1;
                let slot = reuse.unwrap_or_else(|| {
                    next_slot += 1;
                    next_slot
                });
                cache
                    .publish_slot(key, slot, stamp, |_, _, _| Ok(()))
                    .unwrap();
                cache.resident_bytes += key.2.bytes();
                model.insert(key, (slot, stamp));
            }
            assert_eq!(cache.slots.len(), model.len());
        }
        assert!(model_victims.len() > 500, "the sequence must evict ({})", model_victims.len());
        // Slots freed by the cache match the model's victims' slots in order.
        assert_eq!(victims.len(), model_victims.len());
        for (key, &(slot, age)) in &model {
            assert_eq!(cache.slots.get(key), Some(&(slot, age)));
        }
        for key in &pinned {
            assert!(!cache.eviction_order.iter().any(|e| e.2 == *key));
        }
        // Fake slot addresses: nothing to free on drop.
        cache.slots.clear();
    }

    /// `WW_RES_ACQUIRE_LITE=1`: over a decode-like sequence with pinned
    /// keys (published before they were pinned, then taken out of the order
    /// as the hot-set load does), LFU evictions under group protection with
    /// the rank-first pass on, and phases with resident rank shards (the
    /// lite paths must fall back then), the lite cache makes exactly the same
    /// hits, victims and slots as the plain one, and its full state (slots,
    /// stamps, order, frequencies, rank bytes) is identical after every group.
    #[test]
    fn touch_lite_matches_touch() {
        touch_lite_matches_touch_with(true);
    }

    /// The same in LRU mode (`frequencies = None`, `WW_EXPERT_EVICTION`
    /// not `lfu`): order entries carry frequency 0.
    #[test]
    fn touch_lite_matches_touch_lru() {
        touch_lite_matches_touch_with(false);
    }

    fn touch_lite_matches_touch_with(lfu: bool) {
        let make = |lite: bool| {
            let mut cache = DeviceCache::new(0).unwrap();
            cache.frequencies = lfu.then(|| vec![0; EXPERT_KEYS].into_boxed_slice());
            cache.rank_first = true;
            cache.lite = lite;
            cache
        };
        let (mut plain, mut lite) = (make(false), make(true));
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let capacity = 160usize;
        let mut next_slot = 0x1000usize;
        let mut pinned = Vec::new();
        let mut lite_hits = 0usize;
        let mut evictions = 0usize;
        let mut rank_groups = 0usize;
        #[cfg_attr(not(feature = "recipe-prefill"), allow(unused_mut))]
        let mut sibling_hits = 0usize;
        // Hot-set load: publish, then pin (still in the order until the retain).
        for _ in 0..24 {
            let key = Backbone(next(4) as usize).full(next(48) as usize);
            if plain.slots.contains_key(&key) {
                continue;
            }
            for cache in [&mut plain, &mut lite] {
                cache.clock += 1;
                let stamp = cache.clock;
                cache.publish_slot(key, 0x10 + pinned.len(), stamp, |_, _, _| Ok(())).unwrap();
                cache.resident_bytes += SLOT_BYTES;
                cache.pinned.insert(key);
            }
            pinned.push(key);
        }
        for step in 0..4000u64 {
            if step == 300 {
                // The hot-set load's end: pinned keys leave the order.
                for cache in [&mut plain, &mut lite] {
                    let set = std::mem::take(&mut cache.pinned);
                    cache.eviction_order.retain(|(_, _, k)| !set.contains(k));
                    cache.pinned = set;
                    cache.order_excludes_pinned = true;
                }
            }
            #[cfg(feature = "recipe-prefill")]
            let rank_phase = (step / 250) % 3 == 1;
            #[cfg(not(feature = "recipe-prefill"))]
            let rank_phase = false;
            #[cfg(feature = "recipe-prefill")]
            if (step / 250) % 3 == 2 && step % 250 == 0 {
                // A prompt ended: drop every rank shard (`drop_rank_slots`).
                for cache in [&mut plain, &mut lite] {
                    let victims: Vec<_> = cache
                        .eviction_order
                        .iter()
                        .filter(|(_, _, k)| matches!(k.2, SlotFormat::Rank(_)))
                        .copied()
                        .collect();
                    for victim in victims {
                        cache.remove_victim(victim).unwrap();
                    }
                    assert_eq!(cache.rank_bytes, 0);
                }
            }
            let layer = Backbone((step % 4) as usize);
            let mut experts: Vec<usize> = (0..8).map(|_| next(48) as usize).collect();
            experts.sort_unstable();
            experts.dedup();
            if rank_phase {
                rank_groups += 1;
            }
            let group_start = plain.clock;
            for expert in experts {
                #[cfg(feature = "recipe-prefill")]
                let key = if rank_phase && expert % 3 == 0 && step % 8 < 4 { Key(layer, expert, SlotFormat::Rank((step % 2) as u8)) } else { layer.full(expert) };
                #[cfg(not(feature = "recipe-prefill"))]
                let key = layer.full(expert);
                let mut outcome = Vec::new();
                for cache in [&mut plain, &mut lite] {
                    cache.clock += 1;
                    let stamp = cache.clock;
                    cache.decoding = key.2 == SlotFormat::Full;
                    let applies = cache.lite && cache.touch_lite_applies(key);
                    #[cfg(feature = "recipe-prefill")]
                    if !cache.lite && key.2 == SlotFormat::Full && cache.slots.contains_key(&key) {
                        sibling_hits += usize::from(
                            [SlotFormat::Rank(0), SlotFormat::Rank(1)]
                                .iter()
                                .any(|&f| cache.slots.contains_key(&Key(key.0, key.1, f))),
                        );
                    }
                    let hit = cache.touch(key, stamp);
                    if hit.is_some() && applies {
                        lite_hits += 1;
                    }
                    let mut freed = Vec::new();
                    if hit.is_none() {
                        while cache.slots.len() >= capacity && cache.has_evictable() {
                            let Ok((slot, bytes)) = cache.evict_slot(group_start) else { break };
                            freed.push((slot, bytes));
                        }
                        let slot = freed.first().map_or_else(
                            || {
                                next_slot += 1;
                                next_slot
                            },
                            |f| f.0,
                        );
                        cache.publish_slot(key, slot, stamp, |_, _, _| Ok(())).unwrap();
                        cache.resident_bytes += key.2.bytes();
                        if key.2 != SlotFormat::Full {
                            cache.rank_bytes += key.2.bytes();
                        }
                    }
                    outcome.push((hit, freed));
                }
                assert_eq!(outcome[0], outcome[1], "step {step} expert {expert}");
                evictions += outcome[0].1.len();
                // Undo the second fresh-slot draw: both caches got distinct
                // fresh numbers only if they missed without a victim.
                if outcome[0].0.is_none() && outcome[0].1.is_empty() {
                    let fresh = lite.slots[&key].0;
                    lite.slots.get_mut(&key).unwrap().0 = plain.slots[&key].0;
                    assert_eq!(fresh, plain.slots[&key].0 + 1);
                }
            }
            assert_eq!(plain.clock, lite.clock);
            assert_eq!(plain.rank_bytes, lite.rank_bytes);
            assert_eq!(plain.resident_bytes, lite.resident_bytes);
            assert!(plain.eviction_order == lite.eviction_order, "order after step {step} (lfu {lfu})");
            assert_eq!(plain.frequencies, lite.frequencies, "frequencies after step {step}");
            let sorted = |c: &DeviceCache| c.slots.iter().map(|(k, v)| (*k, *v)).collect::<std::collections::BTreeMap<_, _>>();
            assert!(sorted(&plain) == sorted(&lite), "slots after step {step}");
            for cache in [&mut plain, &mut lite] {
                cache.decoding = true;
            }
            assert!(plain.eviction_candidate(plain.clock / 2) == lite.eviction_candidate(lite.clock / 2), "candidate after step {step}");
        }
        assert!(lite_hits > 5000, "the lite path must serve most hits ({lite_hits})");
        assert!(evictions > 1000, "the sequence must evict ({evictions})");
        #[cfg(feature = "recipe-prefill")]
        assert!(rank_groups > 1000, "rank phases must run ({rank_groups})");
        // Full hits with a resident rank sibling: the fallback must run.
        #[cfg(feature = "recipe-prefill")]
        assert!(sibling_hits > 50, "full hits beside a rank shard ({sibling_hits})");
        let _ = sibling_hits;
        let _ = rank_groups;
        // Fake slot addresses: nothing to free on drop.
        plain.slots.clear();
        lite.slots.clear();
    }

    /// F2b: the no-wait layer's residency bookkeeping equals the waiting
    /// path's. Both drive `acquire_routed` per device with the experts of the
    /// same routes (the waiting path from its partition, the no-wait path from
    /// `nowait_side_plan` after its kernels), so over a canned decode-like
    /// sequence (skewed routes, two devices, pinned keys, evictions) both
    /// caches end with the same slots, stamps, LFU counts and order, and the
    /// same fills and victims. The pre-fix no-wait bookkeeping (only the
    /// missing experts acquired) is replayed as well: it diverges and fills
    /// more, the F2 regression.
    #[test]
    fn nowait_residency_bookkeeping_matches_waiting_path() {
        #[derive(Default)]
        struct Sim {
            fills: usize,
            victims: Vec<Key>,
            next_slot: usize,
        }
        // `acquire_for_group` with the upload replaced by a fake slot address:
        // stamp, touch, else evict down to capacity, publish, count the fill.
        fn fake_acquire(cache: &mut DeviceCache, sim: &mut Sim, key: Key, capacity: usize, group_start: u64) -> Result<usize> {
            cache.clock += 1;
            let stamp = cache.clock;
            cache.decoding = key.2 == SlotFormat::Full;
            if let Some(slot) = cache.touch(key, stamp) {
                return Ok(slot);
            }
            let bytes = key.2.bytes();
            let mut reuse = None;
            while cache.resident_bytes + bytes > capacity * bytes && cache.has_evictable() {
                let Some(victim) = cache.eviction_candidate(group_start) else { break };
                sim.victims.push(victim.2);
                let (old, _) = cache.evict_slot(group_start)?;
                reuse.get_or_insert(old);
            }
            let slot = reuse.unwrap_or_else(|| {
                sim.next_slot += 1;
                0x1000 + sim.next_slot
            });
            cache.publish_slot(key, slot, stamp, |_, _, _| Ok(()))?;
            cache.resident_bytes += bytes;
            sim.fills += 1;
            Ok(slot)
        }
        fn new_cache(pinned: &[Key]) -> DeviceCache {
            let mut cache = DeviceCache::new(0).unwrap();
            cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
            cache.rank_first = false;
            for &key in pinned {
                cache.pinned.insert(key);
            }
            cache
        }
        #[derive(Clone, Copy, PartialEq)]
        enum Path {
            Waiting,
            NoWait,
            NoWaitBeforeFix,
        }
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let layers = 4;
        let owned = |expert: usize, primary: bool| (expert % 2 == 0) == primary;
        let pinned: Vec<Key> = (0..layers).map(|l| Backbone(l).full(0)).chain([Backbone(1).full(3)]).collect();
        // Canned routes: 1-3 tokens x 6 distinct experts of 96, 70 % from a
        // hot set of 16, expert-major like `routes_from_gpu`.
        let steps: Vec<(usize, Vec<Route>)> = (0..2400)
            .map(|step| {
                let tokens = 1 + next(3) as usize;
                let mut routes = Vec::new();
                for token in 0..tokens {
                    let mut picked = Vec::new();
                    while picked.len() < 6 {
                        let e = if next(10) < 7 { next(16) } else { 16 + next(80) } as usize;
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    for (rank, expert) in picked.into_iter().enumerate() {
                        routes.push(Route { expert, token, rank, weight: 0.25 });
                    }
                }
                routes.sort_by_key(|r| (r.expert, r.token));
                (step % layers, routes)
            })
            .collect();
        let capacity = 40usize;
        let run = |path: Path| {
            let mut devices = [(new_cache(&pinned), Sim::default()), (new_cache(&pinned), Sim::default())];
            let mut fixup_rows = 0;
            for (layer, routes) in &steps {
                let layer = Backbone(*layer);
                for (side, (cache, sim)) in devices.iter_mut().enumerate() {
                    let primary = side == 0;
                    let mut acquire = |c: &mut DeviceCache, key, capacity, group_start| {
                        fake_acquire(c, sim, key, capacity, group_start)
                    };
                    match path {
                        Path::Waiting => {
                            let part: Vec<&Route> = routes.iter().filter(|r| owned(r.expert, primary)).collect();
                            let unique = unique_experts(part.iter().copied());
                            if unique.is_empty() {
                                continue;
                            }
                            cache.acquire_routed(layer, &unique, true, |_| Ok(capacity), &mut acquire).unwrap();
                        }
                        Path::NoWait => {
                            let (experts, missing) = nowait_side_plan(
                                routes,
                                |e| owned(e, primary),
                                |e| cache.slots.contains_key(&layer.full(e)),
                            );
                            if experts.is_empty() {
                                continue;
                            }
                            cache.acquire_routed(layer, &experts, true, |_| Ok(capacity), &mut acquire).unwrap();
                            // The fix-up finds a slot for every row the builder left out.
                            for r in &missing {
                                assert!(cache.slots.contains_key(&layer.full(r.expert)));
                            }
                            assert!(missing.windows(2).all(|w| w[0].expert <= w[1].expert));
                            fixup_rows += missing.len();
                        }
                        Path::NoWaitBeforeFix => {
                            // F2: only the experts without a slot were acquired.
                            let missing: Vec<&Route> = routes
                                .iter()
                                .filter(|r| owned(r.expert, primary))
                                .filter(|r| !cache.slots.contains_key(&layer.full(r.expert)))
                                .collect();
                            let unique = unique_experts(missing);
                            if unique.is_empty() {
                                continue;
                            }
                            let group_start = cache.clock;
                            for e in unique {
                                acquire(cache, layer.full(e), capacity, group_start).unwrap();
                            }
                        }
                    }
                }
            }
            (devices, fixup_rows)
        };
        let (mut wait, _) = run(Path::Waiting);
        let (mut nowait, fixup_rows) = run(Path::NoWait);
        let (mut before, _) = run(Path::NoWaitBeforeFix);
        assert!(fixup_rows > 0, "the sequence must miss");
        for side in 0..2 {
            let (w, ws) = &wait[side];
            let (n, ns) = &nowait[side];
            assert!(ws.victims.len() > 200, "the sequence must evict ({})", ws.victims.len());
            assert_eq!(ws.fills, ns.fills, "fills, device {side}");
            assert!(ws.victims == ns.victims, "victims, device {side}");
            assert_eq!(w.clock, n.clock, "touch count, device {side}");
            assert_eq!(w.frequencies, n.frequencies, "LFU counts, device {side}");
            assert!(w.eviction_order == n.eviction_order, "eviction order, device {side}");
            assert_eq!(w.slots.len(), n.slots.len());
            for (key, entry) in &w.slots {
                assert_eq!(n.slots.get(key), Some(entry), "slot and stamp, device {side}");
            }
            for key in &pinned {
                assert!(!n.eviction_order.iter().any(|e| e.2 == *key));
            }
        }
        // The pre-fix bookkeeping never counts resident hits: its order
        // differs and it fills more on the same routes.
        let fills = |d: &[(DeviceCache, Sim); 2]| d[0].1.fills + d[1].1.fills;
        assert!(wait[0].0.eviction_order != before[0].0.eviction_order);
        assert!(
            fills(&before) > fills(&wait),
            "pre-fix fills {} vs waiting {}",
            fills(&before),
            fills(&wait)
        );
        eprintln!("fills: waiting {} no-wait {} pre-fix no-wait {}", fills(&wait), fills(&nowait), fills(&before));
        // Fake slot addresses: nothing to free on drop.
        for devices in [&mut wait, &mut nowait, &mut before] {
            for (cache, _) in devices.iter_mut() {
                cache.slots.clear();
            }
        }
    }

    #[test]
    fn slot_table_batch_launches_queued_updates_in_order() {
        let mut cache = DeviceCache::new(0).unwrap();
        // Off by default: begin leaves the immediate path selected.
        cache.begin_table_batch();
        assert!(!cache.table_batch);
        let _fake = fake_table::enable(0);
        // Nothing queued: ending a batch launches nothing.
        cache.end_table_batch().unwrap();
        assert!(fake_table::launches().is_empty());
        cache.table_batch = true;
        let updates = [(7, 0x1000u64), (9, 0x2000), (7, 0), (11, 0x1000), (9, 0)];
        for &(index, value) in &updates {
            cache.table_update(index, value).unwrap();
        }
        assert!(fake_table::launches().is_empty(), "queued, not launched");
        cache.end_table_batch().unwrap();
        assert_eq!(fake_table::launches(), vec![updates.to_vec()]);
        assert!(!cache.table_batch && cache.table_pending.is_empty());
    }

    #[test]
    fn slot_table_batch_retries_a_failed_launch_once() {
        let mut cache = DeviceCache::new(0).unwrap();
        let _fake = fake_table::enable(1);
        cache.table_batch = true;
        let updates = [(3, 0x3000u64), (3, 0), (4, 0x3000)];
        for &(index, value) in &updates {
            cache.table_update(index, value).unwrap();
        }
        cache.end_table_batch().unwrap();
        // The failed launch is not logged; the retry carries every update.
        assert_eq!(fake_table::launches(), vec![updates.to_vec()]);
        assert!(cache.table_pending.is_empty());
    }

    #[test]
    fn slot_table_batch_second_failure_is_fatal() {
        let mut cache = DeviceCache::new(0).unwrap();
        let _fake = fake_table::enable(2);
        cache.table_batch = true;
        cache.table_update(5, 0x5000).unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cache.end_table_batch()));
        let message = outcome.expect_err("two failed launches must not return");
        let text = message
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(text.contains("failed twice"), "{text}");
        assert!(fake_table::launches().is_empty());
    }

    /// Device check of `WW_SLOT_TABLE_BATCH`: after a batched layer that
    /// evicts and uploads, the device table equals the host map (no
    /// mismatches), and before the flush it did not. Run (GPU agent):
    /// WW_GPU_SLOT_TABLE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_slot_table_batch_matches_host_map -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device and WW_GPU_SLOT_TABLE=1"]
    fn cuda_slot_table_batch_matches_host_map() -> Result<()> {
        ensure!(gpu_slot_table(), "set WW_GPU_SLOT_TABLE=1");
        cuda(unsafe { cudaSetDevice(0) })?;
        let mut cache = DeviceCache::new(0)?;
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        let result = slot_table_batch_on_device(&mut cache);
        // Fake slot addresses must never reach `ds_slot_free` on drop.
        cache.slots.clear();
        result
    }

    fn slot_table_batch_on_device(cache: &mut DeviceCache) -> Result<()> {
        let layer = Backbone(3);
        // Fake slot addresses: the table only stores pointers.
        let slot = |i: usize| 0x7000_0000usize + i * 0x1000;
        for i in 0..8 {
            cache.clock += 1;
            let stamp = cache.clock;
            cache.publish_slot(layer.full(i), slot(i), stamp, DeviceCache::mirror_slot)?;
            cache.resident_bytes += SLOT_BYTES;
        }
        cuda(unsafe { cudaDeviceSynchronize() })?;
        ensure!(cache.slot_table_mismatches()? == (8, 0), "immediate mirror");
        // One batched layer: three evictions (LFU order) and three uploads,
        // one of them into an evicted slot's address.
        cache.table_batch = true;
        let group_start = cache.clock;
        let mut freed = Vec::new();
        for _ in 0..3 {
            freed.push(cache.evict_slot(group_start)?.0);
        }
        for (n, expert) in [20usize, 21, 22].into_iter().enumerate() {
            cache.clock += 1;
            let stamp = cache.clock;
            let address = if n == 0 { freed[0] } else { slot(expert) };
            cache.publish_slot(layer.full(expert), address, stamp, DeviceCache::mirror_slot)?;
            cache.resident_bytes += SLOT_BYTES;
        }
        ensure!(cache.table_pending.len() == 6, "six queued updates");
        cuda(unsafe { cudaDeviceSynchronize() })?;
        let (_, before) = cache.slot_table_mismatches()?;
        ensure!(before > 0, "updates were applied before the flush");
        cache.end_table_batch()?;
        cuda(unsafe { cudaDeviceSynchronize() })?;
        let (resident, mismatched) = cache.slot_table_mismatches()?;
        ensure!((resident, mismatched) == (8, 0), "after flush: {resident} resident, {mismatched} mismatched");
        Ok(())
    }

    /// CPU cost of the resident decode hit path (`acquire` on a resident
    /// key: LFU touch, sibling updates, eviction-order maintenance) and of an
    /// eviction-candidate search, at production-like cache sizes. Run with
    /// `cargo test --release ... acquire_host_bench -- --nocapture` (CPU only,
    /// ~0.05 s; the default suite runs it as a smoke test, timings unchecked).
    #[test]
    fn acquire_host_bench() {
        let pinned_n: usize = crate::env::var("BENCH_PINNED").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let evictable_n: usize = crate::env::var("BENCH_EVICTABLE").ok().and_then(|v| v.parse().ok()).unwrap_or(1200);
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        // Deterministic spread of resident keys over the 40 backbone layers.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut resident = Vec::new();
        while resident.len() < pinned_n + evictable_n {
            let key = Backbone((next() % 40) as usize).full((next() % EXPERTS as u64) as usize);
            if cache.slots.contains_key(&key) {
                continue;
            }
            cache.clock += 1;
            let stamp = cache.clock;
            if resident.len() < pinned_n {
                cache.pinned.insert(key);
            }
            cache.publish_slot(key, 0, stamp, |_, _, _| Ok(())).unwrap();
            resident.push(key);
        }
        let steps = 200;
        let per_layer = 60;
        let by_layer: Vec<Vec<Key>> = (0..40)
            .map(|layer| {
                resident
                    .iter()
                    .filter(|k| k.0 == Backbone(layer))
                    .take(per_layer)
                    .copied()
                    .collect()
            })
            .collect();
        let start = std::time::Instant::now();
        let mut touches = 0usize;
        for _ in 0..steps {
            for keys in &by_layer {
                for &key in keys {
                    cache.clock += 1;
                    let stamp = cache.clock;
                    assert!(cache.touch(key, stamp).is_some());
                    touches += 1;
                }
            }
        }
        let touch_ns = start.elapsed().as_nanos() as f64 / touches as f64;
        // `WW_RES_ACQUIRE_LITE=1` hit path over the same keys.
        cache.lite = true;
        cache.order_excludes_pinned = true;
        let start = std::time::Instant::now();
        for _ in 0..steps {
            for keys in &by_layer {
                for &key in keys {
                    cache.clock += 1;
                    let stamp = cache.clock;
                    assert!(cache.touch(key, stamp).is_some());
                }
            }
        }
        let lite_touch_ns = start.elapsed().as_nanos() as f64 / touches as f64;
        cache.lite = false;
        let start = std::time::Instant::now();
        let searches = 2000;
        let mut found = 0;
        for _ in 0..searches {
            found += usize::from(cache.eviction_candidate(cache.clock / 2).is_some());
        }
        let search_ns = start.elapsed().as_nanos() as f64 / searches as f64;
        // The decode eviction as production runs it (`WW_EVICT_RANK_FIRST`
        // default on, `decoding` set by every full-slot acquire): the
        // rank-first pass scans the whole order when no rank shard is
        // resident, then falls back to the plain search.
        cache.decoding = true;
        let start = std::time::Instant::now();
        let mut decode_found = 0;
        for _ in 0..searches {
            decode_found += usize::from(cache.eviction_candidate(cache.clock / 2).is_some());
        }
        let decode_search_ns = start.elapsed().as_nanos() as f64 / searches as f64;
        cache.lite = true;
        let start = std::time::Instant::now();
        for _ in 0..searches {
            decode_found += usize::from(cache.eviction_candidate(cache.clock / 2).is_some());
        }
        let lite_search_ns = start.elapsed().as_nanos() as f64 / searches as f64;
        cache.lite = false;
        cache.decoding = false;
        // Route bookkeeping of one decode layer at the 404k coding shape
        // (~41 verified rows x top-6): decode, order, split by owner, unique.
        let rows = 41;
        let packed: Vec<f32> = (0..rows * TOP_K)
            .flat_map(|i| [f32::from_bits(((i * 131 + i / 6 * 17) % EXPERTS) as u32), 0.1])
            .collect();
        let layers = 20_000;
        let start = std::time::Instant::now();
        let mut unique_total = 0;
        for _ in 0..layers {
            let routes = routes_from_gpu::<EXPERTS, TOP_K>(std::hint::black_box(&packed), rows).unwrap();
            let (local, remote): (Vec<&Route>, Vec<&Route>) = routes.iter().partition(|r| on_primary(r.expert));
            for part in [&local, &remote] {
                let mut e: Vec<usize> = part.iter().map(|r| r.expert).collect();
                e.sort_unstable();
                e.dedup();
                unique_total += e.len();
            }
        }
        let route_ns = start.elapsed().as_nanos() as f64 / layers as f64;
        eprintln!(
            "acquire_host_bench: pinned {pinned_n} evictable {evictable_n}: touch {touch_ns:.0} ns/hit (lite {lite_touch_ns:.0}; {touches} hits), eviction search {search_ns:.0} ns ({found}/{searches} found), decode eviction search {decode_search_ns:.0} ns (lite {lite_search_ns:.0}; {decode_found}/{} found, rank-first {}), order {}; route bookkeeping {route_ns:.0} ns/layer ({} unique experts/layer)",
            2 * searches,
            cache.rank_first,
            cache.eviction_order.len(),
            unique_total / layers
        );
    }

    /// Host model of `build_decode_descriptors[_fast]` for one device: the
    /// routed rows of every expert with a nonzero `view` entry, expert-major,
    /// token-ascending, each as (expert, token, output) with output the rank
    /// slot (`t*K + rank`) or, staged, the compact row index.
    fn model_build(routes: &[&Route], view: &[u64], staged: bool) -> Vec<(usize, usize, usize)> {
        let mut rows = Vec::new();
        for (e, &slot) in view.iter().enumerate() {
            if slot == 0 {
                continue;
            }
            let mut mine: Vec<&&Route> = routes.iter().filter(|r| r.expert == e).collect();
            mine.sort_by_key(|r| r.token);
            for r in mine {
                let out = if staged { rows.len() } else { r.token * TOP_K + r.rank };
                rows.push((r.expert, r.token, out));
            }
        }
        rows
    }

    /// `fetch_split_view` on the host.
    fn model_view(table: &[u64], plan: &FetchPlan, keep: bool) -> Vec<u64> {
        table.iter().enumerate().map(|(e, &v)| if plan.fetched(e) == keep { v } else { 0 }).collect()
    }

    fn split_routes(experts_per_token: &[&[usize]]) -> Vec<Route> {
        let mut routes = Vec::new();
        for (token, experts) in experts_per_token.iter().enumerate() {
            let mut sorted = experts.to_vec();
            sorted.sort_unstable();
            for &expert in experts.iter() {
                // Rank = position among the token's experts in ascending order (the builder's rule).
                let rank = sorted.iter().position(|&e| e == expert).unwrap();
                routes.push(Route { expert, token, rank, weight: 0.5 });
            }
        }
        routes.sort_by_key(|r| (r.expert, r.token));
        routes
    }

    /// `build_decode_descriptors{,_fast}` on the host, job list only:
    /// `packed` is the router's per-token (expert bits, weight) pairs, `view`
    /// the slot table (or a fetch-split view) and the parity / div / skip
    /// rules are the kernel's. Returns (expert, begin, count) per job.
    fn model_builder_jobs(
        packed: &[f32],
        parity: i32,
        div: i32,
        view: &[u64],
        skip_missing: bool,
    ) -> Vec<(usize, usize, usize)> {
        let owner = |e: i32| if div > 0 { e % div == 0 } else { e % -div != 0 };
        let mut counts = vec![0usize; EXPERTS];
        for e in 0..EXPERTS {
            let mine = parity < 0 || (owner(e as i32) == (parity == 0));
            if !mine {
                continue;
            }
            let c = packed.chunks_exact(2).filter(|p| p[0].to_bits() as usize == e).count();
            counts[e] = if skip_missing && view[e] == 0 { 0 } else { c };
        }
        let mut jobs = Vec::new();
        let mut row = 0;
        for (e, &c) in counts.iter().enumerate() {
            let mut start = row;
            while start < row + c {
                jobs.push((e, start, (row + c - start).min(JOB_ROWS)));
                start += JOB_ROWS;
            }
            row += c;
        }
        jobs
    }

    /// Random router output: `batch` tokens of TOP_K experts drawn from a
    /// pool (small pools put > 16 routes on one expert: several jobs). With
    /// `distinct` false a token may repeat an expert (the builder and the
    /// host count every pair, so the counts must still agree).
    fn random_packed(next: &mut impl FnMut() -> u64, batch: usize, pool: &[usize], distinct: bool) -> Vec<f32> {
        let mut packed = Vec::with_capacity(batch * TOP_K * 2);
        for _ in 0..batch {
            let mut picked: Vec<usize> = Vec::new();
            while picked.len() < TOP_K {
                let e = pool[(next() % pool.len() as u64) as usize];
                if !distinct || !picked.contains(&e) {
                    picked.push(e);
                }
            }
            for e in picked {
                packed.extend([f32::from_bits(e as u32), 0.25]);
            }
        }
        packed
    }

    /// `WW_EXPERT_GRID_FIT`: the host job count of every waiting-path pass
    /// (`pass_jobs` over the host routes) equals the device builder's job
    /// count (`counts[1]`, modelled by `model_builder_jobs`), over random
    /// routes with heavy duplication across tokens (and within tokens), for
    /// the single device (parity -1), the owner's and the peer's shares
    /// (div 2, 3, inverted 3), CPU-served routes (slot-less, skipped), and the
    /// fetch-split first and late passes. The fitted grid never exceeds the
    /// pass's bound, and the padded jobs it drops all have count 0.
    #[test]
    fn expert_grid_fit_counts_match_the_builder() {
        let mut state = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let wide: Vec<usize> = (0..EXPERTS).collect();
        let pools: [Vec<usize>; 4] = [vec![7], vec![3, 4, 17, 40, 64, 100, 127, 128], (0..24).map(|i| i * 16 + 1).collect(), wide];
        let mut checked = 0;
        for batch in [1usize, 2, 6, 7, 36, 48] {
            for pool in &pools {
                for distinct in [true, false] {
                    if distinct && pool.len() < TOP_K {
                        continue;
                    }
                    let packed = random_packed(&mut next, batch, pool, distinct);
                    let routes = routes_from_gpu::<EXPERTS, TOP_K>(&packed, batch).unwrap();
                    let bound = batch * TOP_K;
                    for div in [2i32, 3, -3] {
                        let owner = |e: usize| if div > 0 { e as i32 % div == 0 } else { e as i32 % -div != 0 };
                        // Slot-less experts: CPU-served (removed from the parts
                        // on the host, skipped by the builder via skip_missing).
                        let cold: Vec<bool> = (0..EXPERTS).map(|_| next() % 5 == 0).collect();
                        for with_cpu in [false, true] {
                            let table: Vec<u64> =
                                (0..EXPERTS).map(|e| if with_cpu && cold[e] { 0 } else { 0x1000 + e as u64 }).collect();
                            let served = |r: &&Route| !(with_cpu && cold[r.expert]);
                            for parity in [-1i32, 0, 1] {
                                let part: Vec<&Route> = routes
                                    .iter()
                                    .filter(served)
                                    .filter(|r| parity < 0 || owner(r.expert) == (parity == 0))
                                    .collect();
                                let device = model_builder_jobs(&packed, parity, div, &table, with_cpu);
                                assert_eq!(pass_jobs(&part, None, false), device.len(), "batch {batch} div {div} parity {parity} cpu {with_cpu}");
                                assert!(device.len() <= bound);
                                assert!(device.iter().all(|j| j.2 >= 1 && j.2 <= JOB_ROWS));
                                checked += 1;
                                // Fetch split: random fetched subsets of the part's experts.
                                let unique = unique_experts(part.iter().copied());
                                for _ in 0..3 {
                                    let fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
                                    let plan = FetchPlan::new(&part, &fetched).unwrap();
                                    let first = model_builder_jobs(&packed, parity, div, &model_view(&table, &plan, false), true);
                                    let late = model_builder_jobs(&packed, parity, div, &model_view(&table, &plan, true), true);
                                    assert_eq!(pass_jobs(&part, Some(&plan), false), first.len());
                                    assert_eq!(pass_jobs(&part, Some(&plan), true), late.len());
                                    // The late pass's bound (late_rows) covers its jobs.
                                    assert!(late.len() <= late_rows(&routes, &plan));
                                    // Whole experts go to one pass: the halves' jobs sum to the single pass's.
                                    assert_eq!(first.len() + late.len(), device.len());
                                    checked += 2;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 1000, "{checked}");
        // Hand-checked: 17 routes on one expert = 2 jobs; 16 = 1; plus singles.
        let mut experts = vec![5usize; 17];
        experts.extend([9, 9, 300]);
        assert_eq!(decode_job_count(experts.iter().copied()), 4);
        assert_eq!(decode_job_count(std::iter::repeat_n(5usize, 16)), 1);
        assert_eq!(decode_job_count(std::iter::repeat_n(5usize, 33)), 3);
        assert_eq!(decode_job_count(std::iter::empty()), 0);
    }

    /// `WW_EXPERT_BALANCE` (src/moe/balance.rs): the combine order does not
    /// depend on the placement. For random decode passes and random balanced
    /// placements (plus all-primary, all-peer and the parity rule), the host
    /// model of the waiting path writes each primary row to its rank slot
    /// (`token * K + rank`, as the builder does), collects the peer's rows in
    /// expert-major order and scatters them through `gather_map` (the slots
    /// `scatter_peer` writes): every slot is written exactly once with the
    /// same route's value, so the finish's rank-order sum is bit-identical.
    /// A row's value is a function of (token, expert) only: the per-row
    /// arithmetic does not depend on the device (the GPU identity test,
    /// `cuda_expert_balance_identity`, checks that end to end).
    #[test]
    fn expert_balance_keeps_the_rank_slot_combine() {
        const K: usize = TOP_K;
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..400 {
            let batch = 1 + (next() % 12) as usize;
            let pool = 8 + (next() % 120) as usize;
            let mut packed = Vec::new();
            for _ in 0..batch {
                let mut experts = Vec::new();
                while experts.len() < K {
                    let e = (next() % pool as u64) as usize * (EXPERTS / pool.max(1)).max(1) % EXPERTS;
                    if !experts.contains(&e) {
                        experts.push(e);
                    }
                }
                for e in experts {
                    packed.extend([f32::from_bits(e as u32), 0.25]);
                }
            }
            let routes = routes_from_gpu::<EXPERTS, K>(&packed, batch).unwrap();
            let value = |r: &Route| {
                let bits = 0x3a00_0000 + ((r.token * 7919 + r.expert * 104_729) % 0x0800_0000) as u32;
                f32::from_bits(bits) * if (r.expert + r.token) % 3 == 0 { -1.0 } else { 1.0 }
            };
            let combine = |primary: &dyn Fn(usize) -> bool| -> Vec<u32> {
                let (local, remote): (Vec<&Route>, Vec<&Route>) = routes.iter().partition(|r| primary(r.expert));
                let mut slots = vec![None; batch * K];
                for r in &local {
                    assert!(slots[r.token * K + r.rank].replace(value(r)).is_none());
                }
                let mut ordered = remote.clone();
                ordered.sort_by_key(|r| (r.expert, r.token));
                let compact: Vec<f32> = ordered.iter().map(|r| value(r)).collect();
                let map = gather_map::<K>(batch, &ordered, batch * K).unwrap();
                for (slot, &src) in map.iter().enumerate() {
                    if src >= 0 {
                        assert!(slots[slot].replace(compact[src as usize]).is_none(), "slot {slot} written twice");
                    }
                }
                (0..batch)
                    .map(|t| (0..K).fold(0f32, |sum, r| sum + slots[t * K + r].expect("every slot written")).to_bits())
                    .collect()
            };
            let reference = combine(&|e| e % 2 == 0);
            assert_eq!(combine(&|_| true), reference);
            assert_eq!(combine(&|_| false), reference);
            let mut experts: Vec<usize> = routes.iter().map(|r| r.expert).collect();
            experts.sort_unstable();
            let runs: Vec<(usize, usize)> = experts.chunk_by(|a, b| a == b).map(|run| (run[0], run.len())).collect();
            for bias in [-1, 0, 1, 3] {
                let movable = next();
                let items: Vec<balance::Item> = runs
                    .iter()
                    .enumerate()
                    .map(|(i, &(expert, rows))| balance::Item {
                        expert,
                        jobs: rows.div_ceil(JOB_ROWS),
                        primary: expert % 2 == 0,
                        movable: movable >> (i % 64) & 1 == 1,
                    })
                    .collect();
                let pass = balance::place(&items, bias);
                assert_eq!(combine(&|e| balance::bit(&pass.primary, e)), reference);
            }
        }
    }

    /// The grid rule: the bound without the flag, the exact count (at least
    /// one block, at most the bound) with it.
    #[test]
    fn expert_grid_fit_grid_rule() {
        assert_eq!(expert_grid(false, 36, || 7, 8), 36);
        assert_eq!(expert_grid(true, 36, || 7, 8), 7);
        assert_eq!(expert_grid(true, 36, || 36, 8), 36);
        assert_eq!(expert_grid(true, 36, || 0, 8), 1);
        assert_eq!(expert_grid(true, 12, || 40, 8), 12);
        assert_eq!(blocks_per_job(8), 1216);
    }

    /// `WW_EXPERT_FLAT` gridding (the native `flat_grid` / `flat_item` the
    /// launcher uses, no CUDA call). For both projections at 8 splits and
    /// every job count 1..=64 (the verify-row note's 3-18 rows put ~7-26
    /// distinct experts per card per layer, the 25k C6 case ~46), against the
    /// co-resident capacity of an RTX PRO 6000 (188 SMs x 12 = 2,256) and two
    /// lower occupancies:
    /// - work items map one-to-one onto `project`'s blocks, in its linear
    ///   order (x fastest, then the job, then the K split);
    /// - at or below the capacity the grid is one CTA per item (today's grid);
    /// - above it, no CTA runs more than ceil(items / capacity) items (the
    ///   fewest rounds any schedule of whole items can take), every CTA runs
    ///   that many or one fewer, and the last round keeps at least
    ///   grid - per + 1 CTAs busy, while `project`'s last wave can hold a single
    ///   CTA (no overflow step).
    #[test]
    fn expert_flat_grid_rule() {
        let flat = |items: i32, capacity: i32| {
            let (mut grid, mut per) = (0, 0);
            unsafe { ds_expert_flat_grid(items, capacity, &mut grid, &mut per) };
            (grid, per)
        };
        let shape = |down: bool| {
            let (mut tiles, mut zs) = (0, 0);
            unsafe { ds_expert_flat_shape(down.into(), 8, &mut tiles, &mut zs) };
            (tiles, zs)
        };
        assert_eq!(shape(false), ((INTER / 64) as i32, 16));
        assert_eq!(shape(true), ((HIDDEN / 64) as i32, 8));
        // The tail cases of the note (gate/up 576 CTAs and down 640 per job).
        assert_eq!(flat(4 * 576, 2256), (1152, 2));
        assert_eq!(flat(8 * 576, 2256), (1536, 3));
        assert_eq!(flat(3 * 576, 2256), (1728, 1));
        assert_eq!(flat(4 * 640, 2256), (1280, 2));
        assert_eq!(flat(0, 2256), (0, 0));
        assert_eq!(flat(100, 0), (100, 1), "no capacity: one CTA per item");
        // Dispatch (review 2026-12-11): work within one wave, or no capacity,
        // launches `project` with today's grid; only overflow runs `project_flat`.
        let loops = |items: i32, capacity: i32| unsafe { ds_expert_flat_loops(items, capacity) } != 0;
        assert!(!loops(576, 2256) && !loops(3 * 576, 2256) && !loops(2256, 2256) && !loops(100_000, 0));
        assert!(loops(2257, 2256) && loops(4 * 576, 2256) && loops(46 * 640, 2256));
        for items in 1..=3 * 2256 {
            assert_eq!(loops(items, 2256), flat(items, 2256).1 > 1, "{items} items");
        }
        let mut stock_worst_tail = 1.0f64;
        let mut checked = 0;
        for capacity in [2256, 1880, 1504] {
            for down in [false, true] {
                let (tiles, zs) = shape(down);
                for jobs in 1..=64 {
                    let items = tiles * jobs * zs;
                    let (grid, per) = flat(items, capacity);
                    assert!(grid >= 1 && grid <= capacity.max(1), "{items} items: grid {grid}");
                    if items <= capacity {
                        assert_eq!((grid, per), (items, 1));
                    } else {
                        assert_eq!(per, (items + capacity - 1) / capacity, "fewest rounds");
                        assert!(grid * per >= items && grid * (per - 1) < items);
                    }
                    // The strided loop's per-CTA item counts.
                    let counts: Vec<i32> = (0..grid).map(|b| (items - b + grid - 1) / grid).collect();
                    assert_eq!(counts.iter().sum::<i32>(), items);
                    assert_eq!(*counts.iter().max().unwrap(), per);
                    assert!(counts.iter().all(|&c| c == per || c == per - 1));
                    let last_round = items - grid * (per - 1);
                    assert!(last_round >= grid - per + 1, "{items} items: last round {last_round} of {grid}");
                    assert!(f64::from(last_round) / f64::from(grid) >= 0.9, "{items} items: tail {last_round}/{grid}");
                    // `project`'s own grid: the same number of waves, but the
                    // last holds items mod capacity CTAs.
                    let waves = (items + capacity - 1) / capacity;
                    assert_eq!(waves, per);
                    let stock_last = items - capacity * (waves - 1);
                    stock_worst_tail = stock_worst_tail.min(f64::from(stock_last) / f64::from(capacity));
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 3 * 2 * 64);
        assert!(stock_worst_tail < 0.05, "the stock grid has near-empty last waves ({stock_worst_tail})");
        // Item -> block: a bijection onto (tiles, jobs, zs), x fastest.
        for (tiles, jobs, zs) in [(36, 1, 16), (36, 7, 16), (80, 13, 8), (80, 46, 8)] {
            let mut seen = vec![false; (tiles * jobs * zs) as usize];
            for w in 0..tiles * jobs * zs {
                let (mut bx, mut by, mut bz) = (0, 0, 0);
                unsafe { ds_expert_flat_item(w, tiles, jobs, &mut bx, &mut by, &mut bz) };
                assert!(bx < tiles && by < jobs && bz < zs);
                assert_eq!(bx + tiles * (by + jobs * bz), w, "linear order");
                let i = w as usize;
                assert!(!seen[i]);
                seen[i] = true;
            }
            assert!(seen.iter().all(|&s| s));
        }
    }

    /// `WW_FETCH_LATE_ONE`: the host-built late descriptors equal what the
    /// late builder writes (`model_build` / `model_builder_jobs` over the
    /// late view: rows expert-major and token-ascending with their rank slot
    /// or compact index, jobs of up to 16 rows), the weights are the
    /// builder's half rounding, each row and job carries its expert's slot,
    /// and the one-launch bounds (2 jobs, 32 rows; the native limits) are
    /// enforced. Random routes, primary (rank slots) and staged (peer)
    /// layouts, every parity.
    #[test]
    fn late_one_descriptors_match_the_builder() {
        let (mut native_jobs, mut native_rows) = (0, 0);
        unsafe { ds_moe_late_one_limits(&mut native_jobs, &mut native_rows) };
        assert_eq!((native_jobs as usize, native_rows as usize), (LATE_ONE_JOBS, LATE_ONE_ROWS));
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let table: Vec<u64> = (0..EXPERTS).map(|e| 0x10_0000 + 0x100 * e as u64).collect();
        let slot = |e: usize| Some(table[e] as usize);
        // Small pools put many rows on one expert (several jobs); top-k never
        // repeats an expert within a token, so every draw is distinct.
        let pools: [Vec<usize>; 3] = [(6..12).collect(), (0..12).map(|i| i * 31 + 2).collect(), (0..EXPERTS).collect()];
        let (mut fitted, mut refused) = (0, 0);
        for batch in [1usize, 2, 3, 6, 8, 12] {
            for pool in &pools {
                let packed = random_packed(&mut next, batch, pool, true);
                let mut weights = packed.clone();
                for w in weights.chunks_exact_mut(2) {
                    w[1] = (next() % 10_000) as f32 / 7_777.0;
                }
                let routes = routes_from_gpu::<EXPERTS, TOP_K>(&weights, batch).unwrap();
                for parity in [-1i32, 0, 1] {
                    let part: Vec<&Route> =
                        routes.iter().filter(|r| parity < 0 || (r.expert % 2 == 0) == (parity == 0)).collect();
                    let unique = unique_experts(part.iter().copied());
                    if unique.is_empty() {
                        continue;
                    }
                    for _ in 0..4 {
                        let mut fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
                        if fetched.is_empty() {
                            fetched.push(unique[(next() % unique.len() as u64) as usize]);
                        }
                        let plan = FetchPlan::new(&part, &fetched).unwrap();
                        let view = model_view(&table, &plan, true);
                        let want_jobs = model_builder_jobs(&weights, parity, 2, &view, true);
                        for staged in [false, true] {
                            let want_rows = model_build(&part, &view, staged);
                            let got = late_one_descriptors::<TOP_K>(&part, &plan, staged, slot);
                            let fits = want_jobs.len() <= LATE_ONE_JOBS && want_rows.len() <= LATE_ONE_ROWS;
                            let Some((jobs, rows)) = got else {
                                assert!(!fits, "batch {batch} parity {parity}: refused a pass that fits");
                                refused += 1;
                                continue;
                            };
                            assert!(fits, "batch {batch} parity {parity}: accepted {} jobs {} rows", jobs.len(), rows.len());
                            assert_eq!(rows.len(), want_rows.len());
                            for (row, &(expert, token, output)) in rows.iter().zip(&want_rows) {
                                assert_eq!(row.expert, table[expert] as usize);
                                assert_eq!((row.token as usize, row.output as usize), (token, output));
                                let route = part.iter().find(|r| r.expert == expert && r.token == token).unwrap();
                                assert_eq!(row.weight.to_bits(), half::f16::from_f32(route.weight).to_f32().to_bits());
                            }
                            let got_jobs: Vec<(usize, usize, usize)> = jobs
                                .iter()
                                .map(|j| {
                                    let e = table.iter().position(|&t| t as usize == j.expert).unwrap();
                                    (e, j.begin as usize, j.count as usize)
                                })
                                .collect();
                            assert_eq!(got_jobs, want_jobs);
                            fitted += 1;
                        }
                    }
                }
            }
        }
        assert!(fitted > 50 && refused > 10, "fitted {fitted} refused {refused}");
        // Hand-checked: 17 rows on one expert = 2 jobs (16 + 1) fit; a third
        // job or a 33rd row does not; a fetched expert without a slot refuses.
        let many: Vec<&[usize]> = vec![&[5]; 17];
        let routes = split_routes(&many);
        let refs: Vec<&Route> = routes.iter().collect();
        let plan = FetchPlan::new(&refs, &[5]).unwrap();
        let (jobs, rows) = late_one_descriptors::<TOP_K>(&refs, &plan, true, slot).unwrap();
        assert_eq!(jobs.iter().map(|j| (j.begin, j.count)).collect::<Vec<_>>(), [(0, 16), (16, 1)]);
        assert_eq!(rows.iter().map(|r| r.output).collect::<Vec<_>>(), (0..17).collect::<Vec<i32>>());
        let three: Vec<&[usize]> = vec![&[5, 6, 7]];
        let routes = split_routes(&three);
        let refs: Vec<&Route> = routes.iter().collect();
        assert!(late_one_descriptors::<TOP_K>(&refs, &FetchPlan::new(&refs, &[5, 6, 7]).unwrap(), false, slot).is_none());
        let two = FetchPlan::new(&refs, &[5, 7]).unwrap();
        let (jobs, rows) = late_one_descriptors::<TOP_K>(&refs, &two, false, slot).unwrap();
        assert_eq!(jobs.len(), 2);
        // Rank slots: token 0's experts 5, 6, 7 have ranks 0, 1, 2.
        assert_eq!(rows.iter().map(|r| r.output).collect::<Vec<_>>(), [0, 2]);
        assert!(late_one_descriptors::<TOP_K>(&refs, &two, false, |_| None).is_none());
        let wide: Vec<&[usize]> = vec![&[5]; 33];
        let routes = split_routes(&wide);
        let refs: Vec<&Route> = routes.iter().collect();
        assert!(late_one_descriptors::<TOP_K>(&refs, &FetchPlan::new(&refs, &[5]).unwrap(), true, slot).is_none());
    }

    /// R4-7 partition: resident vs fetched routes, the empty, all-resident
    /// and all-fetched cases, and the mask bounds.
    #[test]
    fn fetch_split_plan_partitions_routes() {
        let routes = split_routes(&[&[1, 5, 64, 200, 300, 383], &[1, 2, 64, 65, 128, 383]]);
        let refs: Vec<&Route> = routes.iter().collect();
        let plan = FetchPlan::new(&refs, &[64, 383]).unwrap();
        assert!(plan.fetched(64) && plan.fetched(383) && !plan.fetched(1) && !plan.fetched(65));
        assert_eq!((plan.resident_routes, plan.fetched_routes, plan.late_experts()), (8, 4, 2));
        assert_eq!(plan.mask[1], 1);
        assert_eq!(plan.mask[5], 1 << 63);
        // All resident: an empty fetched list (forward_resident then keeps the single pass).
        let none = FetchPlan::new(&refs, &[]).unwrap();
        assert_eq!((none.resident_routes, none.fetched_routes, none.late_experts()), (12, 0, 0));
        assert_eq!(none.mask, [0; 6]);
        // All fetched: no first pass.
        let all: Vec<usize> = unique_experts(refs.iter().copied());
        let every = FetchPlan::new(&refs, &all).unwrap();
        assert_eq!((every.resident_routes, every.fetched_routes, every.late_experts()), (0, 12, all.len()));
        // No routes on the device.
        let empty = FetchPlan::new(&[], &[]).unwrap();
        assert_eq!((empty.resident_routes, empty.fetched_routes), (0, 0));
        // Out of the 384-entry view.
        assert!(FetchPlan::new(&refs, &[384]).is_err());
        assert!(!plan.fetched(10_000));
    }

    /// R4-7 exactness on the host model of the builder: the two halves
    /// compute every route exactly once, each expert keeps its rows (same
    /// tokens, same order, so the same jobs), the primary's outputs are the
    /// same rank slots, and the peer's compact rows, collected in
    /// `split_collect_order`, reach the same rank slots as the single pass.
    #[test]
    fn fetch_split_halves_cover_the_single_pass() {
        let tokens: Vec<Vec<usize>> = (0..7)
            .map(|t| (0..6).map(|k| (t * 37 + k * 61 + k * k * 5) % 384).collect())
            .collect();
        let token_refs: Vec<&[usize]> = tokens.iter().map(|v| v.as_slice()).collect();
        let routes = split_routes(&token_refs);
        let refs: Vec<&Route> = routes.iter().collect();
        let table: Vec<u64> = (0..384u64).map(|e| 0x10_0000 + e * 0x100).collect();
        let experts = unique_experts(refs.iter().copied());
        for fetched in [vec![], vec![experts[0]], vec![experts[3], experts[9], *experts.last().unwrap()], experts.clone()] {
            let plan = FetchPlan::new(&refs, &fetched).unwrap();
            for staged in [false, true] {
                let single = model_build(&refs, &table, staged);
                let first = model_build(&refs, &model_view(&table, &plan, false), staged);
                let late = model_build(&refs, &model_view(&table, &plan, true), staged);
                assert_eq!(first.len(), plan.resident_routes);
                assert_eq!(late.len(), plan.fetched_routes);
                // The late pass's grid bound covers its rows (one device, no parity here).
                assert_eq!(late_rows(&routes, &plan), plan.fetched_routes);
                assert!(first.iter().all(|r| !plan.fetched(r.0)) && late.iter().all(|r| plan.fetched(r.0)));
                // Per expert: identical (token, order) rows in exactly one half.
                for &e in &experts {
                    let rows = |v: &[(usize, usize, usize)]| v.iter().filter(|r| r.0 == e).map(|r| r.1).collect::<Vec<_>>();
                    let (a, b) = (rows(&first), rows(&late));
                    assert!(a.is_empty() || b.is_empty());
                    assert_eq!([a, b].concat(), rows(&single), "expert {e}");
                }
                if !staged {
                    // Primary: same (expert, token) -> rank slot, nothing written twice.
                    let mut split: Vec<_> = first.iter().chain(&late).copied().collect();
                    let mut whole = single.clone();
                    split.sort_unstable();
                    whole.sort_unstable();
                    assert_eq!(split, whole);
                    let mut slots: Vec<usize> = split.iter().map(|r| r.2).collect();
                    slots.sort_unstable();
                    slots.dedup();
                    assert_eq!(slots.len(), refs.len());
                } else {
                    // Peer: the late pass writes after the first pass's rows; the
                    // collect maps compact row i to ordered[i]'s rank slot.
                    let written: Vec<(usize, usize)> =
                        first.iter().chain(&late).map(|r| (r.0, r.1)).collect();
                    let ordered = split_collect_order(&refs, Some(&plan));
                    let collected: Vec<(usize, usize)> = ordered.iter().map(|r| (r.expert, r.token)).collect();
                    assert_eq!(written, collected);
                    let dest = |pairs: &[(usize, usize)]| {
                        let mut d: Vec<(usize, usize, usize)> = pairs
                            .iter()
                            .map(|&(e, t)| {
                                let r = refs.iter().find(|r| r.expert == e && r.token == t).unwrap();
                                (e, t, t * TOP_K + r.rank)
                            })
                            .collect();
                        d.sort_unstable();
                        d
                    };
                    let unsplit: Vec<(usize, usize)> = split_collect_order(&refs, None).iter().map(|r| (r.expert, r.token)).collect();
                    assert_eq!(dest(&collected), dest(&unsplit));
                    // Without a plan the order is the waiting path's (expert, token).
                    let mut legacy = refs.clone();
                    legacy.sort_by_key(|r| (r.expert, r.token));
                    assert!(legacy.iter().zip(split_collect_order(&refs, None)).all(|(a, b)| std::ptr::eq(*a, b)));
                    if plan.fetched_routes == 0 {
                        assert_eq!(collected, unsplit);
                    }
                }
            }
        }
    }

    /// R4-7 lifetime invariant on the host bookkeeping: with the split's hit
    /// detection wrapped around `acquire_routed` (as in `forward_resident`),
    /// over a canned sequence with evictions inside a layer's group, (1) an
    /// expert found resident at its turn keeps its slot to the end of the
    /// group (never evicted or reused by a later miss), so the first pass
    /// reads only slots no copy of this layer writes; (2) the fetched experts
    /// are exactly the uploads; (3) the detection does not change residency:
    /// slots, stamps and fills equal the plain waiting path's.
    #[test]
    fn fetch_split_hits_keep_their_slots_through_the_group() {
        #[derive(Default)]
        struct Sim {
            fills: usize,
            next_slot: usize,
            uploaded: Vec<(usize, usize)>,
        }
        fn fake_acquire(cache: &mut DeviceCache, sim: &mut Sim, key: Key, capacity: usize, group_start: u64) -> Result<usize> {
            cache.clock += 1;
            let stamp = cache.clock;
            cache.decoding = key.2 == SlotFormat::Full;
            if let Some(slot) = cache.touch(key, stamp) {
                return Ok(slot);
            }
            let bytes = key.2.bytes();
            let mut reuse = None;
            while cache.resident_bytes + bytes > capacity * bytes && cache.has_evictable() {
                let Some(_) = cache.eviction_candidate(group_start) else { break };
                let (old, _) = cache.evict_slot(group_start)?;
                reuse.get_or_insert(old);
            }
            let slot = reuse.unwrap_or_else(|| {
                sim.next_slot += 1;
                0x1000 + sim.next_slot
            });
            cache.publish_slot(key, slot, stamp, |_, _, _| Ok(()))?;
            cache.resident_bytes += bytes;
            sim.fills += 1;
            sim.uploaded.push((key.1, slot));
            Ok(slot)
        }
        let new_cache = || {
            let mut cache = DeviceCache::new(0).unwrap();
            cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
            cache.rank_first = false;
            cache.pinned.insert(Backbone(0).full(0));
            cache
        };
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        // Deterministic prefix at capacity 3: 30 is the least used when the
        // group [5, 30] misses on 5, so 5's upload evicts 30 before its turn
        // and 30 is fetched too. Then a random sequence at capacity 14.
        let prefix: Vec<(usize, Vec<usize>, usize)> =
            [vec![10, 20, 30], vec![10, 20], vec![10, 20], vec![5, 30]].into_iter().map(|e| (1, e, 3)).collect();
        let steps: Vec<(usize, Vec<usize>, usize)> = prefix.into_iter().chain((0..1500)
            .map(|step| {
                let mut experts = Vec::new();
                while experts.len() < 6 + next(10) as usize {
                    let e = if next(10) < 6 { next(12) } else { 12 + next(60) } as usize;
                    if !experts.contains(&e) {
                        experts.push(e);
                    }
                }
                experts.sort_unstable();
                (step % 3, experts, 14)
            }))
            .collect();
        let (mut plain, mut split) = ((new_cache(), Sim::default()), (new_cache(), Sim::default()));
        let (mut groups_with_both, mut late_evicted) = (0, 0);
        // Fork model: a fetch takes the fetch stream only for a cold-plan
        // expert (here: expert % 7 == 0); the others upload synchronously.
        let cold = |e: usize| e % 7 == 0;
        let (mut split_devices, mut skipped_no_fork, mut joins) = (0, 0, 0);
        for &(layer, ref experts, capacity) in &steps {
            let layer = Backbone(layer);
            {
                let (cache, sim) = (&mut plain.0, &mut plain.1);
                let mut acquire = |c: &mut DeviceCache, key, capacity, group_start| fake_acquire(c, sim, key, capacity, group_start);
                cache.acquire_routed(layer, experts, true, |_| Ok(capacity), &mut acquire).unwrap();
            }
            let (cache, sim) = (&mut split.0, &mut split.1);
            let before: std::collections::HashMap<usize, usize> =
                experts.iter().filter_map(|&e| cache.slots.get(&layer.full(e)).map(|s| (e, s.0))).collect();
            sim.uploaded.clear();
            let mut fetched = Vec::new();
            let mut hits = Vec::new();
            let mut acquire = |c: &mut DeviceCache, key: Key, capacity, group_start| {
                let hit = c.slots.contains_key(&key);
                if !hit {
                    fetched.push(key.1);
                }
                let slot = fake_acquire(c, sim, key, capacity, group_start)?;
                if hit {
                    hits.push((key.1, slot));
                }
                Ok(slot)
            };
            cache.acquire_routed(layer, experts, true, |_| Ok(capacity), &mut acquire).unwrap();
            // A routed expert resident before the group but evicted before its turn is fetched.
            late_evicted += before.keys().filter(|e| fetched.contains(e)).count();
            groups_with_both += usize::from(!hits.is_empty() && !fetched.is_empty());
            // forward_resident's decision: split only with a fork; every
            // split device then has copies to join.
            let forked = sim.uploaded.iter().any(|u| cold(u.0));
            match fetch_split_mode(!fetched.is_empty(), forked) {
                FetchSplitMode::Single => assert!(fetched.is_empty()),
                FetchSplitMode::SkippedNoFork => {
                    assert!(!fetched.is_empty() && fetched.iter().all(|&e| !cold(e)));
                    skipped_no_fork += 1;
                }
                FetchSplitMode::Split => {
                    assert!(fetched.iter().any(|&e| cold(e)));
                    split_devices += 1;
                    joins += usize::from(forked);
                }
            }
            // (2) fetched = uploads, in acquire order; hits + fetched = the group.
            assert_eq!(fetched, sim.uploaded.iter().map(|u| u.0).collect::<Vec<_>>());
            let mut all: Vec<usize> = hits.iter().map(|h| h.0).chain(fetched.iter().copied()).collect();
            all.sort_unstable();
            assert_eq!(&all, experts);
            // (1) every hit still holds the slot it was touched with, and no
            // upload of this group landed in a hit's slot.
            for &(e, slot) in &hits {
                assert_eq!(cache.slots.get(&layer.full(e)).map(|s| s.0), Some(slot), "hit {e} lost its slot");
                assert!(sim.uploaded.iter().all(|u| u.1 != slot), "hit {e}'s slot reused by a fetch");
            }
        }
        assert!(groups_with_both > 100, "sequence must exercise mixed groups ({groups_with_both})");
        assert!(late_evicted > 0, "sequence must evict a routed expert before its turn");
        assert!(split_devices > 0 && skipped_no_fork > 0, "split {split_devices}, skipped {skipped_no_fork}");
        assert_eq!(joins, split_devices, "fetch_split_joins == fetch_split_late_launches");
        assert_eq!(fetch_split_mode(false, false), FetchSplitMode::Single);
        assert_eq!(fetch_split_mode(false, true), FetchSplitMode::Single);
        assert_eq!(fetch_split_mode(true, false), FetchSplitMode::SkippedNoFork);
        assert_eq!(fetch_split_mode(true, true), FetchSplitMode::Split);
        // (3) identical residency to the plain waiting path.
        assert_eq!(plain.1.fills, split.1.fills);
        assert_eq!(plain.0.clock, split.0.clock);
        let snapshot = |c: &DeviceCache| {
            let mut v: Vec<(Key, (usize, u64))> = c.slots.iter().map(|(k, v)| (*k, *v)).collect();
            v.sort_unstable_by_key(|(k, _)| *k);
            v
        };
        assert!(snapshot(&plain.0) == snapshot(&split.0), "slots or stamps differ");
        assert!(plain.0.eviction_order == split.0.eviction_order, "LFU order differs");
        // Fake slot addresses: nothing to free on drop.
        plain.0.slots.clear();
        split.0.slots.clear();
    }

    /// `WW_ROUTE_TOPK_V2`: the register-state `route_topk_kernel` overload
    /// against the baseline `route_topk_kernel`, bit for bit on the packed
    /// (expert, weight) pairs and on the `remote` copy, at 1 / 6 / 8 / 36 / 48
    /// / 128 / 1,000 tokens, over continuous logits, coarsely quantized logits
    /// and biases (exact ties inside a lane and across lanes), all-equal
    /// scores, and rows with +-inf and NaN logits; also a null-`remote` launch.
    /// A launch counter asserts the v2 kernel ran whenever it was forced on.
    /// Model-free, one GPU. Run:
    /// WW_TEST_DEVICE=0 cargo test --release --locked cuda_route_topk_v2_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_route_topk_v2_matches() -> Result<()> {
        unsafe extern "C" {
            fn ds_route_topk_v2_force(v: i32);
            fn ds_route_topk_v2_launches() -> u64;
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        }
        struct Restore;
        impl Drop for Restore {
            fn drop(&mut self) {
                unsafe { ds_route_topk_v2_force(-1) }
            }
        }
        let _restore = Restore;
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        let dev = crate::env::int_or("WW_TEST_DEVICE", 0) as i32;
        cuda(unsafe { cudaSetDevice(dev) })?;
        let mut state = 0xbb67_ae85_84ca_a73bu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let max_batch = 1000usize;
        let mut owned: Vec<*mut c_void> = Vec::new();
        let result = (|| -> Result<()> {
            let mut alloc = |bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push(p);
                Ok(p)
            };
            let logits = alloc(max_batch * EXPERTS * 4)? as *mut f32;
            let bias = alloc(EXPERTS * 4)? as *mut f32;
            let out = alloc(max_batch * TOP_K * 2 * 4)? as *mut f32;
            let remote = alloc(max_batch * TOP_K * 2 * 4)? as *mut f32;
            let mut compared = 0usize;
            for regime in 0..4 {
                let mut l = vec![0f32; max_batch * EXPERTS];
                let mut b = vec![0f32; EXPERTS];
                for (i, v) in l.iter_mut().enumerate() {
                    let r = next();
                    *v = match regime {
                        0 => ((r % 200_001) as f32 / 100_000. - 1.) * 6.,
                        1 => ((r % 33) as f32 - 16.) * 0.25,
                        2 => 0.5,
                        _ => match r % 64 {
                            0 => f32::INFINITY,
                            1 => f32::NEG_INFINITY,
                            2 => f32::NAN,
                            _ => ((r % 17) as f32 - 8.) * 0.5 + (i % 3) as f32 * 0.125,
                        },
                    };
                }
                for v in b.iter_mut() {
                    let r = next();
                    *v = match regime {
                        0 => ((r % 2001) as f32 / 1000. - 1.) * 0.1,
                        1 | 3 => ((r % 5) as f32 - 2.) * 0.25,
                        _ => 0.,
                    };
                }
                cuda(unsafe { cudaMemcpy(logits.cast(), l.as_ptr().cast(), l.len() * 4, H2D) })?;
                cuda(unsafe { cudaMemcpy(bias.cast(), b.as_ptr().cast(), b.len() * 4, H2D) })?;
                for batch in [1usize, 6, 8, 36, 48, 128, 1000] {
                    // `with_remote` false: the null-`remote` launch (out only; the
                    // remote buffer must keep its poison).
                    let run = |v2: i32, with_remote: bool| -> Result<(Vec<u32>, Vec<u32>)> {
                        unsafe { ds_route_topk_v2_force(v2) };
                        let n = batch * TOP_K * 2;
                        let poison = vec![0x7fc0_dead_u32; n];
                        cuda(unsafe { cudaMemcpy(out.cast(), poison.as_ptr().cast(), n * 4, H2D) })?;
                        cuda(unsafe { cudaMemcpy(remote.cast(), poison.as_ptr().cast(), n * 4, H2D) })?;
                        let before = unsafe { ds_route_topk_v2_launches() };
                        let dst = if with_remote { remote } else { ptr::null_mut() };
                        cuda(unsafe {
                            ds_moe_route_topk_to(logits, bias, batch as i32, EXPERTS as i32, TOP_K as i32, out, dst)
                        })?;
                        // The register-state kernel ran iff it was forced on (no silent fallback).
                        let launched = unsafe { ds_route_topk_v2_launches() } - before;
                        assert_eq!(launched, v2 as u64, "regime {regime} batch {batch}: v2 {v2} launched {launched}");
                        let mut o = vec![0u32; n];
                        let mut r = vec![0u32; n];
                        cuda(unsafe { cudaMemcpy(o.as_mut_ptr().cast(), out.cast(), n * 4, D2H) })?;
                        cuda(unsafe { cudaMemcpy(r.as_mut_ptr().cast(), remote.cast(), n * 4, D2H) })?;
                        Ok((o, r))
                    };
                    let (base, base_remote) = run(0, true)?;
                    let (v2, v2_remote) = run(1, true)?;
                    let (v2_local, v2_untouched) = run(1, false)?;
                    assert_eq!(base, v2_local, "regime {regime} batch {batch}: null-remote v2 differs");
                    assert!(v2_untouched.iter().all(|&w| w == 0x7fc0_dead), "regime {regime} batch {batch}: null remote was written");
                    assert!(base.iter().all(|&w| w != 0x7fc0_dead), "regime {regime} batch {batch}: baseline left poison");
                    for (i, (a, c)) in base.iter().zip(&v2).enumerate() {
                        assert_eq!(a, c, "regime {regime} batch {batch} token {} slot {}: baseline {a:#x} v2 {c:#x}", i / (2 * TOP_K), i % (2 * TOP_K));
                    }
                    assert_eq!(base_remote, v2_remote, "regime {regime} batch {batch}: remote copies differ");
                    assert_eq!(base, base_remote, "regime {regime} batch {batch}: remote differs from out");
                    compared += base.len();
                }
            }
            eprintln!("route_topk_v2: {compared} words bit-identical");
            Ok(())
        })();
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result
    }

    /// `WW_EXPERT_GRID_FIT` device identity check (model-free, one GPU,
    /// ~0.4 GB): synthetic expert slots for 20 experts, random routes (six
    /// distinct experts per token) at 1, 6, 36 and 48 tokens. For each pass
    /// shape the waiting path launches (single device parity -1 into rank
    /// slots; owner parity 0 and peer parity 1 into staged compact rows; the
    /// fetch-split first and late passes of a random fetched subset, with the
    /// late pass at its `late_rows` bound), the descriptors are built once,
    /// the device job count (`counts[1]`) must equal the host's `pass_jobs`,
    /// and the pass run at the fitted grid must give bit-identical output
    /// words to the padded launch (output poisoned before each run). Run
    /// (GPU agent):
    /// WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_expert_grid_fit_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_expert_grid_fit_matches() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const TRELLIS: usize = HIDDEN * INTER * 3 / 8;
        cuda(unsafe { cudaSetDevice(0) })?;
        let k = TOP_K;
        let pool: Vec<usize> = vec![2, 3, 8, 17, 40, 63, 64, 99, 100, 127, 128, 150, 151, 200, 255, 256, 300, 301, 382, 383];
        let mut state = 0xb7e1_5162_8aed_2a6bu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let contents: Vec<Vec<u8>> = pool
            .iter()
            .map(|_| {
                let mut bytes = vec![0u8; SLOT_BYTES];
                for chunk in bytes[..3 * TRELLIS].chunks_mut(8) {
                    let v = next().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                for chunk in bytes[3 * TRELLIS..].chunks_mut(2) {
                    let h = half::f16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0);
                    chunk.copy_from_slice(&h.to_bits().to_le_bytes()[..chunk.len()]);
                }
                bytes
            })
            .collect();
        let alloc = |bytes: usize| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
            Ok(p)
        };
        let upload = |dst: *mut c_void, src: *const c_void, bytes: usize| cuda(unsafe { cudaMemcpy(dst, src, bytes, H2D) });
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut scratch = ptr::null_mut();
        let mut scratch_bytes = 0usize;
        let result = (|| -> Result<()> {
            let mut table_host = vec![0u64; EXPERTS];
            for (i, c) in contents.iter().enumerate() {
                let p = alloc(SLOT_BYTES)?;
                owned.push(p);
                upload(p, c.as_ptr() as *const c_void, SLOT_BYTES)?;
                table_host[pool[i]] = p as u64;
            }
            let mut table = ptr::null_mut();
            cuda(unsafe { ds_slot_table_alloc(0, EXPERTS as i32, &mut table) })?;
            owned.push(table);
            let index: Vec<i32> = (0..EXPERTS as i32).collect();
            cuda(unsafe { ds_slot_table_set_many(table, index.as_ptr(), table_host.as_ptr(), EXPERTS as i32) })?;
            let view = alloc(EXPERTS * 8)?;
            owned.push(view);
            let div = device_div();
            let owner = |e: usize| if div > 0 { e as i32 % div == 0 } else { e as i32 % -div != 0 };
            let mut compared = 0usize;
            for batch in [1usize, 6, 36, 48] {
                let max_rows = batch * k;
                let packed = random_packed(&mut next, batch, &pool, true);
                let routes = routes_from_gpu::<EXPERTS, TOP_K>(&packed, batch)?;
                let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
                let x = alloc(x_host.len() * 4)? as *mut f32;
                owned.push(x as *mut c_void);
                upload(x as *mut c_void, x_host.as_ptr() as *const c_void, x_host.len() * 4)?;
                let packed_dev = alloc(packed.len() * 4)? as *mut f32;
                owned.push(packed_dev as *mut c_void);
                upload(packed_dev as *mut c_void, packed.as_ptr() as *const c_void, packed.len() * 4)?;
                let layout = DescLayout::new(batch, k);
                let desc = alloc(layout.total)?;
                owned.push(desc);
                let (jobs, rows, counts) = layout.pointers(desc);
                let out = alloc(max_rows * HIDDEN * 4)? as *mut f32;
                owned.push(out as *mut c_void);
                // One pass: build at `bound`, check the device job count, run
                // padded and fitted, compare the output words.
                let mut pass = |label: &str, slots: *const c_void, parity: i32, staged: bool, skip: i32, bound: usize, needed: usize| -> Result<()> {
                    cuda(unsafe {
                        ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, slots, parity, div, staged.into(), JOB_ROWS as i32, jobs, rows, counts, bound as i32, bound as i32, skip, ptr::null_mut())
                    })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                    let mut device_counts = [0i32; 3];
                    cuda(unsafe { cudaMemcpy(device_counts.as_mut_ptr() as *mut c_void, counts as *const c_void, 12, D2H) })?;
                    ensure!(device_counts[1] as usize == needed, "batch {batch} {label}: device jobs {} host {needed}", device_counts[1]);
                    if needed == 0 {
                        return Ok(());
                    }
                    let mut outputs = Vec::new();
                    for grid in [bound, needed] {
                        cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) })?;
                        cuda(unsafe { ds_moe_run_resident_grid(&mut scratch, &mut scratch_bytes, jobs, bound as i32, rows, bound as i32, x, out, 0, 8, 2, grid as i32) })?;
                        cuda(unsafe { cudaDeviceSynchronize() })?;
                        let mut host = vec![0u32; max_rows * HIDDEN];
                        cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, out as *const c_void, host.len() * 4, D2H) })?;
                        outputs.push(host);
                    }
                    let equal = outputs[0] == outputs[1];
                    eprintln!("expert grid fit: batch {batch} {label}: grid {needed} of {bound} -> {}", if equal { "bit-identical" } else { "DIFFERENT" });
                    ensure!(equal, "batch {batch} {label}: fitted grid differs from the padded launch");
                    compared += 1;
                    Ok(())
                };
                let all: Vec<&Route> = routes.iter().collect();
                pass("single", table, -1, false, 0, max_rows, pass_jobs(&all, None, false))?;
                for parity in [0, 1] {
                    let part: Vec<&Route> = routes.iter().filter(|r| owner(r.expert) == (parity == 0)).collect();
                    pass(&format!("parity {parity} staged"), table, parity, true, 0, max_rows, pass_jobs(&part, None, false))?;
                }
                // Fetch split over the whole device: a random fetched subset.
                let unique = unique_experts(all.iter().copied());
                let mut fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
                if fetched.is_empty() {
                    fetched.push(unique[0]);
                }
                let plan = FetchPlan::new(&all, &fetched)?;
                if plan.resident_routes > 0 {
                    cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 0) })?;
                    pass("split first", view, -1, false, 1, max_rows, pass_jobs(&all, Some(&plan), false))?;
                }
                cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 1) })?;
                let late = late_rows(&routes, &plan);
                pass("split late", view, -1, false, 1, late, pass_jobs(&all, Some(&plan), true))?;
            }
            eprintln!("expert grid fit: {compared} passes bit-identical");
            Ok(())
        })();
        cuda(unsafe { cudaDeviceSynchronize() })?;
        if !scratch.is_null() {
            unsafe { ds_moe_graph_release(scratch) };
            owned.push(scratch);
        }
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result
    }

    /// Review F3 (docs/notes/code-review-native-2026-12-13.md): the slow
    /// decode builder (`build_decode_descriptors`: the code default with
    /// `WW_FAST_BUILD` unset, and every batch above 682 tokens) counts the
    /// routes whose expert has no slot exactly (`counts[2]` with
    /// `skip_missing = 1`; thread 0's `missing = 0` used to race other warps'
    /// adds). 1,000 builds at 48 tokens (the slow builder because
    /// `WW_FAST_BUILD` is unset, asserted) and 1,000 at 700 tokens (slow in
    /// any case), a fresh random batch every 50 builds, on a slot table with
    /// two thirds of the experts missing; every count equals the host's, and
    /// the listed rows are the rest. The builder never dereferences the slot
    /// addresses (no padding requested), so they are fake. A deterministic
    /// view of the old race: `compute-sanitizer --tool racecheck` on this test.
    /// Run: `env -u SHELLOPTS bash tools/test_gpu.sh cuda_slow_builder_counts_every_missing_route -- --nocapture`.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_slow_builder_counts_every_missing_route() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        ensure!(
            crate::env::var("WW_FAST_BUILD").map_or(true, |v| v != "1"),
            "run with WW_FAST_BUILD unset (the 48-token arm must take the slow builder)"
        );
        cuda(unsafe { cudaSetDevice(0) })?;
        let mut state = 0x5eed_f3f3_0bad_c0deu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let slots_host: Vec<u64> = (0..EXPERTS as u64).map(|e| if e % 3 == 0 { 0x10_0000 + e * 0x1000 } else { 0 }).collect();
        let pool: Vec<usize> = (0..EXPERTS).collect();
        let mut owned: Vec<*mut c_void> = Vec::new();
        let result = (|| -> Result<()> {
            let alloc = |bytes: usize, owned: &mut Vec<*mut c_void>| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                owned.push(p);
                Ok(p)
            };
            let slots = alloc(EXPERTS * 8, &mut owned)?;
            cuda(unsafe { cudaMemcpy(slots, slots_host.as_ptr().cast(), EXPERTS * 8, H2D) })?;
            let mut builds = 0usize;
            for (batch, repeats) in [(48usize, 1000usize), (700, 1000)] {
                let layout = DescLayout::new(batch, TOP_K);
                let desc = alloc(layout.total, &mut owned)?;
                let (jobs, rows, counts) = layout.pointers(desc);
                let packed_dev = alloc(batch * TOP_K * 2 * 4, &mut owned)? as *mut f32;
                let mut want = 0i32;
                for rep in 0..repeats {
                    if rep % 50 == 0 {
                        let packed = random_packed(&mut next, batch, &pool, true);
                        want = (0..batch * TOP_K)
                            .filter(|&i| slots_host[packed[2 * i].to_bits() as usize] == 0)
                            .count() as i32;
                        cuda(unsafe { cudaMemcpy(packed_dev.cast(), packed.as_ptr().cast(), packed.len() * 4, H2D) })?;
                    }
                    cuda(unsafe {
                        ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, TOP_K as i32, slots, -1, device_div(), 0,
                            JOB_ROWS as i32, jobs, rows, counts, 0, 0, 1, ptr::null_mut())
                    })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                    let mut got = [0i32; 3];
                    cuda(unsafe { cudaMemcpy(got.as_mut_ptr().cast(), counts as *const c_void, 12, D2H) })?;
                    ensure!(
                        got[2] == want && got[0] == (batch * TOP_K) as i32 - want,
                        "batch {batch} build {rep}: counts {got:?}, host missing {want}"
                    );
                    builds += 1;
                }
            }
            eprintln!("slow builder: {builds} builds, every missing-route count equal to the host's");
            Ok(())
        })();
        cuda(unsafe { cudaDeviceSynchronize() })?;
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result
    }

    /// R4-7 device identity check (model-free, one GPU, ~0.5 GB): synthetic
    /// expert slots, six tokens x top-6 over ten experts. The single pass
    /// (every slot uploaded, full table) is the reference. The split pass
    /// uploads the fetched experts into fresh, 0xFF-poisoned slots with
    /// `ds_fetch_copy_h2d` from pinned copies, runs the resident half from the
    /// zeroed view, joins, then the fetched half. Asserts bit-identical
    /// `weighted` rank slots (primary layout) and bit-identical rows after the
    /// collect order (peer staged layout), for none / one / three / all
    /// fetched. `FETCH_SPLIT_NO_JOIN=1` is a negative control: the late pass
    /// skips the join and should then read poisoned slots (reported, not
    /// asserted). Run (GPU agent):
    /// WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_fetch_split_matches_single_pass -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_fetch_split_matches_single_pass() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaFreeHost(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const TRELLIS: usize = HIDDEN * INTER * 3 / 8;
        let no_join = crate::env::var("FETCH_SPLIT_NO_JOIN").as_deref() == Ok("1");
        cuda(unsafe { cudaSetDevice(0) })?;
        let (batch, k) = (6usize, TOP_K);
        let max_rows = batch * k;
        let experts = [3usize, 17, 40, 64, 100, 127, 128, 200, 300, 383];
        let mut state = 0x6a09_e667_f3bc_c908u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Routes: token t takes six distinct experts of the ten.
        let mut packed = Vec::new();
        let mut routes = Vec::new();
        for t in 0..batch {
            let mut picked: Vec<usize> = Vec::new();
            while picked.len() < k {
                let e = experts[(next() % experts.len() as u64) as usize];
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            let mut sorted = picked.clone();
            sorted.sort_unstable();
            for &e in &picked {
                let w = 0.05 + (next() % 1000) as f32 / 4000.0;
                packed.extend([f32::from_bits(e as u32), w]);
                routes.push(Route { expert: e, token: t, rank: sorted.iter().position(|&s| s == e).unwrap(), weight: w });
            }
        }
        let refs: Vec<&Route> = routes.iter().collect();
        // Expert bytes: random trellis words, scales as halves in [0.5, 1.5).
        let contents: Vec<Vec<u8>> = experts
            .iter()
            .map(|_| {
                let mut bytes = vec![0u8; SLOT_BYTES];
                for chunk in bytes[..3 * TRELLIS].chunks_mut(8) {
                    let v = next().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                for chunk in bytes[3 * TRELLIS..].chunks_mut(2) {
                    let h = half::f16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0);
                    chunk.copy_from_slice(&h.to_bits().to_le_bytes()[..chunk.len()]);
                }
                bytes
            })
            .collect();
        let alloc = |bytes: usize| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
            Ok(p)
        };
        let upload = |dst: *mut c_void, src: *const c_void, bytes: usize| cuda(unsafe { cudaMemcpy(dst, src, bytes, H2D) });
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut pinned: Vec<*mut c_void> = Vec::new();
        let result = (|| -> Result<()> {
            let reference_slots: Vec<*mut c_void> = contents
                .iter()
                .map(|c| {
                    let p = alloc(SLOT_BYTES)?;
                    owned.push(p);
                    upload(p, c.as_ptr() as *const c_void, SLOT_BYTES)?;
                    Ok(p)
                })
                .collect::<Result<_>>()?;
            for c in &contents {
                let mut p = ptr::null_mut();
                cuda(unsafe { ds_host_pinned(SLOT_BYTES, &mut p) })?;
                pinned.push(p);
                unsafe { ptr::copy_nonoverlapping(c.as_ptr(), p as *mut u8, SLOT_BYTES) };
            }
            let mut table = ptr::null_mut();
            cuda(unsafe { ds_slot_table_alloc(0, EXPERTS as i32, &mut table) })?;
            owned.push(table);
            let set_table = |slots: &[*mut c_void]| -> Result<()> {
                let index: Vec<i32> = (0..EXPERTS as i32).collect();
                let mut value = vec![0u64; EXPERTS];
                for (i, &e) in experts.iter().enumerate() {
                    value[e] = slots[i] as u64;
                }
                cuda(unsafe { ds_slot_table_set_many(table, index.as_ptr(), value.as_ptr(), EXPERTS as i32) })
            };
            let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
            let x = alloc(x_host.len() * 4)? as *mut f32;
            owned.push(x as *mut c_void);
            upload(x as *mut c_void, x_host.as_ptr() as *const c_void, x_host.len() * 4)?;
            let packed_dev = alloc(packed.len() * 4)? as *mut f32;
            owned.push(packed_dev as *mut c_void);
            upload(packed_dev as *mut c_void, packed.as_ptr() as *const c_void, packed.len() * 4)?;
            let layout = DescLayout::new(batch, k);
            let desc = alloc(layout.total)?;
            owned.push(desc);
            let (jobs, rows, counts) = layout.pointers(desc);
            let view = alloc(EXPERTS * 8)?;
            owned.push(view);
            let out = alloc(max_rows * HIDDEN * 4)? as *mut f32;
            owned.push(out as *mut c_void);
            let mut scratch = ptr::null_mut();
            let mut scratch_bytes = 0usize;
            // `bound`: the pass's max_jobs = max_rows (batch * K, or the late
            // pass's `late_rows` bound as in forward_resident).
            let build = |slots: *const c_void, staged: bool, skip: i32, bound: usize| {
                cuda(unsafe {
                    ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, slots, -1, device_div(), staged.into(), 16, jobs, rows, counts, bound as i32, bound as i32, skip, ptr::null_mut())
                })
            };
            let run = |out: *mut f32, bound: usize, scratch: &mut *mut c_void, scratch_bytes: &mut usize| {
                cuda(unsafe { ds_moe_run_resident(scratch, scratch_bytes, jobs, bound as i32, rows, bound as i32, x, out, 0, 8, 2) })
            };
            let read = |out: *mut f32| -> Result<Vec<u32>> {
                cuda(unsafe { cudaDeviceSynchronize() })?;
                let mut host = vec![0u32; max_rows * HIDDEN];
                cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, out as *const c_void, host.len() * 4, D2H) })?;
                Ok(host)
            };
            let poison_out = || cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) });
            // References: the single pass, primary (rank slots) and staged layouts.
            set_table(&reference_slots)?;
            let mut reference = Vec::new();
            for staged in [false, true] {
                poison_out()?;
                build(table, staged, 0, max_rows)?;
                run(out, max_rows, &mut scratch, &mut scratch_bytes)?;
                reference.push(read(out)?);
            }
            let unique = unique_experts(refs.iter().copied());
            for fetched in [vec![], vec![unique[2]], vec![unique[0], unique[4], unique[unique.len() - 1]], unique.clone()] {
                let plan = FetchPlan::new(&refs, &fetched)?;
                for (layout_index, staged) in [false, true].into_iter().enumerate() {
                    // Fresh, poisoned slots for the fetched experts.
                    let mut slots = reference_slots.clone();
                    let mut fresh = Vec::new();
                    for (i, e) in experts.iter().enumerate() {
                        if plan.fetched(*e) {
                            let p = alloc(SLOT_BYTES)?;
                            fresh.push(p);
                            cuda(unsafe { cudaMemset(p, 0xff, SLOT_BYTES) })?;
                            slots[i] = p;
                        }
                    }
                    set_table(&slots)?;
                    poison_out()?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                    for (i, e) in experts.iter().enumerate() {
                        if plan.fetched(*e) {
                            cuda(unsafe { ds_fetch_copy_h2d(slots[i], pinned[i], SLOT_BYTES) })?;
                        }
                    }
                    if plan.resident_routes > 0 {
                        cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 0) })?;
                        build(view, staged, 1, max_rows)?;
                        run(out, max_rows, &mut scratch, &mut scratch_bytes)?;
                    }
                    if plan.fetched_routes > 0 {
                        if !no_join {
                            cuda(unsafe { ds_fetch_join(0, ptr::null_mut()) })?;
                        }
                        cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 1) })?;
                        let late = late_rows(&routes, &plan);
                        build(view, staged, 1, late)?;
                        let late_out = if staged { unsafe { out.add(plan.resident_routes * HIDDEN) } } else { out };
                        run(late_out, late, &mut scratch, &mut scratch_bytes)?;
                    }
                    let got = read(out)?;
                    cuda(unsafe { ds_fetch_join(0, ptr::null_mut()) })?;
                    cuda(unsafe { cudaDeviceSynchronize() })?;
                    for p in fresh {
                        unsafe { cudaFree(p) };
                    }
                    let want = &reference[layout_index];
                    let equal = if staged {
                        // Compact rows: map both layouts to (expert, token).
                        let split_order = split_collect_order(&refs, Some(&plan));
                        let single_order = split_collect_order(&refs, None);
                        split_order.iter().enumerate().all(|(i, r)| {
                            let j = single_order.iter().position(|s| std::ptr::eq(*s, *r)).unwrap();
                            got[i * HIDDEN..(i + 1) * HIDDEN] == want[j * HIDDEN..(j + 1) * HIDDEN]
                        })
                    } else {
                        got == *want
                    };
                    eprintln!(
                        "fetch split: fetched {:?} staged {staged}: resident routes {} fetched routes {} -> {}",
                        fetched,
                        plan.resident_routes,
                        plan.fetched_routes,
                        if equal { "bit-identical" } else { "DIFFERENT" }
                    );
                    if !no_join {
                        ensure!(equal, "fetched {fetched:?} staged {staged}: outputs differ from the single pass");
                    }
                }
            }
            unsafe { ds_moe_graph_release(scratch) };
            owned.push(scratch);
            Ok(())
        })();
        cuda(unsafe { cudaDeviceSynchronize() })?;
        for p in owned {
            unsafe { cudaFree(p) };
        }
        for p in pinned {
            unsafe { cudaFreeHost(p) };
        }
        result
    }

    /// `WW_EXPERT_FLAT` device identity check (model-free, one GPU, ~0.4 GB):
    /// the `cuda_expert_grid_fit_matches` pass shapes (synthetic slots for 20
    /// experts, six distinct experts per token at 1, 6, 36 and 48 tokens;
    /// single device into rank slots, owner and peer parities into staged
    /// rows, fetch-split first and late passes), each built once and run with
    /// the flat grid off and on, at the fitted grid and at the padded bound.
    /// The output words must be bit-identical (output poisoned before each
    /// run). At 36-48 tokens the gate/up work exceeds the co-resident CTAs, so
    /// the flat kernel loops several items per CTA. Run (GPU agent):
    /// WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_expert_flat_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_expert_flat_matches() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn ds_expert_flat_force(v: i32);
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const TRELLIS: usize = HIDDEN * INTER * 3 / 8;
        cuda(unsafe { cudaSetDevice(0) })?;
        let k = TOP_K;
        let pool: Vec<usize> = vec![2, 3, 8, 17, 40, 63, 64, 99, 100, 127, 128, 150, 151, 200, 255, 256, 300, 301, 382, 383];
        let mut state = 0x3c6e_f372_fe94_f82bu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let contents: Vec<Vec<u8>> = pool
            .iter()
            .map(|_| {
                let mut bytes = vec![0u8; SLOT_BYTES];
                for chunk in bytes[..3 * TRELLIS].chunks_mut(8) {
                    let v = next().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                for chunk in bytes[3 * TRELLIS..].chunks_mut(2) {
                    let h = half::f16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0);
                    chunk.copy_from_slice(&h.to_bits().to_le_bytes()[..chunk.len()]);
                }
                bytes
            })
            .collect();
        let alloc = |bytes: usize| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
            Ok(p)
        };
        let upload = |dst: *mut c_void, src: *const c_void, bytes: usize| cuda(unsafe { cudaMemcpy(dst, src, bytes, H2D) });
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut scratch = ptr::null_mut();
        let mut scratch_bytes = 0usize;
        let launches_before = unsafe { ds_expert_flat_launches() };
        let result = (|| -> Result<()> {
            let mut table_host = vec![0u64; EXPERTS];
            for (i, c) in contents.iter().enumerate() {
                let p = alloc(SLOT_BYTES)?;
                owned.push(p);
                upload(p, c.as_ptr() as *const c_void, SLOT_BYTES)?;
                table_host[pool[i]] = p as u64;
            }
            let mut table = ptr::null_mut();
            cuda(unsafe { ds_slot_table_alloc(0, EXPERTS as i32, &mut table) })?;
            owned.push(table);
            let index: Vec<i32> = (0..EXPERTS as i32).collect();
            cuda(unsafe { ds_slot_table_set_many(table, index.as_ptr(), table_host.as_ptr(), EXPERTS as i32) })?;
            let view = alloc(EXPERTS * 8)?;
            owned.push(view);
            let div = device_div();
            let owner = |e: usize| if div > 0 { e as i32 % div == 0 } else { e as i32 % -div != 0 };
            let mut compared = 0usize;
            for batch in [1usize, 6, 36, 48] {
                let max_rows = batch * k;
                let packed = random_packed(&mut next, batch, &pool, true);
                let routes = routes_from_gpu::<EXPERTS, TOP_K>(&packed, batch)?;
                let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
                let x = alloc(x_host.len() * 4)? as *mut f32;
                owned.push(x as *mut c_void);
                upload(x as *mut c_void, x_host.as_ptr() as *const c_void, x_host.len() * 4)?;
                let packed_dev = alloc(packed.len() * 4)? as *mut f32;
                owned.push(packed_dev as *mut c_void);
                upload(packed_dev as *mut c_void, packed.as_ptr() as *const c_void, packed.len() * 4)?;
                let layout = DescLayout::new(batch, k);
                let desc = alloc(layout.total)?;
                owned.push(desc);
                let (jobs, rows, counts) = layout.pointers(desc);
                let out = alloc(max_rows * HIDDEN * 4)? as *mut f32;
                owned.push(out as *mut c_void);
                let mut pass = |label: &str, slots: *const c_void, parity: i32, staged: bool, skip: i32, bound: usize, needed: usize| -> Result<()> {
                    cuda(unsafe {
                        ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, slots, parity, div, staged.into(), JOB_ROWS as i32, jobs, rows, counts, bound as i32, bound as i32, skip, ptr::null_mut())
                    })?;
                    if needed == 0 {
                        return Ok(());
                    }
                    for grid in [bound, needed] {
                        let mut outputs = Vec::new();
                        for flat in [0, 1] {
                            unsafe { ds_expert_flat_force(flat) };
                            cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) })?;
                            for fused in [1, 2] {
                                if fused == 2 {
                                    // Packed decode (production) last: its output is compared.
                                    cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) })?;
                                }
                                cuda(unsafe { ds_moe_run_resident_grid(&mut scratch, &mut scratch_bytes, jobs, bound as i32, rows, bound as i32, x, out, 0, 8, fused, grid as i32) })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                                let mut host = vec![0u32; max_rows * HIDDEN];
                                cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, out as *const c_void, host.len() * 4, D2H) })?;
                                outputs.push(host);
                            }
                        }
                        unsafe { ds_expert_flat_force(-1) };
                        // [off fused 1, off fused 2, on fused 1, on fused 2]
                        let equal = outputs[0] == outputs[2] && outputs[1] == outputs[3];
                        eprintln!(
                            "expert flat: batch {batch} {label}: {needed} jobs, grid {grid} of {bound} -> {}",
                            if equal { "bit-identical" } else { "DIFFERENT" }
                        );
                        ensure!(equal, "batch {batch} {label} grid {grid}: the flat grid differs from project's grid");
                        compared += 1;
                    }
                    Ok(())
                };
                let all: Vec<&Route> = routes.iter().collect();
                pass("single", table, -1, false, 0, max_rows, pass_jobs(&all, None, false))?;
                for parity in [0, 1] {
                    let part: Vec<&Route> = routes.iter().filter(|r| owner(r.expert) == (parity == 0)).collect();
                    pass(&format!("parity {parity} staged"), table, parity, true, 0, max_rows, pass_jobs(&part, None, false))?;
                }
                let unique = unique_experts(all.iter().copied());
                let mut fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
                if fetched.is_empty() {
                    fetched.push(unique[0]);
                }
                let plan = FetchPlan::new(&all, &fetched)?;
                if plan.resident_routes > 0 {
                    cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 0) })?;
                    pass("split first", view, -1, false, 1, max_rows, pass_jobs(&all, Some(&plan), false))?;
                }
                cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 1) })?;
                let late = late_rows(&routes, &plan);
                pass("split late", view, -1, false, 1, late, pass_jobs(&all, Some(&plan), true))?;
            }
            let launches = unsafe { ds_expert_flat_launches() } - launches_before;
            eprintln!("expert flat: {compared} passes bit-identical ({launches} flat launches)");
            ensure!(launches > 0, "no flat launch ran");
            Ok(())
        })();
        unsafe { ds_expert_flat_force(-1) };
        cuda(unsafe { cudaDeviceSynchronize() })?;
        if !scratch.is_null() {
            unsafe { ds_moe_graph_release(scratch) };
            owned.push(scratch);
        }
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result
    }

    /// `WW_FETCH_EARLY` + `WW_FETCH_LATE_ONE` device identity check
    /// (model-free, one GPU, ~0.5 GB), on `cuda_fetch_split_matches_single_pass`'s
    /// fixture (six tokens x top-6 over ten experts; the single pass with every
    /// slot uploaded is the reference). Per fetched set (none, one, two, three,
    /// all) and layout (rank slots, staged peer rows), with the flat grid off
    /// and on: fresh 0xFF-poisoned slots for the fetched experts, the layer
    /// mark (`ds_fetch_mark`) recorded before the first pass is enqueued, the
    /// fetched experts copied with `ds_fetch_copy_h2d_early` (after the mark,
    /// not after the first pass), the first pass from the zeroed view, the
    /// join, then the late pass as one cooperative launch over the host-built
    /// descriptors (`late_one_descriptors` + `ds_moe_late_one`) when it fits
    /// (one and two fetched experts here), else today's view + builder +
    /// pass. Asserts bit-identical outputs, that early copies and one-launch
    /// late passes both ran, and that the larger sets fell back. Then the
    /// refill race (review finding 3): an early copy into a slot an earlier
    /// pass still reads (held by a spin) must wait for that pass, and the
    /// negative control (mark before the reader) must differ. Run (GPU agent):
    /// WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_fetch_early_late_one_match -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_fetch_early_late_one_match() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaFreeHost(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn ds_expert_flat_force(v: i32);
            fn ds_hop_debug_spin(device: i32, ns: u64) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const TRELLIS: usize = HIDDEN * INTER * 3 / 8;
        cuda(unsafe { cudaSetDevice(0) })?;
        let (batch, k) = (6usize, TOP_K);
        let max_rows = batch * k;
        let experts = [3usize, 17, 40, 64, 100, 127, 128, 200, 300, 383];
        let mut state = 0xbb67_ae85_84ca_a73bu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut packed = Vec::new();
        let mut routes = Vec::new();
        for t in 0..batch {
            let mut picked: Vec<usize> = Vec::new();
            while picked.len() < k {
                let e = experts[(next() % experts.len() as u64) as usize];
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            let mut sorted = picked.clone();
            sorted.sort_unstable();
            for &e in &picked {
                let w = 0.05 + (next() % 1000) as f32 / 4000.0;
                packed.extend([f32::from_bits(e as u32), w]);
                routes.push(Route { expert: e, token: t, rank: sorted.iter().position(|&s| s == e).unwrap(), weight: w });
            }
        }
        routes.sort_by_key(|r| (r.expert, r.token));
        let refs: Vec<&Route> = routes.iter().collect();
        let contents: Vec<Vec<u8>> = experts
            .iter()
            .map(|_| {
                let mut bytes = vec![0u8; SLOT_BYTES];
                for chunk in bytes[..3 * TRELLIS].chunks_mut(8) {
                    let v = next().to_le_bytes();
                    chunk.copy_from_slice(&v[..chunk.len()]);
                }
                for chunk in bytes[3 * TRELLIS..].chunks_mut(2) {
                    let h = half::f16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0);
                    chunk.copy_from_slice(&h.to_bits().to_le_bytes()[..chunk.len()]);
                }
                bytes
            })
            .collect();
        let alloc = |bytes: usize| -> Result<*mut c_void> {
            let mut p = ptr::null_mut();
            cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
            Ok(p)
        };
        let upload = |dst: *mut c_void, src: *const c_void, bytes: usize| cuda(unsafe { cudaMemcpy(dst, src, bytes, H2D) });
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut pinned: Vec<*mut c_void> = Vec::new();
        let (early_before, one_before) = unsafe { (ds_fetch_early_copies(), ds_moe_late_one_launches()) };
        let result = (|| -> Result<()> {
            let reference_slots: Vec<*mut c_void> = contents
                .iter()
                .map(|c| {
                    let p = alloc(SLOT_BYTES)?;
                    owned.push(p);
                    upload(p, c.as_ptr() as *const c_void, SLOT_BYTES)?;
                    Ok(p)
                })
                .collect::<Result<_>>()?;
            for c in &contents {
                let mut p = ptr::null_mut();
                cuda(unsafe { ds_host_pinned(SLOT_BYTES, &mut p) })?;
                pinned.push(p);
                unsafe { ptr::copy_nonoverlapping(c.as_ptr(), p as *mut u8, SLOT_BYTES) };
            }
            let mut table = ptr::null_mut();
            cuda(unsafe { ds_slot_table_alloc(0, EXPERTS as i32, &mut table) })?;
            owned.push(table);
            let set_table = |slots: &[*mut c_void]| -> Result<()> {
                let index: Vec<i32> = (0..EXPERTS as i32).collect();
                let mut value = vec![0u64; EXPERTS];
                for (i, &e) in experts.iter().enumerate() {
                    value[e] = slots[i] as u64;
                }
                cuda(unsafe { ds_slot_table_set_many(table, index.as_ptr(), value.as_ptr(), EXPERTS as i32) })
            };
            let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
            let x = alloc(x_host.len() * 4)? as *mut f32;
            owned.push(x as *mut c_void);
            upload(x as *mut c_void, x_host.as_ptr() as *const c_void, x_host.len() * 4)?;
            let packed_dev = alloc(packed.len() * 4)? as *mut f32;
            owned.push(packed_dev as *mut c_void);
            upload(packed_dev as *mut c_void, packed.as_ptr() as *const c_void, packed.len() * 4)?;
            let layout = DescLayout::new(batch, k);
            let desc = alloc(layout.total)?;
            owned.push(desc);
            let (jobs, rows, counts) = layout.pointers(desc);
            let view = alloc(EXPERTS * 8)?;
            owned.push(view);
            let out = alloc(max_rows * HIDDEN * 4)? as *mut f32;
            owned.push(out as *mut c_void);
            let mut scratch = ptr::null_mut();
            let mut scratch_bytes = 0usize;
            let build = |slots: *const c_void, staged: bool, skip: i32, bound: usize| {
                cuda(unsafe {
                    ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, slots, -1, device_div(), staged.into(), 16, jobs, rows, counts, bound as i32, bound as i32, skip, ptr::null_mut())
                })
            };
            let read = |out: *mut f32| -> Result<Vec<u32>> {
                cuda(unsafe { cudaDeviceSynchronize() })?;
                let mut host = vec![0u32; max_rows * HIDDEN];
                cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, out as *const c_void, host.len() * 4, D2H) })?;
                Ok(host)
            };
            let poison_out = || cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) });
            set_table(&reference_slots)?;
            let mut reference = Vec::new();
            for staged in [false, true] {
                poison_out()?;
                build(table, staged, 0, max_rows)?;
                cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out, 0, 8, 2) })?;
                reference.push(read(out)?);
            }
            let unique = unique_experts(refs.iter().copied());
            let (mut one_launch, mut fallback) = (0usize, 0usize);
            for flat in [0, 1] {
                unsafe { ds_expert_flat_force(flat) };
                for fetched in [
                    vec![],
                    vec![unique[2]],
                    vec![unique[1], unique[3]],
                    vec![unique[0], unique[4], unique[unique.len() - 1]],
                    unique.clone(),
                ] {
                    let plan = FetchPlan::new(&refs, &fetched)?;
                    for (layout_index, staged) in [false, true].into_iter().enumerate() {
                        let mut slots = reference_slots.clone();
                        let mut fresh = Vec::new();
                        for (i, e) in experts.iter().enumerate() {
                            if plan.fetched(*e) {
                                let p = alloc(SLOT_BYTES)?;
                                fresh.push(p);
                                cuda(unsafe { cudaMemset(p, 0xff, SLOT_BYTES) })?;
                                slots[i] = p;
                            }
                        }
                        set_table(&slots)?;
                        poison_out()?;
                        cuda(unsafe { cudaDeviceSynchronize() })?;
                        // Layer start: the mark precedes everything below.
                        cuda(unsafe { ds_fetch_mark(0) })?;
                        for (i, e) in experts.iter().enumerate() {
                            if plan.fetched(*e) {
                                cuda(unsafe { ds_fetch_copy_h2d_early(slots[i], pinned[i], SLOT_BYTES) })?;
                            }
                        }
                        unsafe { ds_fetch_unmark(0) };
                        if plan.resident_routes > 0 {
                            cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 0) })?;
                            build(view, staged, 1, max_rows)?;
                            cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out, 0, 8, 2) })?;
                        }
                        let mut used_one = false;
                        if plan.fetched_routes > 0 {
                            cuda(unsafe { ds_fetch_join(0, ptr::null_mut()) })?;
                            let late_out = if staged { unsafe { out.add(plan.resident_routes * HIDDEN) } } else { out };
                            let slot_of = |e: usize| experts.iter().position(|&x| x == e).map(|i| slots[i] as usize);
                            if let Some((hj, hr)) = late_one_descriptors::<TOP_K>(&refs, &plan, staged, slot_of) {
                                let status = unsafe {
                                    ds_moe_late_one(&mut scratch, &mut scratch_bytes, hj.as_ptr() as *const c_void, hj.len() as i32, hr.as_ptr() as *const c_void, hr.len() as i32, x, late_out, 8, 2)
                                };
                                if status != CUDA_ERROR_NOT_SUPPORTED {
                                    cuda(status)?;
                                    used_one = true;
                                }
                            }
                            if !used_one {
                                cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 1) })?;
                                let late = late_rows(&routes, &plan);
                                build(view, staged, 1, late)?;
                                cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, late as i32, rows, late as i32, x, late_out, 0, 8, 2) })?;
                                fallback += 1;
                            } else {
                                one_launch += 1;
                            }
                        }
                        let got = read(out)?;
                        cuda(unsafe { ds_fetch_join(0, ptr::null_mut()) })?;
                        cuda(unsafe { cudaDeviceSynchronize() })?;
                        for p in fresh {
                            unsafe { cudaFree(p) };
                        }
                        let want = &reference[layout_index];
                        let equal = if staged {
                            let split_order = split_collect_order(&refs, Some(&plan));
                            let single_order = split_collect_order(&refs, None);
                            split_order.iter().enumerate().all(|(i, r)| {
                                let j = single_order.iter().position(|s| std::ptr::eq(*s, *r)).unwrap();
                                got[i * HIDDEN..(i + 1) * HIDDEN] == want[j * HIDDEN..(j + 1) * HIDDEN]
                            })
                        } else {
                            got == *want
                        };
                        eprintln!(
                            "fetch early + late one (flat {flat}): fetched {:?} staged {staged}: late pass {} -> {}",
                            fetched,
                            if plan.fetched_routes == 0 { "none" } else if used_one { "one launch" } else { "stock" },
                            if equal { "bit-identical" } else { "DIFFERENT" }
                        );
                        ensure!(equal, "fetched {fetched:?} staged {staged} flat {flat}: outputs differ from the single pass");
                    }
                }
            }
            unsafe { ds_expert_flat_force(-1) };
            // Refill race (review finding 3, docs/notes/expert-row-cost-2026-12-11-review.md): the
            // early copy refills a slot S that an earlier pass still reads. Pass 1 reads expert
            // `ea` from S (bytes A) behind a 20 ms spin on the legacy stream, so it is still queued
            // when B's bytes are copied into S with `ds_fetch_copy_h2d_early`; pass 2 (after the
            // join) reads S again. Correct order: the mark is recorded after pass 1 is enqueued, so
            // the copy waits for it: pass 1 = the A reference, pass 2 = the B reference. Negative
            // control: the mark recorded before the spin and pass 1 lets the copy (~1 ms) land
            // while pass 1 is held, so pass 1 must differ from the A reference (else the case
            // cannot detect a wrong wait). Run once under compute-sanitizer racecheck too.
            const SPIN_NS: u64 = 20_000_000;
            let ea = unique[0];
            let ia = experts.iter().position(|&e| e == ea).unwrap();
            let ib = (ia + 1) % experts.len();
            let slot = alloc(SLOT_BYTES)?;
            owned.push(slot);
            let out2 = alloc(max_rows * HIDDEN * 4)? as *mut f32;
            owned.push(out2 as *mut c_void);
            let mut b_slots = reference_slots.clone();
            b_slots[ia] = reference_slots[ib];
            set_table(&b_slots)?;
            poison_out()?;
            build(table, false, 0, max_rows)?;
            cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out, 0, 8, 2) })?;
            let reference_b = read(out)?;
            ensure!(reference_b != reference[0], "refill race: expert bytes A and B give the same output");
            let mut race_slots = reference_slots.clone();
            race_slots[ia] = slot;
            for mark_first in [false, true] {
                upload(slot, contents[ia].as_ptr() as *const c_void, SLOT_BYTES)?;
                set_table(&race_slots)?;
                poison_out()?;
                cuda(unsafe { cudaMemset(out2 as *mut c_void, 0x7f, max_rows * HIDDEN * 4) })?;
                cuda(unsafe { cudaDeviceSynchronize() })?;
                let early_at = unsafe { ds_fetch_early_copies() };
                if mark_first {
                    cuda(unsafe { ds_fetch_mark(0) })?;
                }
                cuda(unsafe { ds_hop_debug_spin(0, SPIN_NS) })?;
                cuda(unsafe { cudaSetDevice(0) })?;
                build(table, false, 0, max_rows)?;
                cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out, 0, 8, 2) })?;
                if !mark_first {
                    cuda(unsafe { ds_fetch_mark(0) })?;
                }
                cuda(unsafe { ds_fetch_copy_h2d_early(slot, pinned[ib], SLOT_BYTES) })?;
                unsafe { ds_fetch_unmark(0) };
                cuda(unsafe { ds_fetch_join(0, ptr::null_mut()) })?;
                build(table, false, 0, max_rows)?;
                cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out2, 0, 8, 2) })?;
                let (first, second) = (read(out)?, read(out2)?);
                ensure!(unsafe { ds_fetch_early_copies() } > early_at, "refill race: the copy did not take the early path");
                let (first_a, second_b) = (first == reference[0], second == reference_b);
                eprintln!(
                    "fetch early refill race ({}): pass 1 {} A, pass 2 {} B",
                    if mark_first { "negative control, mark before the reader" } else { "mark after the reader" },
                    if first_a { "=" } else { "!=" },
                    if second_b { "=" } else { "!=" }
                );
                ensure!(second_b, "refill race (mark_first {mark_first}): the pass after the join did not read B");
                if mark_first {
                    ensure!(!first_a, "refill race negative control: pass 1 still read A, so the case cannot detect a wrong wait");
                } else {
                    ensure!(first_a, "refill race: the early copy overtook the pass still reading the slot");
                }
            }
            let (early, one) =
                unsafe { (ds_fetch_early_copies() - early_before, ds_moe_late_one_launches() - one_before) };
            eprintln!("fetch early + late one: {early} early copies, {one} one-launch late passes, {fallback} stock late passes");
            ensure!(early > 0 && one_launch > 0 && one as usize == one_launch && fallback > 0, "a path did not run");
            unsafe { ds_moe_graph_release(scratch) };
            owned.push(scratch);
            Ok(())
        })();
        unsafe { ds_expert_flat_force(-1) };
        cuda(unsafe { cudaDeviceSynchronize() })?;
        for p in owned {
            unsafe { cudaFree(p) };
        }
        for p in pinned {
            unsafe { cudaFreeHost(p) };
        }
        result
    }

    // ---- WW_EXPERT_EPILOGUE_FUSE / WW_DRAFT_EXPERT_GROUP -----------------
    // docs/notes/expert-epilogue-2026-12-07.md.
    unsafe extern "C" {
        fn ds_expert_epilogue_force(v: i32);
        fn ds_draft_expert_group_force(v: i32);
        fn ds_expert_pass_plan(mcg: i32, inline_desc: i32, grid_jobs: i32, counters_ok: i32, out: *mut i32, cap: i32) -> i32;
        fn ds_expert_pass_counts(out: *mut u64);
    }
    // `PassKernel` ids (native/moe.cu).
    const PK_WRITE: i32 = 1;
    const PK_ROT: i32 = 2;
    const PK_ROT_STAGED: i32 = 3;
    const PK_GU: i32 = 4;
    const PK_PREP: i32 = 5;
    const PK_DOWN: i32 = 6;
    const PK_ROT_OUT: i32 = 7;
    const PK_GU_FUSED: i32 = 8;
    const PK_DOWN_FUSED: i32 = 9;

    fn pass_plan_now(mcg: bool, inline_desc: bool, grid_jobs: i32, counters_ok: bool) -> Vec<i32> {
        let mut out = [0i32; 8];
        let n = unsafe {
            ds_expert_pass_plan(i32::from(mcg), i32::from(inline_desc), grid_jobs, i32::from(counters_ok), out.as_mut_ptr(), 8)
        };
        out[..n as usize].to_vec()
    }

    /// The kernel sequence of one expert pass under every flag combination
    /// (the sequence `launch_fused` / `ds_moe_run_dev` issue): the target's
    /// passes follow WW_EXPERT_EPILOGUE_FUSE only, the drafter's
    /// WW_DRAFT_EXPERT_GROUP only; a refused counter set (capture, grid
    /// above the counters' 1024 jobs) keeps the standalone epilogues.
    #[test]
    fn expert_pass_plan_sequences() {
        let standalone = vec![PK_ROT, PK_GU, PK_PREP, PK_DOWN, PK_ROT_OUT];
        let standalone_inline = vec![PK_WRITE, PK_ROT, PK_GU, PK_PREP, PK_DOWN, PK_ROT_OUT];
        let fused = vec![PK_ROT, PK_GU_FUSED, PK_DOWN_FUSED];
        let staged_fused = vec![PK_ROT_STAGED, PK_GU_FUSED, PK_DOWN_FUSED];
        let staged = vec![PK_ROT_STAGED, PK_GU, PK_PREP, PK_DOWN, PK_ROT_OUT];
        for (epi, draft) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            unsafe {
                ds_expert_epilogue_force(epi);
                ds_draft_expert_group_force(draft);
            }
            // Target: resident passes (device descriptors) and inline groups.
            let target = pass_plan_now(false, false, 60, true);
            let target_inline = pass_plan_now(false, true, 60, true);
            assert_eq!(target, if epi == 1 { fused.clone() } else { standalone.clone() }, "{epi} {draft}");
            let mut want_inline = target.clone();
            want_inline.insert(0, PK_WRITE);
            assert_eq!(target_inline, want_inline, "{epi} {draft}");
            assert_eq!(pass_plan_now(false, false, 1024, true), target, "a 1024-job grid still fits");
            assert_eq!(pass_plan_now(false, false, 1025, true), standalone, "above the counters");
            assert_eq!(pass_plan_now(false, false, 60, false), standalone, "no counters");
            // Drafter: inline descriptor groups (ds_moe_run_dev) and the rest.
            let drafter = pass_plan_now(true, true, 13, true);
            assert_eq!(drafter, if draft == 1 { staged_fused.clone() } else { standalone_inline.clone() }, "{epi} {draft}");
            assert_eq!(pass_plan_now(true, false, 13, true), if draft == 1 { fused.clone() } else { standalone.clone() });
            assert_eq!(pass_plan_now(true, true, 13, false), if draft == 1 { staged.clone() } else { standalone_inline.clone() });
            // Every plan: one input rotation first, each projection once,
            // gate+up before down, standalone epilogues only without fusion.
            for plan in [target, target_inline, drafter] {
                let at = |k: &[i32]| plan.iter().position(|x| k.contains(x));
                assert_eq!(plan.iter().filter(|k| [PK_ROT, PK_ROT_STAGED].contains(k)).count(), 1);
                assert!(at(&[PK_ROT, PK_ROT_STAGED]) < at(&[PK_GU, PK_GU_FUSED]));
                assert!(at(&[PK_GU, PK_GU_FUSED]) < at(&[PK_DOWN, PK_DOWN_FUSED]));
                let fused_plan = plan.contains(&PK_GU_FUSED);
                assert_eq!(fused_plan, plan.contains(&PK_DOWN_FUSED));
                assert_eq!(fused_plan, !plan.contains(&PK_PREP) && !plan.contains(&PK_ROT_OUT));
                assert!(!(plan.contains(&PK_WRITE) && plan.contains(&PK_ROT_STAGED)));
            }
        }
        unsafe {
            ds_expert_epilogue_force(-1);
            ds_draft_expert_group_force(-1);
        }
    }

    /// Launch accounting of one waiting decode layer (docs table): the fused
    /// pass is 3 kernels instead of 5, and the gathered finish drops the
    /// `scatter_peer` launch; the collect plan keeps the scatter whenever the
    /// CPU-expert combine needs the slots or the map does not fit.
    #[test]
    fn expert_epilogue_launch_accounting() {
        use CollectStep::*;
        assert_eq!(collect_finish_plan(false, false, 24, true), [CollectScatter, Finish]);
        assert_eq!(collect_finish_plan(true, false, 24, true), [CollectCopy, FinishGather]);
        assert_eq!(collect_finish_plan(true, true, 24, true), [CollectScatter, Finish]);
        assert_eq!(collect_finish_plan(true, false, 24, false), [CollectScatter, Finish]);
        for fuse in [false, true] {
            assert_eq!(collect_finish_plan(fuse, false, 0, true), [Finish]);
        }
        // C1 (8 rows, 48 routes, ~24 per device): two builds, two passes.
        assert_eq!(resident_layer_launches(false, 2, 2, 24), 14);
        assert_eq!(resident_layer_launches(true, 2, 2, 24), 9);
        // With a fetch-split late pass on one device: + view/build pair and a pass.
        assert_eq!(resident_layer_launches(false, 3, 5, 24), 22);
        assert_eq!(resident_layer_launches(true, 3, 5, 24), 15);
        // C6 (40 rows, 240 routes, ~120 per device).
        assert_eq!(resident_layer_launches(false, 2, 2, 120), 14);
        assert_eq!(resident_layer_launches(true, 2, 2, 120), 9);
        // > 256 peer rows: the scatter splits into launches of 256 rows.
        assert_eq!(resident_layer_launches(false, 2, 2, 257), 15);
        assert_eq!(resident_layer_launches(true, 2, 2, 257), 9);
    }

    /// `gather_map` against the scatter it replaces: a CPU model of
    /// `scatter_peer` + `finish` and of `finish_gather` over random rank
    /// slots, peer subsets and collect orders (single pass and fetch split)
    /// gives the same bits. Bad maps are refused (the caller then scatters).
    #[test]
    fn gather_map_reproduces_the_scatter() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        const K: usize = TOP_K;
        const W: usize = 8; // features modelled per slot
        for batch in [1usize, 6, 8, 36, 40, 48] {
            let mut routes = Vec::new();
            for t in 0..batch {
                let mut picked: Vec<usize> = Vec::new();
                while picked.len() < K {
                    let e = (next() % EXPERTS as u64) as usize;
                    if !picked.contains(&e) {
                        picked.push(e);
                    }
                }
                let mut sorted = picked.clone();
                sorted.sort_unstable();
                for &e in &picked {
                    routes.push(Route { expert: e, token: t, rank: sorted.iter().position(|&s| s == e).unwrap(), weight: 0.1 });
                }
            }
            let remote: Vec<&Route> = routes.iter().filter(|r| r.expert % 2 == 1).collect();
            let unique = unique_experts(remote.iter().copied());
            let fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
            let plan = FetchPlan::new(&remote, &fetched).unwrap();
            for ordered in [split_collect_order(&remote, None), split_collect_order(&remote, Some(&plan))] {
                let map = gather_map::<K>(batch, &ordered, 1024).expect("map fits");
                let value = |next: &mut dyn FnMut() -> u64| f32::from_bits((next() as u32 & 0x807f_ffff) | 0x3c00_0000);
                let weighted: Vec<f32> = (0..batch * K * W).map(|_| value(&mut next)).collect();
                let compact: Vec<f32> = (0..ordered.len() * W).map(|_| value(&mut next)).collect();
                let shared: Vec<f32> = (0..batch * W).map(|_| value(&mut next)).collect();
                // scatter_peer + finish
                let mut scattered = weighted.clone();
                for (i, r) in ordered.iter().enumerate() {
                    let slot = r.token * K + r.rank;
                    scattered[slot * W..(slot + 1) * W].copy_from_slice(&compact[i * W..(i + 1) * W]);
                }
                let finish = |src: &dyn Fn(usize, usize, usize) -> f32| -> Vec<u32> {
                    (0..batch * W)
                        .map(|i| {
                            let (t, h) = (i / W, i % W);
                            let mut sum = 0f32;
                            for r in 0..K {
                                sum += src(t, r, h);
                            }
                            half::bf16::from_f32(sum + shared[i]).to_f32().to_bits()
                        })
                        .collect()
                };
                let reference = finish(&|t, r, h| scattered[(t * K + r) * W + h]);
                let gathered = finish(&|t, r, h| {
                    let s = map[t * K + r];
                    if s < 0 { weighted[(t * K + r) * W + h] } else { compact[s as usize * W + h] }
                });
                assert_eq!(reference, gathered, "batch {batch}");
                assert_eq!(map.iter().filter(|&&s| s >= 0).count(), ordered.len());
            }
            assert!(gather_map::<K>(batch, &[], 1024).is_some());
            assert!(gather_map::<K>(batch, &split_collect_order(&remote, None), batch * K - 1).is_none() || remote.is_empty());
        }
        let r = Route { expert: 1, token: 0, rank: 2, weight: 0. };
        assert!(gather_map::<TOP_K>(1, &[&r, &r], 1024).is_none(), "two rows for one slot");
        let bad = Route { expert: 1, token: 0, rank: TOP_K, weight: 0. };
        assert!(gather_map::<TOP_K>(2, &[&bad], 1024).is_none(), "rank out of range");
        let far = Route { expert: 1, token: 3, rank: 0, weight: 0. };
        assert!(gather_map::<TOP_K>(2, &[&far], 1024).is_none(), "token out of range");
        assert!(gather_map::<TOP_K>(171, &[], 1024).is_none(), "171 x 6 slots exceed the parameter map");
    }

    /// Synthetic expert slot bytes: random trellis words, scales in [0.5, 1.5).
    fn random_slot(next: &mut impl FnMut() -> u64) -> Vec<u8> {
        const TRELLIS: usize = HIDDEN * INTER * 3 / 8;
        let mut bytes = vec![0u8; SLOT_BYTES];
        for chunk in bytes[..3 * TRELLIS].chunks_mut(8) {
            let v = next().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
        for chunk in bytes[3 * TRELLIS..].chunks_mut(2) {
            let h = half::f16::from_f32(0.5 + (next() % 1024) as f32 / 1024.0);
            chunk.copy_from_slice(&h.to_bits().to_le_bytes()[..chunk.len()]);
        }
        bytes
    }

    /// WW_EXPERT_EPILOGUE_FUSE identity on the hardware (model-free, ~0.5 GB
    /// per device): synthetic slots, random routes at 1 / 6 / 36 / 48 tokens,
    /// the resident passes of a waiting layer (single, both parity-staged
    /// peer layouts, fetch-split first and late passes) at the padded and the
    /// fitted grid, on every visible device (two with
    /// CUDA_VISIBLE_DEVICES=1,2). Each pass runs standalone, then fused
    /// twice (the second run checks that the arrival counters were left at
    /// zero); the `weighted` words must be identical. Then the gathered
    /// finish against copy + `ds_moe_finish` (the scatter is a plain fp32
    /// copy) with random peer slots, the peer slots of `weighted` poisoned.
    /// Run (GPU agent):
    /// WW_FAST_BUILD=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_expert_epilogue_fuse_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_expert_epilogue_fuse_matches() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
            fn cudaGetDeviceCount(count: *mut i32) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        const D2D: i32 = 3;
        let mut devices = 0;
        cuda(unsafe { cudaGetDeviceCount(&mut devices) })?;
        let k = TOP_K;
        let pool: Vec<usize> = vec![2, 3, 8, 17, 40, 63, 64, 99, 100, 127, 128, 150, 151, 200, 255, 256, 300, 301, 382, 383];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let contents: Vec<Vec<u8>> = pool.iter().map(|_| random_slot(&mut next)).collect();
        let mut compared = 0usize;
        let mut counts_before = [0u64; 4];
        unsafe { ds_expert_pass_counts(counts_before.as_mut_ptr()) };
        for device in 0..devices.min(2) {
            cuda(unsafe { cudaSetDevice(device) })?;
            let alloc = |bytes: usize| -> Result<*mut c_void> {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaMalloc(&mut p, bytes) })?;
                Ok(p)
            };
            let upload = |dst: *mut c_void, src: *const c_void, bytes: usize| cuda(unsafe { cudaMemcpy(dst, src, bytes, H2D) });
            let download = |src: *const c_void, words: usize| -> Result<Vec<u32>> {
                cuda(unsafe { cudaDeviceSynchronize() })?;
                let mut host = vec![0u32; words];
                cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, src, words * 4, D2H) })?;
                Ok(host)
            };
            let mut owned: Vec<*mut c_void> = Vec::new();
            let mut scratch = ptr::null_mut();
            let mut scratch_bytes = 0usize;
            let result = (|| -> Result<()> {
                let mut table_host = vec![0u64; EXPERTS];
                for (i, c) in contents.iter().enumerate() {
                    let p = alloc(SLOT_BYTES)?;
                    owned.push(p);
                    upload(p, c.as_ptr() as *const c_void, SLOT_BYTES)?;
                    table_host[pool[i]] = p as u64;
                }
                let mut table = ptr::null_mut();
                cuda(unsafe { ds_slot_table_alloc(device, EXPERTS as i32, &mut table) })?;
                owned.push(table);
                let index: Vec<i32> = (0..EXPERTS as i32).collect();
                cuda(unsafe { ds_slot_table_set_many(table, index.as_ptr(), table_host.as_ptr(), EXPERTS as i32) })?;
                let view = alloc(EXPERTS * 8)?;
                owned.push(view);
                let div = device_div();
                let owner = |e: usize| if div > 0 { e as i32 % div == 0 } else { e as i32 % -div != 0 };
                for batch in [1usize, 6, 36, 48] {
                    let max_rows = batch * k;
                    let packed = random_packed(&mut next, batch, &pool, true);
                    let routes = routes_from_gpu::<EXPERTS, TOP_K>(&packed, batch)?;
                    let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
                    let x = alloc(x_host.len() * 4)? as *mut f32;
                    owned.push(x as *mut c_void);
                    upload(x as *mut c_void, x_host.as_ptr() as *const c_void, x_host.len() * 4)?;
                    let packed_dev = alloc(packed.len() * 4)? as *mut f32;
                    owned.push(packed_dev as *mut c_void);
                    upload(packed_dev as *mut c_void, packed.as_ptr() as *const c_void, packed.len() * 4)?;
                    let layout = DescLayout::new(batch, k);
                    let desc = alloc(layout.total)?;
                    owned.push(desc);
                    let (jobs, rows, counts) = layout.pointers(desc);
                    let out = alloc(max_rows * HIDDEN * 4)? as *mut f32;
                    owned.push(out as *mut c_void);
                    let mut pass = |label: &str, slots: *const c_void, parity: i32, staged: bool, skip: i32, bound: usize, needed: usize| -> Result<()> {
                        cuda(unsafe {
                            ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, slots, parity, div, staged.into(), JOB_ROWS as i32, jobs, rows, counts, bound as i32, bound as i32, skip, ptr::null_mut())
                        })?;
                        if needed == 0 {
                            return Ok(());
                        }
                        for grid in [bound, needed] {
                            let mut outputs = Vec::new();
                            for force in [0, 1, 1] {
                                unsafe { ds_expert_epilogue_force(force) };
                                cuda(unsafe { cudaMemset(out as *mut c_void, 0x7f, max_rows * HIDDEN * 4) })?;
                                cuda(unsafe { ds_moe_run_resident_grid(&mut scratch, &mut scratch_bytes, jobs, bound as i32, rows, bound as i32, x, out, 0, 8, 2, grid as i32) })?;
                                outputs.push(download(out as *const c_void, max_rows * HIDDEN)?);
                            }
                            let equal = outputs[0] == outputs[1] && outputs[0] == outputs[2];
                            eprintln!("expert epilogue fuse: device {device} batch {batch} {label} grid {grid} of {bound} -> {}", if equal { "bit-identical" } else { "DIFFERENT" });
                            ensure!(equal, "device {device} batch {batch} {label} grid {grid}: fused epilogues differ");
                            compared += 1;
                        }
                        Ok(())
                    };
                    let all: Vec<&Route> = routes.iter().collect();
                    pass("single", table, -1, false, 0, max_rows, pass_jobs(&all, None, false))?;
                    for parity in [0, 1] {
                        let part: Vec<&Route> = routes.iter().filter(|r| owner(r.expert) == (parity == 0)).collect();
                        pass(&format!("parity {parity} staged"), table, parity, true, 0, max_rows, pass_jobs(&part, None, false))?;
                    }
                    let unique = unique_experts(all.iter().copied());
                    let mut fetched: Vec<usize> = unique.iter().copied().filter(|_| next() % 3 == 0).collect();
                    if fetched.is_empty() {
                        fetched.push(unique[0]);
                    }
                    let plan = FetchPlan::new(&all, &fetched)?;
                    if plan.resident_routes > 0 {
                        cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 0) })?;
                        pass("split first", view, -1, false, 1, max_rows, pass_jobs(&all, Some(&plan), false))?;
                    }
                    cuda(unsafe { ds_fetch_split_view(table, view, EXPERTS as i32, plan.mask.as_ptr(), 1) })?;
                    let late = late_rows(&routes, &plan);
                    pass("split late", view, -1, false, 1, late, pass_jobs(&all, Some(&plan), true))?;

                    // Gathered finish: `weighted` from the single pass (every
                    // rank slot written), the odd-parity slots as peer rows.
                    unsafe { ds_expert_epilogue_force(0) };
                    cuda(unsafe { ds_moe_build_decode(packed_dev, batch as i32, EXPERTS as i32, k as i32, table, -1, div, 0, JOB_ROWS as i32, jobs, rows, counts, max_rows as i32, max_rows as i32, 0, ptr::null_mut()) })?;
                    cuda(unsafe { ds_moe_run_resident(&mut scratch, &mut scratch_bytes, jobs, max_rows as i32, rows, max_rows as i32, x, out, 0, 8, 2) })?;
                    let remote: Vec<&Route> = routes.iter().filter(|r| !owner(r.expert)).collect();
                    let ordered = split_collect_order(&remote, None);
                    let Some(map) = gather_map::<TOP_K>(batch, &ordered, unsafe { ds_moe_gather_slots() } as usize) else {
                        bail!("batch {batch}: gather map refused");
                    };
                    let compact_host: Vec<f32> = (0..ordered.len().max(1) * HIDDEN).map(|_| ((next() % 4001) as f32 - 2000.0) / 997.0).collect();
                    let shared_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 4001) as f32 - 2000.0) / 1013.0).collect();
                    let compact = alloc(compact_host.len() * 4)?;
                    owned.push(compact);
                    upload(compact, compact_host.as_ptr() as *const c_void, compact_host.len() * 4)?;
                    let scattered = alloc(max_rows * HIDDEN * 4)?;
                    owned.push(scattered);
                    cuda(unsafe { cudaMemcpy(scattered, out as *const c_void, max_rows * HIDDEN * 4, D2D) })?;
                    for (i, r) in ordered.iter().enumerate() {
                        let slot = r.token * k + r.rank;
                        cuda(unsafe {
                            cudaMemcpy((scattered as *mut f32).add(slot * HIDDEN).cast(), (compact as *const f32).add(i * HIDDEN).cast(), HIDDEN * 4, D2D)
                        })?;
                        // The gathered finish must not read the peer slots.
                        cuda(unsafe { cudaMemset((out as *mut f32).add(slot * HIDDEN).cast(), 0x7f, HIDDEN * 4) })?;
                    }
                    let shared_a = alloc(shared_host.len() * 4)? as *mut f32;
                    let shared_b = alloc(shared_host.len() * 4)? as *mut f32;
                    owned.push(shared_a.cast());
                    owned.push(shared_b.cast());
                    upload(shared_a.cast(), shared_host.as_ptr() as *const c_void, shared_host.len() * 4)?;
                    upload(shared_b.cast(), shared_host.as_ptr() as *const c_void, shared_host.len() * 4)?;
                    cuda(unsafe { ds_moe_finish(scattered as *const f32, shared_a, batch * HIDDEN, TOP_K as i32) })?;
                    cuda(unsafe {
                        ds_moe_finish_gather(out as *const f32, compact as *const f32, map.as_ptr(), map.len() as i32, shared_b, batch * HIDDEN, TOP_K as i32)
                    })?;
                    let a = download(shared_a as *const c_void, batch * HIDDEN)?;
                    let b = download(shared_b as *const c_void, batch * HIDDEN)?;
                    eprintln!("expert epilogue fuse: device {device} batch {batch} gathered finish ({} peer rows) -> {}", ordered.len(), if a == b { "bit-identical" } else { "DIFFERENT" });
                    ensure!(a == b, "device {device} batch {batch}: gathered finish differs from scatter + finish");
                    compared += 1;
                }
                Ok(())
            })();
            unsafe { ds_expert_epilogue_force(-1) };
            cuda(unsafe { cudaDeviceSynchronize() })?;
            if !scratch.is_null() {
                unsafe { ds_moe_graph_release(scratch) };
                owned.push(scratch);
            }
            for p in owned {
                unsafe { cudaFree(p) };
            }
            result?;
        }
        let mut counts = [0u64; 4];
        unsafe { ds_expert_pass_counts(counts.as_mut_ptr()) };
        eprintln!(
            "expert epilogue fuse: {compared} comparisons bit-identical; fused passes {} standalone {} refused {}",
            counts[0] - counts_before[0],
            counts[1] - counts_before[1],
            counts[3] - counts_before[3]
        );
        ensure!(counts[0] > counts_before[0] && counts[3] == counts_before[3], "the fused passes did not run");
        Ok(())
    }

    /// WW_DRAFT_EXPERT_GROUP (and WW_EXPERT_EPILOGUE_FUSE through the same
    /// grouped entry) identity on the hardware, model-free: host-built groups
    /// like `Dispatch::run_group` (expert-major rows, 16-row jobs, rank
    /// slots) through `ds_moe_run_dev` with the drafter's MCG codebook (128
    /// experts, top-3) and the target's, at 1 / 9 / 27 / 54 / 100 tokens
    /// (inline descriptor capacities 8 / 64 / 256 and the copied path above
    /// 256 rows), splits 8 and 2, inline descriptors on and off. Standalone
    /// against fused (run twice) must be bit-identical. Run (GPU agent):
    /// CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_draft_expert_group_dev_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires a CUDA device"]
    fn cuda_draft_expert_group_dev_matches() -> Result<()> {
        unsafe extern "C" {
            fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> i32;
            fn cudaFree(ptr: *mut c_void) -> i32;
            fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32) -> i32;
            fn cudaMemset(ptr: *mut c_void, value: i32, bytes: usize) -> i32;
        }
        const H2D: i32 = 1;
        const D2H: i32 = 2;
        cuda(unsafe { cudaSetDevice(0) })?;
        let mut state = 0xc2b2_ae3d_27d4_eb4fu64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let experts = 24usize; // distinct slots shared by the 128 expert ids
        let contents: Vec<Vec<u8>> = (0..experts).map(|_| random_slot(&mut next)).collect();
        let mut owned: Vec<*mut c_void> = Vec::new();
        let mut scratch = ptr::null_mut();
        let mut scratch_bytes = 0usize;
        let mut compared = 0;
        let result = (|| -> Result<()> {
            let mut slots = Vec::new();
            for c in &contents {
                let mut p = ptr::null_mut();
                cuda(unsafe { cudaMalloc(&mut p, SLOT_BYTES) })?;
                owned.push(p);
                cuda(unsafe { cudaMemcpy(p, c.as_ptr() as *const c_void, SLOT_BYTES, H2D) })?;
                slots.push(p as usize);
            }
            for (mcg, experts_n, k) in [(1, DRAFT_EXPERTS, DRAFT_TOP_K), (0, EXPERTS, TOP_K)] {
                for batch in [1usize, 9, 27, 54, 100] {
                    // Routes: per token k distinct experts, expert-major order.
                    let mut routes = Vec::new();
                    for t in 0..batch {
                        let mut picked: Vec<usize> = Vec::new();
                        while picked.len() < k {
                            // Concentrated like the drafter's noise rows: a small hot set.
                            let e = if next() % 2 == 0 { (next() % 8) as usize } else { (next() % experts_n as u64) as usize };
                            if !picked.contains(&e) {
                                picked.push(e);
                            }
                        }
                        let mut sorted = picked.clone();
                        sorted.sort_unstable();
                        for &e in &picked {
                            let w = 0.05 + (next() % 1000) as f32 / 4000.0;
                            routes.push(Route { expert: e, token: t, rank: sorted.iter().position(|&s| s == e).unwrap(), weight: w });
                        }
                    }
                    routes.sort_by_key(|r| (r.expert, r.token));
                    let mut jobs = Vec::new();
                    let mut rows = Vec::new();
                    for group in routes.chunk_by(|a, b| a.expert == b.expert) {
                        let slot = slots[group[0].expert % experts];
                        let first = rows.len();
                        for start in (0..group.len()).step_by(16) {
                            jobs.push(Job { expert: slot, begin: (first + start) as i32, count: (group.len() - start).min(16) as i32 });
                        }
                        for r in group {
                            rows.push(RoutedRow {
                                expert: slot,
                                token: r.token as i32,
                                output: (r.token * k + r.rank) as i32,
                                weight: half::f16::from_f32(r.weight).to_f32(),
                            });
                        }
                    }
                    let x_host: Vec<f32> = (0..batch * HIDDEN).map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0).collect();
                    let mut x = ptr::null_mut();
                    cuda(unsafe { cudaMalloc(&mut x, x_host.len() * 4) })?;
                    owned.push(x);
                    cuda(unsafe { cudaMemcpy(x, x_host.as_ptr() as *const c_void, x_host.len() * 4, H2D) })?;
                    let words = batch * k * HIDDEN;
                    let mut out = ptr::null_mut();
                    cuda(unsafe { cudaMalloc(&mut out, words * 4) })?;
                    owned.push(out);
                    for splits in [8, 2] {
                        for inline in [1, 0] {
                            let mut outputs = Vec::new();
                            for force in [0, 1, 1] {
                                unsafe {
                                    if mcg == 1 { ds_draft_expert_group_force(force) } else { ds_expert_epilogue_force(force) }
                                }
                                cuda(unsafe { cudaMemset(out, 0x7f, words * 4) })?;
                                cuda(unsafe {
                                    ds_moe_run_dev(&mut scratch, &mut scratch_bytes, jobs.as_ptr(), jobs.len() as i32, rows.as_ptr(), rows.len() as i32, x as *const f32, out as *mut f32, mcg, splits, inline, 2, 0, 0)
                                })?;
                                cuda(unsafe { cudaDeviceSynchronize() })?;
                                let mut host = vec![0u32; words];
                                cuda(unsafe { cudaMemcpy(host.as_mut_ptr() as *mut c_void, out, words * 4, D2H) })?;
                                outputs.push(host);
                            }
                            let equal = outputs[0] == outputs[1] && outputs[0] == outputs[2];
                            eprintln!(
                                "draft expert group: mcg {mcg} batch {batch} rows {} jobs {} splits {splits} inline {inline} -> {}",
                                rows.len(),
                                jobs.len(),
                                if equal { "bit-identical" } else { "DIFFERENT" }
                            );
                            ensure!(equal, "mcg {mcg} batch {batch} splits {splits} inline {inline}: fused group differs");
                            compared += 1;
                        }
                    }
                }
            }
            Ok(())
        })();
        unsafe {
            ds_draft_expert_group_force(-1);
            ds_expert_epilogue_force(-1);
        }
        cuda(unsafe { cudaDeviceSynchronize() })?;
        if !scratch.is_null() {
            unsafe { ds_moe_graph_release(scratch) };
            owned.push(scratch);
        }
        for p in owned {
            unsafe { cudaFree(p) };
        }
        result?;
        eprintln!("draft expert group: {compared} groups bit-identical");
        Ok(())
    }
}

/// `WW_COLD_RESIDENT_FIRST`: the source decision of `group_lists` (which list
/// a cold-plan expert lands in, under each mode, on the wide and the narrow
/// path) and the eviction guard of the slots it borrows. CPU only.
#[cfg(test)]
mod cold_resident_first_tests {
    use super::*;
    use std::cell::RefCell;

    const LAYER: Layer = Layer::Backbone(7);
    /// Experts 3 and 9 hot; 5 cold with a resident slot copy; 7 cold, not resident.
    const COLD: [(usize, usize); 2] = [(5, 0xA005), (7, 0xA007)];
    const RESIDENT: [(usize, usize); 3] = [(3, 0x5003), (5, 0x5005), (9, 0x5009)];

    #[derive(Default)]
    struct Fake {
        /// "acquire 3", "peek 5", ...: the order of the calls.
        log: RefCell<Vec<String>>,
        uploads: usize,
    }

    fn pinned(key: Key) -> Option<usize> {
        COLD.iter().find(|(e, _)| LAYER.full(*e) == key).map(|&(_, p)| p)
    }
    fn slot_of(expert: usize) -> Option<usize> {
        RESIDENT.iter().find(|(e, _)| *e == expert).map(|&(_, s)| s)
    }

    /// 3 x 2 rows, 5 x 130 rows (two 128-row jobs on the wide path), 7 x 3, 9 x 1.
    fn routes() -> Vec<Route> {
        let mut routes = Vec::new();
        let mut token = 0;
        for (expert, rows) in [(3, 2), (5, 130), (7, 3), (9, 1)] {
            for r in 0..rows {
                routes.push(Route { expert, token, rank: r % 6, weight: 0.25 + token as f32 / 1024.0 });
                token += 1;
            }
        }
        routes
    }

    fn lists(mode: ColdResidentFirst, wide: bool, ctx: &mut Fake) -> GroupLists {
        group_lists(
            ctx,
            LAYER,
            &routes(),
            6,
            false,
            if wide { 128 } else { 16 },
            wide,
            mode,
            pinned,
            |c: &Fake, key| {
                c.log.borrow_mut().push(format!("peek {}", key.1));
                slot_of(key.1)
            },
            |c: &mut Fake, key| {
                c.log.borrow_mut().push(format!("acquire {}", key.1));
                Ok(slot_of(key.1).unwrap_or_else(|| {
                    c.uploads += 1;
                    0x6000 + key.1
                }))
            },
        )
        .unwrap()
    }

    /// An expert's (jobs, rows) in a list, with the expert pointer and the
    /// list offset taken out: what must not depend on the list it lands in.
    #[allow(clippy::type_complexity)]
    fn expert_part(jobs: &[Job], rows: &[RoutedRow], ptr: usize) -> (Vec<(i32, i32)>, Vec<(i32, i32, u32)>) {
        let first = rows.iter().position(|r| r.expert == ptr).unwrap() as i32;
        (
            jobs.iter().filter(|j| j.expert == ptr).map(|j| (j.begin - first, j.count)).collect(),
            rows.iter().filter(|r| r.expert == ptr).map(|r| (r.token, r.output, r.weight.to_bits())).collect(),
        )
    }

    fn all_outputs(l: &GroupLists) -> Vec<(i32, i32)> {
        let mut v: Vec<(i32, i32)> =
            l.rows.iter().chain(l.cold.iter().flat_map(|c| &c.2)).map(|r| (r.token, r.output)).collect();
        v.sort();
        v
    }

    #[test]
    fn wide_groups_take_the_ring_unless_on_finds_a_resident_copy() {
        use ColdResidentFirst::*;
        let mut ctx = Fake::default();
        let off = lists(Off, true, &mut ctx);
        // Off: both cold experts go to the ring from their pinned copies, the
        // hot ones to the hot list; the cold keys are never acquired or peeked.
        assert_eq!(off.cold.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0xA005, 0xA007]);
        assert!(off.jobs.iter().all(|j| [0x5003, 0x5009].contains(&j.expert)));
        assert_eq!((off.cold_from_cache, off.cold_from_host, off.cold_host_resident), (0, 2, 0));
        assert!(off.borrowed.is_empty());
        assert_eq!(*ctx.log.borrow(), ["acquire 3", "acquire 9"]);
        assert_eq!(ctx.uploads, 0);
        // The 130-row expert keeps 128-row jobs on the ring.
        assert_eq!(
            off.cold[0].1,
            vec![Job { expert: 0xA005, begin: 0, count: 128 }, Job { expert: 0xA005, begin: 128, count: 2 }]
        );

        // Probe: Off's lists exactly, plus the count of resident ring reads.
        let mut ctx = Fake::default();
        let probe = lists(Probe, true, &mut ctx);
        assert_eq!((&probe.jobs, &probe.rows, &probe.cold), (&off.jobs, &off.rows, &off.cold));
        assert_eq!((probe.cold_from_cache, probe.cold_from_host, probe.cold_host_resident), (0, 2, 1));
        assert!(probe.borrowed.is_empty());
        // Peeks come after every acquire (pass 2), so this group's own uploads
        // and evictions can not invalidate a peeked slot.
        assert_eq!(*ctx.log.borrow(), ["acquire 3", "acquire 9", "peek 5", "peek 7"]);

        // On: the resident cold expert joins the hot list at its slot, in
        // route order; the other stays on the ring; nothing is uploaded.
        let mut ctx = Fake::default();
        let on = lists(On, true, &mut ctx);
        assert_eq!(on.cold.iter().map(|c| c.0).collect::<Vec<_>>(), vec![0xA007]);
        let ptrs: Vec<usize> = on.rows.iter().map(|r| r.expert).collect();
        let order: Vec<usize> = ptrs.chunk_by(|a, b| a == b).map(|c| c[0]).collect();
        assert_eq!(order, vec![0x5003, 0x5005, 0x5009]);
        assert_eq!((on.cold_from_cache, on.cold_from_host, on.cold_host_resident), (1, 1, 0));
        assert_eq!(on.borrowed, vec![LAYER.full(5)]);
        assert_eq!(*ctx.log.borrow(), ["acquire 3", "acquire 9", "peek 5", "peek 7"]);
        assert_eq!(ctx.uploads, 0);
        // Same descriptors otherwise: expert 5's jobs (relative begins and
        // counts) and rows (token, output slot, weight bits) are identical in
        // the hot list under On and in its ring entry under Off; so are the
        // unchanged experts' entries.
        let (ring_jobs, ring_rows) = (&off.cold[0].1, &off.cold[0].2);
        assert_eq!(expert_part(&on.jobs, &on.rows, 0x5005), expert_part(ring_jobs, ring_rows, 0xA005));
        assert_eq!(on.cold[0], off.cold[1]);
        for hot in [0x5003, 0x5009] {
            assert_eq!(expert_part(&on.jobs, &on.rows, hot), expert_part(&off.jobs, &off.rows, hot));
        }
        // Every route lands exactly once, at the same output slot.
        assert_eq!(all_outputs(&on), all_outputs(&off));
        assert_eq!(all_outputs(&on).len(), routes().len());
    }

    #[test]
    fn narrow_groups_use_the_slot_path_under_every_mode() {
        use ColdResidentFirst::*;
        let mut base = Fake::default();
        let want = lists(Off, false, &mut base);
        for mode in [Off, On, Probe] {
            let mut ctx = Fake::default();
            let got = lists(mode, false, &mut ctx);
            // No ring, no peek: every expert (cold ones included) is acquired
            // in route order (LFU hit, else upload: expert 7 is uploaded).
            assert!(got.cold.is_empty(), "{mode:?}");
            assert_eq!(*ctx.log.borrow(), ["acquire 3", "acquire 5", "acquire 7", "acquire 9"], "{mode:?}");
            assert_eq!(ctx.uploads, 1, "{mode:?}");
            assert_eq!((got.cold_from_cache, got.cold_from_host, got.cold_host_resident), (0, 0, 0));
            assert_eq!((&got.jobs, &got.rows), (&want.jobs, &want.rows), "{mode:?}");
        }
        // 16-row jobs on the narrow path.
        assert!(want.jobs.iter().all(|j| j.count <= 16));
    }

    #[test]
    fn compact_outputs_follow_route_order_in_both_lists() {
        let mut ctx = Fake::default();
        let routes = routes();
        let on = group_lists(
            &mut ctx,
            LAYER,
            &routes,
            6,
            true,
            128,
            true,
            ColdResidentFirst::On,
            pinned,
            |_: &Fake, key| slot_of(key.1),
            |_: &mut Fake, key| Ok(slot_of(key.1).unwrap()),
        )
        .unwrap();
        // Route i (token i here) writes compact slot i, wherever it runs.
        let outputs = all_outputs(&on);
        assert_eq!(outputs.len(), routes.len());
        assert!(outputs.iter().enumerate().all(|(i, &(t, o))| t as usize == i && o as usize == i));
    }

    #[test]
    fn borrowed_slots_are_not_evictable_and_peek_changes_no_lfu_state() {
        let mut cache = DeviceCache::new(0).unwrap();
        cache.frequencies = Some(vec![0; EXPERT_KEYS].into_boxed_slice());
        cache.rank_first = false;
        for (i, e) in [5usize, 8, 11].into_iter().enumerate() {
            cache.clock += 1;
            let stamp = cache.clock;
            cache.publish_slot(LAYER.full(e), 0x7000 + i, stamp, |_, _, _| Ok(())).unwrap();
            cache.resident_bytes += SLOT_BYTES;
        }
        let order = cache.eviction_order.clone();
        let slots = cache.slots.clone();
        // A peek returns the slot and changes nothing the LFU decides with.
        assert_eq!(cache.peek_full(LAYER.full(5)), Some(0x7000));
        assert_eq!(cache.peek_full(LAYER.full(6)), None);
        assert!(cache.eviction_order == order && cache.slots == slots);
        let group_start = cache.clock;
        assert!(cache.eviction_candidate(group_start).map(|v| v.2) == Some(LAYER.full(5)), "the least used, oldest slot");
        // Borrowed: skipped by every eviction scan; the next candidate instead.
        cache.borrowed.insert(LAYER.full(5));
        assert!(cache.eviction_candidate(group_start).map(|v| v.2) == Some(LAYER.full(8)));
        assert!(cache.eviction_candidate(u64::MAX).map(|v| v.2) == Some(LAYER.full(8)));
        let (evicted, _) = cache.evict_slot(group_start).unwrap();
        assert_eq!(evicted, 0x7001);
        assert!(cache.slots.contains_key(&LAYER.full(5)));
        cache.borrowed.clear();
        assert!(cache.eviction_candidate(group_start).map(|v| v.2) == Some(LAYER.full(5)));
        // `with_borrowed`: guarded while the group issues, released on every
        // exit; a failed issue must not leave the slot unevictable for decode.
        for fail in [false, true] {
            let out = cache.with_borrowed(vec![LAYER.full(5)], |c| {
                assert!(c.eviction_candidate(group_start).map(|v| v.2) != Some(LAYER.full(5)));
                if fail { anyhow::bail!("scratch allocation failed") } else { Ok(7) }
            });
            assert_eq!(out.is_err(), fail);
            assert!(cache.borrowed.is_empty(), "fail={fail}");
            assert!(cache.eviction_candidate(group_start).map(|v| v.2) == Some(LAYER.full(5)), "fail={fail}");
        }
        cache.slots.clear();
    }

    #[test]
    fn boot_parse_accepts_the_documented_values_only() {
        use ColdResidentFirst::*;
        for (v, want) in
            [(None, Off), (Some(""), Off), (Some("0"), Off), (Some("1"), On), (Some("probe"), Probe), (Some(" 1 "), On)]
        {
            assert_eq!(parse_cold_resident_first(v).unwrap(), want, "{v:?}");
            assert_eq!(decode_cold_resident_first(encode_cold_resident_first(v)), want, "{v:?}");
        }
        for bad in ["2", "on", "true", "PROBE", "-1"] {
            let e = parse_cold_resident_first(Some(bad)).unwrap_err().to_string();
            assert!(e.contains("WW_COLD_RESIDENT_FIRST must be 0, 1 or probe"), "{e}");
            assert!(!valid_cold_resident_first(bad));
        }
        for good in ["0", "1", "probe"] {
            assert!(valid_cold_resident_first(good));
        }
    }
}
