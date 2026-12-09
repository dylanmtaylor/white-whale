// Stream hook for CUDA graph capture. Every launch and stream-ordered call
// goes to ds_stream(): the legacy default stream (0) normally, or this
// thread's capture stream for the current device while a decode step is
// being recorded. Defined in dense.cu.
#pragma once
#include <cuda_runtime.h>
extern thread_local cudaStream_t ds_capture_streams[16];
static inline cudaStream_t ds_stream() {
    int d = 0;
    cudaGetDevice(&d);
    return (d >= 0 && d < 16) ? ds_capture_streams[d] : nullptr;
}

// `WW_PROMPT_LANES=2` (native/lanes.cu, docs/notes/prompt-lanes-2026-12-08.md):
// the prompt lane this thread is issuing (-1: none, 0 = lane A, 1 = lane B).
// While a lane is entered, ds_capture_streams[d] holds that lane's blocking
// stream on every device, so ds_stream() is the lane's compute stream.
extern thread_local int ds_prompt_lane;
// The stream for a call that used the legacy default stream explicitly
// (nullptr): the lane's stream while a prompt lane is entered, otherwise the
// legacy stream exactly as before (so the default path is unchanged).
static inline cudaStream_t ds_lane_or_legacy() {
    return ds_prompt_lane >= 0 ? ds_stream() : nullptr;
}
// Lane-indexed per-device singletons: index 0 outside the lanes and for
// lane A (today's instance), 1 for lane B.
static inline int ds_lane_slot() { return ds_prompt_lane == 1 ? 1 : 0; }
// 0 when `tag` (a lane-private object's lane, -1 = untagged) may be used by
// the lane this thread is issuing; an error code (and a counted violation)
// for a cross-lane alias. Always 0 outside the lanes.
extern "C" int ds_prompt_lane_check(int tag);

// Streams which may consume transient or slot pointers participate in the
// lifetime fence when allocator lifetime tracking is enabled.
#include <mutex>
bool ds_async_transients();
bool ds_track_streams();
std::mutex &ds_lifetime_mutex();
cudaError_t ds_create_stream(cudaStream_t *stream, unsigned flags = cudaStreamDefault);
cudaError_t ds_destroy_stream(cudaStream_t stream);
cudaError_t ds_pool_alloc(int device, void **ptr, size_t bytes, bool *malloc_oom = nullptr);
void ds_pool_free(int device, void *ptr);
