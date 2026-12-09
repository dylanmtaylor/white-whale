// Model-free host fault injection against the recipe-prefill native archive.
// Run tests/run_moe_pressure.sh PATH/TO/libwhitewhale.a. No device is opened.
#include "../native/cpuexp.cu" // initialize its publisher without starting the CPU runtime
#include "../native/moe_types.cuh"
#include <cassert>
#include <cstdlib>
#include <cublas_v2.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <utility>

extern "C" void ds_free(int device, void *ptr);
extern "C" void ds_free_collect(int device, int force);
extern "C" int ds_collect_plain_pressure(int device);
extern "C" int ds_slot_pool_release(int device, const int *devices, int count, size_t *free);
extern "C" int ds_alloc_f32(int, float **, size_t);
extern "C" int ds_slot_alloc(int, void **, size_t);
extern "C" int ds_slot_try_alloc(int, void **, size_t, bool *);
struct PeerEvents;
extern "C" int ds_moe_peer_mark_compact(PeerEvents *);
extern "C" int ds_moe_peer_reduce(PeerEvents *, const float *, float *, int, const int *, const int *, int);
extern "C" int ds_moe_peer_end(PeerEvents *);
extern "C" int ds_moe_peer_collect_finish(PeerEvents *, const float *, int, float *, const unsigned char *,
                                           const float *, float *, int, void *);
extern "C" void ds_moe_defer_finish_once(int);
extern "C" void ds_moe_deferred_cancel(int);
extern "C" int ds_moe_deferred_take(int, const float *, int *, int *);
extern "C" int ds_moe_deferred_slice(int, int);
extern "C" int ds_moe_deferred_flush(int);
struct ShardBuilder;
extern "C" int ds_shard_builder_create(int, ShardBuilder **);
extern "C" void ds_shard_builder_destroy(ShardBuilder *);
extern "C" int ds_shard_from_full(ShardBuilder *, ShardBuilder *, const char *, int, char *);
extern "C" int ds_moe_peer_begin(PeerEvents **, int, int);
extern "C" void ds_moe_peer_free(PeerEvents *);
extern "C" int ds_moe_peer_prepare(PeerEvents *, int, const void *, size_t, size_t, size_t *);
extern "C" int ds_moe_peer_routes(PeerEvents *, const float *, size_t, float **);
extern "C" int ds_moe_peer_stage(PeerEvents *, const float *, size_t, size_t, float **, float **);
extern "C" int ds_moe_peer_stage_decode(PeerEvents *, const float *, size_t, const float *, size_t, size_t,
                                         float **, float **, float **);
extern "C" int ds_moe_peer_stage_early(PeerEvents *, const void *, size_t);
extern "C" int ds_hc_side_begin(int);
extern "C" int ds_hc_side_end(int);
extern "C" int ds_hc_side_join(int);
extern "C" int ds_hc_side_pending(int);
extern "C" int ds_hc_side_drain(int);
extern "C" int ds_hc_mix_update(int, float *, const float *, const float *, const float *, const float *, int);
extern "C" int ds_moe_peer_open(PeerEvents **, int, int);
extern "C" int ds_moe_peer_stage_fused(PeerEvents *, const float *, size_t, const float *, size_t, size_t,
                                        float **, float **, float **);
extern "C" int ds_moe_peer_stage_direct(PeerEvents *, size_t, const float *, size_t, size_t, int,
                                         float **, float **, float **);
extern "C" int ds_moe_route_topk_to(const float *, const float *, int, int, int, float *, float *);
extern "C" int ds_hc_prepare_to(int, const float *, float *, const float *, const float *, const float *,
                                const float *, float *, int, int, float *);
extern "C" int ds_hop_init(int, int, const unsigned long long *, unsigned long long, int, int, int);
extern "C" void ds_hop_shutdown();
extern "C" int ds_hop_wait(int, int);
extern "C" int ds_hop_signal(int, int);
extern "C" int ds_hop_join_side(int);
extern "C" int ds_hop_counters(unsigned long long *);
extern "C" void *ds_hop_landing(int, int);
extern "C" unsigned long long ds_hop_test_pending(int, int);
extern "C" unsigned long long ds_hop_test_seq(int, int);
extern "C" void *ds_hop_test_side_stream(int);
extern "C" int ds_moe_peer_stage_bytes(PeerEvents *, const void *, size_t, size_t, void **, float **);
extern "C" int ds_moe_peer_collect(PeerEvents *, const float *, float *, const int *, int, float *);
extern "C" int ds_moe_peer_collect_fused(PeerEvents *, const float *, const int *, int, float *, int);
extern "C" int ds_hop_debug_spin(int, unsigned long long);
extern "C" int ds_fetch_copy_h2d(void *, const void *, size_t);
extern "C" int ds_fetch_join(int, int *);
struct ColdStream;
extern "C" int ds_cold_stream_create(int, ColdStream **);
extern "C" void ds_cold_stream_destroy(ColdStream *);
extern "C" size_t ds_recipe_scratch_bytes(int, int, bool);
extern "C" int ds_cold_scratch_prepare(ColdStream *, size_t);
extern "C" int ds_moe_peer_release(PeerEvents *, size_t, size_t *);
extern "C" int ds_cold_scratch_release(ColdStream *, size_t, size_t *);
extern "C" int ds_recipe_group_cold(ColdStream *, const Job *, int, const RoutedRow *, int,
                                     const void *, int, float *, int, int);
extern "C" int ds_upload_init(int);
extern "C" int ds_upload_ready(int);
extern "C" int ds_upload_slots();
extern "C" size_t ds_upload_slot_bytes();
extern "C" int ds_upload_stage(int, const void *, size_t, void **, int *);
extern "C" int ds_upload_release(int, int);
extern "C" int ds_upload_drain(int);
extern "C" void ds_upload_counters(unsigned long long *);
extern "C" void ds_upload_shutdown();
extern "C" void *ds_upload_test_stream(int);
extern "C" void *ds_upload_test_event(int, int, int);
extern "C" void *ds_upload_test_topk_done(int);
extern "C" int ds_upload_test_next(int);
extern "C" void ds_upload_test_skip_wait(int);
extern "C" int ds_moe_run_resident(void **, size_t *, const void *, int, const void *, int, const float *, float *,
                                   int, int, int);
extern "C" int ds_moe_run_resident_grid(void **, size_t *, const void *, int, const void *, int, const float *,
                                        float *, int, int, int, int);
extern "C" void ds_expert_epilogue_force(int);
extern "C" void ds_draft_expert_group_force(int);
extern "C" void ds_expert_pass_counts(unsigned long long *);
extern "C" int ds_moe_run_dev(void **, size_t *, const Job *, int, const RoutedRow *, int, const float *, float *, int,
                              int, int, int, int, int);
extern "C" int ds_moe_finish_gather(const float *, const float *, const int *, int, float *, size_t, int);
extern "C" int ds_moe_router_start_up(float **, size_t *, cudaEvent_t *, const float *, size_t, int *, int);

struct SplitSelect;
extern "C" int ds4_split_new(int, int, int, int, SplitSelect **);
extern "C" void ds4_split_free(SplitSelect *);
extern "C" int ds4_split_select(SplitSelect *, const float *, const float *, float *, int, float, unsigned long long, int);
extern "C" int ds4_split_gather(SplitSelect *, const float *, const float *, float *, float *, int);
extern "C" int ds4_split_select_batch(SplitSelect *, const float *, const float *, int, const int *, const int *,
                                      const float *, const unsigned long long *, float *, int);

namespace mock {
std::vector<int> *mirror_copy_clocks = nullptr;
// Every peer copy: (device it was issued from, stream, that stream's clock).
struct CopyIssue { int device; cudaStream_t stream; int clock; };
std::vector<CopyIssue> *copy_log = nullptr;
// Every peer copy's byte range while logging (prefill copy hide case).
struct PeerRange { void *dst; const void *src; size_t bytes; int dst_dev, src_dev; };
std::vector<PeerRange> *range_log = nullptr;
// Every kernel launch, event record and event wait while logging (hop fusion
// case): (device, stream, that stream's clock before the operation).
std::vector<CopyIssue> *launch_log = nullptr, *record_log = nullptr, *wait_log = nullptr;
// Every cudaMemcpyAsync while logging (upload stream case): device, stream,
// that stream's clock (each logged copy takes one tick), direction.
struct MemcpyIssue { int device; cudaStream_t stream; int clock; cudaMemcpyKind kind; };
std::vector<MemcpyIssue> *memcpy_log = nullptr;
// Every cudaMemcpyAsync's byte range while logging (prefix store case):
// dst_dev = the issuing device, src_dev = -1.
struct AsyncRange { void *dst; const void *src; size_t bytes; int device; cudaStream_t stream; int clock; };
std::vector<AsyncRange> *async_range_log = nullptr;
// `ds_project` stand-in (engram return case): each projection is one 80-tick
// launch on the current device's legacy stream; off = the real projection.
bool mock_project = false;
// Every launch's grid while logging (expert grid fit case).
std::vector<dim3> *grid_log = nullptr;
// Every stream creation's flags while logging (prompt lanes case).
std::vector<unsigned> *stream_flags_log = nullptr;
// While logging, each copy takes one clock tick on its stream (so an event
// recorded before a copy is distinguishable from one recorded after it), and
// the copy whose 1-based log position equals `fail_logged_copy` fails.
int fail_logged_copy = -1;
cudaError_t pending[2] = {};
bool reject_pool = false, reject_publication = false;
int device = 0, allocation = 0, fail = -1, transfers = 0, launches = 0, drains = 0;
bool fail_push = false, fail_free = false, fail_join = false, fail_drain = false;
bool track_copies = false;
int copy_attempt = 0, fail_copy = -1, fail_record = -1;
cudaStream_t transfer_stream = nullptr;
std::vector<unsigned char *> writes;
void *pool_idle = nullptr;
int join_waits = 0, mailbox_ops = 0, event_drains = 0;
std::unordered_map<void *, int> owners;
std::unordered_map<void *, int> ready;
std::unordered_map<void *, unsigned> event_work;
std::unordered_map<void *, unsigned> stream_work;
int clocks[2] = {};
int reject_switch_to = -1, switch_countdown = 0, reject_record_on = -1, reject_drain_on = -1;
int fail_event_create_on = -1, fail_event_record_on = -1;
bool event_create_injected = false, event_record_injected = false, switch_injected = false;
int pending_event_on = -1, drained_devices = 0, required_drains = 0, visible_devices = 2;
unsigned pending_side_work = 0;
void *watched_plain = nullptr;
cudaStream_t launching = nullptr;
bool recipe_copies = false, check_pageable_copies = false, fail_recipe_launch = false;
int &clock(cudaStream_t stream) { return stream ? ready[stream] : clocks[device]; }
void *stream_key(cudaStream_t stream) {
    return stream ? static_cast<void *>(stream)
                  : reinterpret_cast<void *>(static_cast<uintptr_t>(device + 1));
}
cudaError_t alloc(void **ptr, size_t size) {
    if (++allocation == fail) return cudaErrorMemoryAllocation;
    *ptr = malloc(size); assert(*ptr); owners[*ptr] = device; return cudaSuccess;
}
cudaError_t release(void *ptr, bool device_owned = true) {
    if (ptr) { assert(!device_owned || owners.at(ptr) == device); assert(owners.erase(ptr)); ready.erase(ptr); free(ptr); }
    return cudaSuccess;
}
}

extern "C" {
cudaError_t __wrap_cudaGetDeviceCount(int *count) { *count = mock::visible_devices; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceGetDefaultMemPool(cudaMemPool_t *out, int) { *out = nullptr; return cudaSuccess; }
cudaError_t __wrap_cudaMallocFromPoolAsync(void **out, size_t bytes, cudaMemPool_t, cudaStream_t) {
    if (mock::reject_pool) return mock::pending[mock::device] = cudaErrorMemoryAllocation;
    if (mock::pool_idle) { *out = mock::pool_idle; mock::pool_idle = nullptr; return cudaSuccess; }
    return mock::alloc(out, bytes);
}
cudaError_t __wrap_cudaFreeAsync(void *ptr, cudaStream_t) {
    assert(!mock::pool_idle); mock::pool_idle = ptr; return cudaSuccess;
}
cudaError_t __wrap_cudaGetDevice(int *out) { *out = mock::device; return cudaSuccess; }
cudaError_t __wrap_cudaSetDevice(int dev) {
    if (mock::reject_switch_to == dev && --mock::switch_countdown == 0) {
        mock::switch_injected = true;
        return cudaErrorInvalidDevice;
    }
    mock::device = dev; return cudaSuccess;
}
cudaError_t __wrap_cudaDeviceCanAccessPeer(int *out, int, int) { *out = 1; return cudaSuccess; }
cudaError_t __wrap_cudaDeviceEnablePeerAccess(int, unsigned) { return cudaSuccess; }
cudaError_t __wrap_cudaPeekAtLastError() { return mock::pending[mock::device]; }
cudaError_t __wrap_cudaGetLastError() { return std::exchange(mock::pending[mock::device], cudaSuccess); }
cudaError_t __wrap_cudaMemGetInfo(size_t *available, size_t *total) { *available = 0; *total = 1 << 20; return cudaSuccess; }
cudaError_t __wrap_cudaMemPoolGetAttribute(cudaMemPool_t, cudaMemPoolAttr, void *value) {
    *static_cast<unsigned long long *>(value) = 0; return cudaSuccess;
}
cudaError_t __wrap_cudaMemPoolSetAttribute(cudaMemPool_t, cudaMemPoolAttr, void *) { return cudaSuccess; }
cudaError_t __wrap_cudaMemPoolSetAccess(cudaMemPool_t, const cudaMemAccessDesc *, size_t) { return cudaSuccess; }
cudaError_t __wrap_cudaMalloc(void **out, size_t size) { return mock::alloc(out, size); }
cudaError_t __wrap_cudaFree(void *v) {
    if (v && v == mock::watched_plain) {
        assert((mock::drained_devices & mock::required_drains) == mock::required_drains);
        mock::watched_plain = nullptr;
    }
    mock::release(v); return mock::fail_free ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t __wrap_cudaHostAlloc(void **out, size_t size, unsigned) { return mock::alloc(out, size); }
cudaError_t __wrap_cudaFreeHost(void *v) { return mock::release(v); }
cudaError_t __wrap_cudaHostGetDevicePointer(void **out, void *host, unsigned) { *out = host; return cudaSuccess; }
cudaError_t __wrap_cudaMemset(void *out, int value, size_t n) { memset(out, value, n); return cudaSuccess; }
cudaError_t __wrap_cudaMemsetAsync(void *out, int value, size_t n, cudaStream_t) { memset(out, value, n); return cudaSuccess; }
cudaError_t __wrap_cudaStreamIsCapturing(cudaStream_t, cudaStreamCaptureStatus *status) {
    *status = cudaStreamCaptureStatusNone;
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t *e, unsigned) {
    if (mock::device == mock::fail_event_create_on) {
        mock::event_create_injected = true;
        return cudaErrorMemoryAllocation;
    }
    return mock::alloc((void **)e, 1);
}
cudaError_t __wrap_cudaEventDestroy(cudaEvent_t e) {
    mock::event_work.erase(e);
    return mock::release(e, false);
}
cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags) {
    if (mock::stream_flags_log) mock::stream_flags_log->push_back(flags);
    return mock::alloc((void **)s, 1);
}
cudaError_t __wrap_cudaStreamDestroy(cudaStream_t s) { return mock::release(s); }
cudaError_t __wrap_cudaEventQuery(cudaEvent_t e) {
    if (mock::owners.at(e) == mock::pending_event_on) return cudaErrorNotReady;
    if (mock::event_work[e] & mock::pending_side_work) return cudaErrorNotReady;
    if (mock::pending_event_on >= 0 &&
        (mock::event_work[e] & (1u << mock::pending_event_on))) return cudaErrorNotReady;
    return cudaSuccess;
}
cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t) { ++mock::event_drains; return cudaSuccess; }
cudaError_t __wrap_cudaEventRecord(cudaEvent_t e, cudaStream_t s) {
    if (mock::device == mock::fail_event_record_on) {
        mock::event_record_injected = true;
        return cudaErrorInvalidResourceHandle;
    }
    if (mock::device == mock::reject_record_on) return cudaErrorInvalidResourceHandle;
    if (mock::track_copies && s == mock::transfer_stream && mock::copy_attempt == mock::fail_record) return cudaErrorInvalidValue;
    if (mock::fail_join && e == publishers[0].join) return cudaErrorInvalidValue;
    assert(mock::owners.at(e) == mock::device);
    if (mock::record_log) mock::record_log->push_back({mock::device, s, mock::clock(s)});
    mock::ready[e] = mock::clock(s);
    mock::event_work[e] = mock::stream_work[mock::stream_key(s)];
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned) {
    if (e == publishers[0].join) ++mock::join_waits;
    if (mock::wait_log) mock::wait_log->push_back({mock::device, s, mock::clock(s)});
    mock::clock(s) = std::max(mock::clock(s), mock::ready[e]);
    mock::stream_work[mock::stream_key(s)] |= mock::event_work[e] | (1u << mock::owners.at(e));
    return cudaSuccess;
}
cudaError_t __wrap_cudaDeviceSynchronize() {
    ++mock::drains;
    if (mock::device == mock::reject_drain_on) return cudaErrorUnknown;
    mock::drained_devices |= 1 << mock::device;
    return cudaSuccess;
}
cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    ++mock::drains;
    if (mock::reject_publication) return cudaErrorMemoryAllocation;
    if (mock::fail_drain) return cudaErrorUnknown;
    if (mock::track_copies && stream == mock::transfer_stream) {
        for (auto dst : mock::writes) *dst = 0x88;
        mock::writes.clear();
    }
    return cudaSuccess;
}
cudaError_t __wrap_cudaMemcpyPeerAsync(void *dst, int dst_dev, const void *src, int src_dev, size_t bytes,
                                       cudaStream_t stream) {
    ++mock::transfers;
    if (mock::range_log) mock::range_log->push_back({dst, src, bytes, dst_dev, src_dev});
    if (mock::copy_log) {
        mock::copy_log->push_back({mock::device, stream, mock::clock(stream)++});
        if (int(mock::copy_log->size()) == mock::fail_logged_copy) return cudaErrorInvalidValue;
    }
    if (mock::mirror_copy_clocks) {
        assert(mock::device == src_dev && stream == nullptr);
        mock::mirror_copy_clocks->push_back(mock::clock(stream));
    }
    if (mock::track_copies) {
        mock::transfer_stream = stream;
        if (++mock::copy_attempt == mock::fail_copy) return cudaErrorInvalidValue;
        mock::writes.push_back(static_cast<unsigned char *>(dst));
    }
    return mock::fail_push ? cudaErrorInvalidValue : cudaSuccess;
}
cudaError_t __wrap_cudaMemcpy2DAsync(void *, size_t, const void *, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) {
    return cudaSuccess;
}
cudaError_t __wrap_cudaMallocHost(void **out, size_t size) { return mock::alloc(out, size); }
cudaError_t __wrap_cudaMemcpyAsync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
    if (mock::async_range_log) mock::async_range_log->push_back({dst, src, bytes, mock::device, stream, mock::clock(stream)});
    if (mock::memcpy_log) mock::memcpy_log->push_back({mock::device, stream, mock::clock(stream)++, kind});
    if (mock::recipe_copies) {
        mock::transfer_stream = stream;
        if (++mock::copy_attempt == mock::fail_copy) return cudaErrorInvalidValue;
        mock::writes.push_back(static_cast<unsigned char *>(dst));
    }
    return cudaSuccess;
}

unsigned __wrap___cudaPushCallConfiguration(dim3 grid, dim3, size_t, cudaStream_t s) {
    if (mock::grid_log) mock::grid_log->push_back(grid);
    mock::launching = s; return 0;
}
cudaError_t __wrap___cudaPopCallConfiguration(dim3 *grid, dim3 *block, size_t *smem, void *s) {
    *grid = 1; *block = 1; *smem = 0; *static_cast<cudaStream_t *>(s) = mock::launching; return cudaSuccess;
}
cudaError_t __wrap___cudaGetKernel(cudaKernel_t *k, const void *) { *k = nullptr; return cudaSuccess; }
cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void **, size_t, cudaStream_t s) {
    ++mock::launches;
    if (mock::fail_recipe_launch) {
        assert(mock::transfer_stream == s);
        if (mock::check_pageable_copies) assert(mock::writes.empty());
        mock::pending[mock::device] = cudaErrorInvalidConfiguration;
    }
    // dev_jobs is deliberately delayed. Any subsequent table landing on
    // either main stream must see its completion. The slower input publisher
    // can continue on the side stream independently.
    assert(mock::clock(s) >= 17);
    if (mock::launch_log) mock::launch_log->push_back({mock::device, s, mock::clock(s)});
    mock::clock(s) += mock::launches == 1 ? 40 : 80;
    return cudaSuccess;
}
}

// `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): the peer link frees only buffers
// above the floor, drains both GPUs before the first free (growth's rule),
// and a released kind regrows without a drain; the cold scratch drains its
// stream before the deferred free and regrows on the next prepare.
static void prompt_release() {
    using namespace mock;
    device = 0;
    size_t bytes = 0, released = 0;
    float x[16] = {};
    PeerEvents *link = nullptr;
    assert(ds_moe_peer_begin(&link, 0, 1) == 0);
    assert(ds_moe_peer_prepare(link, 0, nullptr, 16, 0, &bytes) == 0);   // routes: 64 B
    assert(ds_moe_peer_prepare(link, 2, x, 16, 64, &bytes) == 0);        // staging: 64 rows x 5120 f32
    void *staging = nullptr;
    float *out = nullptr;
    assert(ds_moe_peer_stage_bytes(link, x, 16, 64, &staging, &out) == 0 && staging);
    const size_t live = owners.size();
    // Every buffer under the floor: no drain, nothing freed.
    int before = drains;
    assert(ds_moe_peer_release(link, 64 << 20, &released) == 0);
    assert(released == 0 && drains == before && owners.size() == live && device == 0);
    // The staging is above a 64 KiB floor: both devices drained before its free.
    watched_plain = staging;
    drained_devices = 0;
    required_drains = 3;
    assert(ds_moe_peer_release(link, 64 << 10, &released) == 0);
    assert(!watched_plain && drains == before + 2 && device == 0);
    assert(released >= 64 * 5120 * sizeof(float) && owners.size() == live - 1);
    required_drains = 0;
    // Nothing left above the floor: a second pass neither drains nor frees.
    before = drains;
    assert(ds_moe_peer_release(link, 64 << 10, &released) == 0 && released == 0 && drains == before);
    // The released staging regrows on the next prepare, without a drain.
    const int allocations = allocation;
    assert(ds_moe_peer_prepare(link, 2, x, 16, 64, &bytes) == 0);
    assert(drains == before && allocation == allocations + 1 && owners.size() == live);
    assert(ds_moe_peer_stage_bytes(link, x, 16, 64, &staging, &out) == 0 && staging);
    // An early-input marker never outlives its buffer.
    assert(ds_moe_peer_prepare(link, 1, nullptr, 1 << 20, 0, &bytes) == 0);
    assert(ds_moe_peer_stage_early(link, x, 1 << 20) == 0);
    assert(ds_moe_peer_release(link, 64 << 20, &released) == 0 && released == 0);
    assert(ds_moe_peer_release(link, 64 << 10, &released) == 0 && released >= (1u << 20));
    // Staging the same input now copies it again instead of reading the freed early buffer.
    void *restaged = nullptr;
    assert(ds_moe_peer_prepare(link, 2, x, 1 << 20, 64, &bytes) == 0);
    const int copies = transfers;
    assert(ds_moe_peer_stage_bytes(link, x, 1 << 20, 64, &restaged, &out) == 0);
    assert(transfers == copies + 1 && restaged && out != restaged);
    ds_moe_peer_free(link);

    ColdStream *cold = nullptr;
    assert(ds_cold_stream_create(0, &cold) == 0);
    auto fresh = [](const std::unordered_map<void *, int> &old) {
        void *found = nullptr;
        for (auto &[ptr, owner] : owners)
            if (!old.count(ptr) && owner == 0) { assert(!found); found = ptr; }
        return found;
    };
    auto snapshot = owners;
    assert(ds_cold_scratch_prepare(cold, 1 << 20) == 0);
    void *scratch = fresh(snapshot);
    assert(scratch);
    before = drains;
    assert(ds_cold_scratch_release(cold, 2 << 20, &released) == 0 && released == 0 && drains == before);
    assert(ds_cold_scratch_release(cold, 64 << 10, &released) == 0 && released == (1u << 20));
    assert(drains >= before + 1 && device == 0);  // the stream drain precedes the deferred free
    ds_free_collect(0, 1);
    assert(!owners.count(scratch));
    assert(ds_cold_scratch_release(cold, 64 << 10, &released) == 0 && released == 0);
    snapshot = owners;
    assert(ds_cold_scratch_prepare(cold, 1 << 20) == 0 && fresh(snapshot));
    ds_cold_stream_destroy(cold);
    ds_free_collect(0, 1);
}

static void plain_retirement() {
    using namespace mock;
    device = 1;
    cudaStream_t peer_side = nullptr;
    assert(ds_create_stream(&peer_side, cudaStreamNonBlocking) == cudaSuccess);
    stream_work[stream_key(peer_side)] = 1u << 2; // Pending work exclusive to the peer side stream.
    auto pointer_on_owner = [] {
        device = 0;
        assert(alloc(&watched_plain, 16) == cudaSuccess);
        device = 1; // Caller must regain its context on success and on fallback.
        drained_devices = required_drains = 0;
        return watched_plain;
    };
    auto more_readers = fork();
    assert(more_readers >= 0);
    if (more_readers == 0) {
        auto ptr = pointer_on_owner();
        visible_devices = 3;
        required_drains = 7;
        ds_free(0, ptr);
        assert(!watched_plain && owners.find(ptr) == owners.end() && device == 1);
        std::_Exit(0);
    }
    int child_status = 0;
    assert(waitpid(more_readers, &child_status, 0) == more_readers && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
    for (int event_device : {0, 1}) {
        auto ptr = pointer_on_owner();
        pending_event_on = event_device;
        pending_side_work = event_device == 0 ? (1u << 2) : 0;
        ds_free(0, ptr);
        assert(watched_plain == ptr && device == 1 && drained_devices == 0);
        pending_event_on = -1;
        device = 0;
        if (event_device == 0) {
            ds_free_collect(0, 0);
            assert(watched_plain == ptr); // A peer default-stream-only fence must not retire it.
            pending_side_work = 0;
            stream_work[stream_key(peer_side)] = 0;
        }
        assert(ds_collect_plain_pressure(0) == 0);
        assert(!watched_plain && owners.find(ptr) == owners.end());
    }
    for (int fault = 0; fault < 4; ++fault) {
        auto ptr = pointer_on_owner();
        required_drains = 3;
        event_create_injected = event_record_injected = switch_injected = false;
        if (fault == 0) fail_event_create_on = 0; // Completion event allocation.
        else if (fault < 3) fail_event_record_on = fault - 1; // Owner or peer reader fence.
        else { reject_switch_to = 1; switch_countdown = 1; }
        ds_free(0, ptr);
        assert(!watched_plain && owners.find(ptr) == owners.end() && device == 1);
        assert(fault == 0 ? event_create_injected : fault < 3 ? event_record_injected : switch_injected);
        fail_event_create_on = fail_event_record_on = reject_switch_to = -1;
    }
    for (int fault = 0; fault < 3; ++fault) {
        auto child = fork();
        assert(child >= 0);
        if (child == 0) {
            auto ptr = pointer_on_owner();
            if (fault < 2) {
                fail_event_create_on = 0;
                reject_drain_on = fault;
                required_drains = 3;
            } else {
                fail_event_create_on = 0;
                reject_switch_to = 1;
                switch_countdown = 3; // Default + side-stream setup, then fallback's peer drain.
            }
            ds_free(0, ptr);
            std::_Exit(42);
        }
        int status = 0;
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    }
    // Failure while collecting an already fenced pointer is reported by the next allocation.
    auto ptr = pointer_on_owner();
    fail_free = true;
    ds_free(0, ptr);
    fail_free = false;
    float *next = nullptr;
    assert(ds_alloc_f32(0, &next, 8) == -1 && !next && !watched_plain && owners.find(ptr) == owners.end());
    assert(ds_collect_plain_pressure(0) == int(cudaErrorInvalidValue));
    device = 1;
    assert(ds_destroy_stream(peer_side) == cudaSuccess);
}

static void pooled_collect_errors() {
    using namespace mock;
    clocks[0] = clocks[1] = 17;
    const int tokens = 1024;
    const size_t size = size_t(tokens) * 5120 * sizeof(float);
    unsigned char codes[tokens * 6] = {};
    int ignored = 0;
    float x = 0;
    size_t bytes = 0;
    PeerEvents *link = nullptr;
    assert(ds_async_transients() && ds_moe_peer_begin(&link, 0, 1) == 0);
    assert(ds_moe_peer_prepare(link, 3, nullptr, tokens + 2, 0, &bytes) == 0);
    assert(ds_moe_peer_prepare(link, 4, nullptr, sizeof(codes) / 4, 0, &bytes) == 0);
    void *ptr = nullptr;
    assert(ds_pool_alloc(0, &ptr, size) == cudaSuccess);
    auto compact = static_cast<float *>(ptr);
    for (int fault : {0, 1, 2}) {
        assert(ds_moe_peer_mark_compact(link) == 0);
        assert(ds_moe_peer_reduce(link, compact, compact, tokens, &ignored, &ignored, 1) == 0);
        assert(ds_moe_peer_end(link) == 0);
        ds_moe_defer_finish_once(0);
        track_copies = true; copy_attempt = 0;
        // Second event creation; second DMA after one submitted copy; last
        // event recording after both copies submitted.
        if (fault == 0) fail = allocation + 2;
        fail_copy = fault == 1 ? 2 : -1;
        fail_record = fault == 2 ? 2 : -1;
        int rc = ds_moe_peer_collect_finish(link, compact, tokens, compact, codes, &x, &x, 6, nullptr);
        assert(rc == (fault == 0 ? cudaErrorMemoryAllocation : cudaErrorInvalidValue));
        assert(copy_attempt == (fault == 0 ? 0 : 2));
        fail = fail_record = fail_copy = -1;
        assert(writes.empty());
        ds_moe_deferred_cancel(0);
        ds_pool_free(0, compact);
        assert(ds_pool_alloc(0, &ptr, size) == cudaSuccess && ptr == compact);
        auto first = reinterpret_cast<unsigned char *>(ptr);
        *first = 0x33;
        if (transfer_stream) assert(__wrap_cudaStreamSynchronize(transfer_stream) == cudaSuccess);
        assert(*first == 0x33);
        track_copies = false;
    }
    ds_moe_peer_free(link);
    assert(release(ptr) == cudaSuccess);
}

static void cold_recipe_errors() {
    using namespace mock;
    float x = 0;
    Job job{nullptr, 0, 1};
    RoutedRow row{nullptr, 0, 0, 1.f};
    const size_t bytes = ds_recipe_scratch_bytes(1, 1, false);
    std::vector<char> storage(bytes);
    void *scratch = storage.data();
    size_t capacity = bytes;
    clocks[0] = 17;
    recipe_copies = track_copies = true;
    const char *async_meta = ds_getenv_flag("WW_RECIPE_ASYNC_META");
    check_pageable_copies = async_meta && async_meta[0] == '0';
    // After a failed second copy or failed pinned-slab event record, the
    // default stream must have finished reading any borrowed host storage.
    for (bool record : {false, true}) {
        if (record && check_pageable_copies) continue;
        copy_attempt = 0;
        fail_copy = record ? -1 : 2;
        fail_record = record ? 2 : -1;
        const int before = drains;
        assert(ds_recipe_group(&scratch, &capacity, &job, 1, &row, 1, &x, 0, &x) == cudaErrorInvalidValue);
        assert(copy_attempt == 2 && drains == before + 1 && writes.empty());
    }
    fail_copy = fail_record = -1;
    ColdStream *cold = nullptr;
    assert(ds_cold_stream_create(0, &cold) == 0);
    assert(ds_cold_scratch_prepare(cold, bytes) == 0);
    const int before = drains;
    copy_attempt = 0;
    fail_recipe_launch = true;
    assert(ds_recipe_group_cold(cold, &job, 1, &row, 1, &x, 0, &x, 1, 0) == cudaErrorInvalidConfiguration);
    assert(copy_attempt == 2 && launches == 1 && transfer_stream != nullptr);
    assert(drains == before + 1 + int(check_pageable_copies) && writes.empty());
    ds_cold_stream_destroy(cold);

    // An unconfirmed drain cannot release the borrowed host descriptors.
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        copy_attempt = 0;
        fail_copy = 2;
        fail_drain = true;
        ds_recipe_group(&scratch, &capacity, &job, 1, &row, 1, &x, 0, &x);
        std::_Exit(42);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
}

#ifdef TEST_FLASH_MIRROR
extern "C" void *ds4_attn_buffer_new();
extern "C" void ds4_attn_buffer_free(int, void *);
extern "C" int ds4_attn_prepare_buffer(int, void *, size_t, size_t, int *);
extern "C" size_t ds4_attn_flash_bytes_heads(int, int, int, int, int);
extern "C" size_t ds4_attn_flash_page_bytes(int);
extern "C" int ds4_attn_flash_mirror(int, void *, int, const void *, int, int, int, int,
                                     int, cudaEvent_t, int *, const int *, unsigned char *, int);

static void flash_mirror_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1, rows = 1, width = 1, heads = 32;
    auto *source = ds4_attn_buffer_new();
    auto *destination = ds4_attn_buffer_new();
    assert(source && destination);
    int oom = 0, source_pick = 0, peer_pick = 0;
    auto bytes = ds4_attn_flash_bytes_heads(0, rows, rows, width, heads);
    assert(ds4_attn_prepare_buffer(owner, source, bytes, 0, &oom) == 0);
    assert(ds4_attn_prepare_buffer(peer, destination, bytes, 0, &oom) == 0);
    std::vector<unsigned char> store(ds4_attn_flash_page_bytes(rows));
    std::vector<int> observed;
    mirror_copy_clocks = &observed;
    auto mirror = [&](unsigned char *page_store) {
        return ds4_attn_flash_mirror(peer, destination, owner, source, 0, rows, rows, width,
                                     heads, nullptr, &peer_pick, &source_pick, page_store, 0);
    };
    clocks[peer] = 4;
    assert(mirror(nullptr) == 0);
    assert((observed == std::vector<int>{4, 4})); // workspace and picks

    // Another peer operation uses a returned scratch buffer after the first
    // mirror. Every owner-issued copy must observe that later use.
    clocks[peer] = 19;
    observed.clear();
    assert(mirror(store.data()) == 0);
    assert((observed == std::vector<int>{19, 19, 19})); // window, page store, picks

    clocks[peer] = 36;
    observed.clear();
    reject_record_on = peer;
    assert(mirror(store.data()) == cudaErrorInvalidResourceHandle && observed.empty());
    reject_record_on = -1;
    assert(mirror(store.data()) == 0);
    assert((observed == std::vector<int>{36, 36, 36}));
    mirror_copy_clocks = nullptr;
    ds4_attn_buffer_free(peer, destination);
    ds4_attn_buffer_free(owner, source);
    assert(owners.empty());
}
#endif

// WW_EARLY_STAGING=1: the decode route/x staging copies run on the link's
// own stage stream. They must wait for the owner's legacy stream (router
// output and x) and the peer's legacy stream (earlier readers of the staging
// buffers), never run on either legacy stream themselves, and the peer's
// legacy stream must wait for them before anything that reads the buffers.
static void early_staging_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1;
    const size_t count = 72, nx = 6 * 5120, rows = 36;
    std::vector<float> packed(count), x(nx);
    PeerEvents *link = nullptr;
    device = owner;
    size_t needed = 0;
    assert(ds_moe_peer_begin(&link, owner, peer) == 0);
    assert(ds_moe_peer_prepare(link, 0, nullptr, count, 0, &needed) == 0);
    assert(ds_moe_peer_prepare(link, 2, nullptr, nx, rows, &needed) == 0);
    assert(ds_moe_peer_end(link) == 0);
    float *legacy_routes = nullptr, *legacy_x = nullptr, *legacy_out = nullptr;
    assert(ds_moe_peer_routes(link, packed.data(), count, &legacy_routes) == 0);
    assert(ds_moe_peer_stage(link, x.data(), nx, rows, &legacy_x, &legacy_out) == 0);
    std::vector<CopyIssue> log;
    copy_log = &log;
    cudaStream_t stage = nullptr;
    // Round 1 the sources bind (owner at 40, peer readers at 25); round 2 the
    // destinations' earlier readers bind (owner 50, peer 70).
    for (auto [owner_clock, peer_clock] : {std::pair{40, 25}, std::pair{50, 70}}) {
        clocks[owner] = owner_clock;
        clocks[peer] = peer_clock;
        log.clear();
        float *routes = nullptr, *px = nullptr, *out = nullptr;
        assert(ds_moe_peer_stage_decode(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) == 0);
        assert(device == owner);
        assert(routes == legacy_routes && px == legacy_x && out == legacy_out);
        const int bound = std::max(owner_clock, peer_clock);
        assert(log.size() == 2);
        for (auto &c : log) {
            assert(c.device == peer && c.stream != nullptr && c.clock >= bound);
            if (!stage) stage = c.stream;
            assert(c.stream == stage);
        }
        assert(log[1].clock > log[0].clock);    // routes, then x, on one stream
        assert(clocks[owner] == owner_clock);   // the owner's legacy stream is not held
        // The peer's legacy stream waits for the end of the last copy (an event
        // recorded before either copy would leave it at `bound`).
        assert(clocks[peer] > log.back().clock);
    }
    // Capacity is checked before anything is issued.
    log.clear();
    float *routes = nullptr, *px = nullptr, *out = nullptr;
    assert(ds_moe_peer_stage_decode(link, packed.data(), count + 1, x.data(), nx, rows, &routes, &px, &out) ==
           cudaErrorInvalidValue);
    assert(ds_moe_peer_stage_decode(link, packed.data(), count, x.data(), nx, rows + 1, &routes, &px, &out) ==
           cudaErrorInvalidValue);
    assert(log.empty() && device == owner);
    // A failed copy drains the stage stream before returning.
    const int before = drains;
    fail_push = true;
    assert(ds_moe_peer_stage_decode(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) ==
           cudaErrorInvalidValue);
    fail_push = false;
    assert(drains == before + 1 && device == owner);
    // The x copy fails after the routes copy was issued: still one drain.
    log.clear();
    fail_logged_copy = 2;
    assert(ds_moe_peer_stage_decode(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) ==
           cudaErrorInvalidValue);
    fail_logged_copy = -1;
    assert(log.size() == 2 && drains == before + 2 && device == owner);
    copy_log = nullptr;
    ds_moe_peer_free(link);
    device = owner;
}

// WW_PREFILL_COPY_HIDE=1 (docs/notes/prefill-copy-hiding-2026-12-08.md): stream /
// event ordering of the three moved prompt copies, with negative controls
// (`ds_copy_hide_test_fault`) that the same checks must catch.
extern "C" int ds_moe_peer_stage_sliced(PeerEvents *, const void *, size_t, size_t, int);
extern "C" void ds_copy_hide_test_fault(int);
extern "C" void ds_copy_hide_counters(unsigned long long *);
extern "C" int ds_copy_peer_f32_hidden(int, float *, int, const float *, size_t, size_t, int);
extern "C" int ds_scratch_snapshot(int, void **);

// Producers (f32_to_half, router, read-back D2H) are queued on the owner's
// legacy stream; the slices must follow all of them and the peer's earlier
// readers, run in row order on one non-legacy stream without holding the
// owner, tile the source and the early buffer exactly, and release the peer
// only after the last slice.
static void copy_hide_x_staging() {
    using namespace mock;
    constexpr int owner = 0, peer = 1;
    const size_t rows = 12, row_bytes = 64, bytes = rows * row_bytes;
    std::vector<unsigned char> x(bytes);
    PeerEvents *link = nullptr;
    device = owner;
    size_t needed = 0;
    assert(ds_moe_peer_begin(&link, owner, peer) == 0);
    assert(ds_moe_peer_prepare(link, 1, nullptr, bytes, 0, &needed) == 0);
    assert(ds_moe_peer_prepare(link, 2, x.data(), bytes, rows, &needed) == 0);
    std::vector<CopyIssue> log;
    std::vector<PeerRange> ranges;
    std::vector<MemcpyIssue> reads;
    copy_log = &log;
    range_log = &ranges;
    unsigned long long before[8], after[8];
    ds_copy_hide_counters(before);
    cudaStream_t stage = nullptr;
    void *early = nullptr;
    // Each round's owner clock is far beyond everything the stage stream saw
    // before, so "after the read-back" is not satisfied by its own history.
    int round = 0;
    for (int slices : {4, 1, 64}) {
        log.clear();
        ranges.clear();
        clocks[owner] = 1000 * ++round;
        clocks[peer] = 25;
        // The router read-back, queued on the owner's legacy stream first.
        memcpy_log = &reads;
        assert(__wrap_cudaMemcpyAsync(nullptr, nullptr, 590, cudaMemcpyDeviceToHost, nullptr) == cudaSuccess);
        memcpy_log = nullptr;
        const int read_back_done = clocks[owner];
        assert(read_back_done == 1000 * round + 1);
        assert(ds_moe_peer_stage_sliced(link, x.data(), bytes, rows, slices) == 0);
        assert(device == owner);
        const size_t n = std::min<size_t>(std::max(slices, 1), std::min<size_t>(16, rows));
        assert(log.size() == n && ranges.size() == n);
        for (size_t i = 0; i < n; ++i) {
            assert(log[i].device == peer && log[i].stream != nullptr);
            if (!stage) stage = log[i].stream;
            assert(log[i].stream == stage);                       // the link's stage stream
            assert(log[i].clock >= read_back_done);               // after the read-back ...
            assert(log[i].clock >= 25);                           // ... and the peer's readers
            if (i) assert(log[i].clock > log[i - 1].clock);       // row order
            const size_t begin = rows * i / n, end = rows * (i + 1) / n;
            if (!early) early = ranges[0].dst;
            assert(ranges[i].dst == static_cast<char *>(early) + begin * row_bytes);
            assert(ranges[i].src == x.data() + begin * row_bytes);
            assert(ranges[i].bytes == (end - begin) * row_bytes);
            assert(ranges[i].dst_dev == peer && ranges[i].src_dev == owner);
        }
        assert(clocks[owner] == read_back_done);                  // the owner is not held
        assert(clocks[peer] > log.back().clock);                  // the peer waits for the last slice
        // The consumer hands out the early copy: no further copy.
        void *px = nullptr;
        float *out = nullptr;
        log.clear();
        assert(ds_moe_peer_stage_bytes(link, x.data(), bytes, rows, &px, &out) == 0);
        assert(log.empty() && px == early);
    }
    ds_copy_hide_counters(after);
    assert(after[0] - before[0] == 3 && after[1] - before[1] == 4 + 1 + 12);
    // Negative control 1: the peer released after the first slice. The check
    // above (peer clock beyond the last slice) must fail.
    log.clear();
    clocks[owner] = 5000;
    clocks[peer] = 25;
    ds_copy_hide_test_fault(1);
    assert(ds_moe_peer_stage_sliced(link, x.data(), bytes, rows, 4) == 0);
    ds_copy_hide_test_fault(0);
    assert(log.size() == 4 && clocks[peer] <= log.back().clock);
    // Negative control 2: no source wait. The copies no longer follow the
    // owner's producers (the check "after the read-back" must fail).
    log.clear();
    clocks[owner] = 9000;
    clocks[peer] = 25;
    ds_copy_hide_test_fault(2);
    assert(ds_moe_peer_stage_sliced(link, x.data(), bytes, rows, 4) == 0);
    ds_copy_hide_test_fault(0);
    assert(log.size() == 4 && log[0].clock < 9000);
    // Capacity is checked before anything is issued.
    log.clear();
    assert(ds_moe_peer_stage_sliced(link, x.data(), bytes + row_bytes, rows + 1, 4) == cudaErrorInvalidValue);
    assert(log.empty() && device == owner);
    // A failed slice drains the stage stream before returning.
    const int drained = drains;
    fail_logged_copy = 3;
    assert(ds_moe_peer_stage_sliced(link, x.data(), bytes, rows, 4) == cudaErrorInvalidValue);
    fail_logged_copy = -1;
    assert(log.size() == 3 && drains == drained + 1 && device == owner);
    copy_log = nullptr;
    range_log = nullptr;
    assert(ds_moe_peer_end(link) == 0);
    ds_moe_peer_free(link);
    device = owner;
}

// The layer-20 hand-off: with stream tracking, slices on a registered
// destination stream after both legacy streams, the destination waits for the
// last slice, no host wait, and the all-stream fence a dropped source's reuse
// waits for (`ds_scratch_snapshot`) sees the copy. Without tracking: declined
// (1), nothing issued. Negative control: a copy on an unregistered stream is
// not seen by the same fence.
static void copy_hide_handoff() {
    using namespace mock;
    constexpr int src_dev = 0, dst_dev = 1;
    const size_t n = 64 * 24;
    std::vector<float> src(n), dst(n);
    std::vector<CopyIssue> log;
    std::vector<PeerRange> ranges;
    copy_log = &log;
    range_log = &ranges;
    const int drained = drains;
    // Round 1 the source binds (layer 19's expand), round 2 the destination's
    // earlier users bind.
    for (auto [src_at, dst_at] : {std::pair{30, 12}, std::pair{100, 400}}) {
        log.clear();
        ranges.clear();
        device = dst_dev;
        clocks[src_dev] = src_at;
        clocks[dst_dev] = dst_at;
        const int status = ds_copy_peer_f32_hidden(dst_dev, dst.data(), src_dev, src.data(), n, n / 64, 8);
        if (!ds_track_streams()) {
            assert(status == 1 && log.empty() && drains == drained);
            continue;
        }
        assert(status == 0 && device == dst_dev && drains == drained);   // no host wait
        assert(log.size() == 8 && ranges.size() == 8);
        for (size_t i = 0; i < 8; ++i) {
            assert(log[i].device == dst_dev && log[i].stream && log[i].stream == log[0].stream);
            assert(log[i].clock >= src_at && log[i].clock >= dst_at);
            if (i) assert(log[i].clock > log[i - 1].clock);
            const size_t begin = 24 * i / 8 * 64, end = 24 * (i + 1) / 8 * 64;
            assert(ranges[i].dst == dst.data() + begin && ranges[i].src == src.data() + begin);
            assert(ranges[i].bytes == (end - begin) * sizeof(float));
            assert(ranges[i].dst_dev == dst_dev && ranges[i].src_dev == src_dev);
        }
        assert(clocks[src_dev] == src_at);             // the source device is not held
        assert(clocks[dst_dev] > log.back().clock);    // layer 20 waits for the last slice
    }
    if (!ds_track_streams()) {
        copy_log = nullptr;
        range_log = nullptr;
        device = 0;
        return;
    }
    // The source is dropped now: its reuse fence must cover the copy.
    const int last = log.back().clock;
    void *fence = nullptr;
    device = src_dev;
    assert(ds_scratch_snapshot(src_dev, &fence) == 0 && fence);
    assert(ready.at(fence) > last);
    // Negative control: the same fence misses a copy on an unregistered stream.
    cudaStream_t loose = nullptr;
    assert(__wrap_cudaStreamCreateWithFlags(&loose, cudaStreamNonBlocking) == cudaSuccess);
    ready[loose] = 5000;
    log.clear();
    assert(__wrap_cudaMemcpyPeerAsync(dst.data(), dst_dev, src.data(), src_dev, 64, loose) == cudaSuccess);
    void *fence2 = nullptr;
    assert(ds_scratch_snapshot(src_dev, &fence2) == 0 && fence2);
    assert(ready.at(fence2) <= log.back().clock);
    __wrap_cudaStreamDestroy(loose);
    copy_log = nullptr;
    range_log = nullptr;
    device = 0;
}

#ifdef TEST_FLASH_MIRROR
extern "C" int ds4_attn_flash_mirror_hidden(int, void *, int, void *, int, int, int, const int *, int *, int, int,
                                            unsigned char *, int, int);
extern "C" int ds4_attn_flash_peer_join(int, void *);
// The hidden head-parallel mirror: copies on the owner's (registered) copy
// stream after the owner's producers and the peer's earlier readers; the
// owner's legacy stream is not held until the join; the peer waits for the
// last copy; `copy_picks` 0 skips only the picks. Negative control: the peer
// released before the picks copy.
static void copy_hide_mirror() {
    using namespace mock;
    constexpr int owner = 0, peer = 1, rows = 1, width = 1, heads = 32;
    auto *source = ds4_attn_buffer_new();
    auto *destination = ds4_attn_buffer_new();
    assert(source && destination);
    int oom = 0, source_pick = 7, peer_pick = 0;
    auto bytes = ds4_attn_flash_bytes_heads(0, rows, rows, width, heads);
    assert(ds4_attn_prepare_buffer(owner, source, bytes, 0, &oom) == 0);
    assert(ds4_attn_prepare_buffer(peer, destination, bytes, 0, &oom) == 0);
    std::vector<unsigned char> store(ds4_attn_flash_page_bytes(rows));
    std::vector<CopyIssue> log;
    std::vector<PeerRange> ranges;
    copy_log = &log;
    range_log = &ranges;
    unsigned long long before[8], after[8];
    ds_copy_hide_counters(before);
    int round = 0;
    auto mirror = [&](unsigned char *page_store, int copy_picks) {
        log.clear();
        ranges.clear();
        return ds4_attn_flash_mirror_hidden(owner, source, peer, destination, 0, rows, rows, &source_pick,
                                            &peer_pick, width, heads, page_store, 0, copy_picks);
    };
    for (auto [page_store, copy_picks, copies] : {std::tuple{(unsigned char *)nullptr, 1, 2},
                                                  std::tuple{store.data(), 1, 3},
                                                  std::tuple{store.data(), 0, 2},
                                                  std::tuple{(unsigned char *)nullptr, 0, 1}}) {
        // Alternate which legacy stream is ahead, beyond the copy stream's
        // own history: the copies must follow both.
        const int owner_at = 1000 * (++round), peer_at = owner_at + ((round & 1) ? 300 : -300);
        clocks[owner] = owner_at;
        clocks[peer] = peer_at;
        assert(mirror(page_store, copy_picks) == 0 && device == owner);
        assert(int(log.size()) == copies);
        for (size_t i = 0; i < log.size(); ++i) {
            assert(log[i].device == owner && log[i].stream && log[i].stream == log[0].stream);
            assert(log[i].clock >= owner_at && log[i].clock >= peer_at);
            if (i) assert(log[i].clock > log[i - 1].clock);
            assert(ranges[i].dst_dev == peer && ranges[i].src_dev == owner);
        }
        const bool picks_sent = ranges.back().src == &source_pick;
        assert(picks_sent == (copy_picks == 1));
        if (picks_sent) assert(ranges.back().dst == &peer_pick && ranges.back().bytes == sizeof(int));
        assert(clocks[owner] == owner_at);          // the owner's heads are not held
        assert(clocks[peer] > log.back().clock);    // the peer's heads wait for every copy
        assert(ds4_attn_flash_peer_join(owner, source) == 0);
        assert(clocks[owner] > log.back().clock);   // later owner writers follow the mirror
    }
    ds_copy_hide_counters(after);
    assert(after[2] - before[2] == 4 && after[3] - before[3] == 2 && after[4] - before[4] == 2);
    // Negative control: released before the picks copy.
    clocks[owner] = 40;
    clocks[peer] = 52;
    ds_copy_hide_test_fault(3);
    assert(mirror(nullptr, 1) == 0);
    ds_copy_hide_test_fault(0);
    assert(log.size() == 2 && ranges.back().src == &source_pick && clocks[peer] <= log.back().clock);
    // A peer scratch growth drains the copy stream first.
    const int drained = drains;
    clocks[owner] = 40;
    clocks[peer] = 52;
    log.clear();
    assert(ds4_attn_flash_mirror_hidden(owner, source, peer, destination, 0, 4 * rows, rows, &source_pick,
                                        &peer_pick, 0, heads, nullptr, 0, 1) != cudaErrorInvalidDevice);
    assert(drains >= drained + 1);
    copy_log = nullptr;
    range_log = nullptr;
    ds4_attn_buffer_free(peer, destination);
    ds4_attn_buffer_free(owner, source);
    device = owner;
}
#endif

// cuBLAS mock for the dense-context case: handles are tokens, every call on
// them is logged as a string ("create", "stream", "workspace:<bytes>", "gemm",
// "destroy:<workspace still allocated>").
namespace cublas_mock {
std::vector<std::string> calls;
void *workspace = nullptr; // the last workspace pointer handed to cuBLAS
int handles = 0;
}
extern "C" {
cudaError_t __wrap_cudaGetDeviceProperties(cudaDeviceProp *prop, int) {
    *prop = cudaDeviceProp{};
    std::strcpy(prop->name, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition");
    prop->major = 12; prop->minor = 0;
    return cudaSuccess;
}
cublasStatus_t __wrap_cublasCreate_v2(cublasHandle_t *out) {
    *out = reinterpret_cast<cublasHandle_t>(static_cast<uintptr_t>(0x100 + ++cublas_mock::handles));
    cublas_mock::calls.push_back("create");
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t __wrap_cublasDestroy_v2(cublasHandle_t) {
    const bool live = cublas_mock::workspace && mock::owners.count(cublas_mock::workspace);
    cublas_mock::calls.push_back(std::string("destroy:") + (live ? "1" : "0"));
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t __wrap_cublasSetStream_v2(cublasHandle_t, cudaStream_t) {
    cublas_mock::calls.push_back("stream");
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t __wrap_cublasSetWorkspace_v2(cublasHandle_t, void *ptr, size_t bytes) {
    // Engine-owned: a tracked (mock) device allocation of at least `bytes`.
    assert(ptr && mock::owners.count(ptr));
    cublas_mock::workspace = ptr;
    cublas_mock::calls.push_back("workspace:" + std::to_string(bytes));
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t __wrap_cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int,
                                   const void *, const void *, cudaDataType, int, const void *, cudaDataType,
                                   int, const void *, void *, cudaDataType, int, cublasComputeType_t,
                                   cublasGemmAlgo_t) {
    cublas_mock::calls.push_back("gemm");
    return CUBLAS_STATUS_SUCCESS;
}
}
extern "C" int ds_dense_create(int, void **);
extern "C" void ds_dense_destroy(void *);
extern "C" long long ds_dense_create_bytes(const void *);
extern "C" int ds_dense_set_workspace(void *, size_t);
extern "C" int ds_hc_side_prepare(int);
extern "C" int ds_project(void *, const void *, const float *, float *, int, int, int, int, int, int, int, int, int);

// WW_CUBLAS_WORKSPACE_MIB: the engine-owned workspace is a tracked
// allocation, installed right after creation and re-applied after every
// cublasSetStream (which resets a handle to cuBLAS's default pool) before the
// GEMM; it outlives the handle. Without it the call order is unchanged.
static void dense_workspace_ordering() {
    using namespace cublas_mock;
    mock::device = 1;
    void *plain = nullptr, *owned = nullptr;
    assert(ds_dense_create(1, &plain) == 0 && plain);
    assert(ds_dense_create_bytes(plain) == 0); // the mock driver reports no change
    float x[4 * 2] = {}, y[2 * 2] = {}, w[2 * 4] = {};
    // FP32 weights (mode 0) take the cuBLAS path: one GEMM per group.
    assert(ds_project(plain, w, x, y, 2, 4, 2, 1, 0, 0, 1, 1, 2) == 0);
    assert((calls == std::vector<std::string>{"create", "stream", "gemm"}));
    calls.clear();
    const int allocations = mock::allocation;
    assert(ds_dense_create(1, &owned) == 0);
    assert(ds_dense_set_workspace(owned, 8u << 20) == 0);
    assert(mock::allocation == allocations + 1 && mock::owners.count(workspace) && mock::owners.at(workspace) == 1);
    void *first = workspace;
    assert(ds_dense_set_workspace(owned, 8u << 20) != 0); // only once
    assert(ds_dense_set_workspace(plain, 0) != 0);
    for (int round = 0; round < 2; ++round)
        assert(ds_project(owned, w, x, y, 2, 4, 2, 1, 0, 0, 1, 1, 2) == 0);
    const std::string ws = "workspace:" + std::to_string(8u << 20);
    assert((calls == std::vector<std::string>{"create", ws, "stream", ws, "gemm", "stream", ws, "gemm"}));
    assert(workspace == first);
    calls.clear();
    ds_dense_destroy(owned);
    assert((calls == std::vector<std::string>{"destroy:1"})); // the handle goes first
    assert(!mock::owners.count(first));                     // then the workspace
    ds_dense_destroy(plain);
    // Boot preparation of the HC side stream (Runtime::open with
    // WW_HC_SIDE_STREAM=1): the stream and events exist before the first
    // ds_hc_side_begin, which then creates nothing; the caller's device is kept.
    mock::device = 0;
    const int before = mock::allocation;
    assert(ds_hc_side_prepare(1) == 0 && mock::device == 0);
    const int prepared = mock::allocation;
    assert(prepared > before);
    assert(ds_hc_side_prepare(1) == 0 && mock::allocation == prepared);
    assert(ds_hc_side_begin(1) == 0 && mock::allocation == prepared && ds_capture_streams[1]);
    assert(ds_hc_side_end(1) == 0 && ds_hc_side_join(1) == 0 && mock::device == 0);
    assert(ds_hc_side_prepare(16) == cudaErrorInvalidDevice);
}

extern "C" size_t ds_dense_need_growth(void *, int, int, int, int, int, int, int, int);
extern "C" int ds_dense_prepare(void *, int, int, int, int, int, int, int, int, int *);
extern "C" void ds_slot_free(int, void *);
extern "C" void ds_dense_y_bf16_once(void *);
extern "C" void ds_dense_y_bf16_clear(void *);
// Prefill scratch recovery (docs/notes/prefill-scratch-recovery-2026-12-08.md):
// a dense scratch regrow whose cudaMalloc is refused reports `malloc_oom`,
// leaves the failed buffer empty (its old allocation freed exactly once) and
// submits nothing; the expert-cache pressure pass then frees an evicted slot
// only behind its fence (both GPUs drained first); the one retry succeeds and
// the projection itself allocates nothing.
static void dense_scratch_recovery() {
    using namespace mock;
    device = 1;
    void *ctx = nullptr;
    assert(ds_dense_create(1, &ctx) == 0 && ctx);
    // Packed MXFP8 decode shape: a BF16 input copy and split-K partials.
    const int rows = 64, cols = 2048, mode = 4, small = 4, big = 64;
    int oom = 7;
    assert(ds_dense_prepare(ctx, rows, cols, small, 1, mode, rows, 0, 0, &oom) == 0 && oom == 0);
    assert(ds_dense_need_growth(ctx, rows, cols, small, 1, mode, rows, 0, 0) == 0);
    const size_t growth = ds_dense_need_growth(ctx, rows, cols, big, 1, mode, rows, 0, 0);
    assert(growth > 0);
    // An expert slot the pressure pass will evict.
    void *slot = nullptr;
    assert(ds_slot_alloc(1, &slot, 1 << 16) == 0 && slot);
    // The regrow's second cudaMalloc (the partials) is refused.
    const size_t live = owners.size();
    const int launched = launches;
    fail = allocation + 2;
    assert(ds_dense_prepare(ctx, rows, cols, big, 1, mode, rows, 0, 0, &oom) == -1 && oom == 1);
    fail = -1;
    // Input regrown (old freed, new live), old partials freed, none allocated.
    assert(owners.size() == live - 1 && launches == launched && device == 1);
    const size_t remaining = ds_dense_need_growth(ctx, rows, cols, big, 1, mode, rows, 0, 0);
    assert(remaining > 0); // the refused partials, now empty
    // The mock driver's memory is unbounded: without the injection the same
    // regrow succeeds and leaves nothing to grow.
    assert(ds_dense_prepare(ctx, rows, cols, big, 1, mode, rows, 0, 0, &oom) == 0 && oom == 0);
    assert(ds_dense_need_growth(ctx, rows, cols, big, 1, mode, rows, 0, 0) == 0);
    // Back to the failed state for the full recovery sequence.
    void *ctx2 = nullptr;
    assert(ds_dense_create(1, &ctx2) == 0);
    fail = allocation + 2;
    assert(ds_dense_prepare(ctx2, rows, cols, big, 1, mode, rows, 0, 0, &oom) == -1 && oom == 1);
    fail = -1;
    // Pressure release as MoeCache::recover_scratch runs it: evict (the slot
    // is still read by queued work on GPU 1, so its free is deferred), then
    // drain every execution device and collect the fenced frees.
    pending_event_on = 1;
    ds_slot_free(1, slot);
    assert(owners.count(slot) && device == 1);   // not freed under a reader
    pending_event_on = -1;
    watched_plain = slot;
    drained_devices = 0;
    required_drains = 3;
    int devices[2] = {0, 1};
    size_t free_bytes = 0;
    assert(ds_slot_pool_release(1, devices, 2, &free_bytes) == 1);
    assert(!watched_plain && !owners.count(slot) && device == 1); // freed once, after both drains
    required_drains = 0;
    // The one retry succeeds: only the missing buffer is allocated.
    const int before_retry = allocation;
    assert(ds_dense_prepare(ctx2, rows, cols, big, 1, mode, rows, 0, 0, &oom) == 0 && oom == 0);
    assert(allocation == before_retry + 1);
    assert(ds_dense_need_growth(ctx2, rows, cols, big, 1, mode, rows, 0, 0) == 0);
    // The projection then grows nothing.
    static float x[big * cols], y[big * rows];
    static unsigned char w[rows * cols + rows * cols / 32];
    clocks[1] = std::max(clocks[1], 17);
    const int before_project = allocation;
    // A one-shot BF16 output flag left by a caller that failed before its
    // projection: unconsumed, it fails this (non-wide) projection; the
    // caller's error path clears it (runtime::linear_dev_split).
    ds_dense_y_bf16_once(ctx2);
    assert(ds_project(ctx2, w, x, y, rows, cols, big, 1, mode, 0, 0, 1, rows) == -1);
    ds_dense_y_bf16_once(ctx2);
    ds_dense_y_bf16_clear(ctx2);
    assert(ds_project(ctx2, w, x, y, rows, cols, big, 1, mode, 0, 0, 1, rows) == 0);
    assert(allocation == before_project);
    // No double free: destroying both contexts frees each buffer once.
    const size_t before_destroy = owners.size();
    ds_dense_destroy(ctx2);
    ds_dense_destroy(ctx);
    assert(owners.size() == before_destroy - 4);
    std::fprintf(stderr, "dense scratch recovery: malloc_oom reported, old buffer freed once, slot freed behind both drains, retry ok, projection allocation-free\n");
}

// WW_HC_SIDE_STREAM=1: a fused residual boundary's projection and mix update
// are launched between ds_hc_side_begin and ds_hc_side_end. They must go to a
// side stream that waits for everything already on the device's legacy
// stream, must not advance the legacy stream, and the legacy stream must wait
// for them at the join. A capture stream is never replaced, failures restore
// the legacy stream, and a failed `done` record drains instead of leaving an
// unjoined tail.
static void hc_side_ordering() {
    using namespace mock;
    constexpr int dev = 1;
    float mix[24] = {}, projection[24] = {}, h_inv[1] = {}, scale[3] = {}, base[24] = {};
    auto launch = [&] { assert(ds_hc_mix_update(dev, mix, projection, h_inv, scale, base, 1) == 0); };
    device = 0; // the caller's current device, restored by every call
    clocks[dev] = 30; // expand_prepare and earlier mix writers on the legacy stream
    assert(ds_hc_side_join(dev) == 0 && !ds_hc_side_pending(dev) && clocks[dev] == 30);
    assert(ds_hc_side_begin(dev) == 0 && device == 0);
    cudaStream_t side = ds_capture_streams[dev];
    assert(side != nullptr && ready[side] >= 30);
    launch();
    assert(launching == side);
    const int side_done = ready[side];
    assert(side_done > 30 && clocks[dev] == 30); // the legacy stream is not held
    device = 0;
    assert(ds_hc_side_begin(dev) == cudaErrorInvalidValue); // nested
    assert(ds_hc_side_end(dev) == 0 && device == 0);
    assert(ds_capture_streams[dev] == nullptr && ds_hc_side_pending(dev));
    assert(ds_hc_side_begin(dev) == cudaErrorInvalidValue); // join first
    launch();
    assert(launching == nullptr); // back on the legacy stream
    device = 0;
    clocks[dev] = 30;
    assert(ds_hc_side_join(dev) == 0 && device == 0);
    assert(clocks[dev] >= side_done && !ds_hc_side_pending(dev));
    const int joined = clocks[dev];
    assert(ds_hc_side_join(dev) == 0 && clocks[dev] == joined); // nothing pending: no wait
    // A decode-graph capture stream is never replaced.
    auto capture = reinterpret_cast<cudaStream_t>(uintptr_t(0x1234));
    ds_capture_streams[dev] = capture;
    assert(ds_hc_side_begin(dev) == cudaErrorInvalidValue && ds_capture_streams[dev] == capture);
    ds_capture_streams[dev] = nullptr;
    // A failed begin leaves launches on the legacy stream.
    fail_event_record_on = dev;
    assert(ds_hc_side_begin(dev) != 0 && ds_capture_streams[dev] == nullptr && device == 0);
    fail_event_record_on = -1;
    // A failed `done` record restores the legacy stream and drains the side.
    assert(ds_hc_side_begin(dev) == 0);
    const int before = drains;
    fail_event_record_on = dev;
    assert(ds_hc_side_end(dev) != 0);
    fail_event_record_on = -1;
    assert(drains == before + 1 && !ds_hc_side_pending(dev) && ds_capture_streams[dev] == nullptr && device == 0);
    // end without begin is refused; a drain clears a pending tail.
    assert(ds_hc_side_end(dev) == cudaErrorInvalidValue);
    assert(ds_hc_side_begin(dev) == 0 && ds_hc_side_end(dev) == 0 && ds_hc_side_pending(dev));
    assert(ds_hc_side_drain(dev) == 0 && !ds_hc_side_pending(dev) && device == 0);
}

// WW_HOP_FUSION=staging (R4-9 stage 1): the fused staging issues exactly
// one push (owner, hop side stream, forked after the owner's legacy stream)
// and then one poller (peer, legacy stream), in that host order; no copy, no
// cross-device event on either side. The fused link open records nothing.
// The event path (begin + routes + stage) is unchanged with fusion booted.
static void hop_staging_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1;
    const size_t count = 72, nx = 6 * 5120, rows = 36;
    std::vector<float> packed(count), x(nx);
    const unsigned long long caps[4] = {256 + 48 * 5120 * 4, 0, 0, 0};
    std::vector<CopyIssue> launches_seen, records, waits;
    for (int flag_mode : {1, 0}) {
        device = owner;
        assert(ds_hop_init(owner, peer, caps, 1000000000ull, flag_mode, 0, /*canary*/ 0) == 0);
        assert(device == owner);
        auto *side = static_cast<cudaStream_t>(ds_hop_test_side_stream(owner));
        assert(side && side != ds_hop_test_side_stream(peer));
        PeerEvents *link = nullptr;
        launch_log = &launches_seen; record_log = &records; wait_log = &waits;
        // The fused open creates the link but records and waits nothing.
        records.clear(); waits.clear();
        assert(ds_moe_peer_open(&link, owner, peer) == 0 && device == owner);
        assert(records.empty() && waits.empty());
        size_t needed = 0;
        assert(ds_moe_peer_prepare(link, 2, nullptr, nx, rows, &needed) == 0);
        const int before_copies = transfers;
        for (auto [owner_clock, peer_clock] : {std::pair{40, 25}, std::pair{50, 400}}) {
            clocks[owner] = owner_clock;
            clocks[peer] = peer_clock;
            launches_seen.clear(); records.clear(); waits.clear();
            const unsigned long long seq_before = ds_hop_test_seq(peer, 0);
            float *routes = nullptr, *px = nullptr, *out = nullptr;
            assert(ds_moe_peer_stage_fused(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) == 0);
            assert(device == owner && transfers == before_copies);  // no copy
            auto *landing = static_cast<char *>(ds_hop_landing(peer, 0));
            assert(reinterpret_cast<char *>(routes) == landing && reinterpret_cast<char *>(px) == landing + 512);
            assert(ds_hop_test_seq(peer, 0) == seq_before + 1 && ds_hop_test_pending(peer, 0) == 0);
            // The push: owner device, side stream, after the owner's legacy position.
            assert(!launches_seen.empty() && launches_seen[0].device == owner && launches_seen[0].stream == side);
            assert(launches_seen[0].clock >= owner_clock);
            assert(clocks[owner] == owner_clock);  // the owner's legacy stream is not held
            // Events: only owner-local ones (the fork on the owner's legacy
            // stream, the side stream's join point and, in event mode, the
            // push's event); the side stream waits the fork. In event mode the
            // peer's legacy stream waits the push's event, nothing else.
            for (auto &r : records) assert(r.device == owner);
            for (auto &w : waits)
                assert((w.device == owner && w.stream == side) || (!flag_mode && w.device == peer && !w.stream));
            assert(int(waits.size()) == (flag_mode ? 1 : 2));
            if (flag_mode) {
                // Then the poller: peer device, legacy stream, at the peer's own
                // position (no cross-device event binds it to the owner).
                assert(launches_seen.size() == 2);
                assert(launches_seen[1].device == peer && launches_seen[1].stream == nullptr);
                assert(launches_seen[1].clock == peer_clock);
            } else {
                // Event mode: the peer's legacy stream waits the push's event
                // (recorded after the push on the side stream), no poller.
                assert(launches_seen.size() == 1);
                assert(clocks[peer] > launches_seen[0].clock);
            }
            // The side stream is joined into the owner's legacy stream on request.
            records.clear(); waits.clear();
            assert(ds_hop_join_side(owner) == 0 && device == owner);
            assert(waits.size() == 1 && waits[0].device == owner && waits[0].stream == nullptr);
            assert(clocks[owner] > launches_seen[0].clock);  // after the push
            assert(ds_hop_join_side(owner) == 0 && waits.size() == 1);  // nothing outstanding
        }
        // Rows above the landing: refused before anything is issued.
        launches_seen.clear(); records.clear(); waits.clear();
        std::vector<float> wide(49 * 5120);
        assert(ds_moe_peer_prepare(link, 2, nullptr, wide.size(), rows, &needed) == 0);
        float *routes = nullptr, *px = nullptr, *out = nullptr;
        assert(ds_moe_peer_stage_fused(link, packed.data(), count, wide.data(), wide.size(), rows, &routes, &px, &out) ==
               cudaErrorInvalidValue);
        assert(launches_seen.empty() && records.empty() && waits.empty() && device == owner);
        // A wait without its producer is refused and counted, never enqueued.
        unsigned long long counters[5] = {};
        assert(ds_hop_wait(peer, 0) == cudaErrorInvalidValue && launches_seen.empty() && waits.empty());
        assert(ds_hop_counters(counters) == 0 && counters[0] == 0 && counters[1] == 1);
        // So is a second producer before the first one's wait.
        assert(ds_hop_signal(owner, 2) == 0);
        assert(ds_hop_signal(owner, 2) == cudaErrorInvalidValue);
        assert(ds_hop_wait(owner, 2) == 0 && ds_hop_test_pending(owner, 2) == 0);
        assert(ds_hop_counters(counters) == 0 && counters[1] == 2);
        // The event path with fusion booted: the legacy pair, unchanged.
        launches_seen.clear(); records.clear(); waits.clear();
        std::vector<CopyIssue> copies;
        copy_log = &copies;
        clocks[owner] = 60;
        clocks[peer] = 30;
        assert(ds_moe_peer_begin(&link, owner, peer) == 0);
        assert(ds_moe_peer_prepare(link, 0, nullptr, count, 0, &needed) == 0);
        float *legacy_routes = nullptr, *legacy_x = nullptr, *legacy_out = nullptr;
        assert(ds_moe_peer_routes(link, packed.data(), count, &legacy_routes) == 0);
        assert(ds_moe_peer_stage(link, x.data(), nx, rows, &legacy_x, &legacy_out) == 0);
        assert(launches_seen.empty());
        assert(copies.size() == 2 && copies[0].device == peer && copies[0].stream == nullptr && copies[0].clock >= 60);
        assert(records.size() == 2 && records[0].device == owner && records[1].device == owner);
        assert(waits.size() == 2 && waits[0].device == peer && waits[1].device == peer);
        // The fused path hands out the landing for routes and x but the same
        // expert output region as the event path.
        launches_seen.clear();
        assert(ds_moe_peer_stage_fused(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) == 0);
        assert(out == legacy_out && px != legacy_x && routes != legacy_routes && copies.size() == 2);
        assert(ds_hop_join_side(owner) == 0);
        copy_log = nullptr;
        launch_log = record_log = wait_log = nullptr;
        ds_moe_peer_free(link);
        device = owner;
        ds_hop_shutdown();
    }
}

// R4-9 direct staging (`WW_HOP_FUSION_STAGING=direct`, §10.13): the
// producers (the FFN-input kernel and the top-k kernel, owner legacy stream)
// store into the peer's landing; `ds_moe_peer_stage_direct` then issues ONE
// signal kernel on the owner's legacy stream, after both producers, and the
// peer's poller (legacy stream) after it, in that host order: no push
// kernel, no side stream (nothing on it, nothing to join), no copy, no
// cross-device event (flag mode). Event mode: the signal is the producer's
// event recorded on the owner's legacy stream after the producers. Fallback
// (`x_direct` 0): the routes stay direct, `x` alone is pushed on the side
// stream (offset 512 for 36 rows' routes), then the poller. Refusals issue
// nothing.
static void hop_staging_direct_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1;
    const size_t rows_tokens = 6, count = rows_tokens * 12, nx = rows_tokens * 5120, rows = 36;
    std::vector<float> x(nx), logits(rows_tokens * 384), bias(384), packed(count), h(rows_tokens * 4 * 5120),
        mix(rows_tokens * 24), proj(rows_tokens * 24), scale(3), base(24), norm(5120);
    const unsigned long long caps[4] = {256 + 48 * 5120 * 4, 0, 0, 0};
    std::vector<CopyIssue> launches_seen, records, waits, copies;
    for (int flag_mode : {1, 0}) {
        device = owner;
        assert(ds_hop_init(owner, peer, caps, 1000000000ull, flag_mode, 0, /*canary*/ 0) == 0);
        auto *side = static_cast<cudaStream_t>(ds_hop_test_side_stream(owner));
        auto *landing = static_cast<char *>(ds_hop_landing(peer, 0));
        assert(side && landing);
        PeerEvents *link = nullptr;
        assert(ds_moe_peer_open(&link, owner, peer) == 0 && device == owner);
        size_t needed = 0;
        assert(ds_moe_peer_prepare(link, 2, nullptr, nx, rows, &needed) == 0);
        launch_log = &launches_seen; record_log = &records; wait_log = &waits; copy_log = &copies;
        for (int x_direct : {1, 0}) {
            for (auto [owner_clock, peer_clock] : {std::pair{40, 25}, std::pair{50, 400}}) {
                clocks[owner] = owner_clock;
                clocks[peer] = peer_clock;
                launches_seen.clear(); records.clear(); waits.clear(); copies.clear();
                const int before_copies = transfers;
                // The producers, owner legacy stream: the FFN-input kernel
                // (remote = the landing's x region when x_direct) and the top-k
                // kernel (remote = the landing's routes region).
                float *x_remote = x_direct ? reinterpret_cast<float *>(landing + 512) : nullptr;
                assert(ds_hc_prepare_to(owner, h.data(), mix.data(), proj.data(), scale.data(), base.data(), norm.data(),
                                        x.data(), int(rows_tokens), 1, x_remote) == 0);
                assert(ds_moe_route_topk_to(logits.data(), bias.data(), int(rows_tokens), 384, 6, packed.data(),
                                            reinterpret_cast<float *>(landing)) == 0);
                assert(launches_seen.size() == 2 && device == owner);
                for (auto &l : launches_seen) assert(l.device == owner && l.stream == nullptr);
                const int producers_end = clocks[owner];
                const unsigned long long seq_before = ds_hop_test_seq(peer, 0);
                float *routes = nullptr, *px = nullptr, *out = nullptr;
                assert(ds_moe_peer_stage_direct(link, count, x.data(), nx, rows, x_direct, &routes, &px, &out) == 0);
                assert(device == owner && transfers == before_copies && copies.empty());  // no copy
                assert(reinterpret_cast<char *>(routes) == landing && reinterpret_cast<char *>(px) == landing + 512);
                assert(ds_hop_test_seq(peer, 0) == seq_before + 1 && ds_hop_test_pending(peer, 0) == 0);
                const std::vector<CopyIssue> hop(launches_seen.begin() + 2, launches_seen.end());
                if (x_direct) {
                    // Nothing on the side stream, no fork/join event at all.
                    for (auto &l : launches_seen) assert(l.stream != side);
                    for (auto &r : records) assert(r.stream != side);
                    for (auto &w : waits) assert(w.stream != side);
                    if (flag_mode) {
                        // Signal (owner legacy, after both producers), then the
                        // poller (peer legacy, at the peer's own position).
                        assert(records.empty() && waits.empty());
                        assert(hop.size() == 2);
                        assert(hop[0].device == owner && hop[0].stream == nullptr && hop[0].clock >= producers_end);
                        assert(hop[1].device == peer && hop[1].stream == nullptr && hop[1].clock == peer_clock);
                    } else {
                        // Event mode: the producer's event, recorded on the
                        // owner's legacy stream after the producers; the peer's
                        // legacy stream waits it. No kernel.
                        assert(hop.empty());
                        assert(records.size() == 1 && records[0].device == owner && records[0].stream == nullptr);
                        assert(records[0].clock >= producers_end);
                        assert(waits.size() == 1 && waits[0].device == peer && waits[0].stream == nullptr);
                        assert(clocks[peer] >= producers_end);
                    }
                    // Nothing to join: the join issues nothing.
                    records.clear(); waits.clear();
                    assert(ds_hop_join_side(owner) == 0 && records.empty() && waits.empty());
                } else {
                    // Fallback: the x push on the side stream, forked after the
                    // producers on the owner's legacy stream; then the poller.
                    assert(!hop.empty() && hop[0].device == owner && hop[0].stream == side);
                    assert(hop[0].clock >= producers_end);
                    assert(clocks[owner] == producers_end);  // the owner's legacy stream is not held
                    if (flag_mode) {
                        assert(hop.size() == 2 && hop[1].device == peer && hop[1].stream == nullptr);
                        assert(hop[1].clock == peer_clock);
                    } else {
                        assert(hop.size() == 1 && clocks[peer] > hop[0].clock);
                    }
                    records.clear(); waits.clear();
                    assert(ds_hop_join_side(owner) == 0);
                    assert(waits.size() == 1 && waits[0].device == owner && waits[0].stream == nullptr);
                    assert(clocks[owner] > hop[0].clock);
                }
            }
        }
        // Refusals issue nothing: rows above the landing, a pushed x without a
        // source, no link.
        launches_seen.clear(); records.clear(); waits.clear();
        const unsigned long long seq_before = ds_hop_test_seq(peer, 0);
        float *routes = nullptr, *px = nullptr, *out = nullptr;
        std::vector<float> wide(49 * 5120);
        assert(ds_moe_peer_prepare(link, 2, nullptr, wide.size(), rows, &needed) == 0);
        assert(ds_moe_peer_stage_direct(link, count, wide.data(), wide.size(), rows, 1, &routes, &px, &out) ==
               cudaErrorInvalidValue);
        assert(ds_moe_peer_stage_direct(link, count, nullptr, nx, rows, 0, &routes, &px, &out) == cudaErrorInvalidValue);
        assert(ds_moe_peer_stage_direct(nullptr, count, x.data(), nx, rows, 1, &routes, &px, &out) ==
               cudaErrorInvalidValue);
        assert(launches_seen.empty() && records.empty() && waits.empty() && device == owner);
        assert(ds_hop_test_seq(peer, 0) == seq_before && ds_hop_test_pending(peer, 0) == 0);
        unsigned long long counters[5] = {};
        assert(ds_hop_counters(counters) == 0 && counters[0] == 0 && counters[1] == 0);
        // A null remote pointer: the producers store nothing remotely and the
        // push path is the stage-1 one (`ds_moe_peer_stage_fused`, unchanged).
        launches_seen.clear();
        assert(ds_moe_route_topk_to(logits.data(), bias.data(), int(rows_tokens), 384, 6, packed.data(), nullptr) == 0);
        assert(launches_seen.size() == 1 && launches_seen[0].device == owner && launches_seen[0].stream == nullptr);
        copy_log = nullptr;
        launch_log = record_log = wait_log = nullptr;
        ds_moe_peer_free(link);
        device = owner;
        ds_hop_shutdown();
    }
}

// R4-9 stage 2 (`WW_HOP_FUSION=staging,collect`): the fused collect issues
// its producer (push, or signal in direct mode) on the PEER's legacy stream at
// the call position (after the peer's fetch join and late pass, i.e. where the
// event path records `done`), then the owner's poller and the scatter from the
// landing on the owner's legacy stream: no copy, no `done` record/wait (flag
// mode), no pooled destination. Refusals issue nothing. The event-path
// collect with fusion booted is unchanged (`done` pair, one copy, scatter).
static void hop_collect_ordering() {
    using namespace mock;
    constexpr int owner = 0, peer = 1;
    const size_t count = 72, nx = 6 * 5120, rows = 36;
    const int remote = 20;
    std::vector<float> packed(count), x(nx), weighted(rows * 5120), compact(rows * 5120), slot(64);
    std::vector<int> ids(remote);
    for (int i = 0; i < remote; ++i) ids[i] = (i * 7) % int(rows);
    const unsigned long long caps[4] = {256 + 48 * 5120 * 4, 0, 0, 48ull * 6 * 5120 * 4};
    std::vector<CopyIssue> launches_seen, records, waits, copies;
    for (int flag_mode : {1, 0}) {
        for (int direct : {0, 1}) {
            device = owner;
            assert(ds_hop_init(owner, peer, caps, 1000000000ull, flag_mode, 0, /*canary*/ 0) == 0);
            auto *landing = static_cast<float *>(ds_hop_landing(owner, 3));
            assert(landing && landing != ds_hop_landing(peer, 3));
            PeerEvents *link = nullptr;
            assert(ds_moe_peer_open(&link, owner, peer) == 0);
            size_t needed = 0;
            assert(ds_moe_peer_prepare(link, 2, nullptr, nx, rows, &needed) == 0);
            for (auto [owner_clock, peer_clock] : {std::pair{40, 25}, std::pair{50, 400}}) {
                clocks[owner] = owner_clock;
                clocks[peer] = peer_clock;
                // The fused staging of this layer (its poller is consumed here).
                float *routes = nullptr, *px = nullptr, *out = nullptr;
                assert(ds_moe_peer_stage_fused(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) == 0);
                assert(ds_hop_join_side(owner) == 0);
                // The peer's fetch-stream copy, its join and its late pass.
                launch_log = &launches_seen; record_log = &records; wait_log = &waits; copy_log = &copies;
                launches_seen.clear(); records.clear(); waits.clear(); copies.clear();
                device = peer;
                int joined = 0;
                assert(ds_fetch_copy_h2d(slot.data(), slot.data(), slot.size() * 4) == 0);
                assert(ds_fetch_join(peer, &joined) == 0 && joined == 1);
                assert(ds_hop_debug_spin(peer, 1) == 0);  // the late pass
                assert(device == peer);
                const int late_end = clocks[peer];
                const size_t late_waits = waits.size();
                device = owner;
                launches_seen.clear(); records.clear();
                const int transfers_before = transfers;
                const int owner_at = clocks[owner];
                const unsigned long long seq_before = ds_hop_test_seq(owner, 3);
                const float *peer_output = direct ? landing : out;
                assert(ds_moe_peer_collect_fused(link, peer_output, ids.data(), remote, weighted.data(), direct) == 0);
                assert(device == owner && transfers == transfers_before && copies.empty());  // no copy
                assert(ds_hop_test_seq(owner, 3) == seq_before + 1 && ds_hop_test_pending(owner, 3) == 0);
                // The producer: peer device, legacy stream, after the late pass
                // (and after the fetch join, earlier on the same stream).
                if (!flag_mode && direct) {
                    // Event mode, direct: the expert passes were the producers;
                    // the signal is only the event, recorded on the peer's
                    // legacy stream after the late pass and waited by the owner.
                    assert(records.size() == 1 && records[0].device == peer && !records[0].stream);
                    assert(records[0].clock >= late_end);
                    assert(waits.size() == late_waits + 1 && waits.back().device == owner && !waits.back().stream);
                    assert(launches_seen.size() == 1 && launches_seen[0].device == owner);
                    assert(launches_seen[0].clock >= records[0].clock);
                    launch_log = nullptr; record_log = nullptr; wait_log = nullptr; copy_log = nullptr;
                    continue;
                }
                assert(!launches_seen.empty() && launches_seen[0].device == peer && launches_seen[0].stream == nullptr);
                assert(launches_seen[0].clock >= late_end);
                if (flag_mode) {
                    // No event at all: neither `done` nor anything else.
                    assert(records.empty() && waits.size() == late_waits);
                    // Then the poller and the scatter, owner legacy stream, in order.
                    assert(launches_seen.size() == 3);
                    assert(launches_seen[1].device == owner && launches_seen[1].stream == nullptr);
                    assert(launches_seen[1].clock == owner_at);  // not bound to the peer by any event
                    assert(launches_seen[2].device == owner && launches_seen[2].stream == nullptr);
                    assert(launches_seen[2].clock > launches_seen[1].clock);
                } else {
                    // Event mode: the producer's event, waited by the owner; no poller.
                    assert(records.size() == 1 && records[0].device == peer && records[0].stream == nullptr);
                    assert(records[0].clock > launches_seen[0].clock);
                    assert(waits.size() == late_waits + 1 && waits.back().device == owner && !waits.back().stream);
                    assert(launches_seen.size() == 2 && launches_seen[1].device == owner);
                    assert(launches_seen[1].clock >= records[0].clock);  // scatter after the producer
                }
                launch_log = nullptr; record_log = nullptr; wait_log = nullptr; copy_log = nullptr;
            }
            // Refusals issue nothing: rows above the landing, the wrong direct
            // pointer, no rows.
            launch_log = &launches_seen; record_log = &records; wait_log = &waits;
            launches_seen.clear(); records.clear(); waits.clear();
            float *out = nullptr, *routes = nullptr, *px = nullptr;
            assert(ds_moe_peer_stage_fused(link, packed.data(), count, x.data(), nx, rows, &routes, &px, &out) == 0);
            assert(ds_hop_join_side(owner) == 0);
            launches_seen.clear(); records.clear(); waits.clear();
            const unsigned long long seq_before = ds_hop_test_seq(owner, 3);
            std::vector<int> wide(48 * 6 + 1, 0);
            assert(ds_moe_peer_collect_fused(link, direct ? landing : out, wide.data(), int(wide.size()), weighted.data(), direct) ==
                   cudaErrorInvalidValue);
            assert(ds_moe_peer_collect_fused(link, direct ? out : landing, ids.data(), remote, weighted.data(), 1) ==
                   (direct ? cudaErrorInvalidValue : 0));
            if (!direct) {
                // `landing` passed as the direct pointer is accepted: one hop.
                assert(ds_hop_test_seq(owner, 3) == seq_before + 1);
                launches_seen.clear(); records.clear(); waits.clear();
            }
            assert(ds_moe_peer_collect_fused(link, out, ids.data(), 0, weighted.data(), 0) == cudaErrorInvalidValue);
            assert(launches_seen.empty() && records.empty() && waits.empty() && device == owner);
            // The event-path collect with fusion booted: the legacy `done` pair,
            // one copy on the owner's legacy stream, the scatter; no hop kernel.
            launches_seen.clear(); records.clear(); waits.clear();
            copy_log = &copies;
            copies.clear();
            clocks[owner] = 70;
            clocks[peer] = 90;
            assert(ds_moe_peer_end(link) == 0);
            assert(ds_moe_peer_collect(link, out, compact.data(), ids.data(), remote, weighted.data()) == 0);
            assert(records.size() == 1 && records[0].device == peer);
            assert(waits.size() == 1 && waits[0].device == owner && !waits[0].stream);
            assert(copies.size() == 1 && copies[0].device == owner && copies[0].stream == nullptr && copies[0].clock >= 90);
            assert(launches_seen.size() == 1 && launches_seen[0].device == owner);
            unsigned long long counters[5] = {};
            assert(ds_hop_counters(counters) == 0 && counters[0] == 0 && counters[1] == 0);
            copy_log = nullptr;
            launch_log = record_log = wait_log = nullptr;
            ds_moe_peer_free(link);
            device = owner;
            ds_hop_shutdown();
        }
    }
}


// WW_UPLOAD_STREAM (docs/notes/upload-stream-2026-12-07.md): an attention upload
// is one H2D on the device's copy stream `up`, issued after `up` waited the
// slot's `consumed` event; `copied` is recorded on `up` after the copy and
// the legacy stream waits it before the consumer; nothing is copied on the
// legacy stream. A release records `consumed` on the legacy stream; reusing
// the slot a ring later makes the copy wait for it. A busy host slot is a
// counted ring stall (the host waits its copy). Oversize uploads, captures
// and an unbooted device fall back. The route read (`attn,route`) records
// `topk_done` on the legacy stream, `up` waits it, the D2H and `ready` go to
// `up`; a later legacy read of the same buffer first waits that `ready`.
static void upload_stream_ordering() {
    using namespace mock;
    constexpr int dev = 1;
    device = 0; // the caller's current device, restored by every call
    float words[64] = {};
    void *dst = nullptr;
    int slot = 7;
    unsigned long long c[5], c0[5];
    ds_upload_counters(c0);
    // Not booted: fallback, no copy.
    assert(!ds_upload_ready(dev));
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == -1 && !dst);
    assert(ds_upload_init(dev) == 0 && ds_upload_ready(dev) && device == 0);
    assert(ds_upload_init(dev) == 0); // idempotent
    auto up = static_cast<cudaStream_t>(ds_upload_test_stream(dev));
    assert(up);
    const int slots = ds_upload_slots();
    std::vector<CopyIssue> waits, records;
    std::vector<MemcpyIssue> copies;
    wait_log = &waits;
    record_log = &records;
    memcpy_log = &copies;
    clocks[dev] = 30; // the legacy stream so far (the producers of the upload's inputs)
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == 0 && dst && device == 0);
    auto copied0 = static_cast<cudaEvent_t>(ds_upload_test_event(dev, 0, 0));
    auto consumed0 = static_cast<cudaEvent_t>(ds_upload_test_event(dev, 0, 1));
    assert(copies.size() == 1 && copies[0].device == dev && copies[0].stream == up &&
           copies[0].kind == cudaMemcpyHostToDevice);
    // up waits consumed[0] before the copy; the legacy stream waits after it.
    assert(waits.size() == 2 && waits[0].stream == up && waits[1].stream == nullptr && waits[1].device == dev);
    assert(records.size() == 1 && records[0].stream == up && ready[copied0] > copies[0].clock);
    assert(clocks[dev] >= ready[copied0]); // the consumer is ordered after the copy
    // Release after the consumer launch: consumed on the legacy stream.
    clocks[dev] = 100;
    assert(ds_upload_release(dev, slot) == 0 && ready[consumed0] == 100 && device == 0);
    // Through the ring once; slot 0's next copy waits its consumer (clock 100).
    for (int i = 1; i < slots; ++i) {
        assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == i);
        assert(ds_upload_release(dev, slot) == 0);
    }
    copies.clear();
    waits.clear();
    ready[up] = 0;
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == 0);
    assert(copies.size() == 1 && copies[0].stream == up && copies[0].clock >= 100);
    assert(ds_upload_release(dev, slot) == 0);
    // Ring stall: the host slot's previous copy is still running.
    ds_upload_counters(c);
    const int drained = event_drains;
    pending_event_on = dev;
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == 1);
    pending_event_on = -1;
    unsigned long long after[5];
    ds_upload_counters(after);
    assert(after[2] == c[2] + 1 && event_drains == drained + 1);
    assert(ds_upload_release(dev, slot) == 0);
    // Fallbacks: oversize, empty, a capture (or side) stream installed. No copy.
    copies.clear();
    ds_upload_counters(c);
    static unsigned char big[64 << 10];
    assert(ds_upload_stage(dev, big, ds_upload_slot_bytes() + 4, &dst, &slot) == 0 && slot == -1);
    assert(ds_upload_stage(dev, words, 0, &dst, &slot) == 0 && slot == -1);
    auto capture = reinterpret_cast<cudaStream_t>(uintptr_t(0x1234));
    ds_capture_streams[dev] = capture;
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == -1);
    ds_capture_streams[dev] = nullptr;
    ds_upload_counters(after);
    assert(copies.empty() && after[3] == c[3] + 3);
    // A full slot still fits.
    assert(ds_upload_stage(dev, big, ds_upload_slot_bytes(), &dst, &slot) == 0 && slot >= 0);
    assert(ds_upload_release(dev, slot) == 0);
    // Negative-control switch: no legacy wait.
    waits.clear();
    ds_upload_test_skip_wait(1);
    assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot >= 0);
    ds_upload_test_skip_wait(0);
    assert(waits.size() == 1 && waits[0].stream == up);
    assert(ds_upload_release(dev, slot) == 0);
    // Every attention upload so far went to `up`; none to the legacy stream.
    for (auto &m : copies) assert(m.stream == up);
    ds_upload_counters(c);
    assert(c[0] - c0[0] == unsigned(slots) + 4 && (c[0] - c0[0]) - (c[1] - c0[1]) == 1); // one skipped wait
    // A slot whose `Slot` is still held a ring later is not reused: its
    // `consumed` record does not exist yet (the copy would wait only the
    // previous generation's). The stage falls back (counted, no copy) until
    // the release; then the slot is taken again.
    {
        int held_slot = -1;
        assert(ds_upload_stage(dev, words, sizeof words, &dst, &held_slot) == 0 && held_slot >= 0);
        for (int i = 1; i < slots; ++i) {
            assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot >= 0 && slot != held_slot);
            assert(ds_upload_release(dev, slot) == 0);
        }
        assert(ds_upload_test_next(dev) == held_slot);
        copies.clear();
        unsigned long long g0[5], g1[5];
        ds_upload_counters(g0);
        assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == -1 && !dst);
        assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == -1);
        ds_upload_counters(g1);
        assert(copies.empty() && g1[3] == g0[3] + 2 && g1[0] == g0[0]);
        assert(ds_upload_release(dev, held_slot) == 0);
        assert(ds_upload_stage(dev, words, sizeof words, &dst, &slot) == 0 && slot == held_slot);
        assert(copies.size() == 1 && copies[0].stream == up);
        assert(ds_upload_release(dev, slot) == 0);
    }

    // Route read-back (attn,route), issued on the device that owns the events.
    device = dev;
    float *host = nullptr;
    size_t capacity = 0;
    cudaEvent_t ready_ev = nullptr;
    int on_up = 0;
    float logits[12] = {};
    copies.clear();
    waits.clear();
    records.clear();
    clocks[dev] = 200; // route_topk enqueued
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, logits, 12, &on_up, 1) == 0 && on_up == 1 && host);
    auto topk_done = static_cast<cudaEvent_t>(ds_upload_test_topk_done(dev));
    assert(records.size() == 2 && records[0].stream == nullptr && records[0].clock == 200 && ready[topk_done] == 200);
    assert(waits.size() == 1 && waits[0].stream == up);
    assert(copies.size() == 1 && copies[0].stream == up && copies[0].kind == cudaMemcpyDeviceToHost &&
           copies[0].clock >= 200);
    assert(records[1].stream == up && ready[ready_ev] > copies[0].clock);
    assert(clocks[dev] == 200); // the legacy stream is not held by the read
    // A legacy read of the same buffer next (prompt chunk): waits the up read first.
    copies.clear();
    waits.clear();
    const int up_read_done = ready[ready_ev];
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, logits, 12, &on_up, 0) == 0 && on_up == 0);
    assert(waits.size() == 1 && waits[0].stream == nullptr && copies.size() == 1 && copies[0].stream == nullptr);
    assert(copies[0].clock >= up_read_done);
    // Legacy after legacy: no extra wait.
    waits.clear();
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, logits, 12, &on_up, 0) == 0 && waits.empty());
    // A capture stream installed: the decode read stays where today's read is.
    copies.clear();
    ds_capture_streams[dev] = capture;
    ready[capture] = 0;
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, logits, 12, &on_up, 1) == 0 && on_up == 0);
    assert(copies.size() == 1 && copies[0].stream == capture);
    ds_capture_streams[dev] = nullptr;
    // Growth after an up read drains `ready` before freeing the old buffer.
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, logits, 12, &on_up, 1) == 0 && on_up == 1);
    const int drains_before = event_drains;
    static float wide[64] = {};
    assert(ds_moe_router_start_up(&host, &capacity, &ready_ev, wide, 64, &on_up, 1) == 0 && capacity == 64);
    assert(event_drains == drains_before + 1);
    device = 0;
    wait_log = nullptr;
    record_log = nullptr;
    memcpy_log = nullptr;
    assert(ds_upload_drain(dev) == 0);
    ds_upload_shutdown();
    assert(!ds_upload_ready(dev));
}

// WW_SPLIT_ARGMAX: the peer reduces its half on its legacy stream after the
// owner's `start` (so the persistent candidate buffers are not rewritten
// under the previous call's copy or merge); the only P2P copy is the
// candidates', issued by the owner on its own non-blocking stream after the
// peer's kernel; the owner merges after the copy. No legacy-stream copy, no
// host sync. The greedy fallback gather copies on the peer's legacy stream
// (the stream that owns the source) after `start`, and the owner's
// interleave follows it. A failed record drains both devices.
static void split_argmax_ordering() {
    using namespace mock;
    constexpr int owner = 1, peer = 0;
    SplitSelect *s = nullptr;
    device = owner;
    assert(ds4_split_new(owner, peer, 16, 64640, &s) == 0 && s && device == owner);
    std::vector<CopyIssue> copies, kernels, records, waits;
    copy_log = &copies; launch_log = &kernels; record_log = &records; wait_log = &waits;
    float home[4] = {}, half[4] = {}, ids[4] = {}, landing[4] = {}, out[4] = {};
    clocks[peer] = 100;
    for (float temperature : {0.f, 0.7f}) {
        clocks[owner] += 500; // the owner's head half and earlier work
        copies.clear(); kernels.clear(); records.clear(); waits.clear();
        const int owner_at = clocks[owner];
        assert(ds4_split_select(s, home, half, ids, 9, temperature, 7, 0) == 0 && device == owner);
        assert(copies.size() == 1 && copies[0].device == owner && copies[0].stream != nullptr);
        const cudaStream_t copy = copies[0].stream;
        assert(kernels.size() == 3);
        // Peer score: peer legacy stream, after the owner's `start`.
        assert(kernels[0].device == peer && kernels[0].stream == nullptr && kernels[0].clock >= owner_at);
        // The candidates' copy follows the peer's kernel.
        assert(copies[0].clock > kernels[0].clock);
        // Owner score and merge on the owner's legacy stream; the merge after the copy.
        assert(kernels[1].device == owner && kernels[1].stream == nullptr);
        assert(kernels[2].device == owner && kernels[2].stream == nullptr && kernels[2].clock > copies[0].clock);
        // The copy stream is never the legacy stream and nothing else copies.
        for (auto &k : kernels) assert(k.stream != copy);
        assert(records.size() == 3 && waits.size() == 3);
    }
    // Batched: six sessions (greedy and sampled mixed, 1-4 rows each, any
    // source rows) are ONE selection: one peer kernel on the peer's legacy
    // stream after `start`, exactly one P2P copy on the owner's copy stream
    // after it, one owner kernel and one merge on the owner's legacy stream,
    // the merge after the copy; 3 records and 3 waits, as one session.
    {
        const int src[6] = {9, 0, 3, 12, 6, 14};
        const int rows[6] = {2, 3, 1, 2, 3, 4};
        const float temps[6] = {0.f, 0.7f, 0.f, 1.5f, 1.f, 0.f};
        const unsigned long long seeds[6] = {1, 2, 3, 4, 5, 6};
        for (int sessions : {1, 3, 6}) {
            clocks[owner] += 500;
            copies.clear(); kernels.clear(); records.clear(); waits.clear();
            const int owner_at = clocks[owner];
            assert(ds4_split_select_batch(s, home, half, sessions, src, rows, temps, seeds, ids, 0) == 0 && device == owner);
            assert(copies.size() == 1 && copies[0].device == owner && copies[0].stream != nullptr);
            assert(kernels.size() == 3);
            assert(kernels[0].device == peer && kernels[0].stream == nullptr && kernels[0].clock >= owner_at);
            assert(copies[0].clock > kernels[0].clock);
            assert(kernels[1].device == owner && kernels[1].stream == nullptr);
            assert(kernels[2].device == owner && kernels[2].stream == nullptr && kernels[2].clock > copies[0].clock);
            for (auto &k : kernels) assert(k.stream != copies[0].stream);
            assert(records.size() == 3 && waits.size() == 3);
        }
        // Refused before anything is issued: rows past the persistent
        // capacity (16 here) summed over sessions, an empty or oversized
        // session table, a session without rows or a negative source row.
        const int big[2] = {9, 8}, zero[2] = {2, 0}, neg[1] = {-1};
        copies.clear(); kernels.clear(); records.clear(); waits.clear();
        assert(ds4_split_select_batch(s, home, half, 2, src, big, temps, seeds, ids, 0) == cudaErrorInvalidValue);
        assert(ds4_split_select_batch(s, home, half, 0, src, rows, temps, seeds, ids, 0) == cudaErrorInvalidValue);
        assert(ds4_split_select_batch(s, home, half, 65, src, rows, temps, seeds, ids, 0) == cudaErrorInvalidValue);
        assert(ds4_split_select_batch(s, home, half, 2, src, zero, temps, seeds, ids, 0) == cudaErrorInvalidValue);
        assert(ds4_split_select_batch(s, home, half, 1, neg, rows, temps, seeds, ids, 0) == cudaErrorInvalidValue);
        assert(copies.empty() && kernels.empty() && records.empty() && waits.empty());
    }
    // Rows above the persistent capacity are refused before anything is issued.
    copies.clear(); kernels.clear();
    assert(ds4_split_select(s, home, half, ids, 17, 0.f, 0, 0) == cudaErrorInvalidValue);
    assert(copies.empty() && kernels.empty());
    // Fallback gather.
    clocks[owner] += 500;
    copies.clear(); kernels.clear();
    const int owner_at = clocks[owner];
    assert(ds4_split_gather(s, home, half, landing, out, 9) == 0 && device == owner);
    assert(copies.size() == 1 && copies[0].device == peer && copies[0].stream == nullptr && copies[0].clock >= owner_at);
    assert(kernels.size() == 1 && kernels[0].device == owner && kernels[0].stream == nullptr &&
           kernels[0].clock > copies[0].clock);
    // A failed record on the peer drains both GPUs and reports the error.
    const int before = drains;
    fail_event_record_on = peer;
    assert(ds4_split_select(s, home, half, ids, 9, 0.f, 0, 0) != 0);
    fail_event_record_on = -1;
    assert(drains == before + 2 && event_record_injected);
    copy_log = nullptr; launch_log = nullptr; record_log = nullptr; wait_log = nullptr;
    device = owner;
    ds4_split_free(s);
    assert(device == owner);
}

// `WW_EXPERT_GRID_FIT` launch shape: the resident pass launches rotate_input,
// project (gate+up), prepare_down, project (down), rotate_output. Only the two
// `project` grids take grid.y = the job count the host derived from the routes
// (per expert ceil(routes / 16)); the row kernels keep the padded row bound
// (rotate_input strides its paired output by gridDim.y), and the default entry
// point keeps today's padded bound. Out-of-range grids are rejected before
// any launch.
static void expert_grid_fit() {
    using namespace mock;
    device = 0;
    clocks[0] = 100; // the launch hook asserts clock >= 17
    // Canned routes (a 36-row bound): expert 5 on six tokens, 9 on two, 17
    // alone and 20 routes on expert 40 (more than 16 rows: 2 jobs) ->
    // needed = 1 + 1 + 1 + 2 = 5 of the 36-job bound.
    std::vector<int> routes = {5, 5, 5, 5, 5, 5, 9, 9, 17};
    routes.insert(routes.end(), 20, 40);
    std::unordered_map<int, int> per_expert;
    for (int e : routes) ++per_expert[e];
    int needed = 0;
    for (auto &kv : per_expert) needed += (kv.second + 15) / 16;
    assert(needed == 5);
    const int bound = 36, rows = 36;
    std::vector<Job> jobs(bound);
    std::vector<RoutedRow> routed(rows);
    std::vector<float> x(1), w(1);
    void *scratch = nullptr;
    size_t bytes = 0;
    std::vector<dim3> grids;
    grid_log = &grids;
    auto check = [&](int want_jobs) {
        assert(grids.size() == 5);
        assert(grids[0].x == 10 && grids[0].y == unsigned(rows) && grids[0].z == 2); // rotate_input
        assert(grids[1].x == 2304 / 64 && grids[1].y == unsigned(want_jobs) && grids[1].z == 16); // gate+up
        assert(grids[2].x == 5 && grids[2].y == unsigned(rows)); // prepare_down
        assert(grids[3].x == 5120 / 64 && grids[3].y == unsigned(want_jobs) && grids[3].z == 8); // down
        assert(grids[4].x == 10 && grids[4].y == unsigned(rows)); // rotate_output
        grids.clear();
    };
    for (int fused : {1, 2}) {
        assert(ds_moe_run_resident(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(), w.data(), 0, 8,
                                   fused) == 0);
        check(bound);
        assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(), w.data(),
                                        0, 8, fused, needed) == 0);
        check(needed);
        assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(), w.data(),
                                        0, 8, fused, bound) == 0);
        check(bound);
    }
    for (int bad : {0, -1, bound + 1}) {
        int before = launches;
        assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(), w.data(),
                                        0, 8, 2, bad) == cudaErrorInvalidValue);
        assert(launches == before && grids.empty());
    }
    grid_log = nullptr;
    assert(__wrap_cudaFree(scratch) == cudaSuccess);
    std::printf("expert grid fit: project grid.y %d of bound %d, row kernels %d\n", needed, bound, rows);
}

// `WW_EXPERT_EPILOGUE_FUSE` / `WW_DRAFT_EXPERT_GROUP` launch sequence. A
// resident target pass is rotate_input + 5 kernels standalone and
// rotate_input + the two fused projections with the flag (same grids for the
// projections, no row kernels); a grid above the counters' 1024 jobs falls
// back to the standalone sequence. A drafter (MCG) group through
// ds_moe_run_dev is write_descriptors + 5 standalone and the staged rotation
// (descriptor write folded in, the row grid of rotate_input) + the two fused
// projections with its flag. Each flag governs only its family. The gathered
// finish is one launch over the finish grid.
static void expert_epilogue() {
    using namespace mock;
    device = 0;
    clocks[0] = 100;
    const int bound = 36, rows = 36, needed = 5;
    std::vector<Job> jobs(1100);
    std::vector<RoutedRow> routed(1100);
    std::vector<float> x(1), w(1);
    void *scratch = nullptr;
    size_t bytes = 0;
    std::vector<dim3> grids;
    grid_log = &grids;
    unsigned long long before[4], after[4];
    auto standalone = [&](int want_jobs, int want_rows) {
        assert(grids.size() == 5);
        assert(grids[0].x == 10 && grids[0].y == unsigned(want_rows) && grids[0].z == 2);
        assert(grids[1].x == 36 && grids[1].y == unsigned(want_jobs) && grids[1].z == 16);
        assert(grids[2].x == 5 && grids[2].y == unsigned(want_rows));
        assert(grids[3].x == 80 && grids[3].y == unsigned(want_jobs) && grids[3].z == 8);
        assert(grids[4].x == 10 && grids[4].y == unsigned(want_rows));
        grids.clear();
    };
    auto fused = [&](int want_jobs, int want_rows, int splits) {
        assert(grids.size() == 3);
        assert(grids[0].x == 10 && grids[0].y == unsigned(want_rows) && grids[0].z == 2);
        assert(grids[1].x == 36 && grids[1].y == unsigned(want_jobs) && grids[1].z == unsigned(2 * splits));
        assert(grids[2].x == 80 && grids[2].y == unsigned(want_jobs) && grids[2].z == unsigned(splits));
        grids.clear();
    };
    for (int draft : {0, 1}) {
        ds_draft_expert_group_force(draft);
        ds_expert_epilogue_force(0);
        assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(), w.data(),
                                        0, 8, 2, needed) == 0);
        standalone(needed, rows);
        ds_expert_epilogue_force(1);
        ds_expert_pass_counts(before);
        for (int pass = 0; pass < 2; ++pass) {  // the counters are allocated once
            assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), bound, routed.data(), rows, x.data(),
                                            w.data(), 0, 8, 2, needed) == 0);
            fused(needed, rows, 8);
        }
        assert(ds_moe_run_resident_grid(&scratch, &bytes, jobs.data(), 1100, routed.data(), 1100, x.data(), w.data(), 0,
                                        8, 2, 1025) == 0);
        standalone(1025, 1100);
        ds_expert_pass_counts(after);
        assert(after[0] - before[0] == 2 && after[3] - before[3] == 1);
    }
    // Drafter groups (host descriptors, inline): 27 rows, 9 jobs.
    std::vector<Job> djobs(9);
    for (int i = 0; i < 9; ++i) djobs[i] = {nullptr, 3 * i, 3};
    std::vector<RoutedRow> drows(27);
    for (int i = 0; i < 27; ++i) drows[i] = {nullptr, i / 3, i, 1.f};
    for (int epi : {0, 1}) {
        ds_expert_epilogue_force(epi);
        ds_draft_expert_group_force(0);
        assert(ds_moe_run_dev(&scratch, &bytes, djobs.data(), 9, drows.data(), 27, x.data(), w.data(), 1, 8, 1, 2, 0,
                              0) == 0);
        assert(grids.size() == 6 && grids[0].x == 1 && grids[0].y == 1);  // write_descriptors
        grids.erase(grids.begin());
        standalone(9, 27);
        ds_draft_expert_group_force(1);
        assert(ds_moe_run_dev(&scratch, &bytes, djobs.data(), 9, drows.data(), 27, x.data(), w.data(), 1, 2, 1, 2, 0,
                              0) == 0);
        fused(9, 27, 2);  // rotate_input_staged has rotate_input's grid
    }
    ds_expert_epilogue_force(-1);
    ds_draft_expert_group_force(-1);
    // Gathered finish: one kernel over tokens * H.
    std::vector<int> src = {-1, 0, -1, 1, -1, -1, 2, -1, -1, -1, -1, -1};
    std::vector<float> out(1);
    assert(ds_moe_finish_gather(w.data(), x.data(), src.data(), 12, out.data(), 2 * 5120, 6) == 0);
    assert(grids.size() == 1 && grids[0].x == (2 * 5120 + 255) / 256);
    grids.clear();
    assert(ds_moe_finish_gather(w.data(), x.data(), src.data(), 12, out.data(), 3 * 5120, 6) == cudaErrorInvalidValue);
    src[1] = 32768;
    assert(ds_moe_finish_gather(w.data(), x.data(), src.data(), 12, out.data(), 2 * 5120, 6) == cudaErrorInvalidValue);
    assert(grids.empty());
    grid_log = nullptr;
    assert(__wrap_cudaFree(scratch) == cudaSuccess);
    std::printf("expert epilogue: pass 5 -> 3 launches, drafter group 6 -> 3, gathered finish 2 -> 1\n");
}

// WW_PROMPT_LANES=2 (docs/notes/prompt-lanes-2026-12-08.md, native/lanes.cu): the
// lane stream protocol. Each lane has one blocking, registered stream per
// device; entering a lane installs them as this thread's streams on both
// devices; two lanes' launches interleave with no cross-lane wait; the only
// cross-lane orderings are the publish fence (a shared fill) and the fenced
// slot free; lane-private objects used by the other lane are refused
// (negative controls); join and drain cover both lanes.
extern "C" int ds_prompt_lanes_prepare(const int *, int);
extern "C" int ds_prompt_lane_enter(int);
extern "C" void ds_prompt_lane_exit();
extern "C" int ds_prompt_lane_current();
extern "C" int ds_prompt_lanes_join();
extern "C" int ds_prompt_lanes_drain();
extern "C" int ds_prompt_lanes_publish(int);
extern "C" void ds_prompt_lanes_counters(unsigned long long *);
extern "C" void *ds_prompt_lanes_test_stream(int, int);
extern "C" void *ds_prompt_lanes_test_legacy_or_lane();
extern "C" int ds_prompt_lanes_test_slot();
extern "C" int ds_f32_to_half(const float *, void *, size_t);
extern "C" void ds_moe_peer_tag(PeerEvents *, int);
extern "C" void ds_cold_stream_tag(ColdStream *, int);
extern "C" int ds_cold_ring_init(ColdStream *, int);
extern "C" int ds_cold_stage(ColdStream *, const void *const *, int, void **);
extern "C" void ds_slot_free(int, void *);
static void prompt_lanes_protocol() {
    using namespace mock;
    const int devices[2] = {0, 1};
    unsigned long long c0[8], c1[8];
    if (!ds_track_streams()) {
        // Lanes need stream tracking (every fence covers registered streams only).
        assert(ds_prompt_lanes_prepare(devices, 2) == cudaErrorNotSupported);
        assert(ds_prompt_lane_enter(0) == cudaErrorInvalidValue && ds_prompt_lane_current() == -1);
        assert(ds_capture_streams[0] == nullptr && ds_capture_streams[1] == nullptr);
        std::fprintf(stderr, "prompt lanes: refused without stream tracking ok\n");
        return;
    }
    std::vector<unsigned> flags;
    stream_flags_log = &flags;
    device = 0;
    assert(ds_prompt_lanes_prepare(devices, 2) == 0 && device == 0);
    stream_flags_log = nullptr;
    // Four streams (2 lanes x 2 devices), all blocking: a missed legacy-stream
    // call is then a barrier with both lanes, never a race.
    assert(flags.size() == 4);
    for (unsigned f : flags) assert(f == cudaStreamDefault);
    cudaStream_t lane[2][2];
    for (int l = 0; l < 2; ++l)
        for (int d = 0; d < 2; ++d) {
            lane[l][d] = static_cast<cudaStream_t>(ds_prompt_lanes_test_stream(l, d));
            assert(lane[l][d]);
            ready[lane[l][d]] = 20; // past the harness's launch floor
        }
    assert(lane[0][0] != lane[1][0] && lane[0][1] != lane[1][1] && lane[0][0] != lane[0][1]);
    assert(ds_prompt_lanes_prepare(devices, 2) == 0); // idempotent
    // Enter / exit: both devices' streams, the legacy-or-lane stream, the slot.
    assert(ds_prompt_lanes_test_legacy_or_lane() == nullptr && ds_prompt_lanes_test_slot() == 0);
    assert(ds_prompt_lane_enter(1) == 0 && ds_prompt_lane_current() == 1);
    assert(ds_capture_streams[0] == lane[1][0] && ds_capture_streams[1] == lane[1][1]);
    device = 1;
    assert(ds_prompt_lanes_test_legacy_or_lane() == lane[1][1] && ds_prompt_lanes_test_slot() == 1);
    ds_prompt_lanes_counters(c0);
    assert(ds_prompt_lane_enter(0) == cudaErrorInvalidValue); // nested: leave first
    ds_prompt_lanes_counters(c1);
    assert(c1[7] == c0[7] + 1 && ds_capture_streams[0] == lane[1][0]);
    ds_prompt_lane_exit();
    assert(ds_prompt_lane_current() == -1 && ds_capture_streams[0] == nullptr && ds_capture_streams[1] == nullptr);
    assert(ds_prompt_lanes_test_legacy_or_lane() == nullptr && ds_prompt_lanes_test_slot() == 0);
    ds_prompt_lane_exit(); // no-op outside
    // A decode-graph capture (or HC side) stream is never replaced.
    auto capture = reinterpret_cast<cudaStream_t>(uintptr_t(0x4321));
    ds_capture_streams[1] = capture;
    assert(ds_prompt_lane_enter(0) == cudaErrorInvalidValue && ds_capture_streams[1] == capture);
    assert(ds_capture_streams[0] == nullptr && ds_prompt_lane_current() == -1);
    ds_capture_streams[1] = nullptr;

    // Interleaved issue (A, B, A, B on both devices): every launch lands on
    // its lane's stream of its device; nothing waits across lanes.
    float src[8] = {}; uint16_t dst[8] = {};
    std::vector<CopyIssue> launches_seen, records, waits;
    launch_log = &launches_seen; record_log = &records; wait_log = &waits;
    for (int round = 0; round < 2; ++round)
        for (int l = 0; l < 2; ++l) {
            assert(ds_prompt_lane_enter(l) == 0);
            for (int d = 0; d < 2; ++d) {
                device = d;
                assert(ds_f32_to_half(src, dst, 8) == 0);
                assert(launching == lane[l][d]);
            }
            ds_prompt_lane_exit();
        }
    assert(launches_seen.size() == 8);
    for (size_t i = 0; i < launches_seen.size(); ++i) {
        const int l = int(i / 2) % 2, d = int(i % 2);
        assert(launches_seen[i].device == d && launches_seen[i].stream == lane[l][d]);
    }
    assert(waits.empty() && records.empty());
    // Outside the lanes the same call is back on the legacy stream.
    device = 0;
    clocks[0] = 20;
    assert(ds_f32_to_half(src, dst, 8) == 0 && launching == nullptr);
    launches_seen.clear();

    // The publish fence: a shared fill by lane A on device 1 makes lane B's
    // stream on device 1 (only) wait for it. The only cross-lane wait.
    for (int l = 0; l < 2; ++l)
        for (int d = 0; d < 2; ++d) ready[lane[l][d]] = 20;
    assert(ds_prompt_lane_enter(0) == 0);
    device = 1;
    ready[lane[0][1]] = 90; // lane A's upload queued up to 90
    ds_prompt_lanes_counters(c0);
    assert(ds_prompt_lanes_publish(1) == 0 && device == 1);
    ds_prompt_lanes_counters(c1);
    assert(c1[2] == c0[2] + 1);
    assert(records.size() == 1 && records[0].stream == lane[0][1] && records[0].clock == 90);
    assert(waits.size() == 1 && waits[0].stream == lane[1][1]);
    assert(ready[lane[1][1]] >= 90 && ready[lane[1][0]] == 20 && ready[lane[0][0]] == 20);
    assert(ds_prompt_lanes_publish(5) == cudaErrorInvalidDevice); // not a lane device
    ds_prompt_lane_exit();
    records.clear(); waits.clear();
    assert(ds_prompt_lanes_publish(1) == 0 && records.empty() && waits.empty()); // no-op outside

    // A slot freed inside a lane (expert eviction) is retired behind every
    // registered stream of every device: both lanes' streams on both GPUs.
    void *slot = std::malloc(64);
    pool_idle = nullptr;
    assert(ds_prompt_lane_enter(1) == 0);
    device = 0;
    ds_prompt_lanes_counters(c0);
    ds_slot_free(0, slot);
    ds_prompt_lanes_counters(c1);
    ds_prompt_lane_exit();
    assert(c1[6] == c0[6] + 1 && pool_idle == slot);
    for (int l = 0; l < 2; ++l)
        for (int d = 0; d < 2; ++d) {
            bool seen = false;
            for (auto &r : records) seen |= r.stream == lane[l][d] && r.device == d;
            assert(seen); // lane l's tail on device d joined the retirement
        }
    // Negative control: the same free outside a lane is the stream-ordered
    // free of the freeing stream only; lane B's stream is not consulted.
    pool_idle = nullptr; records.clear(); waits.clear();
    device = 0;
    ds_slot_free(0, slot);
    assert(pool_idle == slot);
    for (auto &r : records) assert(r.stream != lane[1][0] && r.stream != lane[1][1]);
    pool_idle = nullptr; std::free(slot);
    records.clear(); waits.clear();

    // Lane-private objects: a link or cold stream of one lane used by the
    // other lane is refused and counted (negative controls); untagged
    // objects (the peer index cache's link) and use outside the lanes are
    // never refused.
    device = 0;
    PeerEvents *link_a = nullptr, *link_b = nullptr, *shared = nullptr;
    assert(ds_moe_peer_begin(&link_a, 0, 1) == 0 && ds_moe_peer_begin(&link_b, 0, 1) == 0);
    assert(ds_moe_peer_begin(&shared, 0, 1) == 0);
    ds_moe_peer_tag(link_a, 0);
    ds_moe_peer_tag(link_b, 1);
    ds_prompt_lanes_counters(c0);
    assert(ds_prompt_lane_enter(1) == 0);
    assert(ds_moe_peer_begin(&link_b, 0, 1) == 0);
    assert(ds_moe_peer_begin(&shared, 0, 1) == 0);
    assert(ds_moe_peer_begin(&link_a, 0, 1) == cudaErrorIllegalState); // lane A's link in lane B
    ds_prompt_lane_exit();
    assert(ds_prompt_lane_enter(0) == 0);
    assert(ds_moe_peer_begin(&link_a, 0, 1) == 0);
    assert(ds_moe_peer_begin(&link_b, 0, 1) == cudaErrorIllegalState); // lane B's link in lane A
    ColdStream *cold = nullptr;
    device = 0;
    assert(ds_cold_stream_create(0, &cold) == 0 && ds_cold_ring_init(cold, 2) == 0);
    ds_cold_stream_tag(cold, 1);
    char pinned_expert[8] = {};
    const void *pinned[1] = {pinned_expert};
    void *slots_out[1] = {};
    assert(ds_cold_stage(cold, pinned, 1, slots_out) == cudaErrorIllegalState); // lane B's ring in lane A
    ds_prompt_lane_exit();
    ds_prompt_lanes_counters(c1);
    assert(c1[5] == c0[5] + 3);
    assert(ds_moe_peer_begin(&link_a, 0, 1) == 0 && ds_moe_peer_begin(&link_b, 0, 1) == 0); // outside: unchecked
    assert(ds_prompt_lane_enter(1) == 0);
    device = 0;
    assert(ds_cold_stage(cold, pinned, 1, slots_out) == 0 && slots_out[0]);
    ds_prompt_lane_exit();
    for (auto *l : {link_a, link_b, shared}) assert(ds_moe_peer_end(l) == 0);
    ds_moe_peer_free(link_a); ds_moe_peer_free(link_b); ds_moe_peer_free(shared);
    ds_cold_stream_destroy(cold);

    // Join (outside the lanes): each device's legacy stream waits for both
    // lanes' streams. Refused inside a lane.
    records.clear(); waits.clear();
    for (int l = 0; l < 2; ++l)
        for (int d = 0; d < 2; ++d) ready[lane[l][d]] = 100 + 10 * l + d;
    clocks[0] = clocks[1] = 0;
    device = 0;
    assert(ds_prompt_lanes_join() == 0 && device == 0);
    assert(records.size() == 4 && waits.size() == 4);
    for (auto &w : waits) assert(w.stream == nullptr);
    assert(clocks[0] >= 110 && clocks[1] >= 111);
    assert(ds_prompt_lane_enter(0) == 0 && ds_prompt_lanes_join() == cudaErrorInvalidValue);
    ds_prompt_lane_exit();
    // Drain: both lanes' streams on both devices.
    const int before = drains;
    assert(ds_prompt_lanes_drain() == 0 && drains == before + 4 && device == 0);
    launch_log = nullptr; record_log = nullptr; wait_log = nullptr;
    std::fprintf(stderr, "prompt lanes: stream protocol, publish fence, fenced slot free, lane tags, join, drain ok\n");
}

// ---- docs/notes/prompt-owner-rebalance-2026-12-08.md: stream/event protocols ----
struct Context;
extern "C" int __real_ds_project(Context *, const void *, const float *, float *, int, int, int, int, int, int, int,
                                 int, int);
extern "C" int __wrap_ds_project(Context *c, const void *w, const float *x, float *y, int rows, int cols, int batch,
                                 int groups, int mode, int round, int prefill, int tiles, int full_rows) {
    if (!mock::mock_project)
        return __real_ds_project(c, w, x, y, rows, cols, batch, groups, mode, round, prefill, tiles, full_rows);
    if (mock::launch_log) mock::launch_log->push_back({mock::device, nullptr, mock::clock(nullptr)});
    mock::clock(nullptr) += 80;
    return 0;
}
struct Link;
extern "C" int ds_tp_new(int, int, void **);
extern "C" void ds_tp_destroy(Link *);
extern "C" int ds_tp_project(Link *, Context *, Context *, const void *, const void *, const float *, float *, float *,
                             float *, float *, void *, void *, int, int, int, int, int, int, int);
extern "C" int ds_tp_project_sliced(Link *, Context *, Context *, const void *, const void *, const float *, float *,
                                    float *, float *, void *, void *, int, int, int, int, int, int, int, const int *,
                                    int);
extern "C" int ds_tp_land_slice(Link *, int, const float *, float *, int, int, int, int, int);
extern "C" int ds_engram_apply_b(int, void *, const float *, const float *, const float *, int);

// `WW_ENGRAM_RETURN_SLICED=1`: the peer packs and the owner copies the
// return slice by slice (slice k waits only for the peer's pack of slice k),
// on the owner's (registered) transfer stream; the owner's legacy stream is
// not held by the copies; landing slice k waits only for copy k, so the
// consumer of slice 0 runs before the last slice has landed. Negative
// control: the unsliced `ds_tp_project` consumer waits for the whole return.
static void engram_return_sliced() {
    using namespace mock;
    constexpr int home = 0, peer = 1, rows = 8, half = rows / 2, cols = 4, batch = 12, n = batch * half;
    device = home;
    clocks[home] = 100;
    clocks[peer] = 100;
    void *raw = nullptr;
    assert(ds_tp_new(home, peer, &raw) == 0 && device == home);
    auto *link = static_cast<Link *>(raw);
    std::vector<float> x(batch * cols), parts(2 * n), x_peer(batch * cols), out_peer(n), out(2 * n);
    std::vector<unsigned short> home_wire(batch * cols), peer_wire(std::max(batch * cols, n));
    std::vector<unsigned short> h(batch * 4 * 5120);
    std::vector<float> kv(size_t(batch) * 5 * 5120), q(4 * 5120), k(4 * 5120);
    const int bounds[] = {0, 3, 6, 9, 12};
    // Invalid slice plans are refused before anything is queued.
    const int bad1[] = {0, 3, 3, 12}, bad2[] = {0, 6, 11};
    assert(ds_tp_project_sliced(link, nullptr, nullptr, nullptr, nullptr, x.data(), parts.data(), x_peer.data(),
                                out_peer.data(), home_wire.data(), peer_wire.data(), rows, cols, batch, 4, 1, 1, 0,
                                bad1, 3) != 0);
    assert(ds_tp_project_sliced(link, nullptr, nullptr, nullptr, nullptr, x.data(), parts.data(), x_peer.data(),
                                out_peer.data(), home_wire.data(), peer_wire.data(), rows, cols, batch, 4, 1, 1, 0,
                                bad2, 2) != 0);
    assert(ds_tp_project_sliced(link, nullptr, nullptr, nullptr, nullptr, x.data(), parts.data(), x_peer.data(),
                                out_peer.data(), home_wire.data(), peer_wire.data(), rows, cols, batch, 4, 1, 1, 0,
                                bounds, 9) != 0);
    std::vector<CopyIssue> copies, launches;
    std::vector<PeerRange> ranges;
    copy_log = &copies;
    range_log = &ranges;
    launch_log = &launches;
    mock_project = true;
    device = home;
    assert(ds_tp_project_sliced(link, nullptr, nullptr, nullptr, nullptr, x.data(), parts.data(), x_peer.data(),
                                out_peer.data(), home_wire.data(), peer_wire.data(), rows, cols, batch, 4, 1, 1, 0,
                                bounds, 4) == 0);
    assert(device == home);
    // Copies: the input (peer's transfer stream), then four return slices.
    assert(copies.size() == 5 && ranges.size() == 5);
    assert(ranges[0].bytes == x.size() * 2 && ranges[0].dst_dev == peer);
    auto *landing = reinterpret_cast<char *>(parts.data() + n);
    auto *wire = reinterpret_cast<char *>(peer_wire.data());
    for (int s = 0; s < 4; ++s) {
        const auto &r = ranges[1 + s];
        const size_t a = size_t(bounds[s]) * half * 2, bytes = size_t(bounds[s + 1] - bounds[s]) * half * 2;
        assert(r.dst == landing + a && r.src == wire + a && r.bytes == bytes);
        assert(r.dst_dev == home && r.src_dev == peer);
        assert(copies[1 + s].device == home && copies[1 + s].stream && copies[1 + s].stream == copies[1].stream);
        if (s) assert(copies[1 + s].clock > copies[s].clock);
    }
    // Peer launches: unpack, projection, then one pack per slice.
    std::vector<CopyIssue> on_peer;
    for (auto &l : launches) if (l.device == peer) on_peer.push_back(l);
    assert(on_peer.size() == 2 + 4);
    for (int s = 0; s < 4; ++s) assert(copies[1 + s].clock >= on_peer[2 + s].clock + 80);  // after its pack
    assert(copies[1].clock < on_peer[5].clock + 80);   // slice 0 leaves before the last slice is packed
    assert(clocks[home] < copies[1].clock);            // the owner's stream is not held by the return
    const int last_copy = copies[4].clock;
    // Land each slice and run its consumer (the Engram apply) in between.
    launches.clear();
    for (int s = 0; s < 4; ++s) {
        assert(ds_tp_land_slice(link, s, parts.data(), out.data(), rows, batch, bounds[s], bounds[s + 1], 1) == 0);
        assert(ds_engram_apply_b(home, h.data() + size_t(bounds[s]) * 4 * 5120, kv.data() + size_t(bounds[s]) * 5 * 5120,
                                 q.data(), k.data(), bounds[s + 1] - bounds[s]) == 0);
    }
    device = home;
    assert(launches.size() == 8);
    for (int s = 0; s < 4; ++s) {
        assert(launches[2 * s].device == home && launches[2 * s].clock >= copies[1 + s].clock + 1);  // interleave k
        assert(launches[2 * s + 1].clock > launches[2 * s].clock);                                  // then apply k
    }
    assert(launches[1].clock < last_copy);   // apply of slice 0 before the last slice landed
    assert(ds_tp_land_slice(link, 8, parts.data(), out.data(), rows, batch, 0, 3, 1) != 0);
    assert(ds_tp_land_slice(link, 0, parts.data(), out.data(), rows, batch, 3, 3, 1) != 0);
    if (ds_track_streams()) {
        void *fence = nullptr;
        assert(ds_scratch_snapshot(home, &fence) == 0 && fence && ready.at(fence) > last_copy);
    }
    // Negative control: the unsliced projection's consumer (its interleave)
    // waits for the whole return, so the slice-0 check above fails for it.
    copies.clear();
    ranges.clear();
    launches.clear();
    assert(ds_tp_project(link, nullptr, nullptr, nullptr, nullptr, x.data(), out.data(), parts.data(), x_peer.data(),
                         out_peer.data(), home_wire.data(), peer_wire.data(), rows, cols, batch, 4, 1, 1, 0) == 0);
    assert(copies.size() == 2 && ranges[1].bytes == size_t(n) * 2);
    const auto &consumer = launches.back();
    assert(consumer.device == home && consumer.clock >= copies[1].clock + 1);
    copy_log = nullptr;
    range_log = nullptr;
    launch_log = nullptr;
    mock_project = false;
    ds_tp_destroy(link);
    device = 0;
}

extern "C" void *ds4_attn_buffer_new();
extern "C" void ds4_attn_buffer_free(int, void *);
extern "C" int ds4_attn_prepare_buffer(int, void *, size_t, size_t, int *);
extern "C" void *ds4_attn_data(void *);
extern "C" int ds4_store_begin(int);
extern "C" int ds4_store_window(int, void *, int, int, void *);
extern "C" int ds4_store_copy(int, const void *, void *, size_t);
extern "C" int ds4_store_mark(int, void **, int);
extern "C" int ds4_store_wait(void *);
extern "C" int ds4_store_drain(int);

// `WW_PREFIX_STORE_ASYNC=1`: the store stream waits for the producers on
// the legacy stream; the ring copies (two pieces when the live suffix wraps)
// come first, the legacy stream waits for them (the next chunk overwrites
// the rings) but not for the compressed-row copies behind them; the done
// mark follows every copy; the store stream stays out of the pool's reuse
// fence (pooled buffers freed after a store point do not wait for it).
// Negative controls: without the guard the legacy stream would overwrite a
// ring before its copy; a copy issued without `begin` misses the producers.
static void prefix_store_protocol() {
    using namespace mock;
    constexpr size_t row = 512 * 2, ring_rows = 256;
    std::vector<AsyncRange> log;
    std::vector<unsigned char> image(1 << 20), rows_src(4096);
    for (int dev : {0, 1}) {
        device = dev;
        void *ring = ds4_attn_buffer_new();
        int oom = 0;
        assert(ds4_attn_prepare_buffer(dev, ring, ring_rows * row, 0, &oom) == 0 && !oom);
        auto *base = static_cast<unsigned char *>(ds4_attn_data(ring));
        const int producers = 500 + 100 * dev;
        clocks[dev] = producers;
        log.clear();
        async_range_log = &log;
        memcpy_log = new std::vector<MemcpyIssue>;
        assert(ds4_store_begin(dev) == 0);
        // Live suffix of 127 rows starting at absolute position 200: slots
        // 200..255 then 0..70.
        assert(ds4_store_window(dev, ring, 200, 127, image.data() + 16) == 0);
        assert(log.size() == 2);
        assert(log[0].src == base + 200 * row && log[0].dst == image.data() + 16 && log[0].bytes == 56 * row);
        assert(log[1].src == base && log[1].dst == image.data() + 16 + 56 * row && log[1].bytes == 71 * row);
        // A suffix that does not wrap is one copy.
        assert(ds4_store_window(dev, ring, 10, 100, image.data() + 16) == 0 && log.size() == 3);
        assert(log[2].src == base + 10 * row && log[2].bytes == 100 * row);
        cudaStream_t store = log[0].stream;
        assert(store && log[1].stream == store && log[2].stream == store);
        for (auto &c : log) assert(c.device == dev && c.clock >= producers);   // after the producers
        void *guard = nullptr, *done = nullptr;
        assert(ds4_store_mark(dev, &guard, 1) == 0 && guard);
        const int after_rings = clocks[dev];
        assert(after_rings > log[2].clock);                                    // next chunk after the ring reads
        // Compressed rows: queued behind the rings on the store stream.
        assert(ds4_store_copy(dev, rows_src.data(), image.data() + 4096, 1000) == 0);
        assert(ds4_store_copy(dev, rows_src.data() + 1000, image.data() + 5096, 3096) == 0);
        assert(log.size() == 5 && log[3].stream == store && log[4].stream == store);
        assert(log[3].clock > log[2].clock && log[4].clock > log[3].clock);
        assert(ds4_store_copy(dev, rows_src.data(), image.data(), 0) == 0 && log.size() == 5);  // empty: nothing
        assert(ds4_store_mark(dev, &done, 0) == 0 && done);
        assert(clocks[dev] == after_rings);                                    // not held by the large copies
        assert(ready.at(done) > log[4].clock);                                 // done follows every copy
        if (ds_track_streams()) {
            // The store stream is not a tracked reader: a pooled buffer's reuse
            // fence does not wait for the store copies (they read only session
            // buffers and write pinned host memory).
            void *fence = nullptr;
            assert(ds_scratch_snapshot(dev, &fence) == 0 && fence && ready.at(fence) <= log[4].clock);
        }
        const int waited = event_drains;
        assert(ds4_store_wait(guard) == 0 && ds4_store_wait(done) == 0 && event_drains == waited + 2);
        assert(owners.find(guard) == owners.end() && owners.find(done) == owners.end());   // released
        // Negative control 1: no guard; the next chunk's ring write would run
        // before the ring copy (the check above catches it).
        log.clear();
        clocks[dev] = producers;
        assert(ds4_store_begin(dev) == 0 && ds4_store_window(dev, ring, 0, 64, image.data()) == 0);
        void *unguarded = nullptr;
        assert(ds4_store_mark(dev, &unguarded, 0) == 0);
        assert(!(clocks[dev] > log[0].clock));
        assert(ds4_store_wait(unguarded) == 0);
        // Negative control 2: a copy on a stream that did not wait for the
        // producers starts before them (the producer check catches it).
        cudaStream_t loose = nullptr;
        assert(__wrap_cudaStreamCreateWithFlags(&loose, cudaStreamNonBlocking) == cudaSuccess);
        log.clear();
        assert(__wrap_cudaMemcpyAsync(image.data(), base, row, cudaMemcpyDeviceToHost, loose) == cudaSuccess);
        assert(!(log[0].clock >= producers));
        __wrap_cudaStreamDestroy(loose);
        // Errors: invalid arguments queue nothing.
        log.clear();
        assert(ds4_store_window(dev, ring, 0, int(ring_rows) + 1, image.data()) != 0 && log.empty());
        assert(ds4_store_copy(16, rows_src.data(), image.data(), 1) != 0);
        assert(ds4_store_mark(dev, nullptr, 0) != 0);
        assert(ds4_store_drain(dev) == 0);
        delete memcpy_log;
        memcpy_log = nullptr;
        async_range_log = nullptr;
        ds4_attn_buffer_free(dev, ring);
    }
    device = 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && std::strcmp(argv[1], "engram-return") == 0) {
        engram_return_sliced();
        std::fprintf(stderr, "engram return slices: ordering ok (stream tracking %s)\n",
                     ds_track_streams() ? "on" : "off");
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "prefix-store") == 0) {
        prefix_store_protocol();
        std::fprintf(stderr, "prefix store: ordering ok (stream tracking %s)\n", ds_track_streams() ? "on" : "off");
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "prompt-lanes") == 0) {
        prompt_lanes_protocol();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "expert-epilogue") == 0) {
        expert_epilogue();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "expert-grid-fit") == 0) {
        expert_grid_fit();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "upload-stream") == 0) {
        upload_stream_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "split-argmax") == 0) {
        split_argmax_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "hop-collect") == 0) {
        hop_collect_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "hc-side") == 0) {
        hc_side_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "dense-scratch-recovery") == 0) {
        dense_scratch_recovery();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "dense-workspace") == 0) {
        dense_workspace_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "hop-staging-direct") == 0) {
        hop_staging_direct_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "hop-staging") == 0) {
        hop_staging_ordering();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "early-staging") == 0) {
        early_staging_ordering();
        return 0;
    }
#ifdef TEST_FLASH_MIRROR
    if (argc > 1 && std::strcmp(argv[1], "flash-mirror") == 0) {
        flash_mirror_ordering();
        return 0;
    }
#endif
    if (argc > 1 && std::strcmp(argv[1], "prefill-copy-hide") == 0) {
        copy_hide_x_staging();
        copy_hide_handoff();
        bool mirror = false;
#ifdef TEST_FLASH_MIRROR
        copy_hide_mirror();
        mirror = true;
#endif
        std::fprintf(stderr, "prefill copy hide: x staging ok, hand-off %s, mirror %s\n",
                     ds_track_streams() ? "async ok" : "declined (no stream tracking) ok",
                     mirror ? "ok" : "not built");
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "plain-retirement") == 0) {
        plain_retirement();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "cold-recipe") == 0) { cold_recipe_errors(); return 0; }
    if (argc > 1 && std::strcmp(argv[1], "prompt-release") == 0) { prompt_release(); return 0; }
    if (argc > 1 && std::strcmp(argv[1], "slot-pressure") == 0) {
        using namespace mock;
        // Stream initialization is cached by call_once. A setup OOM must
        // never be interpreted as scratch capacity pressure, even later.
        auto child = fork();
        assert(child >= 0);
        if (child == 0) {
            float *scratch = nullptr;
            fail = allocation + 1;
            assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
            fail = -1;
            assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
            std::_Exit(0);
        }
        int child_status = 0;
        assert(waitpid(child, &child_status, 0) == child && WIFEXITED(child_status) && WEXITSTATUS(child_status) == 0);
        void *slot = nullptr;
        bool oom;
        reject_pool = true;
        device = 1;
        pending[1] = cudaErrorInvalidValue;
        assert(ds_slot_try_alloc(0, &slot, 256, &oom) == cudaErrorMemoryAllocation && oom && !slot);
        assert(device == 1 && pending[0] == cudaSuccess && pending[1] == cudaErrorInvalidValue);
        float *scratch = nullptr;
        assert(ds_alloc_f32(0, &scratch, 64) == 2 && !scratch);
        assert(pending[0] == cudaSuccess && pending[1] == cudaErrorInvalidValue);
        device = 1;
        reject_pool = false;
        reject_publication = true;
        assert(ds_slot_try_alloc(0, &slot, 256, &oom) == cudaErrorMemoryAllocation && !oom && !slot);
        assert(device == 1);
        assert(ds_alloc_f32(0, &scratch, 64) == -1 && !scratch);
        return 0;
    }
    if (argc > 1) { pooled_collect_errors(); return 0; }
    using namespace mock;
    size_t bytes = 0;
    // Fail at each resource creation until the full transaction succeeds.
    for (fail = 1; ; ++fail) {
        allocation = 0;
        int rc = ds_cpuexp_prepare_dev(0, 1, &bytes);
        if (rc == 0) break;
        assert(rc == cudaErrorMemoryAllocation && owners.empty() && device == 0);
        assert(!publishers[0].side && !publishers[0].counter);
    }
    fail = -1;
    const size_t persistent = owners.size();
    g.rt = &g; g.max_T = 1;
    char mailbox[1024] = {};
    g.mbox = reinterpret_cast<uint8_t *>(mailbox);
    clocks[0] = 3; clocks[1] = 17;
    float x = 0;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(launches == 2 && clocks[0] == 57 && clocks[1] == 57);
    assert(ready[publishers[0].side] == 137 && owners.size() == persistent);

    g.wait = g.write = [](CUstream, CUdeviceptr, cuuint32_t, unsigned int) {
        ++mock::mailbox_ops; return CUDA_SUCCESS;
    };
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == 2 && join_waits == 1);
    fail_join = true;
    int before_drain = drains, before_launch = launches;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(launches == before_launch + 2 && drains == before_drain + 1);
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == 4 && join_waits == 1);
    // A worker that cannot retire its side-stream activation reader must
    // terminate before control returns to the caller that can recycle x.
    pid_t child = fork();
    assert(child >= 0);
    if (child == 0) {
        fail_drain = true;
        ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1);
        std::_Exit(42);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_FAILURE);
    fail_join = false;

    // A real promotion-slot allocation fails after publishing. Discard must
    // finish and acknowledge exactly this mailbox item before its slot and x
    // are reused; no combine kernel should run on the abandoned result.
    int published_ops = mailbox_ops;
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    fail = allocation + 1;
    void *rejected = nullptr;
    assert(ds_slot_alloc(0, &rejected, 256) == cudaErrorMemoryAllocation);
    assert(pending_job.slot == 0);
    int active_launches = launches, active_drains = drains;
    ds_cpuexp_discard(0, 0);
    assert(launches == active_launches && drains == active_drains + 2);
    assert(mailbox_ops == published_ops + 2 && pending_job.slot < 0);
    assert(ds_cpuexp_publish_dev(0, &x, 1, 384, 6, &x, &x, 0, 1, &x, 0, 1) == 0);
    assert(ds_cpuexp_combine_dev(0, 6, 6, &x, 0) == 0 && mailbox_ops == published_ops + 4);
    ShardBuilder *src = nullptr, *dst = nullptr;
    for (fail = 1; ; ++fail) {
        allocation = 0;
        int rc = ds_shard_builder_create(1, &src);
        if (rc == 0) break;
        assert(rc == cudaErrorMemoryAllocation && !src && owners.size() == persistent && device == 0);
    }
    fail = -1;
    assert(ds_shard_builder_create(0, &dst) == 0);
    int prior = drains;
    fail_push = true;
    // cut_shard only computes offsets; mock copies never dereference these buffers.
    char *full = static_cast<char *>(malloc(48 << 20));
    char *shard = static_cast<char *>(malloc(24 << 20));
    assert(ds_shard_from_full(src, dst, full, 0, shard) == cudaErrorInvalidValue);
    assert(drains > prior && device == 0);
    free(full); free(shard); fail_push = false;
    ds_shard_builder_destroy(src); ds_shard_builder_destroy(dst);
    assert(owners.size() == persistent && device == 0);

    PeerEvents *link = nullptr;
    assert(ds_moe_peer_begin(&link, 0, 1) == 0);
    const int before = transfers;
    float *routes = nullptr, *out = nullptr;
    void *peer_x = nullptr;
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 0, nullptr, 16, 0, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 64 && transfers == before && device == 0);
    assert(ds_moe_peer_prepare(link, 0, nullptr, 16, 0, &bytes) == 0);
    assert(ds_moe_peer_routes(link, &x, 16, &routes) == 0 && transfers == before + 1);
    assert(ds_moe_peer_prepare(link, 1, nullptr, 16, 0, &bytes) == 0);
    assert(ds_moe_peer_stage_early(link, &x, 16) == 0 && transfers == before + 2);
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 5120 * sizeof(float) && device == 0);
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == 0);
    assert(ds_moe_peer_stage_bytes(link, &x, 16, 1, &peer_x, &out) == 0);
    assert(peer_x && out && transfers == before + 2);
    // The marker is consumed once. Ordinary staging must now allocate its
    // aligned input head and submit exactly one copy on successful retry.
    fail = allocation + 1;
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == cudaErrorMemoryAllocation);
    assert(bytes == 256 + 5120 * sizeof(float) && transfers == before + 2);
    assert(ds_moe_peer_prepare(link, 2, &x, 16, 1, &bytes) == 0);
    assert(ds_moe_peer_stage_bytes(link, &x, 16, 1, &peer_x, &out) == 0 && transfers == before + 3);

    for (int kind : {3, 4}) {
        fail = allocation + 1;
        assert(ds_moe_peer_prepare(link, kind, nullptr, 32, 0, &bytes) == cudaErrorMemoryAllocation);
        assert(ds_moe_peer_prepare(link, kind, nullptr, 32, 0, &bytes) == 0);
    }
    // Reuse the same output address after an expansion allocation fails,
    // first before any finish and then after the first slice was submitted.
    const int tokens = 1024;
    float *compact = static_cast<float *>(malloc(size_t(tokens) * 5120 * sizeof(float)));
    unsigned char codes[tokens * 6] = {};
    int ignored = 0;
    assert(compact);
    assert(ds_moe_peer_prepare(link, 3, nullptr, tokens + 2, 0, &bytes) == 0);
    assert(ds_moe_peer_prepare(link, 4, nullptr, sizeof(codes) / 4, 0, &bytes) == 0);
    for (int completed : {0, 1, 2}) {
        assert(ds_moe_peer_mark_compact(link) == 0);
        assert(ds_moe_peer_reduce(link, compact, compact, tokens, &ignored, &ignored, 1) == 0);
        assert(ds_moe_peer_end(link) == 0);
        ds_moe_defer_finish_once(0);
        assert(ds_moe_peer_collect_finish(link, compact, tokens, compact, codes, &x, &x, 6, nullptr) == 0);
        int slices = 0, per = 0;
        assert(ds_moe_deferred_take(0, &x, &slices, &per) == 1 && slices == 2);
        for (int k = 0; k < completed; ++k) assert(ds_moe_deferred_slice(0, k) == 0);
        int queued = launches, synced = event_drains;
        if (completed < slices) {
            fail = allocation + 1;
            void *failed = nullptr;
            assert(alloc(&failed, 128) == cudaErrorMemoryAllocation);
        }
        ds_moe_deferred_cancel(0);
        assert(event_drains == synced + (completed < slices));
        assert(ds_moe_deferred_take(0, &x, &slices, &per) == 0);
        assert(ds_moe_deferred_flush(0) == 0 && launches == queued);
    }
    free(compact);
    ds_moe_peer_free(link);
    assert(owners.size() == persistent && device == 0);

    void *retired = nullptr;
    fail = -1;
    assert(alloc(&retired, 16) == cudaSuccess);
    fail_free = true;
    ds_free(0, retired);     // the opportunistic collector encounters cudaFree failure
    fail_free = false;
    int devs[] = {0, 1};
    assert(ds_slot_pool_release(0, devs, 2, &bytes) == -int(cudaErrorInvalidValue));
    assert(owners.size() == persistent && device == 0);

    // First host-mode OOM leaves the mailbox and sequence alone. A successful
    // retry publishes the counter once, even if the next allocation would fail.
    unsigned prior_seq = g.seq[0];
    before_launch = launches;
    device = 1;
    fail = allocation + 1;
    assert(ds_cpuexp_prepare_host(0) == cudaErrorMemoryAllocation && device == 1);
    assert(!g_arrive[0] && pending_job.slot < 0 && g.seq[0] == prior_seq && launches == before_launch);
    assert(ds_cpuexp_prepare_host(0) == 0 && device == 1);
    int allocated = allocation;
    fail = allocation + 1;
    assert(ds_cpuexp_prepare_host(0) == 0 && allocation == allocated && device == 1);
    assert(g_arrive[0] && *g_arrive[0] == 0 && launches == before_launch);
    device = 0;
    int job[] = {0, 0, 1}, token = 0;
    assert(ds_cpuexp_submit(0, 1, job, 1, &token, &x, 1, &x, 0) == 0);
    fail = allocation + 1;
    assert(ds_slot_alloc(0, &rejected, 256) == cudaErrorMemoryAllocation);
    ds_cpuexp_discard(0, 0);
    assert(ds_cpuexp_submit(0, 1, job, 1, &token, &x, 1, &x, 0) == 0);
    assert(ds_cpuexp_combine(0, &token, 1, 6, &x) == 0 && pending_job.slot < 0);

}
