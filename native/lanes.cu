// `WW_PROMPT_LANES=2` (docs/notes/prompt-lanes-2026-12-08.md): two sessions' prompt
// chunks issued layer by layer on their own CUDA streams ("lanes").
//
// Each lane owns one *blocking* stream per device (cudaStreamDefault, created
// through ds_create_stream so the allocator's all-stream fences see it). While
// the engine thread issues a lane, ds_capture_streams[d] holds that lane's
// stream on every lane device, so every launch and stream-ordered call that
// goes through ds_stream() lands on the lane's stream. Two properties follow:
//
// - Lane A's and lane B's streams have no implicit ordering between them, so
//   each GPU can run one lane's kernels while the other lane waits for its
//   peer (the point of the design).
// - Both are blocking streams: any operation that still reaches the legacy
//   default stream (a synchronous cudaMemcpy, a missed explicit nullptr) waits
//   for all earlier work of both lanes on that device, and both lanes' later
//   work waits for it. A missed legacy call is therefore a cross-lane barrier
//   (slower), never a cross-lane race.
//
// Outside the lanes (decode, single chunks, the layer-20 tails) nothing here
// is entered: ds_prompt_lane is -1 and ds_capture_streams[d] stays null.
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <ctime>
#include <mutex>
#include "stream.cuh"

thread_local int ds_prompt_lane = -1;

namespace {
struct LaneDevice {
    cudaStream_t stream = nullptr;
    cudaEvent_t mark = nullptr;
};
struct Lanes {
    std::mutex mutex;
    LaneDevice lane[2][16];
    int devices[16] = {};
    int count = 0;
    bool ready = false;
};
Lanes &lanes() { static Lanes *state = new Lanes; return *state; }

// 0 enters, 1 exits, 2 publish fences, 3 joins, 4 drains, 5 lane-tag
// violations, 6 slot frees fenced against every stream, 7 enter refusals.
std::atomic<unsigned long long> counters[8];

struct DeviceRestore {
    int old = -1;
    DeviceRestore() { cudaGetDevice(&old); }
    ~DeviceRestore() { if (old >= 0) cudaSetDevice(old); }
};

bool lane_device(int device) {
    auto &l = lanes();
    for (int i = 0; i < l.count; ++i)
        if (l.devices[i] == device) return true;
    return false;
}
} // namespace

// Boot: create both lanes' streams and marks on every device. Needs stream
// tracking (`WW_FREE_ALL_DEVICES=1` or async transients): the transient pool,
// deferred frees and slot frees fence against registered streams only.
// Returns cudaErrorNotSupported without it (the engine then runs one lane).
extern "C" int ds_prompt_lanes_prepare(const int *devices, int count) {
    if (!devices || count < 1 || count > 16) return int(cudaErrorInvalidValue);
    if (!ds_track_streams()) return int(cudaErrorNotSupported);
    auto &l = lanes();
    std::lock_guard<std::mutex> guard(l.mutex);
    if (l.ready) return 0;
    DeviceRestore restore;
    for (int i = 0; i < count; ++i) {
        const int d = devices[i];
        if (d < 0 || d >= 16) return int(cudaErrorInvalidDevice);
        auto rc = cudaSetDevice(d);
        for (int lane = 0; rc == cudaSuccess && lane < 2; ++lane) {
            auto &ld = l.lane[lane][d];
            if (!ld.stream) rc = ds_create_stream(&ld.stream, cudaStreamDefault);
            if (rc == cudaSuccess && !ld.mark) rc = cudaEventCreateWithFlags(&ld.mark, cudaEventDisableTiming);
        }
        if (rc != cudaSuccess) return int(rc);
        l.devices[i] = d;
    }
    l.count = count;
    l.ready = true;
    return 0;
}

extern "C" int ds_prompt_lanes_ready() { return lanes().ready ? 1 : 0; }

// Install `lane`'s streams as this thread's streams on every lane device.
// Refused (no change) while any capture or side stream is installed (a decode
// graph recording, an open hyper-connection side section, another lane).
extern "C" int ds_prompt_lane_enter(int lane) {
    auto &l = lanes();
    if (!l.ready || lane < 0 || lane > 1) return int(cudaErrorInvalidValue);
    if (ds_prompt_lane >= 0) {
        counters[7].fetch_add(1, std::memory_order_relaxed);
        return int(cudaErrorInvalidValue);
    }
    for (int i = 0; i < l.count; ++i) {
        if (ds_capture_streams[l.devices[i]]) {
            counters[7].fetch_add(1, std::memory_order_relaxed);
            return int(cudaErrorInvalidValue);
        }
    }
    for (int i = 0; i < l.count; ++i) ds_capture_streams[l.devices[i]] = l.lane[lane][l.devices[i]].stream;
    ds_prompt_lane = lane;
    counters[0].fetch_add(1, std::memory_order_relaxed);
    return 0;
}

// Restore the legacy streams (no-op outside a lane). Never fails.
extern "C" void ds_prompt_lane_exit() {
    const int lane = ds_prompt_lane;
    if (lane < 0) return;
    auto &l = lanes();
    for (int i = 0; i < l.count; ++i) {
        const int d = l.devices[i];
        if (ds_capture_streams[d] == l.lane[lane][d].stream) ds_capture_streams[d] = nullptr;
    }
    ds_prompt_lane = -1;
    counters[1].fetch_add(1, std::memory_order_relaxed);
}

extern "C" int ds_prompt_lane_current() { return ds_prompt_lane; }

// Outside the lanes: every device's legacy stream waits for both lanes'
// queued work (the legacy stream would wait for the blocking lane streams at
// its next operation anyway; this makes the join explicit for readers that
// order themselves after an event recorded on the legacy stream).
extern "C" int ds_prompt_lanes_join() {
    auto &l = lanes();
    if (!l.ready) return 0;
    if (ds_prompt_lane >= 0) return int(cudaErrorInvalidValue);
    DeviceRestore restore;
    for (int i = 0; i < l.count; ++i) {
        const int d = l.devices[i];
        auto rc = cudaSetDevice(d);
        for (int lane = 0; rc == cudaSuccess && lane < 2; ++lane) {
            rc = cudaEventRecord(l.lane[lane][d].mark, l.lane[lane][d].stream);
            if (rc == cudaSuccess) rc = cudaStreamWaitEvent(nullptr, l.lane[lane][d].mark, 0);
        }
        if (rc != cudaSuccess) return int(rc);
    }
    counters[3].fetch_add(1, std::memory_order_relaxed);
    return 0;
}

// Error paths: wait for both lanes' streams on every device before any of a
// failed pair's buffers can drop. Returns the first error (all are drained).
extern "C" int ds_prompt_lanes_drain() {
    auto &l = lanes();
    if (!l.ready) return 0;
    DeviceRestore restore;
    cudaError_t first = cudaSuccess;
    for (int i = 0; i < l.count; ++i) {
        const int d = l.devices[i];
        auto rc = cudaSetDevice(d);
        for (int lane = 0; rc == cudaSuccess && lane < 2; ++lane) {
            auto s = cudaStreamSynchronize(l.lane[lane][d].stream);
            if (s != cudaSuccess && first == cudaSuccess) first = s;
        }
        if (rc != cudaSuccess && first == cudaSuccess) first = rc;
    }
    counters[4].fetch_add(1, std::memory_order_relaxed);
    return int(first);
}

// A shared resource the current lane just filled on `device` (an expert slot
// upload and its slot-table entry, a lazily uploaded weight vector): the other
// lane's stream on that device waits for it, so the other lane can never read
// the resource before it is written. No-op outside the lanes.
extern "C" int ds_prompt_lanes_publish(int device) {
    const int lane = ds_prompt_lane;
    if (lane < 0) return 0;
    if (device < 0 || device >= 16 || !lane_device(device)) return int(cudaErrorInvalidDevice);
    auto &l = lanes();
    DeviceRestore restore;
    auto rc = cudaSetDevice(device);
    auto &mine = l.lane[lane][device];
    auto &other = l.lane[lane ^ 1][device];
    if (rc == cudaSuccess) rc = cudaEventRecord(mine.mark, mine.stream);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(other.stream, mine.mark, 0);
    if (rc == cudaSuccess) counters[2].fetch_add(1, std::memory_order_relaxed);
    return int(rc);
}

// Lane tags on lane-private native objects (dense contexts, MoE peer links,
// cold streams): -1 = untagged (not checked), 0 = lane A / outside the lanes,
// 1 = lane B. An object used while a lane is entered must carry that lane's
// tag; anything else is a cross-lane alias and fails the call.
extern "C" int ds_prompt_lane_check(int tag) {
    if (tag < 0 || ds_prompt_lane < 0 || tag == ds_lane_slot()) return 0;
    counters[5].fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "prompt lanes: lane %d used a lane-%d object (cross-lane alias)\n", ds_prompt_lane, tag);
    return int(cudaErrorIllegalState);
}

// Count one slot free retired behind every registered stream (moe.cu).
extern "C" void ds_prompt_lanes_note_fenced_free() { counters[6].fetch_add(1, std::memory_order_relaxed); }

extern "C" void ds_prompt_lanes_counters(unsigned long long *out) {
    for (int i = 0; i < 8; ++i) out[i] = counters[i].load(std::memory_order_relaxed);
}

// Tests (tests/moe_pressure.cu `prompt-lanes`).
extern "C" void *ds_prompt_lanes_test_stream(int lane, int device) {
    if (lane < 0 || lane > 1 || device < 0 || device >= 16) return nullptr;
    return lanes().lane[lane][device].stream;
}
extern "C" void *ds_prompt_lanes_test_legacy_or_lane() { return ds_lane_or_legacy(); }
extern "C" int ds_prompt_lanes_test_slot() { return ds_lane_slot(); }

// ---------------------------------------------------------------------------
// GPU self-test (no weights; `runtime::lanes::tests::cuda_prompt_lanes_streams_ordering`).
namespace {
__device__ unsigned long long lanes_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void lanes_spin_write(int *flag, int value, unsigned long long ns) {
    const unsigned long long start = lanes_now();
    while (lanes_now() - start < ns) {}
    *reinterpret_cast<volatile int *>(flag) = value;
}
__global__ void lanes_read2(const int *a, const int *b, int *out) {
    out[0] = *reinterpret_cast<const volatile int *>(a);
    out[1] = b ? *reinterpret_cast<const volatile int *>(b) : 0;
}
} // namespace

// mode 0: lane A writes `buf` after spinning `ns`, publishes; lane B then reads
//         it on its own stream -> out[0] must be the written value (7).
// mode 1: the same without the publish fence (negative control) -> lane B's
//         read does not wait: out[0] is the stale 0.
// mode 2: lanes A and B each spin `ns` -> out[2] = host ns until both
//         finished (about `ns` when the lane streams overlap, 2x if serial).
// mode 3: lanes A and B each spin then write a flag; a kernel on the legacy
//         stream issued afterwards reads both -> (1, 2): a legacy-stream
//         operation waits for both blocking lane streams.
// Runs on the first lane device; restores the caller's device.
extern "C" int ds_prompt_lanes_selftest(int mode, unsigned long long ns, long long *out) {
    auto &l = lanes();
    if (!l.ready || !out || ds_prompt_lane >= 0) return int(cudaErrorInvalidValue);
    DeviceRestore restore;
    const int d = l.devices[0];
    auto rc = cudaSetDevice(d);
    int *flags = nullptr, *result = nullptr;
    int host[2] = {-1, -1};
    if (rc == cudaSuccess) rc = cudaMalloc(&flags, 2 * sizeof(int));
    if (rc == cudaSuccess) rc = cudaMalloc(&result, 2 * sizeof(int));
    if (rc == cudaSuccess) rc = cudaMemset(flags, 0, 2 * sizeof(int));
    if (rc == cudaSuccess) rc = cudaMemset(result, 0xff, 2 * sizeof(int));
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
    struct timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    auto lane_kernel = [&](int lane, auto launch) {
        if (rc != cudaSuccess) return;
        rc = cudaError_t(ds_prompt_lane_enter(lane));
        if (rc != cudaSuccess) return;
        cudaSetDevice(d);
        launch();
        rc = cudaGetLastError();
        ds_prompt_lane_exit();
    };
    if (mode == 0 || mode == 1) {
        lane_kernel(0, [&] {
            lanes_spin_write<<<1, 1, 0, ds_stream()>>>(flags, 7, ns);
            if (mode == 0) {
                // publish needs the lane entered
                auto p = cudaError_t(ds_prompt_lanes_publish(d));
                if (p != cudaSuccess) rc = p;
            }
        });
        lane_kernel(1, [&] { lanes_read2<<<1, 1, 0, ds_stream()>>>(flags, nullptr, result); });
    } else if (mode == 2 || mode == 3) {
        lane_kernel(0, [&] { lanes_spin_write<<<1, 1, 0, ds_stream()>>>(flags, 1, ns); });
        lane_kernel(1, [&] { lanes_spin_write<<<1, 1, 0, ds_stream()>>>(flags + 1, 2, ns); });
        if (mode == 3 && rc == cudaSuccess) {
            lanes_read2<<<1, 1, 0, nullptr>>>(flags, flags + 1, result);
            rc = cudaGetLastError();
        }
    } else {
        rc = cudaErrorInvalidValue;
    }
    for (int lane = 0; lane < 2; ++lane) {
        auto s = cudaStreamSynchronize(l.lane[lane][d].stream);
        if (rc == cudaSuccess) rc = s;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
    if (rc == cudaSuccess) rc = cudaMemcpy(host, result, sizeof(host), cudaMemcpyDeviceToHost);
    if (flags) cudaFree(flags);
    if (result) cudaFree(result);
    out[0] = host[0];
    out[1] = host[1];
    out[2] = (t1.tv_sec - t0.tv_sec) * 1000000000LL + (t1.tv_nsec - t0.tv_nsec);
    return int(rc);
}
