// `WW_UPLOAD_STREAM` (docs/notes/upload-stream-2026-12-07.md, lever L1/L1b of
// docs/notes/c1-next-levers-2026-12-06.md): the small per-layer H2D uploads of the
// grouped decode attention (rotary angles, FastTok descriptors, window-ring
// pairs) and, with `route`, the router read-back D2H leave the legacy stream
// and run on a per-device non-blocking copy stream `up`. The legacy stream
// then runs kernel -> kernel; it waits only on an event recorded after the
// copy (`copied`), which has long completed when the stream reaches it (the
// host is ~140 us ahead in attention).
//
// Ring (per device, SLOTS slots of SLOT_BYTES): slot s pairs a pinned host
// region with a persistent device region and two events.
//   stage(s):  host  waits copied[s]   (the previous copy out of host[s] is done:
//                                       host write-after-read; counted as a
//                                       ring stall when it was not yet done)
//              host  memcpy -> host[s]
//              up    waits consumed[s] (every reader of dev[s]'s previous
//                                       contents has run: device write-after-read)
//              up    H2D host[s] -> dev[s]; record copied[s]
//              legacy waits copied[s]  (read-after-write, before the consumer)
//   release(s): legacy records consumed[s] (after the consumer launches)
//   A slot still held (staged, not released) is never re-staged: its
//   consumed[s] would name the previous generation; that stage falls back.
// The device regions are plain cudaMalloc at boot: never pooled, never in a
// decode arena, never grown or released between steps, freed only by
// ds_upload_shutdown (tests). `up` is created through ds_create_stream (a
// registered reader stream for the WW_FREE_ALL_DEVICES lifetime fence).
#include <cuda_runtime.h>
#include "stream.cuh"
#include <cstdint>
#include <cstring>
#include <mutex>
#include <atomic>

namespace {
constexpr int MAX_DEVICES = 16;
constexpr int SLOTS = 96;                   // 32 layers x 3 uploads
constexpr size_t SLOT_BYTES = 32 << 10;     // 128 rows of rotary angles
struct Device {
    bool ready = false;
    cudaStream_t up = nullptr;
    unsigned char *host = nullptr;
    unsigned char *dev = nullptr;
    cudaEvent_t copied[SLOTS] = {};
    cudaEvent_t consumed[SLOTS] = {};
    cudaEvent_t topk_done = nullptr;
    // A `Slot` for this region is alive on the host (staged, not released):
    // its `consumed` record does not exist yet, so a copy into it would wait
    // only the previous generation's record. Staging such a slot falls back.
    bool held[SLOTS] = {};
    int next = 0;
    std::mutex mutex;
};
Device devices[MAX_DEVICES];
// uploads, legacy waits, ring stalls, fallbacks, route reads
std::atomic<unsigned long long> counters[5];
std::atomic<int> skip_wait{0};
struct Restore {
    int dev = -1;
    Restore() { cudaGetDevice(&dev); }
    ~Restore() { if (dev >= 0) cudaSetDevice(dev); }
};
#define UP_TRY(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return int(e_); } while (0)
bool valid(int device) { return device >= 0 && device < MAX_DEVICES; }
void free_device(Device &d) {
    if (d.up) { cudaStreamSynchronize(d.up); ds_destroy_stream(d.up); }
    for (auto &e : d.copied) if (e) cudaEventDestroy(e);
    for (auto &e : d.consumed) if (e) cudaEventDestroy(e);
    if (d.topk_done) cudaEventDestroy(d.topk_done);
    if (d.host) cudaFreeHost(d.host);
    if (d.dev) cudaFree(d.dev);
    d.up = nullptr; d.host = nullptr; d.dev = nullptr; d.topk_done = nullptr;
    for (auto &e : d.copied) e = nullptr;
    for (auto &e : d.consumed) e = nullptr;
    for (auto &h : d.held) h = false;
    d.next = 0;
    d.ready = false;
}
}  // namespace

// Boot, once per device (idempotent). On failure everything of that device
// is released and the call returns the error; the caller keeps the flag off.
extern "C" int ds_upload_init(int device) {
    if (!valid(device)) return int(cudaErrorInvalidDevice);
    auto &d = devices[device];
    std::lock_guard<std::mutex> guard(d.mutex);
    if (d.ready) return 0;
    Restore restore;
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = ds_create_stream(&d.up, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaHostAlloc(reinterpret_cast<void **>(&d.host), SLOTS * SLOT_BYTES, cudaHostAllocPortable);
    if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void **>(&d.dev), SLOTS * SLOT_BYTES);
    for (int s = 0; e == cudaSuccess && s < SLOTS; ++s) {
        e = cudaEventCreateWithFlags(&d.copied[s], cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d.consumed[s], cudaEventDisableTiming);
    }
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d.topk_done, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        free_device(d);
        cudaGetLastError();
        return int(e);
    }
    d.next = 0;
    d.ready = true;
    return 0;
}

extern "C" int ds_upload_ready(int device) { return valid(device) && devices[device].ready ? 1 : 0; }
extern "C" size_t ds_upload_slot_bytes() { return SLOT_BYTES; }
extern "C" int ds_upload_slots() { return SLOTS; }

// Copy `bytes` from host `src` into the next ring slot on `up` and make the
// device's current stream (ds_stream(): the legacy stream) wait for it.
// `*slot = -1` (return 0) means "not taken, use the legacy upload": not booted,
// empty or oversize, or a capture/side stream is installed on this thread.
// The caller must call ds_upload_release(device, *slot) after enqueuing every
// consumer of `*dst` on the same stream (Rust: `upload_stream::Slot`'s drop).
extern "C" int ds_upload_stage(int device, const void *src, size_t bytes, void **dst, int *slot) {
    *slot = -1;
    *dst = nullptr;
    if (!valid(device) || !devices[device].ready || bytes == 0 || bytes > SLOT_BYTES ||
        ds_capture_streams[device]) {
        counters[3].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    auto &d = devices[device];
    std::lock_guard<std::mutex> guard(d.mutex);
    Restore restore;
    UP_TRY(cudaSetDevice(device));
    const int s = d.next;
    // The slot's previous `Slot` has not been released (more than SLOTS
    // uploads staged while it was held): legacy upload, counted.
    if (d.held[s]) {
        counters[3].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    // Host write-after-read: the previous copy out of host[s] must be done.
    cudaError_t q = cudaEventQuery(d.copied[s]);
    if (q == cudaErrorNotReady) {
        counters[2].fetch_add(1, std::memory_order_relaxed);
        q = cudaEventSynchronize(d.copied[s]);
    }
    UP_TRY(q);
    unsigned char *host = d.host + size_t(s) * SLOT_BYTES;
    unsigned char *dev = d.dev + size_t(s) * SLOT_BYTES;
    std::memcpy(host, src, bytes);
    // Device write-after-read: every reader of dev[s]'s previous contents.
    UP_TRY(cudaStreamWaitEvent(d.up, d.consumed[s], 0));
    UP_TRY(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, d.up));
    UP_TRY(cudaEventRecord(d.copied[s], d.up));
    d.next = (s + 1) % SLOTS;
    counters[0].fetch_add(1, std::memory_order_relaxed);
    // Read-after-write: the consumer (next on this stream) sees the bytes.
    if (!skip_wait.load(std::memory_order_relaxed)) {
        UP_TRY(cudaStreamWaitEvent(ds_stream(), d.copied[s], 0));
        counters[1].fetch_add(1, std::memory_order_relaxed);
    }
    d.held[s] = true;
    *dst = dev;
    *slot = s;
    return 0;
}

// Every consumer of the slot has been enqueued on the current stream: mark
// the slot's device region reusable after them. If the event cannot be
// recorded, drain the stream instead (the readers are then done) so a later
// copy into the slot can never overtake them.
extern "C" int ds_upload_release(int device, int slot) {
    if (!valid(device) || slot < 0 || slot >= SLOTS || !devices[device].ready) return int(cudaErrorInvalidValue);
    auto &d = devices[device];
    std::lock_guard<std::mutex> guard(d.mutex);
    Restore restore;
    // If the device cannot even be selected the slot stays held (retired:
    // later stages of it fall back) since its readers are not ordered.
    UP_TRY(cudaSetDevice(device));
    cudaError_t e = cudaEventRecord(d.consumed[slot], ds_stream());
    d.held[slot] = false;
    if (e != cudaSuccess) {
        cudaStreamSynchronize(ds_stream());
        return int(e);
    }
    return 0;
}

// L1b (`attn,route`): the router read-back of `ds_moe_router_start` on `up`.
// `use_up` = 0 keeps today's legacy-stream read (prompt chunks, captures); a
// legacy read that follows a read on `up` into the same host buffer first
// makes the legacy stream wait the earlier `ready` (two writers of `*host`
// on different streams are never in flight together). `*on_up` remembers
// where the last read of this buffer went.
extern "C" int ds_dg_capturing();
extern "C" int ds_moe_router_start_up(float **host, size_t *capacity, cudaEvent_t *ready,
                                      const float *logits, size_t count, int *on_up, int use_up) {
    int device = 0;
    UP_TRY(cudaGetDevice(&device));
    const bool capturing = ds_dg_capturing() || !valid(device) || ds_capture_streams[device];
    if (use_up && (capturing || !devices[device].ready)) use_up = 0;
    if (!*ready) UP_TRY(cudaEventCreateWithFlags(ready, cudaEventDisableTiming));
    if (*capacity < count) {
        if (*host) {
            UP_TRY(cudaEventSynchronize(*ready));
            UP_TRY(cudaFreeHost(*host));
            *host = nullptr;
            *capacity = 0;
        }
        UP_TRY(cudaMallocHost(host, count * sizeof(float)));
        *capacity = count;
    }
    if (use_up) {
        auto &d = devices[device];
        std::lock_guard<std::mutex> guard(d.mutex);
        // topk_done sits exactly where the legacy D2H used to be queued.
        UP_TRY(cudaEventRecord(d.topk_done, ds_stream()));
        UP_TRY(cudaStreamWaitEvent(d.up, d.topk_done, 0));
        UP_TRY(cudaMemcpyAsync(*host, logits, count * sizeof(float), cudaMemcpyDeviceToHost, d.up));
        UP_TRY(cudaEventRecord(*ready, d.up));
        *on_up = 1;
        counters[4].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    if (*on_up) UP_TRY(cudaStreamWaitEvent(ds_stream(), *ready, 0));
    UP_TRY(cudaMemcpyAsync(*host, logits, count * sizeof(float), cudaMemcpyDeviceToHost, ds_stream()));
    if (ds_dg_capturing())
        UP_TRY(cudaEventRecordWithFlags(*ready, ds_stream(), cudaEventRecordExternal));
    else
        UP_TRY(cudaEventRecord(*ready, ds_stream()));
    *on_up = 0;
    return 0;
}

// Host drain of `up` (Runtime teardown): nothing of the ring is in flight after.
extern "C" int ds_upload_drain(int device) {
    if (!valid(device) || !devices[device].ready) return 0;
    Restore restore;
    UP_TRY(cudaSetDevice(device));
    return int(cudaStreamSynchronize(devices[device].up));
}

extern "C" void ds_upload_counters(unsigned long long *out) {
    for (int i = 0; i < 5; ++i) out[i] = counters[i].load(std::memory_order_relaxed);
}

// Process teardown (tests): drain and free every device.
extern "C" void ds_upload_shutdown() {
    Restore restore;
    for (int i = 0; i < MAX_DEVICES; ++i) {
        auto &d = devices[i];
        std::lock_guard<std::mutex> guard(d.mutex);
        if (!d.ready) continue;
        cudaSetDevice(i);
        free_device(d);
    }
}

// --- test hooks (identity test negative control, mock harness) ---
extern "C" void *ds_upload_test_stream(int device) { return valid(device) ? devices[device].up : nullptr; }
extern "C" void *ds_upload_test_event(int device, int slot, int consumed) {
    if (!valid(device) || slot < 0 || slot >= SLOTS) return nullptr;
    return consumed ? devices[device].consumed[slot] : devices[device].copied[slot];
}
extern "C" void *ds_upload_test_topk_done(int device) { return valid(device) ? devices[device].topk_done : nullptr; }
extern "C" int ds_upload_test_next(int device) { return valid(device) ? devices[device].next : -1; }
// Skip the legacy wait (negative control only: the consumer may then read stale bytes).
extern "C" void ds_upload_test_skip_wait(int on) { skip_wait.store(on, std::memory_order_relaxed); }
// Fill every device slot with `byte` (synchronous).
extern "C" int ds_upload_test_poison(int device, int byte) {
    if (!valid(device) || !devices[device].ready) return int(cudaErrorInvalidValue);
    Restore restore;
    UP_TRY(cudaSetDevice(device));
    UP_TRY(cudaStreamSynchronize(devices[device].up));
    UP_TRY(cudaMemset(devices[device].dev, byte, SLOTS * SLOT_BYTES));
    return int(cudaDeviceSynchronize());
}
__global__ void upload_hold_kernel(unsigned long long ns) {
    unsigned long long start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (;;) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start >= ns) break;
        __nanosleep(1000);
    }
}
// Hold `up` for `ns` nanoseconds (the next stage's copy runs after it).
extern "C" int ds_upload_test_hold(int device, unsigned long long ns) {
    if (!valid(device) || !devices[device].ready) return int(cudaErrorInvalidValue);
    Restore restore;
    UP_TRY(cudaSetDevice(device));
    upload_hold_kernel<<<1, 1, 0, devices[device].up>>>(ns);
    return int(cudaGetLastError());
}
