// R4-9 hop fusion (docs/notes/r4-9-hop-fusion-2026-12-06.md): cross-device hops as
// P2P stores into persistent landing buffers on the consuming GPU plus a
// 64-bit monotonic sequence number published with a system-scope release,
// consumed by a one-CTA poller kernel at the stream position where the
// cross-device event wait sits on the event path.
//
// Protocol (one channel = (consumer device, kind); the producer is the other
// device of the pair):
//   producer: `ds_hop_push` (SM copy into the consumer's landing, the last CTA
//             publishes) or `ds_hop_signal` (one thread publishes after a
//             producing kernel that already stored into the landing);
//   consumer: `ds_hop_wait`, enqueued by the host AFTER its producer (the
//             native `pending` slot enforces it: a wait without an enqueued
//             producer is refused and counted, never enqueued).
// Sequence numbers are u64, assigned per channel on the host, never reset
// after boot, so a stale flag can never satisfy a later wait (cyclic >=).
//
// Memory: every landing, flag word, counter and the status page are
// allocated once at boot (plain cudaMalloc / mapped cudaHostAlloc, through the
// release-trace wrappers: tag "hop.cu"), never pooled, never in the decode
// arena, never grown, freed only at process exit. Remote stores target only
// these landings.
//
// `WW_HOP_FUSION_MODE=event`: the same P2P stores, but the consumer waits a
// cross-device event recorded right after the producer instead of polling
// (no flag, no timeout machinery).
#include <cuda_runtime.h>
#include "stream.cuh"
#include "pdl.cuh"
#include "decode_fuse.cuh"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <new>
#include <vector>

typedef unsigned long long u64;

namespace {
constexpr int KINDS = 4;          // 0 staging, 1 TP input, 2 TP return, 3 collect (stage 2)
constexpr int FLAG_STRIDE = 16;   // u64 words between flags: 128 bytes
constexpr int COUNTER_STRIDE = 32; // u32 words between last-CTA counters: 128 bytes
constexpr int SCRATCH_FLAG = KINDS; // a flag slot nobody waits on (kernel warm-up)
constexpr int ACCUM_TIMEOUTS = 0;
constexpr int ACCUM_WAIT_NS = 1;
constexpr int ACCUM_WAITS = 1 + KINDS;
constexpr int ACCUM_ABORTS = 1 + 2 * KINDS;  // waits ended by the abort word (review F1)
constexpr int ACCUM_ABORT_EPOCH = 16;        // the abort word, on its own 128-byte line
constexpr int ACCUM_WORDS = 32;
// A wait reads the abort word only after spinning this long (review of the F1
// fix, finding 2): healthy waits are almost all shorter, and a failed step's
// later waits still stop within ~100 us each instead of the full bound.
constexpr u64 ABORT_AFTER_NS = WW_HOP_ABORT_AFTER_NS;

// Written by the pollers of one device (all on that device's legacy stream,
// so one at a time), read by the host without synchronizing.
struct Status {
    u64 timeouts;
    u64 last_kind, last_seq, last_observed;
    u64 wait_ns[KINDS];
    u64 waits[KINDS];
    u64 aborts;  // waits that stopped on the step's abort word (review F1)
};
// A spin-folded consumer (`WW_DECODE_FUSE=hop`, native/decode_fuse.cuh)
// writes the same words through its own copy of these layouts.
static_assert(sizeof(Status) == sizeof(WwHopStatus) && KINDS == WW_HOP_KINDS &&
                  ACCUM_TIMEOUTS == WW_HOP_ACCUM_TIMEOUTS && ACCUM_WAIT_NS == WW_HOP_ACCUM_WAIT_NS &&
                  ACCUM_WAITS == WW_HOP_ACCUM_WAITS && ACCUM_ABORTS == WW_HOP_ACCUM_ABORTS &&
                  ACCUM_ABORT_EPOCH == WW_HOP_ACCUM_ABORT_EPOCH && ACCUM_WORDS > ACCUM_ABORT_EPOCH,
              "hop status / accumulator layouts");

struct DeviceState {
    int device = -1;
    // Resident-thread capacity (SMs x max threads per SM), read at init: the
    // bound for spin-folded consumers (`ds_hop_spin_fits`).
    u64 resident_threads = 0;
    char *landing[KINDS] = {};      // this device consumes: landing buffers
    u64 capacity[KINDS] = {};
    u64 *flags = nullptr;           // [(KINDS + 1) * FLAG_STRIDE], this device consumes
    unsigned *counters = nullptr;   // [KINDS * COUNTER_STRIDE], this device produces into the other's kind
    u64 *accum = nullptr;           // device-local poller totals
    Status *status_host = nullptr, *status_dev = nullptr;
    cudaStream_t side = nullptr;    // hop side stream (staging push), a registered reader stream
    cudaEvent_t fork = nullptr, side_done = nullptr;
    cudaEvent_t produced[KINDS] = {}; // event mode: recorded after producing into the other's kind
    bool side_pending = false;
};

struct HopState {
    DeviceState dev[2];
    u64 seq[2][KINDS] = {};         // [consumer index][kind]: last sequence number given to a producer
    u64 pending[2][KINDS] = {};     // producer enqueued, its wait not yet
    bool flag_mode = true;
    int timing = 0;
    u64 timeout_ns = 0;
    // Review F1: the current step's abort epoch (`ds_hop_step_begin`), never
    // 0 (the boot value of every device's abort word). Handed to every wait.
    std::atomic<unsigned> epoch{1};
    u64 violations = 0;             // waits refused because no producer was enqueued
    u64 skipped_waits = 0;          // test hook only
    int skip_kind = -1;             // test hook only: the next wait of this kind enqueues nothing
    int stall_kind = -1;            // test hook only: a wait of this kind spins to its bound
    u64 stall_after = 0;            // test hook only: waits of `stall_kind` to let through first
    u64 stalled_waits = 0;          // test hook only
};
HopState *g = nullptr;

int index_of(int device) {
    if (!g) return -1;
    for (int i = 0; i < 2; ++i) if (g->dev[i].device == device) return i;
    return -1;
}

struct Restore {
    int dev = -1;
    Restore() { cudaGetDevice(&dev); }
    ~Restore() { if (dev >= 0) cudaSetDevice(dev); }
};
#define HOP_TRY(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return int(e_); } while (0)

__device__ __forceinline__ u64 hop_now() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ u64 hop_ld_acquire(const u64 *p) {
    u64 v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void hop_st_release(u64 *p, u64 v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ bool hop_reached(u64 v, u64 want) { return (long long)(v - want) >= 0; }

struct Segment { const void *src; void *dst; u64 bytes; };
struct Segments { Segment s[2]; int n; };

// Every CTA has stored its share of the payload: the last CTA to arrive
// publishes `seq` (grid-barrier pattern with system-scope fences: the
// payload and the flag live on the consumer GPU). The counter lives on the
// producer and is reset before the flag store, so the next push on the same
// (in-order) stream starts from zero.
__device__ void hop_publish(u64 *flag, unsigned *counter, u64 seq) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {
            atomicExch(counter, 0u);
            __threadfence_system();
            hop_st_release(flag, seq);
        }
    }
}

// Byte-exact SM copy (16-byte vectors when both ends are 16-byte aligned,
// 4-byte words otherwise and for the tail): integer moves only, so the
// landed bytes are the source bytes. `flag` null: no publish (event mode).
template <bool Pdl>
__global__ void hop_push_kernel(const __grid_constant__ Segments segs, u64 *flag, unsigned *counter, u64 seq) {
    ww_pdl_wait<Pdl>();  // PDL: before the sources (upstream outputs) are read
    const u64 first = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    const u64 stride = u64(gridDim.x) * blockDim.x;
    for (int k = 0; k < segs.n; ++k) {
        const Segment s = segs.s[k];
        const u64 words = s.bytes / 4;
        u64 done = 0;
        if (((uintptr_t(s.src) | uintptr_t(s.dst)) & 15) == 0) {
            const u64 vecs = s.bytes / 16;
            const uint4 *src = static_cast<const uint4 *>(s.src);
            uint4 *dst = static_cast<uint4 *>(s.dst);
            for (u64 i = first; i < vecs; i += stride) dst[i] = src[i];
            done = vecs * 4;
        }
        const unsigned *src = static_cast<const unsigned *>(s.src);
        unsigned *dst = static_cast<unsigned *>(s.dst);
        for (u64 i = done + first; i < words; i += stride) dst[i] = src[i];
    }
    if (flag) hop_publish(flag, counter, seq);
    ww_pdl_trigger<Pdl>();
}

// A producing kernel already stored into the consumer's landing (earlier on
// this stream): publish. The kernel boundary orders those stores before this
// thread; the system fence makes them visible before the release.
template <bool Pdl>
__global__ void hop_signal_kernel(u64 *flag, u64 seq) {
    ww_pdl_wait<Pdl>();  // PDL: the producing kernel's landing stores are complete and visible before the release
    __threadfence_system();
    hop_st_release(flag, seq);
    ww_pdl_trigger<Pdl>();
}

// One CTA, one spinning lane: the consumer stream's wait. Tight for 4 us,
// then __nanosleep backoff capped at 256 ns. Bounded: on expiry the timeout
// is recorded (device total + host-mapped status page) and the kernel exits;
// the host fails the step at its end. Never traps.
//
// Review F1 (docs/notes/code-review-native-2026-12-13.md): the first wait of
// a step that times out stores the step's `epoch` into its device's abort
// word (`accum[ACCUM_ABORT_EPOCH]`, system-scope release). Every wait on the
// same device that has spun longer than `ABORT_AFTER_NS` (100 us) loads that
// word once per iteration (acquire; before that it loads only its flag, so a
// healthy wait costs what it did before F1: docs/notes/
// native-timeouts-2026-12-13-review.md, finding 2) and, when it holds this
// step's epoch, stops and is counted as aborted (`Status::aborts`), so the
// rest of a failed step no longer spins the full bound per wait. The host
// starts a new epoch per step (`ds_hop_step_begin`), so an abort never
// reaches a later step's waits; no reset launch is needed. Aborts are not
// timeouts: `ds_hop_counters` leaves them out (they follow a timeout of the
// same step on the same device, which fails that step).
template <bool Pdl>
__global__ void hop_poll_kernel(const u64 *flag, u64 want, u64 timeout_ns, int kind, u64 *accum,
                                Status *status, int timing, unsigned epoch) {
    ww_pdl_wait<Pdl, false>();  // PDL: wait first, then spin; no early trigger (native/pdl.cuh)
    if (threadIdx.x != 0) return;
    const u64 start = hop_now();
    unsigned sleep = 0;
    u64 v = hop_ld_acquire(flag);
    bool ok = true, aborted = false;
    while (!hop_reached(v, want)) {
        const u64 waited = hop_now() - start;
        if (waited > ABORT_AFTER_NS && hop_ld_acquire(accum + ACCUM_ABORT_EPOCH) == u64(epoch)) { aborted = true; break; }
        if (waited > timeout_ns) { ok = false; break; }
        if (waited > 4000) {
            __nanosleep(sleep);
            sleep = sleep < 256 ? sleep + 32 : 256;
        }
        v = hop_ld_acquire(flag);
    }
    if (!ok) {
        const u64 t = ++accum[ACCUM_TIMEOUTS];
        volatile Status *s = status;
        s->last_kind = u64(kind);
        s->last_seq = want;
        s->last_observed = v;
        __threadfence_system();
        s->timeouts = t;
        __threadfence_system();
        hop_st_release(accum + ACCUM_ABORT_EPOCH, u64(epoch));
    }
    if (aborted) {
        const u64 t = atomicAdd(&accum[ACCUM_ABORTS], 1ull) + 1;
        static_cast<volatile Status *>(status)->aborts = t;
        __threadfence_system();
    }
    if (timing) {
        const u64 ns = accum[ACCUM_WAIT_NS + kind] += hop_now() - start;
        const u64 n = accum[ACCUM_WAITS + kind] += 1;
        volatile Status *s = status;
        s->wait_ns[kind] = ns;
        s->waits[kind] = n;
    }
    ww_pdl_trigger<Pdl>();
}

// `interleave` (native/parallel_dense.cu, unpacked) with the two halves as
// separate pointers: the same stores, the peer half read from the landing.
template <bool Pdl>
__global__ void hop_interleave_split(const float *home, const float *peer, float *out, int half, int elements) {
    ww_pdl_wait<Pdl>();  // PDL: before the home half and the landed peer half are read
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    int token = i / half;
    size_t at = size_t(token) * 2 * half + i % half;
    out[at] = home[i];
    out[at + half] = peer[i];
    ww_pdl_trigger<Pdl>();
}

// `WW_DECODE_FUSE=hop`: the TP-return poller folded into the interleave.
// Every CTA spins on the flag first (`hop_poll_kernel`'s loop, thread 0, then
// a CTA barrier), then runs the stores above unchanged.
template <bool Pdl>
__global__ void hop_interleave_split(FuseSpin, const __grid_constant__ HopSpin spin, const float *home,
                                     const float *peer, float *out, int half, int elements) {
    ww_pdl_wait<Pdl, false>();  // PDL: wait first, then spin (as the poller), then the halves are read
    fuse_spin_cta(spin);
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    int token = i / half;
    size_t at = size_t(token) * 2 * half + i % half;
    out[at] = home[i];
    out[at + half] = peer[i];
    ww_pdl_trigger<Pdl>();
}
using InterleaveFn = void (*)(const float *, const float *, float *, int, int);
using InterleaveSpinFn = void (*)(FuseSpin, HopSpin, const float *, const float *, float *, int, int);

// Test-only: hold a stream for `ns` (identity tests' negative controls).
__global__ void hop_spin_kernel(u64 ns) {
    const u64 s = hop_now();
    while (hop_now() - s < ns) {}
}

int grid_for(u64 bytes, bool side) {
    const u64 vecs = (bytes + 15) / 16;
    u64 blocks = (vecs + 255) / 256;
    const u64 cap = side ? 32 : 64;  // the side push shares the GPU with the shared expert
    if (blocks < 1) blocks = 1;
    if (blocks > cap) blocks = cap;
    return int(blocks);
}

void free_device(DeviceState &d) {
    if (d.device < 0) return;
    cudaSetDevice(d.device);
    cudaDeviceSynchronize();
    for (auto &l : d.landing) if (l) { cudaFree(l); l = nullptr; }
    if (d.flags) cudaFree(d.flags);
    if (d.counters) cudaFree(d.counters);
    if (d.accum) cudaFree(d.accum);
    if (d.status_host) cudaFreeHost(d.status_host);
    if (d.side) ds_destroy_stream(d.side);
    if (d.fork) cudaEventDestroy(d.fork);
    if (d.side_done) cudaEventDestroy(d.side_done);
    for (auto &e : d.produced) if (e) cudaEventDestroy(e);
    d = DeviceState{};
}

cudaError_t enable_peer(int dev, int peer) {
    int ok = 0;
    auto e = cudaDeviceCanAccessPeer(&ok, dev, peer);
    if (e != cudaSuccess) return e;
    if (!ok) return cudaErrorPeerAccessUnsupported;
    if ((e = cudaSetDevice(dev)) != cudaSuccess) return e;
    e = cudaDeviceEnablePeerAccess(peer, 0);
    if (e == cudaErrorPeerAccessAlreadyEnabled) { cudaGetLastError(); return cudaSuccess; }
    return e;
}

cudaError_t init_device(DeviceState &d, int device, const u64 *capacity) {
    d.device = device;
    cudaError_t e = cudaSetDevice(device);
    for (int k = 0; k < KINDS && e == cudaSuccess; ++k) {
        if (!capacity[k]) continue;
        d.capacity[k] = (capacity[k] + 255) / 256 * 256;
        e = cudaMalloc(&d.landing[k], d.capacity[k]);
        if (e == cudaSuccess) e = cudaMemset(d.landing[k], 0, d.capacity[k]);
    }
    if (e == cudaSuccess) e = cudaMalloc(&d.flags, (KINDS + 1) * FLAG_STRIDE * sizeof(u64));
    if (e == cudaSuccess) e = cudaMemset(d.flags, 0, (KINDS + 1) * FLAG_STRIDE * sizeof(u64));
    if (e == cudaSuccess) e = cudaMalloc(&d.counters, KINDS * COUNTER_STRIDE * sizeof(unsigned));
    if (e == cudaSuccess) e = cudaMemset(d.counters, 0, KINDS * COUNTER_STRIDE * sizeof(unsigned));
    if (e == cudaSuccess) e = cudaMalloc(&d.accum, ACCUM_WORDS * sizeof(u64));
    if (e == cudaSuccess) e = cudaMemset(d.accum, 0, ACCUM_WORDS * sizeof(u64));
    if (e == cudaSuccess) e = cudaHostAlloc(&d.status_host, sizeof(Status), cudaHostAllocMapped | cudaHostAllocPortable);
    if (e == cudaSuccess) {
        std::memset(d.status_host, 0, sizeof(Status));
        e = cudaHostGetDevicePointer(reinterpret_cast<void **>(&d.status_dev), d.status_host, 0);
    }
    if (e == cudaSuccess) e = ds_create_stream(&d.side, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d.fork, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&d.side_done, cudaEventDisableTiming);
    for (int k = 0; k < KINDS && e == cudaSuccess; ++k)
        e = cudaEventCreateWithFlags(&d.produced[k], cudaEventDisableTiming);
    int sms = 0, per_sm = 0;
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (e == cudaSuccess) e = cudaDeviceGetAttribute(&per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, device);
    if (e == cudaSuccess) d.resident_threads = u64(sms) * u64(per_sm);
    return e;
}

bool valid(int consumer, int kind) { return g && kind >= 0 && kind < KINDS && index_of(consumer) >= 0; }
} // namespace

extern "C" int ds_hop_push(int consumer, int kind, int side, int n, const void *const *src,
                           const unsigned long long *offset, const unsigned long long *bytes);
extern "C" int ds_hop_wait(int consumer, int kind);

// Boot canary: each direction pushes a pattern into every allocated landing
// of the other device, the consumer waits (flag or event), and the host
// compares the landed bytes. Also loads every hop kernel on both devices
// (lazy module loading synchronizes the context on a first launch).
static int canary() {
    std::vector<unsigned> pattern(1024), back(1024);
    for (int c = 0; c < 2; ++c) {
        const int consumer = g->dev[c].device, producer = g->dev[1 - c].device;
        for (int k = 0; k < KINDS; ++k) {
            const u64 cap = g->dev[c].capacity[k];
            if (!cap) continue;
            const size_t n = std::min<size_t>(pattern.size(), cap / 4);
            for (size_t i = 0; i < n; ++i) pattern[i] = 0x9E3779B9u * unsigned(i + 1) ^ unsigned(c * 131 + k);
            void *src = nullptr;
            HOP_TRY(cudaSetDevice(producer));
            HOP_TRY(cudaMalloc(&src, n * 4));
            auto e = cudaMemcpy(src, pattern.data(), n * 4, cudaMemcpyHostToDevice);
            const void *srcs[1] = {src};
            const unsigned long long off[1] = {0}, len[1] = {n * 4};
            int rc = e == cudaSuccess ? ds_hop_push(consumer, k, k == 0, 1, srcs, off, len) : int(e);
            if (!rc) rc = ds_hop_wait(consumer, k);
            if (!rc) rc = int(cudaSetDevice(consumer));
            if (!rc) rc = int(cudaMemcpy(back.data(), g->dev[c].landing[k], n * 4, cudaMemcpyDeviceToHost));
            cudaSetDevice(producer);
            cudaDeviceSynchronize();
            cudaFree(src);
            if (rc) return rc;
            if (std::memcmp(back.data(), pattern.data(), n * 4) != 0) {
                std::fprintf(stderr, "hop fusion: boot canary mismatch (consumer %d, kind %d)\n", consumer, k);
                return int(cudaErrorUnknown);
            }
            HOP_TRY(cudaSetDevice(consumer));
            HOP_TRY(cudaMemset(g->dev[c].landing[k], 0, cap));
        }
        if (g->dev[1 - c].side_pending) {
            HOP_TRY(cudaSetDevice(producer));
            HOP_TRY(cudaStreamWaitEvent(ds_stream(), g->dev[1 - c].side_done, 0));
            g->dev[1 - c].side_pending = false;
        }
    }
    // Warm the kernels the canary did not launch, on both devices.
    for (int c = 0; c < 2; ++c) {
        HOP_TRY(cudaSetDevice(g->dev[c].device));
        hop_signal_kernel<false><<<1, 1, 0, ds_stream()>>>(g->dev[c].flags + SCRATCH_FLAG * FLAG_STRIDE, 1);
        HOP_TRY(cudaGetLastError());
        hop_interleave_split<false><<<1, 32, 0, ds_stream()>>>(nullptr, nullptr, nullptr, 1, 0);
        HOP_TRY(cudaGetLastError());
        if (g->flag_mode) {
            hop_poll_kernel<false><<<1, 32, 0, ds_stream()>>>(g->dev[c].flags + SCRATCH_FLAG * FLAG_STRIDE, 1,
                                                       g->timeout_ns, 0, g->dev[c].accum, g->dev[c].status_dev, 0,
                                                       g->epoch.load(std::memory_order_relaxed));
            HOP_TRY(cudaGetLastError());
        }
        // The PDL instantiations (`WW_PDL`, native/pdl.cuh) are separate
        // functions: load them here too, never first inside an armed step
        // while a poller spins.
        cudaFuncAttributes attr;
        HOP_TRY(cudaFuncGetAttributes(&attr, hop_push_kernel<true>));
        HOP_TRY(cudaFuncGetAttributes(&attr, hop_signal_kernel<true>));
        HOP_TRY(cudaFuncGetAttributes(&attr, static_cast<InterleaveFn>(hop_interleave_split<true>)));
        HOP_TRY(cudaFuncGetAttributes(&attr, hop_poll_kernel<true>));
        HOP_TRY(cudaDeviceSynchronize());
        if (g->dev[c].status_host->timeouts) return int(cudaErrorUnknown);
    }
    return 0;
}

// Allocate the landings (`capacity[kind]` bytes on EACH device: each GPU is
// the consumer of one link's staging/TP-input hops and of the other link's
// TP-return and collect hops), flags, counters and status pages; enable peer access both
// ways; optionally run the boot canary. Called once at boot, before warm-up.
extern "C" int ds_hop_init(int d0, int d1, const unsigned long long *capacity, unsigned long long timeout_ns,
                           int flag_mode, int timing, int run_canary) {
    if (g) return int(cudaErrorInvalidValue);
    if (d0 == d1 || !capacity) return int(cudaErrorInvalidValue);
    Restore restore;
    auto *s = new (std::nothrow) HopState;
    if (!s) return int(cudaErrorMemoryAllocation);
    s->flag_mode = flag_mode != 0;
    s->timing = timing;
    s->timeout_ns = timeout_ns;
    cudaError_t e = enable_peer(d0, d1);
    if (e == cudaSuccess) e = enable_peer(d1, d0);
    if (e == cudaSuccess) e = init_device(s->dev[0], d0, capacity);
    if (e == cudaSuccess) e = init_device(s->dev[1], d1, capacity);
    if (e == cudaSuccess) {
        g = s;
        if (run_canary) {
            if (int rc = canary()) e = cudaError_t(rc);
        }
    }
    if (e != cudaSuccess) {
        g = nullptr;
        free_device(s->dev[0]);
        free_device(s->dev[1]);
        delete s;
        return int(e);
    }
    return 0;
}

extern "C" int ds_hop_ready() { return g != nullptr; }

extern "C" void *ds_hop_landing(int consumer, int kind) {
    return valid(consumer, kind) ? g->dev[index_of(consumer)].landing[kind] : nullptr;
}
extern "C" unsigned long long ds_hop_capacity(int consumer, int kind) {
    return valid(consumer, kind) ? g->dev[index_of(consumer)].capacity[kind] : 0;
}

// Producer of hop (consumer, kind): copy `n` (<= 2) byte ranges into the
// consumer's landing at the given offsets (multiples of 256; byte counts
// multiples of 4), on the producer's legacy stream (`side` 0) or on its hop
// side stream (`side` 1, forked from the producer's legacy stream at this
// point, joined back by `ds_hop_join_side`). Nothing is enqueued when an
// argument or capacity check fails.
extern "C" int ds_hop_push(int consumer, int kind, int side, int n, const void *const *src,
                           const unsigned long long *offset, const unsigned long long *bytes) {
    if (!valid(consumer, kind) || n < 1 || n > 2) return int(cudaErrorInvalidValue);
    const int c = index_of(consumer), p = 1 - c;
    DeviceState &dc = g->dev[c], &dp = g->dev[p];
    if (g->pending[c][kind]) { ++g->violations; return int(cudaErrorInvalidValue); }
    Segments segs{};
    segs.n = n;
    u64 total = 0;
    for (int i = 0; i < n; ++i) {
        if (!src[i] || offset[i] % 256 || bytes[i] % 4 || offset[i] + bytes[i] > dc.capacity[kind])
            return int(cudaErrorInvalidValue);
        segs.s[i] = Segment{src[i], dc.landing[kind] + offset[i], bytes[i]};
        total += bytes[i];
    }
    Restore restore;
    HOP_TRY(cudaSetDevice(dp.device));
    cudaStream_t stream = ds_stream();
    if (side) {
        HOP_TRY(cudaEventRecord(dp.fork, stream));
        HOP_TRY(cudaStreamWaitEvent(dp.side, dp.fork, 0));
        stream = dp.side;
    }
    const u64 seq = g->seq[c][kind] + 1;
    ww_launch(WW_PDL_KERNEL(hop_push_kernel<Pdl>), grid_for(total, side), 256, 0, stream, segs,
              g->flag_mode ? dc.flags + kind * FLAG_STRIDE : nullptr, dp.counters + kind * COUNTER_STRIDE, seq);
    HOP_TRY(cudaGetLastError());
    g->seq[c][kind] = seq;  // consumed by an enqueued producer: never reused
    // From here an error must not leave the push reading a source the caller
    // may reuse: drain the stream it runs on.
    cudaError_t e = cudaSuccess;
    if (!g->flag_mode) e = cudaEventRecord(dp.produced[kind], stream);
    if (e == cudaSuccess && side) e = cudaEventRecord(dp.side_done, stream);
    if (e != cudaSuccess) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "Could not retire hop push (%d); terminating worker\n", int(e));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
        return int(e);
    }
    if (side) dp.side_pending = true;
    g->pending[c][kind] = seq;
    return 0;
}

// Producer of hop (consumer, kind) whose producing kernel already stored into
// the consumer's landing earlier on the producer's legacy stream: publish.
extern "C" int ds_hop_signal(int consumer, int kind) {
    if (!valid(consumer, kind)) return int(cudaErrorInvalidValue);
    const int c = index_of(consumer), p = 1 - c;
    if (g->pending[c][kind]) { ++g->violations; return int(cudaErrorInvalidValue); }
    Restore restore;
    HOP_TRY(cudaSetDevice(g->dev[p].device));
    const u64 seq = g->seq[c][kind] + 1;
    if (g->flag_mode) {
        ww_launch(WW_PDL_KERNEL(hop_signal_kernel<Pdl>), 1, 1, 0, ds_stream(), g->dev[c].flags + kind * FLAG_STRIDE, seq);
        HOP_TRY(cudaGetLastError());
    } else {
        HOP_TRY(cudaEventRecord(g->dev[p].produced[kind], ds_stream()));
    }
    g->seq[c][kind] = seq;
    g->pending[c][kind] = seq;
    return 0;
}

// Test hook (`ds_hop_test_stall_wait`): the sequence number a flag-mode wait
// of `kind` spins for. The armed wait asks for a number its producer never
// publishes (2^62 ahead: the cyclic `>=` stays false), so it spins to its
// bound and records a timeout exactly as for a lost signal, while the
// producer's data lands as usual. Unarmed: `want` unchanged.
static u64 test_want(int kind, u64 want) {
    if (g->stall_kind != kind) return want;
    if (g->stall_after) {
        --g->stall_after;
        return want;
    }
    g->stall_kind = -1;
    ++g->stalled_waits;
    return want + (1ull << 62);
}

// Consumer side of hop (consumer, kind), on the consumer's legacy stream: a
// one-CTA poller for the sequence number of the producer enqueued last (flag
// mode) or a wait on the producer's event (event mode). Refused (and
// counted) when no producer is pending: a poller is never enqueued before its
// producer, which is what makes the dependency graph acyclic (design §2.4).
extern "C" int ds_hop_wait(int consumer, int kind) {
    if (!valid(consumer, kind)) return int(cudaErrorInvalidValue);
    const int c = index_of(consumer), p = 1 - c;
    const u64 want = g->pending[c][kind];
    if (!want) { ++g->violations; return int(cudaErrorInvalidValue); }
    Restore restore;
    HOP_TRY(cudaSetDevice(g->dev[c].device));
    if (g->skip_kind == kind) {
        g->skip_kind = -1;
        ++g->skipped_waits;
    } else if (g->flag_mode) {
        ww_launch(WW_PDL_KERNEL(hop_poll_kernel<Pdl>), 1, 32, 0, ds_stream(), g->dev[c].flags + kind * FLAG_STRIDE, test_want(kind, want), g->timeout_ns,
                  kind, g->dev[c].accum, g->dev[c].status_dev, g->timing, g->epoch.load(std::memory_order_relaxed));
        HOP_TRY(cudaGetLastError());
    } else {
        HOP_TRY(cudaStreamWaitEvent(ds_stream(), g->dev[p].produced[kind], 0));
    }
    g->pending[c][kind] = 0;
    return 0;
}

// Join the producer's hop side stream back into its legacy stream (the push
// read arena memory on the side stream: the owner's legacy stream must wait
// for it before the slice can be handed out again). A no-op without an
// outstanding side push. On a failed wait the side stream is drained.
extern "C" int ds_hop_join_side(int producer) {
    const int p = index_of(producer);
    if (p < 0) return g ? int(cudaErrorInvalidValue) : 0;
    DeviceState &d = g->dev[p];
    if (!d.side_pending) return 0;
    Restore restore;
    cudaError_t e = cudaSetDevice(d.device);
    if (e == cudaSuccess) e = cudaStreamWaitEvent(ds_stream(), d.side_done, 0);
    if (e != cudaSuccess && cudaStreamSynchronize(d.side) != cudaSuccess) {
        std::fprintf(stderr, "Could not retire hop side stream (%d); terminating worker\n", int(e));
        ds_release_trace_exit(__FILE__, __LINE__);
    }
    d.side_pending = false;
    return int(e);
}

// `interleave` with split inputs, on the current device's stream.
extern "C" int ds_hop_interleave_split(const float *home, const float *peer, float *out, int half, int elements) {
    if (elements <= 0) return 0;
    ww_launch(WW_PDL_KERNEL(static_cast<InterleaveFn>(hop_interleave_split<Pdl>)), (elements + 255) / 256, 256, 0, ds_stream(), home, peer, out, half, elements);
    return int(cudaGetLastError());
}

// ---- `WW_DECODE_FUSE=hop` (native/decode_fuse.cuh) ----

// Whether a spin-folded consumer of `ctas` x `threads` keeps at least half
// of `device`'s resident-thread capacity free. A spinning consumer may wait
// on the other device, whose producer can need this device's SMs (the hop
// side-stream push of the staging, 32 CTAs x 256 threads, enqueued earlier);
// the one-CTA poller never held more than one block slot. With the bound the
// push and everything else that runs beside the consumer always find room.
extern "C" int ds_hop_spin_fits(int device, unsigned long long ctas, unsigned threads) {
    const int i = index_of(device);
    if (i < 0 || !g->dev[i].resident_threads) return 0;
    return ctas * threads * 2 <= g->dev[i].resident_threads ? 1 : 0;
}

// The consumer side of hop (consumer, kind) handed to the consumer's first
// kernel instead of a poller launch: `*taken` = 1 and `*out` = the poller's
// arguments for the sequence number of the producer enqueued last (the same
// `pending` check and bookkeeping as `ds_hop_wait`; the skip hook leaves
// `out->flag` null). `*taken` = 0 (nothing changed; call `ds_hop_wait`)
// when the group is not armed, in event mode, or during a recording.
extern "C" int ds_hop_wait_take(int consumer, int kind, HopSpin *out, int *taken) {
    *taken = 0;
    if (!valid(consumer, kind) || !out) return int(cudaErrorInvalidValue);
    if (!g->flag_mode || !ds_fuse_on(WW_FUSE_HOP)) return 0;
    if (ds_fuse_capturing()) {
        ds_fuse_decline(WW_FUSE_DECLINE_CAPTURE);
        return 0;
    }
    const int c = index_of(consumer);
    const u64 want = g->pending[c][kind];
    if (!want) { ++g->violations; return int(cudaErrorInvalidValue); }
    *out = HopSpin{};
    if (g->skip_kind == kind) {
        g->skip_kind = -1;
        ++g->skipped_waits;
    } else {
        out->flag = g->dev[c].flags + kind * FLAG_STRIDE;
        out->want = test_want(kind, want);
        out->timeout_ns = g->timeout_ns;
        out->accum = g->dev[c].accum;
        out->status = g->dev[c].status_dev;
        out->kind = static_cast<unsigned short>(kind);
        out->timing = static_cast<unsigned short>(g->timing);
        out->epoch = g->epoch.load(std::memory_order_relaxed);
    }
    g->pending[c][kind] = 0;
    *taken = 1;
    return 0;
}

// A handed-over wait that its consumer could not fold: the plain poller, on
// the current device's stream (the consumer's), exactly as `ds_hop_wait`
// would have launched it.
extern "C" int ds_hop_spin_launch(const HopSpin *s) {
    if (!s || !s->flag) return 0;
    ww_launch(WW_PDL_KERNEL(hop_poll_kernel<Pdl>), 1, 32, 0, ds_stream(), s->flag, s->want, s->timeout_ns, int(s->kind),
              s->accum, static_cast<Status *>(s->status), int(s->timing), s->epoch);
    return int(cudaGetLastError());
}

// The producer side of hop (consumer, kind) whose producing kernel stores
// into the consumer's landing on the producer's legacy stream, handed to that
// kernel: `*taken` = 1 and `*out` = the flag, the producer's last-CTA counter
// of this kind and the next sequence number, with the same checks and
// bookkeeping as `ds_hop_signal` (the producer is then pending). The caller
// launches the producer with the publish folded in, or the plain signal
// (`ds_hop_publish_launch`) right after it. `*taken` = 0 as for
// `ds_hop_wait_take`.
extern "C" int ds_hop_signal_take(int consumer, int kind, HopPublish *out, int *taken) {
    *taken = 0;
    if (!valid(consumer, kind) || !out) return int(cudaErrorInvalidValue);
    if (!g->flag_mode || !ds_fuse_on(WW_FUSE_HOP)) return 0;
    if (ds_fuse_capturing()) {
        ds_fuse_decline(WW_FUSE_DECLINE_CAPTURE);
        return 0;
    }
    const int c = index_of(consumer), p = 1 - c;
    if (g->pending[c][kind]) { ++g->violations; return int(cudaErrorInvalidValue); }
    const u64 seq = g->seq[c][kind] + 1;
    out->flag = g->dev[c].flags + kind * FLAG_STRIDE;
    out->counter = g->dev[p].counters + kind * COUNTER_STRIDE;
    out->seq = seq;
    g->seq[c][kind] = seq;
    g->pending[c][kind] = seq;
    *taken = 1;
    return 0;
}

// A handed-over signal that its producer could not fold: the plain signal
// kernel on the current device's stream (the producer's).
extern "C" int ds_hop_publish_launch(const HopPublish *p) {
    if (!p) return int(cudaErrorInvalidValue);
    ww_launch(WW_PDL_KERNEL(hop_signal_kernel<Pdl>), 1, 1, 0, ds_stream(), p->flag, p->seq);
    return int(cudaGetLastError());
}

// `ds_hop_interleave_split` after a handed-over TP-return wait (`spin`, null
// or a null flag: none): the spin folded into the interleave when it fits the
// residency bound, else the plain poller then the plain interleave.
extern "C" int ds_hop_interleave_split_spin(const HopSpin *spin, const float *home, const float *peer, float *out,
                                            int half, int elements) {
    const bool pending = spin && spin->flag;
    int device = 0;
    cudaGetDevice(&device);
    const unsigned long long ctas = (unsigned long long)(elements + 255) / 256;
    if (pending && elements > 0 && ds_hop_spin_fits(device, ctas, 256)) {
        ww_launch(WW_PDL_KERNEL(static_cast<InterleaveSpinFn>(hop_interleave_split<Pdl>)), (elements + 255) / 256, 256, 0,
                  ds_stream(), FuseSpin{}, *spin, home, peer, out, half, elements);
        if (cudaError_t e = cudaGetLastError()) return int(e);
        ds_fuse_count(WW_FUSE_HOP);
        return 0;
    }
    if (pending) {
        ds_fuse_decline(elements > 0 ? WW_FUSE_DECLINE_GRID : WW_FUSE_DECLINE_PATH);
        if (int e = ds_hop_spin_launch(spin)) return e;
    }
    return ds_hop_interleave_split(home, peer, out, half, elements);
}

// Load the fused instantiations of this unit on the current device (boot:
// lazy module loading would otherwise load them at their first launch,
// inside a decode step, possibly while a poller spins).
extern "C" int ds_hop_fuse_preload() {
    cudaFuncAttributes attr;
    HOP_TRY(cudaFuncGetAttributes(&attr, static_cast<InterleaveSpinFn>(hop_interleave_split<false>)));
    HOP_TRY(cudaFuncGetAttributes(&attr, static_cast<InterleaveSpinFn>(hop_interleave_split<true>)));
    return 0;
}

// Host view of the counters: timeouts summed over both status pages (pinned
// loads, no synchronization), waits refused for a missing producer, and the
// last timeout's (kind, seq, observed). Aborted waits (review F1) are NOT
// added: an abort only follows a timeout of the same step on the same
// device, which is counted first and fails that step (`hop::StepCheck`).
// Adding them failed the NEXT, healthy step whenever the early check had
// already seen the timeout and later pollers of the step aborted after it
// (docs/notes/native-timeouts-2026-12-13-review.md, finding 1). They are
// reported by `ds_hop_aborts`.
extern "C" int ds_hop_counters(unsigned long long *out /* [5] */) {
    if (!g || !out) return int(cudaErrorInvalidValue);
    u64 timeouts = 0;
    for (auto &d : g->dev) {
        const volatile Status *s = d.status_host;
        timeouts += s->timeouts;
    }
    out[0] = timeouts;
    out[1] = g->violations;
    const volatile Status *s = g->dev[0].status_host->timeouts ? g->dev[0].status_host : g->dev[1].status_host;
    out[2] = s->last_kind;
    out[3] = s->last_seq;
    out[4] = s->last_observed;
    return 0;
}

// Review F1: start the next step's abort epoch (`hop::clear_direct`, the
// decode-issuing thread's step start). Host only: the waits enqueued from
// here on carry the new epoch; an abort word still holding an earlier
// step's epoch never matches it. Skips 0 (the abort word's boot value).
extern "C" void ds_hop_step_begin() {
    if (!g) return;
    unsigned next = g->epoch.load(std::memory_order_relaxed) + 1;
    if (next == 0) next = 1;
    g->epoch.store(next, std::memory_order_relaxed);
}

// Poller wait totals for one kind (WW_STEP_TIMING): nanoseconds and waits,
// summed over both devices.
extern "C" int ds_hop_wait_stats(int kind, unsigned long long *ns, unsigned long long *waits) {
    if (!g || kind < 0 || kind >= KINDS) return int(cudaErrorInvalidValue);
    u64 a = 0, b = 0;
    for (auto &d : g->dev) {
        const volatile Status *s = d.status_host;
        a += s->wait_ns[kind];
        b += s->waits[kind];
    }
    *ns = a;
    *waits = b;
    return 0;
}

// Review F1: waits that stopped on the abort word, summed over both devices
// (`/metrics` `hop_fusion_aborts`; a folded spin counts once per CTA).
extern "C" unsigned long long ds_hop_aborts() {
    if (!g) return 0;
    u64 n = 0;
    for (auto &d : g->dev) n += reinterpret_cast<volatile Status *>(d.status_host)->aborts;
    return n;
}

// Test hooks (ignored GPU identity tests, mock tests).
// Review F1: `pollers` plain pollers, then `spinners` spin-folded interleaves
// of `ctas` CTAs each, on `consumer`'s legacy stream, all waiting on hop
// (consumer, kind) for a sequence number no producer will publish (the
// channel's last number + 2^40), at the current epoch. The host bookkeeping
// (`seq`, `pending`) is not touched. Synchronous: returns after the stream
// drained.
extern "C" int ds_hop_test_stale_waits(int consumer, int kind, int pollers, int spinners, int ctas) {
    if (!valid(consumer, kind) || pollers < 0 || spinners < 0 || ctas < 1) return int(cudaErrorInvalidValue);
    const int c = index_of(consumer);
    Restore restore;
    HOP_TRY(cudaSetDevice(consumer));
    HopSpin spin{};
    spin.flag = g->dev[c].flags + kind * FLAG_STRIDE;
    spin.want = g->seq[c][kind] + (1ull << 40);
    spin.timeout_ns = g->timeout_ns;
    spin.accum = g->dev[c].accum;
    spin.status = g->dev[c].status_dev;
    spin.kind = static_cast<unsigned short>(kind);
    spin.timing = 0;
    spin.epoch = g->epoch.load(std::memory_order_relaxed);
    for (int i = 0; i < pollers; ++i) {
        hop_poll_kernel<false><<<1, 32, 0, ds_stream()>>>(spin.flag, spin.want, spin.timeout_ns, kind, spin.accum,
                                                         static_cast<Status *>(spin.status), 0, spin.epoch);
        HOP_TRY(cudaGetLastError());
    }
    float *buf = nullptr;
    const int elements = ctas * 256, half = 128;
    if (spinners) HOP_TRY(cudaMalloc(&buf, size_t(elements) * 4 * sizeof(float)));
    cudaError_t e = cudaSuccess;
    for (int i = 0; i < spinners && e == cudaSuccess; ++i) {
        hop_interleave_split<false><<<ctas, 256, 0, ds_stream()>>>(FuseSpin{}, spin, buf, buf + elements,
                                                                   buf + 2 * elements, half, elements);
        e = cudaGetLastError();
    }
    const cudaError_t s = cudaStreamSynchronize(ds_stream());
    if (buf) cudaFree(buf);
    return int(e != cudaSuccess ? e : s);
}
extern "C" void ds_hop_test_skip_next_wait(int kind) { if (g) g->skip_kind = kind; }
extern "C" unsigned long long ds_hop_test_skipped_waits() { return g ? g->skipped_waits : 0; }
// Arm (`kind` >= 0) or disarm (-1) `test_want`: let `after` waits of `kind`
// through, then stall the next one to its bound.
extern "C" void ds_hop_test_stall_wait(int kind, unsigned long long after) {
    if (g) {
        g->stall_kind = kind;
        g->stall_after = after;
    }
}
extern "C" unsigned long long ds_hop_test_stalled_waits() { return g ? g->stalled_waits : 0; }
extern "C" unsigned long long ds_hop_test_pending(int consumer, int kind) {
    return valid(consumer, kind) ? g->pending[index_of(consumer)][kind] : 0;
}
extern "C" unsigned long long ds_hop_test_seq(int consumer, int kind) {
    return valid(consumer, kind) ? g->seq[index_of(consumer)][kind] : 0;
}
extern "C" void *ds_hop_test_side_stream(int device) {
    const int i = index_of(device);
    return i < 0 ? nullptr : static_cast<void *>(g->dev[i].side);
}
extern "C" int ds_hop_debug_spin(int device, unsigned long long ns) {
    Restore restore;
    HOP_TRY(cudaSetDevice(device));
    hop_spin_kernel<<<1, 1, 0, ds_stream()>>>(ns);
    return int(cudaGetLastError());
}
// Process teardown (tests): drain both devices, then free everything.
extern "C" void ds_hop_shutdown() {
    if (!g) return;
    Restore restore;
    for (auto &d : g->dev) free_device(d);
    delete g;
    g = nullptr;
}
