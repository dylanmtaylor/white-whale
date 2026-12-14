// `WW_DECODE_FUSE=<prep,hop,entry>` (docs/notes/planning-gap-round2-2026-12-13.md
// section 8): exact launch-fusion groups on the decode step. Only launch
// boundaries move; every value is computed by the same arithmetic in the
// same order as by the separate launches it replaces.
//
//   prep   `prepare -> mx_project`: the projection reads the FP32 input and
//          rounds it to BF16 per element (`mx_project(FuseRound, ...)`, the
//          `RoundB` B-operand path of `mx_project_tile`), instead of a
//          `prepare` launch that stores the rounded copy first.
//   hop    a hop poller (`hop_poll_kernel`) folds into its consumer, which
//          spins on the same flag word with the same `ld.acquire.sys` loop at
//          its start (`fuse_spin_cta`, one lane per CTA, then a CTA barrier);
//          a hop signal (`hop_signal_kernel`) folds into its producer
//          (`mx_sum(FusePublish, ...)`), whose CTAs publish with
//          `hop_push_kernel`'s last-CTA release (`fuse_publish`).
//   entry  `mx_sum -> consumer` for the per-layer entry consumers whose
//          grids are a few CTAs: the q norm (`normalize_rows_v2`), the HC
//          mix update (`mix_update`) and the router top-k
//          (`route_topk_kernel`). Every CTA sums its elements exactly as
//          `mx_sum`; the last CTA to finish (grid counter, fences as the
//          fused `mx_project`) then runs the consumer's body once per
//          consumer block, in block order.
//
// Every fused kernel is a new overload (tag `FuseRound`, `FuseSpin`,
// `FusePublish`, `FuseSum`); the kernels it replaces are unchanged (their
// SASS is byte-identical, tools/sass_diff.py). Every fused kernel is launched
// through `ww_launch` and carries the PDL wait as its first statement and
// the trigger as its last (a spin-folded consumer waits like the poller,
// `ww_pdl_wait<Pdl, false>`, i.e. no check-mode early trigger).
//
// Host state: the groups armed for this thread's decode step (`ds_fuse_arm`,
// src/decode_fuse.rs, the same window as `WW_PDL`), the launches each group
// saved, the declines, and the entry tail (`FuseTail`) a caller registers
// before the projection whose `mx_sum` it extends.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <atomic>
#include <cstddef>
#include <cstdint>

// Group bits (src/decode_fuse.rs `Groups`).
constexpr unsigned WW_FUSE_PREP = 1u, WW_FUSE_HOP = 2u, WW_FUSE_ENTRY = 4u;
// Decline reasons (`/metrics` decode_fuse_declined_*).
constexpr int WW_FUSE_DECLINE_CAPTURE = 0;  // decode-graph recording (hop, entry)
constexpr int WW_FUSE_DECLINE_GRID = 1;     // a spin consumer above the residency bound
constexpr int WW_FUSE_DECLINE_PATH = 2;     // the projection took a path without the fused kernel
constexpr int WW_FUSE_DECLINES = 3;

// A hop wait handed to its consumer (`ds_hop_wait_take`): the poller's
// arguments. `flag` null: nothing to wait for (the identity tests' skip hook).
struct HopSpin {
    const unsigned long long *flag;
    unsigned long long want;
    unsigned long long timeout_ns;
    unsigned long long *accum;   // the device's poller totals (native/hop.cu layout)
    void *status;                // the device's host-mapped status page (native/hop.cu `Status`)
    unsigned short kind;
    unsigned short timing;
    unsigned epoch;              // the step's abort epoch (review F1, native/hop.cu `hop_poll_kernel`)
};
// A hop signal handed to its producer (`ds_hop_signal_take`): the flag on the
// consumer, the producer's last-CTA counter for this kind (zero between
// launches), the sequence number to publish.
struct HopPublish {
    unsigned long long *flag;
    unsigned *counter;
    unsigned long long seq;
};

struct FuseRound {};
struct FuseSpin {};
struct FusePublish {};
struct FuseSum {};

// native/hop.cu's accumulator and status layouts (the poller writes them;
// a spin-folded consumer writes the same words).
constexpr int WW_HOP_ACCUM_TIMEOUTS = 0;
constexpr int WW_HOP_ACCUM_WAIT_NS = 1;
constexpr int WW_HOP_KINDS = 4;
constexpr int WW_HOP_ACCUM_WAITS = 1 + WW_HOP_KINDS;
constexpr int WW_HOP_ACCUM_ABORTS = 1 + 2 * WW_HOP_KINDS;
constexpr int WW_HOP_ACCUM_ABORT_EPOCH = 16;
// Waits read the abort word only after spinning this long (native/hop.cu
// `ABORT_AFTER_NS`).
constexpr unsigned long long WW_HOP_ABORT_AFTER_NS = 100000;
struct WwHopStatus {
    unsigned long long timeouts;
    unsigned long long last_kind, last_seq, last_observed;
    unsigned long long wait_ns[WW_HOP_KINDS];
    unsigned long long waits[WW_HOP_KINDS];
    unsigned long long aborts;
};

#if defined(__CUDACC__)
__device__ __forceinline__ unsigned long long fuse_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ unsigned long long fuse_ld_acquire(const unsigned long long *p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void fuse_st_release(unsigned long long *p, unsigned long long v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// `hop_poll_kernel`'s wait (native/hop.cu), run by thread 0 of every CTA of
// the consumer, then a CTA barrier: the same `ld.acquire.sys` of the same
// flag word until the cyclic `>=` holds, tight for 4 us, then `__nanosleep`
// backoff capped at 256 ns, bounded by the same timeout. A timeout is
// recorded as the poller records it (device total, now atomic because
// several CTAs may record; status page), and the CTA proceeds as the
// poller's successor did. Only the grid's first CTA adds to the wait totals
// (`WW_STEP_TIMING`), so a consumer counts one wait as the poller did. The
// poller's abort word (review F1) the same way: read once per iteration
// after `WW_HOP_ABORT_AFTER_NS` of spinning, stored by a CTA that timed out,
// counted per aborted CTA (`ds_hop_aborts`, not a timeout).
__device__ __forceinline__ void fuse_spin_cta(const HopSpin &s) {
    if (s.flag && threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        const unsigned long long start = fuse_now();
        unsigned sleep = 0;
        unsigned long long v = fuse_ld_acquire(s.flag);
        unsigned long long *abort = s.accum + WW_HOP_ACCUM_ABORT_EPOCH;
        bool ok = true, aborted = false;
        while ((long long)(v - s.want) < 0) {
            const unsigned long long waited = fuse_now() - start;
            if (waited > WW_HOP_ABORT_AFTER_NS && fuse_ld_acquire(abort) == (unsigned long long)s.epoch) {
                aborted = true;
                break;
            }
            if (waited > s.timeout_ns) {
                ok = false;
                break;
            }
            if (waited > 4000) {
                __nanosleep(sleep);
                sleep = sleep < 256 ? sleep + 32 : 256;
            }
            v = fuse_ld_acquire(s.flag);
        }
        volatile WwHopStatus *st = static_cast<WwHopStatus *>(s.status);
        if (!ok) {
            const unsigned long long t = atomicAdd(&s.accum[WW_HOP_ACCUM_TIMEOUTS], 1ull) + 1;
            st->last_kind = (unsigned long long)s.kind;
            st->last_seq = s.want;
            st->last_observed = v;
            __threadfence_system();
            st->timeouts = t;
            __threadfence_system();
            fuse_st_release(abort, (unsigned long long)s.epoch);
        }
        if (aborted) {
            st->aborts = atomicAdd(&s.accum[WW_HOP_ACCUM_ABORTS], 1ull) + 1;
            __threadfence_system();
        }
        if (s.timing && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
            const unsigned long long ns = s.accum[WW_HOP_ACCUM_WAIT_NS + s.kind] += fuse_now() - start;
            const unsigned long long n = s.accum[WW_HOP_ACCUM_WAITS + s.kind] += 1;
            st->wait_ns[s.kind] = ns;
            st->waits[s.kind] = n;
        }
    }
    __syncthreads();
}

// `hop_publish` (native/hop.cu, the push kernel's tail): every CTA has stored
// its share; the last CTA to arrive publishes `seq` with a system-scope
// release after a system fence, and resets the counter first.
__device__ __forceinline__ void fuse_publish(const HopPublish &p) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned prev = atomicAdd(p.counter, 1u);
        if (prev == gridDim.x - 1) {
            atomicExch(p.counter, 0u);
            __threadfence_system();
            fuse_st_release(p.flag, p.seq);
        }
    }
}

// `mx_sum`'s body (native/mxfp8.cuh calls this too): element i of the
// ordered split sum, from 0.f in split order 0..splits-1, rounded to BF16
// when `round`.
__device__ __forceinline__ void fuse_sum_elem(const float *parts, float *result, size_t count, int splits,
                                              bool round) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        float v = 0;
        for (int k = 0; k < splits; ++k) v += parts[size_t(k) * count + i];
        result[i] = round ? __bfloat162float(__float2bfloat16_rn(v)) : v;
    }
}

// "Last CTA of a group of `n`" (the fused `mx_project`'s pattern): true in
// exactly one of the `n` CTAs that count on `counter`, after every one of
// their stores before the call is visible to it (fence, counter atomic,
// fence). The counter is zero between launches: the last CTA resets it.
__device__ __forceinline__ bool fuse_last_cta(int *counter, int n) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(counter, 1) == n - 1;
        if (last) atomicExch(counter, 0);
    }
    __syncthreads();
    if (!last) return false;
    __threadfence();
    return true;
}
#endif  // __CUDACC__

// ---- host side (native/decode_fuse.cu) ----
#include "stream.cuh"
// This thread's armed groups for the current decode step (0: none).
extern thread_local unsigned ds_fuse_armed;
// Whether `group` may fuse a launch issued now on `ds_stream()` by this
// thread (armed, outside a prompt lane). Capture is checked by the caller
// where it matters (`ds_fuse_capturing`). Two thread-local loads.
static inline bool ds_fuse_on(unsigned group) { return (ds_fuse_armed & group) != 0 && ds_prompt_lane < 0; }
bool ds_fuse_capturing();
// Entry-site counters per (site, stream): this many, one per row of the
// q norm's per-row groups (`entry` declines a larger batch).
constexpr int WW_FUSE_COUNTER_ROWS = 4096;
// The entry consumers' row caps: the router's last CTA runs 8 warps, one
// token each (the separate kernel's single block for <= 8 tokens); the mix
// update runs every token in one 64-thread group of a single CTA (<= 16).
constexpr int WW_FUSE_ROUTE_ROWS = 8;
constexpr int WW_FUSE_MIX_ROWS = 16;
// One launch saved by `group` (per step and in total).
void ds_fuse_count(unsigned group);
void ds_fuse_decline(int reason);
// Persistent last-CTA counter of an entry site on `device` (0 = q norm,
// 1 = router, 2 = HC mix), one per (site, legacy / redirected stream);
// null before `ds_fuse_init` (the entry group then declines).
int *ds_fuse_counter(int device, int site);
// Whether a spin-folded consumer of `ctas` x `threads` stays within the
// residency bound on `device` (native/hop.cu: half the device's resident
// threads, so the hop side-stream push always finds room).
extern "C" int ds_hop_spin_fits(int device, unsigned long long ctas, unsigned threads);
extern "C" int ds_hop_spin_launch(const HopSpin *s);
extern "C" int ds_hop_publish_launch(const HopPublish *p);

// The entry tail: registered by the consumer's `*_tail` entry point before
// the projection, claimed by `ds_project` at its plain split-sum launch when
// the shape matches, then finished by the caller (`ds_fuse_tail_finish`).
struct FuseTail;
using FuseTailLaunch = int (*)(const FuseTail &, const float *parts, float *y, size_t count, int splits, bool round);
struct FuseTail {
    FuseTailLaunch launch = nullptr;
    int device = -1, rows = 0, batch = 0;
    int consumed = 0;
    const void *p[6] = {};
    int i[2] = {};
};
extern thread_local FuseTail ds_fuse_tail;
// The fast check before a claim (one thread-local load).
static inline bool ds_fuse_tail_launchable() { return ds_fuse_tail.launch != nullptr; }
// Register a tail (returns 1) when the entry group is on and not recording.
int ds_fuse_tail_set(const FuseTail &t);
// The tail for a split sum of `rows` x `batch` on `device`, or null.
FuseTail *ds_fuse_tail_claim(int device, int rows, int batch);
