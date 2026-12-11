// Programmatic dependent launch on the decode step's same-stream kernel chains
// (`WW_PDL`, docs/notes/pdl-decode-2026-12-12.md).
//
// A kernel launched through `ww_launch` while the issuing thread is armed
// (`ds_pdl_arm`, once per decode step from src/pdl.rs) carries
// `cudaLaunchAttributeProgrammaticStreamSerialization`: its CTAs may be
// scheduled while its same-stream predecessor drains. Every kernel launched
// that way calls `ww_pdl_wait()` (PTX `griddepcontrol.wait`, the
// `cudaGridDependencySynchronize()` of the runtime) as the FIRST statement of
// its body, so nothing it reads or writes in global memory is touched before
// the predecessor grid has completed and its memory is visible. That makes the
// lever exact by construction: same kernels, same arithmetic, same order.
// Without the attribute `griddepcontrol.wait` returns at once, so one binary
// serves both arms. `ww_pdl_trigger()` (`griddepcontrol.launch_dependents`,
// `cudaTriggerProgrammaticLaunchCompletion()`) sits after a kernel's last
// global write; it only lets the successor be scheduled, the successor's own
// wait still waits for this grid's completion.
//
// Rules (checked by src/pdl.rs `tests::pdl_wait_placement_static_check` over
// the .cu/.cuh sources):
//   - every `__global__` definition named by a `ww_launch` call site begins
//     with `ww_pdl_wait();` (`ww_pdl_wait<false>();` in the hop poller);
//   - `ww_pdl_trigger();`, where present, is the last statement of the body;
//   - the attribute is set nowhere else (pdl.cu's probe excepted).
//
// Scope: only the legacy / current `ds_stream()` of an armed thread outside a
// prompt lane. Side streams forked from it keep plain launches unless they are
// the redirected `ds_stream()` itself (the HC side tail), where the same
// same-stream argument holds. Event waits, copies and memsets stay full
// dependencies: the attribute relaxes only a kernel -> kernel edge.
//
// `WW_PDL=check` (debug): every converted kernel of a translation unit reads
// the TU's `ww_pdl_check_delay_ns` (a __constant__, synced from the host per
// device before the next launch through `ww_launch`). When non-zero the kernel
// triggers its dependents at entry (so they are scheduled as early as the
// hardware allows; not the hop poller, see `ww_pdl_wait`) and then, after its
// own wait, spins that many nanoseconds
// before its body: every producer's writes land late while its consumers are
// already resident. A consumer that read upstream data before its wait would
// read stale values, and the identity test (`cuda_e2e_pdl_decode_identity`)
// would see different tokens. With the waits in place the arms are
// bit-identical.
#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include "stream.cuh"

// Armed PDL mode of this thread for the current decode step (0 off, 1 on,
// 2 check); written only by ds_pdl_arm / ds_pdl_disarm (native/pdl.cu).
extern thread_local int ds_pdl_armed;
// PDL launches issued by this thread since the last ds_pdl_arm.
extern thread_local unsigned long long ds_pdl_step_launches;
// Launches the driver refused with the attribute (re-issued plainly).
extern std::atomic<unsigned long long> ds_pdl_refused;
// Check-mode delay in ns every converted kernel should apply (0 = off).
extern std::atomic<unsigned> ds_pdl_check_ns;

// Per translation unit (each TU has its own copy of a static device symbol).
static __constant__ unsigned ww_pdl_check_delay_ns;

// PDL: wait before the first read (or write) of anything a predecessor grid
// touches. Must be the first statement of a kernel launched by ww_launch.
// `EarlyTrigger` = false (hop pollers): no check-mode trigger at entry. A
// poller waits for the OTHER device, whose producer may need an SM of this
// device (the hop side-stream push); successors made resident before the
// poll is satisfied could hold those SMs. Pollers trigger after their spin.
template <bool EarlyTrigger = true>
static __device__ __forceinline__ void ww_pdl_wait() {
#if defined(__CUDA_ARCH__)
    const unsigned delay = ww_pdl_check_delay_ns;
    if (EarlyTrigger && delay) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (delay) {
        unsigned long long t0, t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        do {
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        } while (t - t0 < delay);
    }
#endif
}

// PDL: dependents may be scheduled. Only after this kernel's last global write.
static __device__ __forceinline__ void ww_pdl_trigger() {
#if defined(__CUDA_ARCH__)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Host mirror of this TU's `ww_pdl_check_delay_ns` per device, and whether
// any device of this TU holds a non-zero delay (the default path's fast exit:
// with check mode never used, a launch costs two relaxed loads here).
static std::atomic<unsigned> ww_pdl_check_synced[16];
static std::atomic<bool> ww_pdl_check_any{false};

static inline void ww_pdl_sync_check(cudaStream_t stream) {
    const unsigned want = ds_pdl_check_ns.load(std::memory_order_relaxed);
    if (want == 0 && !ww_pdl_check_any.load(std::memory_order_relaxed)) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 16) return;
    if (ww_pdl_check_synced[d].load(std::memory_order_relaxed) == want) return;
    // Stream-ordered: kernels queued before this copy keep the old delay.
    if (cudaMemcpyToSymbolAsync(ww_pdl_check_delay_ns, &want, sizeof want, 0, cudaMemcpyHostToDevice, stream) !=
        cudaSuccess)
        return;
    ww_pdl_check_synced[d].store(want, std::memory_order_relaxed);
    bool any = false;
    for (auto &v : ww_pdl_check_synced) any = any || v.load(std::memory_order_relaxed) != 0;
    ww_pdl_check_any.store(any, std::memory_order_relaxed);
}

// Whether a launch on `stream` from this thread carries the attribute.
static inline bool ww_pdl_launch_armed(cudaStream_t stream) {
    return ds_pdl_armed != 0 && ds_prompt_lane < 0 && stream == ds_stream();
}

// Launch `kernel` like `kernel<<<grid, block, smem, stream>>>(args...)`, with
// programmatic stream serialization when armed. Errors are left for the call
// site's cudaGetLastError(), as with `<<<>>>`. A launch the driver refuses with
// the attribute is counted and re-issued without it.
template <typename... K, typename... A>
static inline void ww_launch(void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                             const A &...args) {
    ww_pdl_sync_check(stream);
    if (ww_pdl_launch_armed(stream)) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config = {};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = smem;
        config.stream = stream;
        config.attrs = attr;
        config.numAttrs = 1;
        if (cudaLaunchKernelEx(&config, kernel, args...) == cudaSuccess) {
            ++ds_pdl_step_launches;
            return;
        }
        cudaGetLastError();
        ds_pdl_refused.fetch_add(1, std::memory_order_relaxed);
    }
    kernel<<<grid, block, smem, stream>>>(args...);
}
