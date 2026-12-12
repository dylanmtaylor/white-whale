// Programmatic dependent launch on the decode step's same-stream kernel chains
// (`WW_PDL`, docs/notes/pdl-decode-2026-12-12.md).
//
// Every converted kernel is a template whose LAST template parameter is
// `bool Pdl`, and a call site names both instantiations through one
// expression: `ww_launch(WW_PDL_KERNEL(k<A, B, Pdl>), grid, block, smem,
// stream, args...)`. `ww_launch` launches `k<A, B, true>` with
// `cudaLaunchAttributeProgrammaticStreamSerialization` while the issuing
// thread is armed (`ds_pdl_arm`, once per decode step from src/pdl.rs), and
// `k<A, B, false>` with a plain `<<<>>>` otherwise. The choice is made at
// launch time, so no kernel reads a mode: the `Pdl = false` instantiation
// compiles to exactly the pre-PDL kernel (its SASS is byte-identical to the
// pre-PDL build's, tools/sass_diff.sh), and the `Pdl = true` one begins with
// `ww_pdl_wait<Pdl>()` (PTX `griddepcontrol.wait`, the
// `cudaGridDependencySynchronize()` of the runtime) and ends with
// `ww_pdl_trigger<Pdl>()` (`griddepcontrol.launch_dependents`,
// `cudaTriggerProgrammaticLaunchCompletion()`): nothing it reads or writes in
// global memory is touched before the predecessor grid has completed and its
// memory is visible. That makes the lever exact by construction: same
// kernels, same arithmetic, same order. The trigger only lets the successor
// be scheduled; the successor's own wait still waits for this grid's
// completion.
//
// Rules (checked by src/pdl.rs `tests::pdl_wait_placement_static_check` over
// the .cu/.cuh sources):
//   - every `__global__` definition named by a `ww_launch` call site is a
//     template whose last parameter is `bool Pdl`, and its body begins with
//     `ww_pdl_wait<Pdl>();` (`ww_pdl_wait<Pdl, false>();` in the hop poller);
//   - `ww_pdl_trigger<Pdl>();`, where present, is the last statement of the body,
//     or, for a kernel listed in src/pdl_tests.rs `EARLY_TRIGGER` (annotated
//     at its definition), the statement right after the wait;
//   - every `ww_launch` call site passes `WW_PDL_KERNEL(...)`, and every
//     converted kernel (or kernel selector) named in it takes `Pdl` as its last
//     template argument; everywhere else a converted kernel is named with
//     `false` there (plain launches, attribute queries);
//   - the attribute is set nowhere else (pdl.cu's probe excepted).
//
// Scope: only the legacy / current `ds_stream()` of an armed thread outside a
// prompt lane. Side streams forked from it keep plain launches unless they are
// the redirected `ds_stream()` itself (the HC side tail), where the same
// same-stream argument holds. Event waits, copies and memsets stay full
// dependencies: the attribute relaxes only a kernel -> kernel edge.
//
// `WW_PDL=check` (debug; only in `pdl-check` builds: the cargo feature
// `pdl-check`, which build.rs passes to nvcc as `-DWW_PDL_CHECK`; other builds
// refuse the value at boot and at runtime): every `Pdl = true` instantiation
// of a translation unit reads the TU's `ww_pdl_check_delay_ns` (a
// __constant__, synced from the host per device before the next launch
// through `ww_launch`). When non-zero the kernel triggers its dependents at
// entry (so they are scheduled as early as the hardware allows; not the hop
// poller, see `ww_pdl_wait`) and then, after its own wait, spins that many
// nanoseconds before its body: every producer's writes land late while its
// consumers are already resident. A consumer that read upstream data before
// its wait would read stale values, and the identity test
// (`cuda_pdl_decode_identity`) would see different tokens. With the waits in
// place the arms are bit-identical. A production build compiles none of it:
// no constant, no early trigger, no spin, no host-side sync.
#pragma once
#include <cuda_runtime.h>
#include <atomic>
#include <type_traits>
#include "stream.cuh"

// Armed PDL mode of this thread for the current decode step (0 off, 1 on,
// 2 check); written only by ds_pdl_arm / ds_pdl_disarm (native/pdl.cu).
extern thread_local int ds_pdl_armed;
// PDL launches issued by this thread since the last ds_pdl_arm.
extern thread_local unsigned long long ds_pdl_step_launches;
// Launches the driver refused with the attribute (re-issued plainly).
extern std::atomic<unsigned long long> ds_pdl_refused;
// Check-mode delay in ns every converted kernel should apply (0 = off; always
// 0 in a build without `WW_PDL_CHECK`, whose `ds_pdl_arm` never arms check).
extern std::atomic<unsigned> ds_pdl_check_ns;

#if defined(WW_PDL_CHECK)
// Per translation unit (each TU has its own copy of a static device symbol).
static __constant__ unsigned ww_pdl_check_delay_ns;
#endif

// PDL: wait before the first read (or write) of anything a predecessor grid
// touches. The first statement of every converted kernel, as
// `ww_pdl_wait<Pdl>();`; nothing at all in the `Pdl = false` instantiation.
// `EarlyTrigger` = false (hop pollers): no check-mode trigger at entry. A
// poller waits for the OTHER device, whose producer may need an SM of this
// device (the hop side-stream push); successors made resident before the
// poll is satisfied could hold those SMs. Pollers trigger after their spin.
template <bool Pdl, bool EarlyTrigger = true>
static __device__ __forceinline__ void ww_pdl_wait() {
#if defined(__CUDA_ARCH__)
    if constexpr (Pdl) {
#if defined(WW_PDL_CHECK)
        const unsigned delay = ww_pdl_check_delay_ns;
        if (EarlyTrigger && delay) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
        asm volatile("griddepcontrol.wait;" ::: "memory");
#if defined(WW_PDL_CHECK)
        if (delay) {
            unsigned long long t0, t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
            do {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            } while (t - t0 < delay);
        }
#endif
    }
#endif
}

// PDL: dependents may be scheduled. After this kernel's last global write,
// as `ww_pdl_trigger<Pdl>();`, or right after the wait for an `EARLY_TRIGGER`
// kernel (exact either way: a dependent's wait waits for this grid's
// completion); nothing in the `Pdl = false` instantiation.
template <bool Pdl>
static __device__ __forceinline__ void ww_pdl_trigger() {
#if defined(__CUDA_ARCH__)
    if constexpr (Pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#if defined(WW_PDL_CHECK)
// Host mirror of this TU's `ww_pdl_check_delay_ns` per device, and whether
// any device of this TU holds a non-zero delay (the fast exit: with check
// mode never used, a launch costs two relaxed loads here).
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
#else
static inline void ww_pdl_sync_check(cudaStream_t) {}
#endif

// Whether a launch on `stream` from this thread carries the attribute.
static inline bool ww_pdl_launch_armed(cudaStream_t stream) {
    return ds_pdl_armed != 0 && ds_prompt_lane < 0 && stream == ds_stream();
}

// The kernel argument of `ww_launch`: both instantiations of a converted
// kernel as one expression in which `Pdl` names the instantiation, e.g.
// `WW_PDL_KERNEL(qkv_prep<Pdl>)`, `WW_PDL_KERNEL(static_cast<Fn>(mx_sum<Pdl>))`
// or `WW_PDL_KERNEL(parallel_rms ? prepare<false, true, float, Pdl>
// : prepare<false, false, float, Pdl>)`. A generic lambda: `ww_launch`
// evaluates it with `std::false_type` (the plain kernel) or `std::true_type`
// (the PDL kernel); runtime operands are captured by reference.
#define WW_PDL_KERNEL(...)                                  \
    [&](auto ww_pdl_kind_) {                                \
        constexpr bool Pdl = decltype(ww_pdl_kind_)::value; \
        return __VA_ARGS__;                                 \
    }

// The launch-time choice: the PDL instantiation (and `attribute` = true) when
// a launch on `stream` from this thread carries the attribute, else the plain
// one. CPU-tested through `ds_pdl_select_test` (native/pdl.cu).
template <typename Pick>
static inline auto ww_pdl_select(Pick pick, cudaStream_t stream, bool &attribute) {
    attribute = ww_pdl_launch_armed(stream);
    return attribute ? pick(std::true_type{}) : pick(std::false_type{});
}

// A call site's preload slot for PDL kernel `k`, claimed on first sight (-1
// when a site yields more kernels than slots: it is then loaded every time).
constexpr int ww_pdl_preload_slots = 4;
static inline int ww_pdl_preload_slot(std::atomic<const void *> *kernels, const void *k) {
    for (int s = 0; s < ww_pdl_preload_slots; ++s) {
        const void *seen = kernels[s].load(std::memory_order_relaxed);
        if (seen == nullptr && kernels[s].compare_exchange_strong(seen, k, std::memory_order_relaxed)) return s;
        if (seen == k) return s;
    }
    return -1;
}

// Bit d set: device d is visible (`cudaGetDeviceCount`, read once; native/pdl.cu).
extern "C" unsigned ds_pdl_device_mask();

// Lazy module loading loads a function at its first launch and may
// synchronize the context then (native/hop.cu, canary). The PDL instantiation
// is a separate function whose first launch would fall inside an armed decode
// step, possibly while a hop poller spins on the same device. So each call
// site loads it (`cudaFuncGetAttributes`) on each device the first time the
// site runs there, beside its plain kernel's own first launch. Keyed by the
// PDL kernel the site picks now, not by the site alone: a runtime selector
// (`expand_prepare_kernel(v2, ...)`; `WW_EXPAND_PREPARE_V2` is switchable)
// yields another function after a flip, which is loaded then (review
// pdl-lean F1). Afterwards: a short slot scan of relaxed loads per launch.
template <typename Pick>
static inline void ww_pdl_preload(Pick pick) {
    static std::atomic<const void *> kernels[ww_pdl_preload_slots];
    static std::atomic<unsigned> loaded[ww_pdl_preload_slots];
    const void *k = reinterpret_cast<const void *>(pick(std::true_type{}));
    const int s = ww_pdl_preload_slot(kernels, k);
    const unsigned have = s >= 0 ? loaded[s].load(std::memory_order_relaxed) : 0u;
    if (have != 0 && have == ds_pdl_device_mask()) return;
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 32 || (have >> d & 1u)) return;
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, k) != cudaSuccess)
        cudaGetLastError();
    else if (s >= 0)
        loaded[s].fetch_or(1u << d, std::memory_order_relaxed);
}

// Launch like `pick(false_type)<<<grid, block, smem, stream>>>(args...)`, or,
// when armed, `pick(true_type)` with programmatic stream serialization.
// `pick` is a `WW_PDL_KERNEL(...)`. Errors are left for the call site's
// cudaGetLastError(), as with `<<<>>>`. A launch the driver refuses with the
// attribute is counted and re-issued plainly (the plain instantiation).
template <typename Pick, typename... A>
static inline void ww_launch(Pick pick, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, const A &...args) {
    ww_pdl_preload(pick);
    ww_pdl_sync_check(stream);
    bool attribute = false;
    const auto chosen = ww_pdl_select(pick, stream, attribute);
    if (attribute) {
        const auto kernel = chosen;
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
    const auto kernel = pick(std::false_type{});
    kernel<<<grid, block, smem, stream>>>(args...);
}
