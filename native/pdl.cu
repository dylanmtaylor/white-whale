// `WW_PDL` state, counters and the "honoured" probe
// (native/pdl.cuh, docs/notes/pdl-decode-2026-12-12.md).
#include "pdl.cuh"
#include <cstdint>

thread_local int ds_pdl_armed = 0;
thread_local unsigned long long ds_pdl_step_launches = 0;
std::atomic<unsigned long long> ds_pdl_refused{0};
std::atomic<unsigned> ds_pdl_check_ns{0};

// Arm this thread for one decode step: `mode` 0 off, 1 on, 2 check;
// `check_ns` the check-mode delay (used only when mode == 2). Resets the step's
// launch count. Called by src/pdl.rs once per decode step, on the inference
// thread, so every launch of that step sees one value.
extern "C" void ds_pdl_arm(int mode, unsigned check_ns) {
    ds_pdl_armed = (mode == 1 || mode == 2) ? mode : 0;
    ds_pdl_step_launches = 0;
    ds_pdl_check_ns.store(mode == 2 ? check_ns : 0u, std::memory_order_relaxed);
}

// End of the decode step: plain launches again; returns the step's PDL launches.
extern "C" unsigned long long ds_pdl_disarm() {
    ds_pdl_armed = 0;
    const unsigned long long n = ds_pdl_step_launches;
    ds_pdl_step_launches = 0;
    return n;
}

extern "C" unsigned long long ds_pdl_refused_launches() { return ds_pdl_refused.load(std::memory_order_relaxed); }

// Test hook: whether ww_launch on `ds_stream()` of this thread would carry the
// attribute now (the CPU plumbing test; no CUDA call).
extern "C" int ds_pdl_armed_mode() { return ds_pdl_armed; }

// ---- Probe: is the attribute honoured on this stream? ----------------------
// The primary triggers its dependents at entry, then spins `spin_ns` and stamps
// its end; the secondary (launched with the attribute) stamps its entry BEFORE
// its wait and its post-wait time after. Honoured: secondary entry < primary
// end (the secondary was scheduled while the primary ran); the post-wait stamp
// is always >= the primary's end (the wait). Not a production kernel: it is
// launched here directly, not through ww_launch.
namespace {
__device__ __forceinline__ unsigned long long probe_now() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void pdl_probe_primary(unsigned long long *stamps, unsigned long long spin_ns) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const unsigned long long t0 = probe_now();
    while (probe_now() - t0 < spin_ns) {}
    stamps[0] = probe_now();
}
__global__ void pdl_probe_secondary(unsigned long long *stamps) {
    const unsigned long long entry = probe_now();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    stamps[1] = entry;
    stamps[2] = probe_now();
    stamps[3] = stamps[0];  // read after the wait: the primary's stamp is visible
}
} // namespace

// out[0] = primary end, out[1] = secondary entry, out[2] = secondary post-wait,
// out[3] = primary end as read by the secondary (equals out[0]). `legacy`:
// 0 = a fresh non-blocking stream; 1 = the legacy default stream (the engine's
// decode stream), idle; 2 = legacy while a *blocking* stream (like a prompt
// lane, native/lanes.cu) is busy: a 4 x spin_ns kernel is enqueued on it before
// the primary, so both legacy launches carry a pending implicit dependency on
// it (review M2); 3 = legacy with a short blocking-stream kernel enqueued
// between the primary and the secondary (an interleaved lane launch: the
// secondary then depends on a kernel that itself waited for the primary).
namespace {
__global__ void pdl_probe_busy(unsigned long long spin_ns) {
    const unsigned long long t0 = probe_now();
    while (probe_now() - t0 < spin_ns) {}
}
} // namespace
extern "C" int ds_pdl_probe(int device, int legacy, unsigned long long spin_ns, unsigned long long *out) {
    cudaError_t rc = cudaSetDevice(device);
    if (rc != cudaSuccess) return int(rc);
    cudaStream_t stream = nullptr, lane = nullptr;
    if (!legacy && (rc = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess) return int(rc);
    if (legacy >= 2 && (rc = cudaStreamCreateWithFlags(&lane, cudaStreamDefault)) != cudaSuccess) return int(rc);
    unsigned long long *stamps = nullptr;
    rc = cudaMalloc(&stamps, 4 * sizeof(unsigned long long));
    if (rc == cudaSuccess) rc = cudaMemsetAsync(stamps, 0, 4 * sizeof(unsigned long long), stream);
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(stream);
    if (rc == cudaSuccess && legacy == 2) {
        pdl_probe_busy<<<1, 32, 0, lane>>>(4 * spin_ns);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess) {
        pdl_probe_primary<<<1, 32, 0, stream>>>(stamps, spin_ns);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess && legacy == 3) {
        pdl_probe_busy<<<1, 32, 0, lane>>>(spin_ns / 20);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess) {
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t config = {};
        config.gridDim = dim3(1);
        config.blockDim = dim3(32);
        config.stream = stream;
        config.attrs = attr;
        config.numAttrs = 1;
        rc = cudaLaunchKernelEx(&config, pdl_probe_secondary, stamps);
    }
    if (rc == cudaSuccess) rc = cudaStreamSynchronize(stream);
    if (rc == cudaSuccess)
        rc = cudaMemcpy(out, stamps, 4 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    if (stamps) cudaFree(stamps);
    if (lane) {
        cudaStreamSynchronize(lane);
        cudaStreamDestroy(lane);
    }
    if (stream) cudaStreamDestroy(stream);
    return int(rc);
}
