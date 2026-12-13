// `WW_DECODE_FUSE` host state (native/decode_fuse.cuh,
// docs/notes/planning-gap-round2-2026-12-13.md section 8): the groups armed
// for this thread's decode step, the launches each group saved, the
// declines, the entry tail, and the entry sites' persistent counters.
#include "decode_fuse.cuh"
#include "stream.cuh"
#include <cstring>

thread_local unsigned ds_fuse_armed = 0;
thread_local FuseTail ds_fuse_tail;

namespace {
constexpr int GROUPS = 3;
thread_local unsigned long long step_saved[GROUPS] = {};
std::atomic<unsigned long long> total_saved[GROUPS];
std::atomic<unsigned long long> declined[WW_FUSE_DECLINES];
// Entry sites x (legacy, redirected stream), WW_FUSE_COUNTER_ROWS counters each.
constexpr int SITES = 3, COUNTER_STRIDE = WW_FUSE_COUNTER_ROWS;
int *counters[16] = {};
int group_index(unsigned group) { return group == WW_FUSE_PREP ? 0 : group == WW_FUSE_HOP ? 1 : 2; }
} // namespace

extern "C" int ds_dg_capturing();

bool ds_fuse_capturing() { return ds_dg_capturing() != 0; }

void ds_fuse_count(unsigned group) {
    const int g = group_index(group);
    ++step_saved[g];
    total_saved[g].fetch_add(1, std::memory_order_relaxed);
}

void ds_fuse_decline(int reason) {
    if (reason >= 0 && reason < WW_FUSE_DECLINES) declined[reason].fetch_add(1, std::memory_order_relaxed);
}

extern "C" int ds_dense_fuse_preload();
extern "C" int ds_hop_fuse_preload();
extern "C" int ds4_attn_fuse_preload();
extern "C" int ds_hc_fuse_preload();
extern "C" int ds_moe_fuse_preload();

// Boot, outside any decode step (idempotent): allocate the entry counters on
// `device` and load every fused instantiation there (lazy module loading
// would otherwise load each at its first launch, inside a decode step,
// possibly while a hop poller spins). 0 or a CUDA error code (dense units
// report -1).
extern "C" int ds_fuse_init(int device) {
    if (device < 0 || device >= 16) return int(cudaErrorInvalidValue);
    if (counters[device]) return 0;
    int old = 0;
    cudaGetDevice(&old);
    int *p = nullptr;
    const size_t bytes = size_t(SITES) * 2 * COUNTER_STRIDE * sizeof(int);
    int rc = int(cudaSetDevice(device));
    if (!rc) rc = ds_dense_fuse_preload();
    if (!rc) rc = ds_hop_fuse_preload();
    if (!rc) rc = ds4_attn_fuse_preload();
    if (!rc) rc = ds_hc_fuse_preload();
    if (!rc) rc = ds_moe_fuse_preload();
    if (!rc) rc = int(cudaMalloc(&p, bytes));
    if (!rc) rc = int(cudaMemset(p, 0, bytes));
    if (!rc) rc = int(cudaDeviceSynchronize());
    if (!rc) counters[device] = p;
    else if (p) cudaFree(p);
    cudaSetDevice(old);
    return rc;
}

int *ds_fuse_counter(int device, int site) {
    if (device < 0 || device >= 16 || site < 0 || site >= SITES || !counters[device]) return nullptr;
    const int slot = site * 2 + (ds_stream() != nullptr ? 1 : 0);
    return counters[device] + slot * COUNTER_STRIDE;
}

// Arm this thread for one decode step's target forward (`mask`: group bits);
// resets the step's counts. Disarm returns them through `out[3]`.
extern "C" void ds_fuse_arm(unsigned mask) {
    ds_fuse_armed = mask & (WW_FUSE_PREP | WW_FUSE_HOP | WW_FUSE_ENTRY);
    for (auto &n : step_saved) n = 0;
    ds_fuse_tail = FuseTail{};
}

extern "C" void ds_fuse_disarm(unsigned long long *out) {
    ds_fuse_armed = 0;
    ds_fuse_tail = FuseTail{};
    for (int g = 0; g < GROUPS; ++g) {
        if (out) out[g] = step_saved[g];
        step_saved[g] = 0;
    }
}

extern "C" unsigned ds_fuse_armed_mask() { return ds_fuse_armed; }

// out[0..3] launches saved per group (prep, hop, entry), out[3..6] declines
// (capture, grid, path), all steps.
extern "C" void ds_fuse_totals(unsigned long long *out) {
    for (int g = 0; g < GROUPS; ++g) out[g] = total_saved[g].load(std::memory_order_relaxed);
    for (int r = 0; r < WW_FUSE_DECLINES; ++r) out[GROUPS + r] = declined[r].load(std::memory_order_relaxed);
}

int ds_fuse_tail_set(const FuseTail &t) {
    ds_fuse_tail = FuseTail{};
    if (!ds_fuse_on(WW_FUSE_ENTRY)) return 0;
    if (ds_fuse_capturing()) {
        ds_fuse_decline(WW_FUSE_DECLINE_CAPTURE);
        return 0;
    }
    if (!ds_fuse_counter(t.device, 0)) {
        ds_fuse_decline(WW_FUSE_DECLINE_PATH);
        return 0;
    }
    ds_fuse_tail = t;
    ds_fuse_tail.consumed = 0;
    return 1;
}

FuseTail *ds_fuse_tail_claim(int device, int rows, int batch) {
    FuseTail &t = ds_fuse_tail;
    if (!t.launch || t.consumed || t.device != device || t.rows != rows || t.batch != batch) return nullptr;
    if (!ds_fuse_on(WW_FUSE_ENTRY) || ds_fuse_capturing()) return nullptr;
    return &t;
}

// After the projection: 1 when its split sum ran the registered consumer
// (the caller must not launch it), 0 otherwise (a registered tail that was
// not claimed counts as a path decline). Clears the tail either way.
extern "C" int ds_fuse_tail_finish() {
    const bool set = ds_fuse_tail.launch != nullptr;
    const int consumed = ds_fuse_tail.consumed;
    ds_fuse_tail = FuseTail{};
    if (set && !consumed) ds_fuse_decline(WW_FUSE_DECLINE_PATH);
    return consumed;
}

// Drop a registered tail without counting (an error path).
extern "C" void ds_fuse_tail_clear() { ds_fuse_tail = FuseTail{}; }
