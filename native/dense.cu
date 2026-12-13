#include "env_flag.cuh"
#include <cstring>
#include "stream.cuh"
thread_local cudaStream_t ds_capture_streams[16] = {};
#include <unordered_set>
#include <mutex>
#include <atomic>
#include <cstdlib>
// Rust owns descriptors and model ordering. This unit implements dense
// projections with cuBLAS.
#include "head.cuh"
#include "mxfp8.cuh"
#include "dense_grouped.cuh"
#include <algorithm>
#include <cstdio>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
#include <new>

static thread_local char error_message[256];
extern "C" const char *ds_dense_error() { return error_message; }
#define CUDA(call)                                                             \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != cudaSuccess) {                                                    \
      snprintf(error_message, sizeof(error_message), "%s: %s", #call,          \
               cudaGetErrorString(e));                                         \
      return -1;                                                               \
    }                                                                          \
  } while (0)
#define BLAS(call)                                                             \
  do {                                                                         \
    auto e = (call);                                                           \
    if (e != CUBLAS_STATUS_SUCCESS) {                                          \
      snprintf(error_message, sizeof(error_message), "%s: %s", #call,          \
               cublasGetStatusString(e));                                      \
      return -1;                                                               \
    }                                                                          \
  } while (0)
// Every reallocation of a projection scratch buffer moves an address that a
// captured decode graph may hold (native/decode_graph.cu).
static std::atomic<unsigned long long> dense_scratch_epoch{0};
extern "C" unsigned long long ds_dense_scratch_epoch() {
  return dense_scratch_epoch.load(std::memory_order_relaxed);
}
struct Buffer {
  void *ptr = nullptr;
  size_t cap = 0;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  // `malloc_oom` (optional): set to 1 when the cudaMalloc itself was refused
  // (cudaErrorMemoryAllocation). The old allocation is already freed then
  // (ptr null, cap 0) and nothing was submitted, so the caller may release
  // memory and call again (ds_dense_prepare, docs/prefill-scratch-recovery).
  int resize(size_t bytes, int *malloc_oom = nullptr) {
    if (cap >= bytes)
      return 0;
    if (ptr) {
      // Only a reallocation retires an address a graph could have captured.
      dense_scratch_epoch.fetch_add(1, std::memory_order_relaxed);
      CUDA(cudaFree(ptr));
      ptr = nullptr;
      cap = 0;
    }
    auto allocated = cudaMalloc(&ptr, bytes);
    if (allocated == cudaErrorMemoryAllocation && cudaPeekAtLastError() == allocated)
      cudaGetLastError();
    if (allocated != cudaSuccess) {
      ptr = nullptr;
      if (malloc_oom && allocated == cudaErrorMemoryAllocation) *malloc_oom = 1;
    }
    CUDA(allocated);
    cap = bytes;
    return 0;
  }
};
#include "prefill_dense.cuh"
struct Context {
  prefill_dense::Executor lt;
  bool wide_mx = false;
  bool wide_blas = false;
  // One-shot: the next ds_project writes BF16 (`y` points to BF16 storage).
  bool y_bf16 = false;
  // One-shot: the next ds_project_groups reads BF16 input (`x` points to BF16).
  bool x_bf16 = false;
  // One-shot: the next ds_project's input is the previous call's (unchanged).
  bool reuse_input = false;
  int device;
  cublasHandle_t blas = nullptr;
  Buffer input, short_input, output, partial, counters;
  // `WW_CUBLAS_WORKSPACE_MIB` (ds_dense_set_workspace): an engine-owned
  // cuBLAS workspace, allocated through the tracked cudaMalloc wrapper so the
  // meminfo accounting sees it. Empty: cuBLAS uses its own default pool.
  Buffer workspace;
  // Device bytes that disappeared across cublasCreate (driver free before -
  // after, 2 MiB pages; another process allocating meanwhile adds to it).
  // -1: not measured.
  long long create_bytes = -1;
  // `WW_PROMPT_LANES=2`: the prompt lane this context belongs to (-1 =
  // untagged). A context used by the other lane is a cross-lane alias of its
  // scratch and fails the projection (ds_prompt_lane_check).
  int lane_tag = -1;
  // Destroyed before the members, so the handle never outlives `workspace`.
  ~Context() {
    if (blas)
      cublasDestroy(blas);
  }
};
#define LANE_CHECK(c)                                                          \
  do {                                                                         \
    if (ds_prompt_lane_check((c)->lane_tag)) {                                 \
      snprintf(error_message, sizeof(error_message),                           \
               "dense context of prompt lane %d used by lane %d",              \
               (c)->lane_tag, ds_prompt_lane);                                 \
      return -1;                                                               \
    }                                                                          \
  } while (0)
extern "C" void ds_dense_set_lane(void *ctx, int lane) { if (ctx) static_cast<Context *>(ctx)->lane_tag = lane; }
extern "C" void ds_dense_reuse_input_once(void *ctx) { if (ctx) static_cast<Context *>(ctx)->reuse_input = true; }
extern "C" void ds_dense_reuse_input_clear(void *ctx) { if (ctx) static_cast<Context *>(ctx)->reuse_input = false; }
// Startup check (docs/notes/portability-2026-12-09.md): exactly two visible CUDA devices, both RTX PRO 6000
// Blackwell (sm_120), the same test ds_dense_create applies per device. Property queries only: no
// context is created on any device, so a wrongly selected card (e.g. the desktop GPU) is only enumerated.
extern "C" int ds_check_inference_devices() {
  int count = 0;
  CUDA(cudaGetDeviceCount(&count));
  if (count != 2) {
    snprintf(error_message, sizeof(error_message),
             "%d CUDA device(s) visible, the engine needs exactly 2", count);
    return -1;
  }
  for (int device = 0; device < count; ++device) {
    cudaDeviceProp gpu{};
    CUDA(cudaGetDeviceProperties(&gpu, device));
    if (!std::strstr(gpu.name, "RTX PRO 6000") || gpu.major != 12 ||
        gpu.minor != 0) {
      snprintf(error_message, sizeof(error_message),
               "CUDA device %d (%s, sm_%d%d) is not an RTX PRO 6000 Blackwell (sm_120)",
               device, gpu.name, gpu.major, gpu.minor);
      return -1;
    }
  }
  return 0;
}
extern "C" int ds_dense_create(int device, void **out) {
  CUDA(cudaSetDevice(device));
  cudaDeviceProp gpu{};
  CUDA(cudaGetDeviceProperties(&gpu, device));
  if (!std::strstr(gpu.name, "RTX PRO 6000") || gpu.major != 12 ||
      gpu.minor != 0) {
    snprintf(error_message, sizeof(error_message),
             "CUDA device %d (%s) is not an RTX PRO 6000 Blackwell", device,
             gpu.name);
    return -1;
  }
  auto c = new (std::nothrow) Context{};
  if (!c)
    return -1;
  c->device = device;
  const char *wide = ds_getenv_flag("WW_PREFILL_LT");
  c->wide_mx = wide && std::strcmp(wide, "1") == 0;
  const char *wide_blas = ds_getenv_flag("WW_PREFILL_BLAS");
  c->wide_blas = wide_blas && std::strcmp(wide_blas, "1") == 0;
  // cuBLAS allocates its default workspace pool inside cublasCreate (64 MiB
  // per handle with cuBLAS 13.1 on this GPU), outside the tracked wrappers.
  // Measure it, so the boot log names the untracked bytes of every context.
  size_t free_before = 0, free_after = 0, total = 0;
  const bool measured = cudaMemGetInfo(&free_before, &total) == cudaSuccess;
  auto e = cublasCreate(&c->blas);
  if (e != CUBLAS_STATUS_SUCCESS) {
    delete c;
    snprintf(error_message, sizeof(error_message), "cublasCreate status %d",
             (int)e);
    return -1;
  }
  if (measured && cudaMemGetInfo(&free_after, &total) == cudaSuccess)
    c->create_bytes = (long long)free_before - (long long)free_after;
  else
    cudaGetLastError();
  *out = c;
  return 0;
}
extern "C" long long ds_dense_create_bytes(const Context *c) {
  return c ? c->create_bytes : -1;
}
// `WW_CUBLAS_WORKSPACE_MIB`: give the handle an engine-owned workspace of
// `bytes` (tracked cudaMalloc). cublasSetStream resets a handle to the
// default pool, so ds_project re-applies it after every cublasSetStream.
// Only once per context, before its first GEMM.
extern "C" int ds_dense_set_workspace(Context *c, size_t bytes) {
  if (!c || !bytes || c->workspace.ptr) {
    snprintf(error_message, sizeof(error_message),
             "cuBLAS workspace: invalid request (%zu bytes, already set: %d)", bytes,
             c && c->workspace.ptr ? 1 : 0);
    return -1;
  }
  CUDA(cudaSetDevice(c->device));
  if (c->workspace.resize(bytes))
    return -1;
  BLAS(cublasSetWorkspace(c->blas, c->workspace.ptr, c->workspace.cap));
  return 0;
}
extern "C" void ds_dense_destroy(Context *c) {
  cudaSetDevice(c->device);
  delete c;
}
// Deferred, stream-ordered frees. A plain cudaFree only waits for the legacy
// null stream's issued work on this device; a peer device's copy engine that
// was ordered before this stream's event waits can still be touching the
// buffer (Xid 31 CE faults on long prompts after decode). cudaFreeAsync of
// cudaMalloc memory returns it to the device's never-trimmed mempool instead
// of the driver (cudaMalloc then runs out of memory). So: record an event on
// the null stream at drop time and cudaFree the buffer once that event has
// completed, which is checked on every later free and allocation.
#include <chrono>
#include <mutex>
#include <vector>
namespace {
// `peer` (WW_FREE_ALL_DEVICES=1): an event on the other GPU's null stream,
// so a buffer the peer still reads over P2P (peer kernels, peer-side pulls)
// is not freed under it. Without it a freed pool buffer could still be read by
// the other GPU (Xid 31 GPC FAULT_PDE when transient pools were trimmed).
// `more` (WW_FREE_BATCH=1, `ds_free_batch`): further buffers retired behind
// the same all-stream fence; freed together with `ptr`.
struct DeferredFree { void *ptr; cudaEvent_t done; cudaEvent_t peer = nullptr; std::vector<void *> more{}; };
bool free_all_devices() {
  static const bool on = [] { const char *v = ds_getenv_flag("WW_FREE_ALL_DEVICES"); return v && v[0] == '1'; }();
  return on;
}
// A destructor cannot report an unknown device or an undrained reader.
void require_retirement(cudaError_t status, const char *where) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "Could not retire plain CUDA memory (%s, error %d); terminating worker\n",
                 where, int(status));
    ds_release_trace_exit(__FILE__, __LINE__);
  }
}
int device_count() {
  static const int n = [] {
    int count = 0;
    require_retirement(cudaGetDeviceCount(&count), "visible devices");
    return count;
  }();
  return n;
}
cudaError_t record_retirement(int device, cudaEvent_t *event) {
  cudaEvent_t created;
  auto rc = cudaEventCreateWithFlags(&created, cudaEventDisableTiming);
  if (rc != cudaSuccess) return rc;
  *event = created;
  return cudaEventRecord(created, ds_capture_streams[device]);
}
std::mutex deferred_mutex;
std::vector<DeferredFree> deferred[16];
// Drops cannot return errors. Preserve a failed retirement for the next
// checked pressure drain, including failures found opportunistically.
cudaError_t deferred_error[16] = {};
void remember_deferred(int device, cudaError_t rc) {
  if (deferred_error[device] == cudaSuccess && rc != cudaSuccess)
    deferred_error[device] = rc;
}
// Caller holds the lock and has set the device. force: wait for every event.
void collect_deferred(int device, bool force) {
  auto &q = deferred[device];
  size_t kept = 0;
  for (size_t i = 0; i < q.size(); ++i) {
    auto status = force ? cudaEventSynchronize(q[i].done) : cudaEventQuery(q[i].done);
    if (status == cudaSuccess && q[i].peer)
      status = force ? cudaEventSynchronize(q[i].peer) : cudaEventQuery(q[i].peer);
    if (status == cudaSuccess) {
      // Once a free was issued, ownership is ambiguous on error. Never issue
      // it twice, even if a later allocation on this worker is retried.
      remember_deferred(device, cudaFree(q[i].ptr));
      for (void *p : q[i].more) remember_deferred(device, cudaFree(p));
      remember_deferred(device, cudaEventDestroy(q[i].done));
      if (q[i].peer) remember_deferred(device, cudaEventDestroy(q[i].peer));
    } else {
      if (status != cudaErrorNotReady) remember_deferred(device, status);
      if (kept != i) q[kept] = std::move(q[i]);
      ++kept;
    }
  }
  q.resize(kept);
}
cudaError_t collect_plain(int device, bool force) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  std::lock_guard<std::mutex> lock(deferred_mutex);
  collect_deferred(device, force);
  return deferred_error[device];
}
} // namespace

// Pressure-only drain. The caller has synchronized every participating device.
// New entries can still arrive, so wait on their recorded fences as well.
extern "C" int ds_collect_plain_pressure(int device) {
  return int(collect_plain(device, true));
}

extern "C" void ds_free_collect(int device, int force) {
  if (device < 0 || device >= 16) return;
  int current;
  require_retirement(cudaGetDevice(&current), "collector caller");
  if (current != device) require_retirement(cudaSetDevice(device), "collector owner");
  collect_plain(device, force != 0);
  if (current != device) require_retirement(cudaSetDevice(current), "restore collector caller");
}

// Opt-in scratch uses the device default memory pool. First publication waits
// for allocation on a private stream. Rust caches returned buffers in cohorts
// and only reissues them after the registered local and peer readers finish.
// Pointers leaving the Rust cache retire on a separate nonblocking stream.
extern "C" int ds_slot_pool_configure(int device);
#include "pool_lifetime.cuh"
static std::mutex async_mutex;
static std::unordered_set<void *> async_ptrs;
// All entries come from ds_alloc_f32 on the owner device. A batch leaving
// the Rust cache shares a single last-use snapshot, including peer readers.
extern "C" int ds_free_scratch_batch(int device, void **ptrs, size_t count) {
  {
    std::lock_guard<std::mutex> lock(async_mutex);
    for (size_t i = 0; i < count; ++i) {
      if (!async_ptrs.erase(ptrs[i])) {
        CUDA(remember_failure(cudaErrorInvalidDevicePointer, "unknown scratch pointer"));
      }
    }
  }
  int old;
  auto rc = cudaGetDevice(&old);
  CUDA(remember_failure(rc, "batch device"));
  std::lock_guard<std::mutex> guard(ds_lifetime_mutex());
  cudaStream_t retire = nullptr;
  rc = join_readers(device, &retire);
  for (size_t i = 0; rc == cudaSuccess && i < count; ++i)
    rc = cudaFreeAsync(ptrs[i], retire);
  auto restore = cudaSetDevice(old);
  if (rc == cudaSuccess) rc = restore;
  CUDA(remember_failure(rc, "retire scratch batch and restore device"));
  return 0;
}

extern "C" void ds_free(int device, void *ptr) {
  if (!ptr) return;
  int current;
  require_retirement(cudaGetDevice(&current), "caller device");
  if (current != device) require_retirement(cudaSetDevice(device), "owner device");
  if (ds_async_transients()) {
    bool mine;
    {
      std::lock_guard<std::mutex> lock(async_mutex);
      mine = async_ptrs.erase(ptr) > 0;
    }
    if (mine) {
      ds_pool_free(device, ptr);
      if (current != device) cudaSetDevice(current);
      return;
    }
    // Plain allocations must return to the driver. Delay cudaFree until the
    // same all-stream retirement fence has completed on the owning device.
    cudaEvent_t done = nullptr;
    {
      std::lock_guard<std::mutex> lock(ds_lifetime_mutex());
      cudaStream_t retire = nullptr;
      auto rc = join_readers(device, &retire);
      if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (rc == cudaSuccess) rc = cudaEventRecord(done, retire);
      if (rc != cudaSuccess) {
        remember_failure(rc, "retire plain allocation");
        if (done) cudaEventDestroy(done);
        cudaSetDevice(current);
        return;
      }
    }
    {
      std::lock_guard<std::mutex> lock(deferred_mutex);
      deferred[device].push_back({ptr, done});
      collect_deferred(device, false);
    }
    cudaSetDevice(current);
    return;
  }
  require_retirement(valid_device(device), "owner index");
  const int readers = free_all_devices() ? device_count() : 0;
  if (free_all_devices() && device >= readers)
    require_retirement(cudaErrorInvalidDevice, "visible owner");
  // In cross-device mode, fence every registered compute/copy stream before
  // deferring the plain cudaFree. Recording only on the two default streams
  // misses WW_STAGE_STREAM, peer-transfer, prompt-staging and upload readers.
  if (free_all_devices() && readers <= 2) {
    cudaEvent_t done = nullptr;
    {
      std::lock_guard<std::mutex> lifetime_guard(ds_lifetime_mutex());
      cudaStream_t retire = nullptr;
      auto status = join_readers(device, &retire);
      if (status == cudaSuccess) status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
      if (status == cudaSuccess) status = cudaEventRecord(done, retire);
      if (status != cudaSuccess) {
        if (cudaPeekAtLastError() == status) cudaGetLastError();
        if (done) cudaEventDestroy(done);
        for (int d = 0; d < readers; ++d) {
          require_retirement(cudaSetDevice(d), "select device after stream-fence failure");
          require_retirement(cudaDeviceSynchronize(), "drain device after stream-fence failure");
        }
        require_retirement(cudaSetDevice(device), "restore owner after stream-fence failure");
        require_retirement(cudaFree(ptr), "free after stream-fence failure");
        if (current != device) require_retirement(cudaSetDevice(current), "restore caller after stream-fence failure");
        return;
      }
    }
    {
      std::lock_guard<std::mutex> deferred_guard(deferred_mutex);
      deferred[device].push_back({ptr, done});
      collect_deferred(device, false);
    }
    if (current != device) require_retirement(cudaSetDevice(current), "restore caller after stream-fence free");
    return;
  }
  cudaEvent_t done = nullptr, peer = nullptr;
  // With more than two visible devices the two-event queue cannot describe
  // all readers. Use the same checked drain as an incomplete snapshot.
  auto status = readers > 2 ? cudaSuccess : record_retirement(device, &done);
  if (status == cudaSuccess && readers == 2) {
    status = cudaSetDevice(1 - device);
    if (status == cudaSuccess) status = record_retirement(1 - device, &peer);
  }
  if (status != cudaSuccess && cudaPeekAtLastError() == status) cudaGetLastError();
  if (readers == 2) require_retirement(cudaSetDevice(device), "restore owner");
  if (status == cudaSuccess && done) {
    std::lock_guard<std::mutex> lock(deferred_mutex);
    deferred[device].push_back({ptr, done, peer});
    collect_deferred(device, false);
  } else {
    require_retirement(cudaDeviceSynchronize(), "drain owner");
    for (int d = 0; d < readers; ++d) {
      if (d == device) continue;
      require_retirement(cudaSetDevice(d), "select reader");
      require_retirement(cudaDeviceSynchronize(), "drain reader");
    }
    if (readers > 1) require_retirement(cudaSetDevice(device), "restore owner after drain");
    std::lock_guard<std::mutex> lock(deferred_mutex);
    if (peer) remember_deferred(device, cudaEventDestroy(peer));
    if (done) remember_deferred(device, cudaEventDestroy(done));
    remember_deferred(device, cudaFree(ptr));
  }
  if (current != device)
    require_retirement(cudaSetDevice(current), "restore caller");
}
// `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): free this context's grow-only
// scratch buffers that hold more than `floor` bytes once no prompt is in
// progress: the cuBLASLt prompt workspace (a 12288-row `wq_b` half alone is
// 12288 x 16384 x 4 B in its result slice), the BF16 input copy and the split-K
// partials. Growth frees the old buffer with a plain cudaFree; this takes the
// stricter deferred `ds_free` (every registered stream of both GPUs under
// WW_FREE_ALL_DEVICES=1). The next projection reallocates what it needs.
// Bumps the scratch epoch (captured decode graphs) and drops the executor's
// quantized-input reuse. Returns the bytes released.
// Device bytes a context's grow-only buffers hold (lane accounting).
extern "C" size_t ds_dense_buffer_bytes(const Context *c) {
  if (!c) return 0;
  return c->lt.scratch.cap + c->short_input.cap + c->partial.cap + c->input.cap +
         c->output.cap + c->counters.cap + c->workspace.cap;
}
extern "C" size_t ds_dense_release_prompt(Context *c, size_t floor) {
  if (!c) return 0;
  size_t released = 0;
  for (Buffer *b : {&c->lt.scratch, &c->short_input, &c->partial}) {
    if (!b->ptr || b->cap <= floor) continue;
    dense_scratch_epoch.fetch_add(1, std::memory_order_relaxed);
    void *ptr = b->ptr;
    released += b->cap;
    b->ptr = nullptr;
    b->cap = 0;
    ds_free(c->device, ptr);
  }
  if (released) {
    c->lt.last_valid = false;
    c->lt.last_scratch = nullptr;
  }
  return released;
}
// `WW_FREE_BATCH=1`: retire several plain allocations of one device (an
// idle transient pool's reclaim) behind ONE all-stream fence instead of one
// per pointer. Per pointer, ds_free joins every registered stream of both
// GPUs (14 event records + 14 stream waits + an event create/record/destroy
// and ~30 cudaSetDevice), ~15 API calls per freed buffer before the cudaFree.
// The buffers left the Rust pool under its mutex before this call, so no
// later work can use them: one snapshot taken now covers every earlier use,
// exactly as the per-pointer snapshots (taken microseconds apart) did.
// The cudaFree calls themselves are unchanged (one per buffer, issued once
// the fence completes).
//
// `wait`: how many of these buffers the caller re-measures free memory for
// right after this call (the capacity reclaim; 0 for trims and for pressure
// passes, which drain the devices themselves). Per pointer, fence i was
// usually checked while buffer i+1 was retired, so most buffers were freed
// before the re-measure. To keep that, the batch polls its fence (every
// ~4 us, so at most ~80 cudaEventQuery calls for a 21-buffer reclaim at the
// default) for up to WW_FREE_BATCH_SPIN_US (default 15) us per waited
// buffer before leaving it to the deferred collector. If the fenced streams
// stay busy past that window the re-measure sees fewer frees than the
// per-pointer path would have, and capacity() may evict more: a residency
// difference, never an output difference.
static int free_batch_spin_us() {
  static const int us = [] {
    const char *v = ds_getenv_flag("WW_FREE_BATCH_SPIN_US");
    int n = v ? std::atoi(v) : 15;
    return n < 0 ? 0 : n;
  }();
  return us;
}
// Pointers still waiting in the deferred-free queue of `device` (tests).
extern "C" size_t ds_free_deferred_pending(int device) {
  if (device < 0 || device >= 16) return 0;
  std::lock_guard<std::mutex> lock(deferred_mutex);
  size_t n = 0;
  for (auto &entry : deferred[device]) n += 1 + entry.more.size();
  return n;
}
// Fatal host/device divergence detected outside the CUDA allocator (Rust):
// same exit as a failed retirement, with the release trace dumped.
extern "C" void ds_fatal_exit(const char *what) {
  std::fprintf(stderr, "%s; terminating worker\n", what);
  ds_release_trace_exit(__FILE__, __LINE__);
}
extern "C" void ds_free_batch(int device, void *const *ptrs, size_t count, size_t wait) {
  if (!ptrs || count == 0) return;
  const bool batched = count > 1 && !ds_async_transients() && free_all_devices() &&
                       device >= 0 && device < 16 && device_count() <= 2 && device < device_count();
  if (!batched) {
    for (size_t i = 0; i < count; ++i) ds_free(device, ptrs[i]);
    return;
  }
  int current;
  require_retirement(cudaGetDevice(&current), "batch caller device");
  if (current != device) require_retirement(cudaSetDevice(device), "batch owner device");
  cudaEvent_t done = nullptr;
  {
    std::lock_guard<std::mutex> lifetime_guard(ds_lifetime_mutex());
    cudaStream_t retire = nullptr;
    auto status = join_readers(device, &retire);
    if (status == cudaSuccess) status = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (status == cudaSuccess) status = cudaEventRecord(done, retire);
    if (status != cudaSuccess) {
      // Same recovery as ds_free: drain every device, then free directly.
      if (cudaPeekAtLastError() == status) cudaGetLastError();
      if (done) cudaEventDestroy(done);
      for (int d = 0; d < device_count(); ++d) {
        require_retirement(cudaSetDevice(d), "select device after batch fence failure");
        require_retirement(cudaDeviceSynchronize(), "drain device after batch fence failure");
      }
      require_retirement(cudaSetDevice(device), "restore owner after batch fence failure");
      for (size_t i = 0; i < count; ++i)
        if (ptrs[i]) require_retirement(cudaFree(ptrs[i]), "free after batch fence failure");
      if (current != device) require_retirement(cudaSetDevice(current), "restore caller after batch fence failure");
      return;
    }
  }
  DeferredFree entry{nullptr, done};
  for (size_t i = 0; i < count; ++i) {
    if (!ptrs[i]) continue;
    if (!entry.ptr) entry.ptr = ptrs[i];
    else entry.more.push_back(ptrs[i]);
  }
  if (const int spin = free_batch_spin_us(); spin > 0 && wait > 0 && entry.ptr) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::microseconds(int64_t(spin) * int64_t(wait < count ? wait : count));
    for (;;) {
      auto status = cudaEventQuery(done);
      if (status != cudaErrorNotReady) {
        // Errors are left for the collector, which records them.
        break;
      }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) break;
      const auto pause = std::min(deadline, now + std::chrono::microseconds(4));
      while (std::chrono::steady_clock::now() < pause) {}
    }
  }
  {
    std::lock_guard<std::mutex> deferred_guard(deferred_mutex);
    if (entry.ptr) deferred[device].push_back(std::move(entry));
    else remember_deferred(device, cudaEventDestroy(done));
    collect_deferred(device, false);
  }
  if (current != device) require_retirement(cudaSetDevice(current), "restore caller after batch free");
}
extern "C" int ds_set_device(int device) {
  CUDA(cudaSetDevice(device));
  return 0;
}

__global__ void unpack(const __nv_fp8_e4m3 *w, const unsigned char *s,
                       __nv_bfloat16 *out, size_t n, int k) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    size_t scale = (i / k / 32) * ((k + 31) / 32) + (i % k) / 32;
    out[i] = __float2bfloat16_rn(ldexpf(float(w[i]), int(s[scale]) - 127));
  }
}
// mode 0: raw FP32, 1: raw BF16, 2: checkpoint MXFP8 expanded once into BF16.
extern "C" int ds_upload(int device, void **out, const void *src,
                         const void *sc, int rows, int cols, int mode) {
  CUDA(cudaSetDevice(device));
  size_t n = size_t(rows) * cols;
  Buffer result;
  if (mode == 4) {
    Buffer raw;
    size_t scale_n=size_t(rows/32)*(cols/32);
    if (result.resize(n+scale_n) || raw.resize(n)) return -1;
    CUDA(cudaMemcpy(raw.ptr,src,n,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(static_cast<unsigned char*>(result.ptr)+n,sc,scale_n,cudaMemcpyHostToDevice));
    mx_retile<<<dim3(rows/64,cols/16), 128, 0, ds_stream()>>>(static_cast<const unsigned char*>(raw.ptr),
        static_cast<uint2*>(result.ptr),rows,cols);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    *out=result.ptr;result.ptr=nullptr;return 0;
  }
  if (mode == 3 || mode == 7) {
    Buffer bf16, packed;
    if (result.resize(n + n / 32) || bf16.resize(n * 2))
      return -1;
    CUDA(cudaMemcpy(bf16.ptr, src, n * 2, cudaMemcpyHostToDevice));
    if (mode==7 && packed.resize(n)) return -1;
    auto raw = mode==7 ? packed.ptr : result.ptr;
    pack_head<<<(n + 255) / 256, 256, 0, ds_stream()>>>((__nv_bfloat16 *)bf16.ptr,
                                        (__nv_fp8_e4m3 *)raw,
                                        (unsigned char *)result.ptr + n, n);
    CUDA(cudaGetLastError());
    if(mode==7){
      mx_retile<<<dim3(rows/64,cols/16), 128, 0, ds_stream()>>>(static_cast<const unsigned char*>(raw),
          static_cast<uint2*>(result.ptr),rows,cols);
      CUDA(cudaGetLastError());
    }
    CUDA(cudaDeviceSynchronize());
    *out = result.ptr;
    result.ptr = nullptr;
    return 0;
  }
  if (result.resize(n * (mode == 0 || mode == 5 ? 4 : 2)))
    return -1;
  if (mode != 2) {
    CUDA(cudaMemcpy(result.ptr, src, result.cap, cudaMemcpyHostToDevice));
  } else {
    Buffer data, scales;
    size_t scale_n = size_t((rows + 31) / 32) * ((cols + 31) / 32);
    if (data.resize(n) || scales.resize(scale_n))
      return -1;
    CUDA(cudaMemcpy(data.ptr, src, n, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(scales.ptr, sc, scale_n, cudaMemcpyHostToDevice));
    unpack<<<(n + 255) / 256, 256, 0, ds_stream()>>>((const __nv_fp8_e4m3 *)data.ptr,
                                     (const unsigned char *)scales.ptr,
                                     (__nv_bfloat16 *)result.ptr, n, cols);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
  }
  *out = result.ptr;
  result.ptr = nullptr;
  return 0;
}
// `prepare`'s body (also the hop-folded `prepare(FuseSpin, ...)` below).
__device__ __forceinline__ void prepare_body(const float *x, __nv_bfloat16 *y, size_t n, bool quant) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = i < n ? __bfloat162float(__float2bfloat16_rn(x[i])) : 0;
  if (quant) {
    float peak = fabsf(a);
    for (int d = 16; d; d >>= 1)
      peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float scale = exp2f(ceilf(log2f(fmaxf(peak, 0.0001f) / 448.f)));
    a = float(__nv_fp8_e4m3(a / scale)) * scale;
  }
  if (i < n)
    y[i] = __float2bfloat16_rn(a);
}
template <bool Pdl>
__global__ void prepare(const float *x, __nv_bfloat16 *y, size_t n,
                        bool quant) {
  ww_pdl_wait<Pdl>();  // PDL: before x (the upstream activation) is read and y written
  prepare_body(x, y, n, quant);
  ww_pdl_trigger<Pdl>();
}
// `WW_DECODE_FUSE=hop`: the TP-input poller folded into the peer's `prepare`
// (when `prep` is off): `hop_poll_kernel`'s spin at the start of every CTA,
// then `prepare`'s body.
template <bool Pdl>
__global__ void prepare(FuseSpin, const __grid_constant__ HopSpin spin, const float *x, __nv_bfloat16 *y, size_t n,
                        bool quant) {
  ww_pdl_wait<Pdl, false>();  // PDL: wait first, then spin (as the poller), then x is read
  fuse_spin_cta(spin);
  prepare_body(x, y, n, quant);
  ww_pdl_trigger<Pdl>();
}
// Diagnostic: fill a device buffer with a byte value on the null stream.
extern "C" int ds_fill_bytes(int device, void *ptr, size_t bytes, int value) {
  CUDA(cudaSetDevice(device));
  CUDA(cudaMemsetAsync(ptr, value, bytes, ds_stream()));
  return 0;
}
// `WW_DECODE_ARENA_POISON=1` (diagnostic): copy a returned slice's tail
// (canary bytes) into pinned host memory on the null stream, ordered after
// every earlier use and before any reuse; and wait for those copies.
extern "C" int ds_arena_snapshot_async(int device, void *host, const void *src, size_t bytes) {
  CUDA(cudaSetDevice(device));
  CUDA(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, ds_stream()));
  return 0;
}
extern "C" int ds_arena_sync(int device) {
  CUDA(cudaSetDevice(device));
  CUDA(cudaStreamSynchronize(ds_stream()));
  return 0;
}
extern "C" int ds_alloc_f32(int device, float **out, size_t n) {
  CUDA(cudaSetDevice(device));
  if (ds_async_transients()) {
    CUDA(cudaError_t(ds_slot_pool_configure(device)));
    bool malloc_oom = false;
    auto rc = ds_pool_alloc(device, reinterpret_cast<void **>(out), n * sizeof(float), &malloc_oom);
    if (malloc_oom) {
      // A poisoned reader-retirement or allocation-publication stream is
      // terminal for this allocator, even if its CUDA status was also OOM.
      CUDA(lifetime().failure.load());
      if (cudaPeekAtLastError() == rc) cudaGetLastError();
      size_t physical = 0, total = 0;
      cudaMemPool_t pool;
      unsigned long long reserved = 0, used = 0;
      if (cudaMemGetInfo(&physical, &total) == cudaSuccess &&
          cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
          cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
          cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess) {
        snprintf(error_message, sizeof(error_message),
                 "async allocation of %zu bytes on device %d: out of memory (physical_free=%zu pool_reserved=%llu pool_used=%llu)",
                 n * sizeof(float), device, physical, reserved, used);
      } else {
        snprintf(error_message, sizeof(error_message), "async allocation of %zu bytes on device %d: out of memory",
                 n * sizeof(float), device);
      }
      return int(rc);
    }
    CUDA(rc);
    std::lock_guard<std::mutex> lock(async_mutex);
    async_ptrs.insert(*out);
    return 0;
  }
  CUDA(collect_plain(device, false));
  auto rc = cudaMalloc(out, n * sizeof(float));
  if (rc == cudaErrorMemoryAllocation) {
    // Deferred frees may hold the bytes: wait for them and retry once.
    cudaGetLastError();
    CUDA(collect_plain(device, true));
    rc = cudaMalloc(out, n * sizeof(float));
  }
  if (rc != cudaSuccess) {
    // An out-of-memory restore can release its request and keep serving peers.
    if (rc == cudaErrorMemoryAllocation && cudaPeekAtLastError() == rc)
      cudaGetLastError();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    cudaGetLastError();
    snprintf(error_message, sizeof(error_message), "cudaMalloc(%zu bytes): %s (device %d, %zu MiB free)",
             n * sizeof(float), cudaGetErrorString(rc), device, free_b >> 20);
    return int(rc);
  }
  return 0;
}
// `WW_PINNED_H2D` (default 1): small host-to-device uploads go through a
// per-device pinned ring and a stream-ordered copy instead of a synchronous
// cudaMemcpy that drains the stream (the C6 profile had ~30 such copies per
// decode step). The host copies into a free ring slot and may drop its source
// at once; a slot is reused only after its copy's event has completed.
namespace {
struct PinnedRing {
  static constexpr int SLOTS = 16;
  static constexpr size_t BYTES = 256 << 10;
  unsigned char *base = nullptr;
  cudaEvent_t ev[SLOTS] = {};
  int next = 0;
};
PinnedRing pinned_rings[16];
bool pinned_h2d_on() {
  static const bool on = [] {
    const char *v = ds_getenv_flag("WW_PINNED_H2D");
    return !v || v[0] != '0';
  }();
  return on;
}
} // namespace
extern "C" int ds_pinned_h2d(int device, void *dst, const void *src, size_t bytes) {
  if (device < 0 || device >= 16 || bytes > PinnedRing::BYTES || !pinned_h2d_on()) return -1;
  auto &r = pinned_rings[device];
  CUDA(cudaSetDevice(device));
  if (!r.base) {
    CUDA(cudaHostAlloc(reinterpret_cast<void **>(&r.base), PinnedRing::SLOTS * PinnedRing::BYTES,
                       cudaHostAllocPortable));
    for (auto &event : r.ev) CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  const int s = r.next;
  r.next = (s + 1) % PinnedRing::SLOTS;
  CUDA(cudaEventSynchronize(r.ev[s]));
  memcpy(r.base + size_t(s) * PinnedRing::BYTES, src, bytes);
  CUDA(cudaMemcpyAsync(dst, r.base + size_t(s) * PinnedRing::BYTES, bytes, cudaMemcpyHostToDevice, ds_stream()));
  CUDA(cudaEventRecord(r.ev[s], ds_stream()));
  return 0;
}

extern "C" int ds_copy_f32(int device, float *dst, const float *src, size_t n,
                           int to_host) {
  CUDA(cudaSetDevice(device));
  if (to_host == 0 && ds_pinned_h2d(device, dst, src, n * sizeof(float)) == 0) return 0;
  CUDA(cudaMemcpy(dst, src, n * sizeof(float),
                  to_host == 2 ? cudaMemcpyDeviceToDevice :
                  to_host == 1 ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
  return 0;
}
// cudaMemcpyPeer returns before the copy finishes, and a source too large
// for its pool is freed as soon as the caller drops it. Freeing on the source
// device does not wait for a copy engine on the other card, so complete the
// copy before returning (once per prefill chunk).
extern "C" int ds_copy_peer_f32(int dst_dev, float *dst, int src_dev,
                                const float *src, size_t n) {
  CUDA(cudaSetDevice(dst_dev));
  CUDA(cudaMemcpyPeer(dst, dst_dev, src, src_dev, n * sizeof(float)));
  CUDA(cudaStreamSynchronize(nullptr));
  return 0;
}
// Stream-ordered peer move (decode layer-20 handoff): the destination's
// legacy stream waits for the source's queued work, then copies. No host
// wait; the source's free is ordered after both devices' work by ds_free.
extern "C" int ds_copy_peer_f32_async(int dst_dev, float *dst, int src_dev,
                                      const float *src, size_t n) {
  cudaEvent_t ready;
  CUDA(cudaSetDevice(src_dev));
  CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  CUDA(cudaEventRecord(ready, ds_stream()));
  CUDA(cudaSetDevice(dst_dev));
  CUDA(cudaStreamWaitEvent(ds_stream(), ready, 0));
  CUDA(cudaEventDestroy(ready));
  CUDA(cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), ds_stream()));
  return 0;
}
// `WW_PREFILL_COPY_HIDE=1` (docs/notes/prefill-copy-hiding-2026-12-08.md): the
// prompt layer-20 hand-off without the host wait of `ds_copy_peer_f32`. The
// copy runs on a registered (`ds_create_stream`) non-blocking stream of the
// destination device:
//   stream waits src_ready (source legacy stream: the last writer of `src`,
//     layer 19's residual expand) and dst_free (destination legacy stream:
//     earlier users of `dst`);
//   `rows` row-range slices of the `n` floats, in order;
//   done; the destination legacy stream waits done (layer 20's prepare).
// No host wait: the engine thread goes on to queue layer 20 and the next
// chunk while the copy runs. The source is dropped by the caller right after
// the call; its reuse or free is ordered after this copy by the all-stream
// fences (pool reissue snapshot / deferred `ds_free`), which see the stream
// because it is registered. Without stream tracking (`ds_track_streams()`
// false) those fences do not exist: returns 1 and issues nothing (the caller
// takes the synchronous copy). Same bytes into the same destination.
extern "C" void ds_copy_hide_add(int index, unsigned long long n);
extern "C" int ds_copy_hide_slices(size_t rows, int n);
extern "C" void ds_copy_hide_slice(size_t rows, int n, int i, size_t *begin, size_t *end);
static cudaStream_t handoff_streams[16];
extern "C" int ds_copy_peer_f32_hidden(int dst_dev, float *dst, int src_dev, const float *src, size_t n,
                                       size_t rows, int slices) {
  if (dst_dev < 0 || dst_dev >= 16 || src_dev < 0 || src_dev >= 16 || !dst || !src)
    return int(cudaErrorInvalidValue);
  if (!ds_track_streams()) {
    ds_copy_hide_add(7, 1);
    return 1;
  }
  if (rows == 0 || n % rows != 0) rows = 1;
  const int count = ds_copy_hide_slices(rows, slices);
  const size_t row_floats = n / rows;
  cudaEvent_t src_ready = nullptr, dst_free = nullptr, done = nullptr;
  cudaStream_t stream = nullptr;
  bool issued = false;
  auto enqueue = [&]() -> cudaError_t {
    cudaError_t rc = cudaSetDevice(dst_dev);
    if (rc == cudaSuccess && !handoff_streams[dst_dev])
      rc = ds_create_stream(&handoff_streams[dst_dev], cudaStreamNonBlocking);
    stream = handoff_streams[dst_dev];
    if (rc == cudaSuccess) rc = cudaSetDevice(src_dev);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&src_ready, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventRecord(src_ready, ds_stream());
    if (rc == cudaSuccess) rc = cudaSetDevice(dst_dev);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&dst_free, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (rc == cudaSuccess) rc = cudaEventRecord(dst_free, ds_stream());
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(stream, src_ready, 0);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(stream, dst_free, 0);
    for (int i = 0; rc == cudaSuccess && i < count; ++i) {
      size_t begin = 0, end = 0;
      ds_copy_hide_slice(rows, count, i, &begin, &end);
      issued = true;
      rc = cudaMemcpyPeerAsync(dst + begin * row_floats, dst_dev, src + begin * row_floats, src_dev,
                               (end - begin) * row_floats * sizeof(float), stream);
    }
    if (rc == cudaSuccess) rc = cudaEventRecord(done, stream);
    if (rc == cudaSuccess) rc = cudaStreamWaitEvent(ds_stream(), done, 0);
    return rc;
  };
  cudaError_t rc = enqueue();
  // A failure after the first slice must not leave a copy running into or
  // out of buffers the caller drops on the error.
  if (rc != cudaSuccess && issued && stream) cudaStreamSynchronize(stream);
  for (cudaEvent_t e : {src_ready, dst_free, done})
    if (e) cudaEventDestroy(e);  // released once the recorded work completes
  cudaSetDevice(dst_dev);
  if (rc != cudaSuccess) return int(rc);
  ds_copy_hide_add(5, 1);
  ds_copy_hide_add(6, n * sizeof(float));
  return 0;
}
__global__ void round_bf16(float *data, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    data[i] = __bfloat162float(__float2bfloat16_rn(data[i]));
}
// `ww_launch` (native/pdl.cuh) takes a kernel pointer: these name the exact
// overloads (`stable_dot` has a weight-stationary overload) with every
// parameter (default arguments do not pass through a pointer).
template <typename W>
using StableDotFn = void (*)(const W *, const float *, float *, int, int, int, int, int, float *, int *, int);
template <typename W>
using StableDotWsFn = void (*)(WeightStationary, const W *, const float *, float *, int, int, int, int);
using MxProjectFn = void (*)(const uint2 *, const unsigned char *, const __nv_bfloat16 *, float *, int, int, int, int,
                             int, const float *, float *, int *, int);
using MxSumFn = void (*)(const float *, float *, size_t, int, bool);
using PrepareFn = void (*)(const float *, __nv_bfloat16 *, size_t, bool);
// `WW_DECODE_FUSE` overloads (native/decode_fuse.cuh).
using PrepareSpinFn = void (*)(FuseSpin, HopSpin, const float *, __nv_bfloat16 *, size_t, bool);
using MxProjectRoundFn = void (*)(FuseRound, HopSpin, const uint2 *, const unsigned char *, const float *, float *,
                                  int, int, int, int, int);
using MxSumPublishFn = void (*)(FusePublish, HopPublish, const float *, float *, size_t, int, bool);
static int mx_splits(int rows, int cols) {
  return std::max(1, std::min(cols / 32, (512 * 64 + rows - 1) / rows));
}
// `WW_FUSED_GEMV` (default 0): the stable split dot and the packed MXFP8
// projections sum their split partials in the same launch (ordered, by the
// last CTA of each tile) instead of a separate `mx_sum`. Measured 4–5 % slower
// at C4/C6 (2026-11-30): the last CTA's serial sum over ~26 splits is a longer
// tail than the parallel `mx_sum`, and the FP32 B operand doubles its L2 reads.
static bool fused_gemv_on() {
  static const bool on = [] {
    const char *v = ds_getenv_flag("WW_FUSED_GEMV");
    return v && v[0] == '1';
  }();
  return on;
}
// `WW_STABLE_DOT_WS=1` (default off): mode 5/6 projections run the
// weight-stationary `stable_dot(WeightStationary, ...)` overload
// (native/mxfp8.cuh) followed by the same
// `mx_sum`; bit-identical to `stable_dot` (and to its fused form, whose last
// CTA sums the splits in `mx_sum`'s order). `ds_stable_dot_ws_force` (tests):
// -1 = follow the environment, 0 = off, 1 = on.
static std::atomic<int> stable_dot_ws_forced{-1};
extern "C" void ds_stable_dot_ws_force(int v) { stable_dot_ws_forced.store(v); }
// Launches of the weight-stationary kernel (tests assert it actually ran).
static std::atomic<unsigned long long> stable_dot_ws_launches{0};
extern "C" unsigned long long ds_stable_dot_ws_launches() { return stable_dot_ws_launches.load(); }
static bool stable_dot_ws_on() {
  static const bool env = [] {
    const char *v = ds_getenv_flag("WW_STABLE_DOT_WS");
    return v && v[0] == '1';
  }();
  const int f = stable_dot_ws_forced.load(std::memory_order_relaxed);
  return f < 0 ? env : f != 0;
}
// `WW_STABLE_DOT_WS_R` / `WW_STABLE_DOT_WS_TB` (parsed in Rust,
// `runtime::stable_dot_ws_tiles`, and set once per process through
// `ds_stable_dot_ws_set_tiles`): R in {4, 8, 16} rows per CTA (0 = today's
// automatic choice) and TB in {4, 8, 16} tokens per CTA (default 8). Every
// combination computes each output with `stable_dot`'s arithmetic
// (native/mxfp8.cuh, `stable_dot_ws_tile`); they differ only in which CTA
// loads which weights and activations.
static std::atomic<int> stable_dot_ws_r{0}, stable_dot_ws_tb{8};
extern "C" int ds_stable_dot_ws_set_tiles(int r, int tb) {
  if ((r != 0 && r != 4 && r != 8 && r != 16) || (tb != 4 && tb != 8 && tb != 16)) {
    snprintf(error_message, sizeof(error_message), "stable_dot WS tiles R=%d TB=%d not in {0,4,8,16} x {4,8,16}", r, tb);
    return -1;
  }
  stable_dot_ws_r.store(r, std::memory_order_relaxed);
  stable_dot_ws_tb.store(tb, std::memory_order_relaxed);
  return 0;
}
// Launches of each (R, TB) instantiation, plain and grouped (tests assert the
// requested pair ran): index (log2(R) - 2) * 3 + (log2(TB) - 2).
static std::atomic<unsigned long long> stable_dot_ws_tile_launches[9];
static int ws_tile_index(int r, int tb) { return (r == 4 ? 0 : r == 8 ? 1 : 2) * 3 + (tb == 4 ? 0 : tb == 8 ? 1 : 2); }
extern "C" unsigned long long ds_stable_dot_ws_tile_launches(int r, int tb) {
  if ((r != 4 && r != 8 && r != 16) || (tb != 4 && tb != 8 && tb != 16)) return 0;
  return stable_dot_ws_tile_launches[ws_tile_index(r, tb)].load();
}
// Rows per CTA of the weight-stationary `stable_dot`, 0 = not eligible (keep `stable_dot`):
// all of a CTA's rows must read one input group. A configured R that does not
// divide the group's rows falls back to the automatic choice.
static int stable_dot_ws_rows(int rows, int groups, int batch) {
  if (groups <= 0 || rows % groups) return 0;
  const int per_group = rows / groups;
  const int forced = stable_dot_ws_r.load(std::memory_order_relaxed);
  if (forced && per_group % forced == 0) return forced;
  if (batch > 16 && per_group % 16 == 0) return 16;
  return per_group % 8 == 0 ? 8 : 0;
}
static int stable_dot_ws_tokens() { return stable_dot_ws_tb.load(std::memory_order_relaxed); }
// `WW_HEAD_TOKEN_TILES=8` asks for eight token tiles (64 rows per weight
// pass) on the vocabulary head; launches of those kernels (tests).
static std::atomic<unsigned long long> head_tiles8_launches{0};
extern "C" unsigned long long ds_head_tiles8_launches() { return head_tiles8_launches.load(); }
// Stable verification kernels and dense cuBLAS use the same weight storage.
static int projection_mode(Context *c, int mode, int batch, int prefill) {
  if (c->wide_blas && prefill && batch > 128 && (mode == 5 || mode == 6))
    return mode == 5 ? 0 : 1;
  return mode;
}
// The grow-only scratch a `ds_project` / `ds_project_groups` call of this
// shape uses on this context (mirrors their resize calls): the cuBLASLt
// prompt workspace on the wide MXFP8 prompt path, else the BF16 input copy
// and the split-K partials. `lt_only`: a `ds_project_groups` call, which runs
// only on the wide path (anything else returns -2 and grows nothing).
namespace {
struct DenseNeed {
  size_t lt = 0, input = 0, parts = 0;
};
DenseNeed dense_need(Context *c, int rows, int cols, int batch, int groups,
                     int mode, int full_rows, int prefill, int lt_only) {
  DenseNeed need;
  mode = projection_mode(c, mode, batch, prefill);
  if (c->wide_mx && mode == 4 && prefill && batch > 128) {
    prefill_dense::Workspace work(rows / groups, cols, batch);
    need.lt = work.bytes;
    return need;
  }
  if (lt_only || mode == 3) return need;
  const bool stable = mode == 5 || mode == 6;
  const bool packed = mode == 4 || mode == 7;
  // `ds_project`'s fused MXFP8 launch (`WW_FUSED_GEMV=1`) reads FP32 input.
  const bool quant_input = prefill && (mode == 2 || mode == 4) && batch > 128;
  const bool fused = fused_gemv_on() && packed && !quant_input && cols % 16 == 0;
  if (mode != 0 && !stable && !fused)
    need.input = size_t(batch) * groups * cols * sizeof(__nv_bfloat16);
  const int splits = stable ? (cols + 1023) / 1024 : (packed ? mx_splits(full_rows, cols) : 0);
  need.parts = size_t(batch) * rows * splits * sizeof(float);
  return need;
}
size_t net(size_t want, const Buffer &b) { return want > b.cap ? want - b.cap : 0; }
} // namespace
// Scratch buffers release their old allocation before growing. Reserve the
// net increase on this device while packed expert slots can still be evicted.
extern "C" size_t ds_dense_need_growth(Context *c, int rows, int cols, int batch, int groups,
                                       int mode, int full_rows, int prefill, int lt_only) {
  const DenseNeed need = dense_need(c, rows, cols, batch, groups, mode, full_rows, prefill, lt_only);
  return net(need.lt, c->lt.scratch) + net(need.input, c->short_input) + net(need.parts, c->partial);
}
extern "C" size_t ds_dense_growth(Context *c, int rows, int cols, int batch,
                                  int groups, int mode, int full_rows, int prefill) {
  return ds_dense_need_growth(c, rows, cols, batch, groups, mode, full_rows, prefill, 0);
}
// Grow this context's scratch to what the coming projection of this shape
// uses, before it is enqueued, so a refused cudaMalloc can be recovered
// (evict expert slots, call again) without replaying any submitted work:
// the projection then finds its buffers large enough and allocates nothing.
// Returns 0, or -1 with the error text set; `*malloc_oom` = 1 only when a
// cudaMalloc was refused (that buffer is then empty, the others keep their
// size). A regrown cuBLASLt workspace drops the quantized-input reuse (a new
// allocation can land at the old address).
extern "C" int ds_dense_prepare(Context *c, int rows, int cols, int batch, int groups, int mode,
                                int full_rows, int prefill, int lt_only, int *malloc_oom) {
  *malloc_oom = 0;
  LANE_CHECK(c);
  const DenseNeed need = dense_need(c, rows, cols, batch, groups, mode, full_rows, prefill, lt_only);
  if (!net(need.lt, c->lt.scratch) && !net(need.input, c->short_input) && !net(need.parts, c->partial))
    return 0;
  CUDA(cudaSetDevice(c->device));
  if (need.lt > c->lt.scratch.cap) {
    c->lt.last_valid = false;
    c->lt.last_scratch = nullptr;
    if (c->lt.scratch.resize(need.lt, malloc_oom)) return -1;
  }
  if (c->short_input.resize(need.input, malloc_oom)) return -1;
  if (c->partial.resize(need.parts, malloc_oom)) return -1;
  return 0;
}

namespace {
// `WW_DECODE_FUSE=hop` requests of one `ds_project_fused` call: the hop wait
// to fold into the projection's first launch (`spin`, null: none) and the
// hop signal to fold into its last launch (`pub`, null: none). `*_done`: the
// projection folded it; otherwise the caller launches it (`pub`), or the
// projection launched the plain poller before its first launch (`spin`).
struct FuseReq {
  const HopSpin *spin = nullptr;
  const HopPublish *pub = nullptr;
  bool spin_done = false, pub_done = false;
};
} // namespace

static int project_impl(Context *c, const void *w, const float *x, float *y,
                        int rows, int cols, int batch, int groups, int mode,
                        int round_output, int prefill, int mx_tiles, int full_rows, FuseReq *req);

extern "C" int ds_project(Context *c, const void *w, const float *x, float *y,
                          int rows, int cols, int batch, int groups, int mode,
                          int round_output, int prefill, int mx_tiles, int full_rows) {
  return project_impl(c, w, x, y, rows, cols, batch, groups, mode, round_output, prefill, mx_tiles, full_rows,
                      nullptr);
}

// `ds_project` with the hop wait that precedes it (`spin`: from
// `ds_hop_wait_take`, null: none) folded into its first launch and the hop
// signal that follows it (`pub`: from `ds_hop_signal_take`, null: none)
// folded into its last launch, where the path allows (`WW_DECODE_FUSE=hop`,
// native/decode_fuse.cuh). Otherwise the wait runs as the plain poller before
// the first launch and the signal as the plain signal kernel after the last:
// the same stream positions either way.
extern "C" int ds_project_fused(Context *c, const void *w, const float *x, float *y,
                                int rows, int cols, int batch, int groups, int mode,
                                int round_output, int prefill, int mx_tiles, int full_rows,
                                const HopSpin *spin, const HopPublish *pub) {
  FuseReq req;
  req.spin = spin && spin->flag ? spin : nullptr;
  req.pub = pub;
  const int rc = project_impl(c, w, x, y, rows, cols, batch, groups, mode, round_output, prefill, mx_tiles,
                              full_rows, &req);
  if (rc) return rc;
  if (req.pub && !req.pub_done) {
    ds_fuse_decline(WW_FUSE_DECLINE_PATH);
    if (int e = ds_hop_publish_launch(req.pub)) {
      snprintf(error_message, sizeof(error_message), "hop signal after the projection: %s",
               cudaGetErrorString(cudaError_t(e)));
      return -1;
    }
  }
  return 0;
}

// Load this unit's `WW_DECODE_FUSE` instantiations on the current device
// (boot; lazy module loading would otherwise load each at its first launch,
// inside a decode step, possibly while a hop poller spins).
extern "C" int ds_dense_fuse_preload() {
  cudaFuncAttributes attr;
  CUDA(cudaFuncGetAttributes(&attr, static_cast<PrepareSpinFn>(prepare<false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<PrepareSpinFn>(prepare<true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxSumPublishFn>(mx_sum<false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxSumPublishFn>(mx_sum<true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 8, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 8, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 4, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 4, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 2, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 2, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 1, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<true, 1, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 4, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 4, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 4, true, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 4, true, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 2, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 2, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 2, true, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 2, true, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 1, false, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 1, false, true>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 1, true, false>)));
  CUDA(cudaFuncGetAttributes(&attr, static_cast<MxProjectRoundFn>(mx_project<false, 1, true, true>)));
  return 0;
}

static int project_impl(Context *c, const void *w, const float *x, float *y,
                        int rows, int cols, int batch, int groups, int mode,
                        int round_output, int prefill, int mx_tiles, int full_rows, FuseReq *req) {
  LANE_CHECK(c);
  CUDA(cudaSetDevice(c->device));
  const bool y_bf16 = c->y_bf16;
  c->y_bf16 = false;
  // Only the prefill MXFP8 executor honours the input reuse; any other path
  // drops it, and the executor drops a stale one itself.
  const bool reuse_input = c->reuse_input;
  c->reuse_input = false;
  mode = projection_mode(c, mode, batch, prefill);
  size_t nx = size_t(cols) * groups * batch, ny = size_t(rows) * batch;
  const bool fused_dot = fused_gemv_on();
  // `WW_FUSED_GEMV` (default 0, see `fused_gemv_on`): packed MXFP8 projections without the
  // prefill-only MX input quantisation run as one fused launch.
  const bool fused_on = fused_gemv_on();
  const bool quant_input = prefill && (mode == 2 || mode == 4) && batch > 128;
  const bool fused = fused_on && (mode == 4 || mode == 7) && !quant_input && cols % 16 == 0;
  // `WW_DECODE_FUSE` (native/decode_fuse.cuh): the plain packed path
  // (`prepare -> mx_project -> mx_sum`) is the only one with fused kernels. A
  // hop wait handed to any other path runs as the plain poller first.
  const bool plain_packed = (mode == 4 || mode == 7) && !(c->wide_mx && mode == 4 && prefill && batch > 128) &&
                            !y_bf16 && !fused;
  auto flush_spin = [&](int reason) -> int {
    if (!req || !req->spin || req->spin_done) return 0;
    req->spin_done = true;
    ds_fuse_decline(reason);
    return ds_hop_spin_launch(req->spin);
  };
  if (req && req->spin && !plain_packed) {
    if (int e = flush_spin(WW_FUSE_DECLINE_PATH)) {
      snprintf(error_message, sizeof(error_message), "hop wait before the projection: %s",
               cudaGetErrorString(cudaError_t(e)));
      return -1;
    }
  }
  // `prep`: the projection rounds the FP32 input itself (cols in whole
  // 16-column tiles, 8-byte aligned float2 loads). Never inside a recording.
  bool fold_prep = false;
  if (plain_packed && !quant_input && cols % 16 == 0 && (reinterpret_cast<uintptr_t>(x) & 7) == 0 &&
      ds_fuse_on(WW_FUSE_PREP)) {
    if (ds_fuse_capturing()) ds_fuse_decline(WW_FUSE_DECLINE_CAPTURE);
    else fold_prep = true;
  }
  // The entry tail registered for this projection's split sum, if any.
  auto sum_tail = [&]() -> FuseTail * {
    return ds_fuse_tail_launchable() ? ds_fuse_tail_claim(c->device, rows, batch) : nullptr;
  };
  auto launch_tail = [&](FuseTail *t, const float *parts, int splits, bool round) -> int {
    const int e = t->launch(*t, parts, y, ny, splits, round);
    if (e == 0) {
      t->consumed = 1;
      ds_fuse_count(WW_FUSE_ENTRY);
    }
    return e;
  };
  if (c->wide_mx && mode==4 && prefill && batch>128) {
    c->lt.reuse_next = reuse_input;
    return c->lt.multiply(w,x,y,rows,cols,batch,groups,round_output,y_bf16);
  }
  if (y_bf16) {
    snprintf(error_message, sizeof(error_message), "BF16 output requested outside the wide prompt GEMM");
    return -1;
  }
  if (mode == 3) {
    auto weights = static_cast<const __nv_fp8_e4m3 *>(w);
    auto scales = static_cast<const unsigned char *>(w) + size_t(rows) * cols;
    if (batch == 1)
      head_gemv<1><<<(rows + 7) / 8, 256, 0, ds_stream()>>>(weights, scales, x, y, rows, cols, batch);
    else
      head_gemv<4><<<dim3((rows + 7) / 8, (batch+3)/4), 256, 0, ds_stream()>>>(weights, scales, x, y, rows, cols, batch);
    CUDA(cudaGetLastError());
    return 0;
  }
  if(mode==5 || mode==6){
    int splits=(cols+1023)/1024;
    if(c->partial.resize(size_t(splits)*ny*sizeof(float)))return -1;
    // `WW_DOT_TILE=1`: more tokens per block for larger batches (fewer
    // weight re-reads; identical sums).
    static const bool adaptive = [] { const char *v = ds_getenv_flag("WW_DOT_TILE"); return v && v[0] == '1'; }();
    const int tile = !adaptive ? 4 : batch >= 32 ? 16 : batch >= 12 ? 8 : 4;
    dim3 grid(rows,(batch+tile-1)/tile,splits);
    auto parts=static_cast<float*>(c->partial.ptr);
    if (const int ws_rows = stable_dot_ws_on() ? stable_dot_ws_rows(rows, groups, batch) : 0) {
      const int ws_tokens = stable_dot_ws_tokens();
      const dim3 ws_grid(rows / ws_rows, splits, (batch + ws_tokens - 1) / ws_tokens);
      ws_tiles_dispatch(ws_rows, ws_tokens, [&](auto rows_tag, auto tokens_tag) {
        constexpr int R = decltype(rows_tag)::value, TB = decltype(tokens_tag)::value;
        if (mode == 5)
          ww_launch(WW_PDL_KERNEL(static_cast<StableDotWsFn<float>>(stable_dot<float, R, TB, Pdl>)), ws_grid, 128, 0, ds_stream(),
                    WeightStationary{}, static_cast<const float *>(w), x, parts, rows, cols, batch, groups);
        else
          ww_launch(WW_PDL_KERNEL(static_cast<StableDotWsFn<__nv_bfloat16>>(stable_dot<__nv_bfloat16, R, TB, Pdl>)), ws_grid, 128, 0,
                    ds_stream(), WeightStationary{}, static_cast<const __nv_bfloat16 *>(w), x, parts, rows, cols,
                    batch, groups);
      });
      CUDA(cudaGetLastError());
      stable_dot_ws_launches.fetch_add(1, std::memory_order_relaxed);
      stable_dot_ws_tile_launches[ws_tile_index(ws_rows, ws_tokens)].fetch_add(1, std::memory_order_relaxed);
      if (FuseTail *t = sum_tail()) {
        CUDA(cudaError_t(launch_tail(t, parts, splits, round_output != 0)));
        return 0;
      }
      ww_launch(WW_PDL_KERNEL(static_cast<MxSumFn>(mx_sum<Pdl>)), (ny+255)/256, 256, 0, ds_stream(), static_cast<const float*>(parts),y,ny,splits,round_output != 0);
      CUDA(cudaGetLastError());
      return 0;
    }
    auto launch = [&](auto fused_tag, auto tile_tag, int *counters) {
      constexpr bool F = decltype(fused_tag)::value;
      constexpr int T = decltype(tile_tag)::value;
      if(mode==5)ww_launch(WW_PDL_KERNEL(static_cast<StableDotFn<float>>(stable_dot<float,F,T, Pdl>)), grid, 128, 0, ds_stream(), static_cast<const float*>(w),x,parts,rows,cols,batch,groups,splits,y,counters,round_output);
      else ww_launch(WW_PDL_KERNEL(static_cast<StableDotFn<__nv_bfloat16>>(stable_dot<__nv_bfloat16,F,T, Pdl>)), grid, 128, 0, ds_stream(), static_cast<const __nv_bfloat16*>(w),x,parts,rows,cols,batch,groups,splits,y,counters,round_output);
    };
    auto dispatch = [&](auto fused_tag, int *counters) {
      if (tile == 16) launch(fused_tag, std::integral_constant<int,16>{}, counters);
      else if (tile == 8) launch(fused_tag, std::integral_constant<int,8>{}, counters);
      else launch(fused_tag, std::integral_constant<int,4>{}, counters);
    };
    if (fused_dot) {
      const size_t slots = size_t(grid.x) * grid.y * sizeof(int);
      if (c->counters.cap < slots) {
        if (c->counters.resize(slots)) return -1;
        CUDA(cudaMemsetAsync(c->counters.ptr, 0, c->counters.cap, ds_stream()));
      }
      dispatch(std::true_type{}, static_cast<int *>(c->counters.ptr));
      CUDA(cudaGetLastError());
      return 0;
    }
    dispatch(std::false_type{}, nullptr);
    CUDA(cudaGetLastError());
    if (FuseTail *t = sum_tail()) {
      CUDA(cudaError_t(launch_tail(t, parts, splits, round_output != 0)));
      return 0;
    }
    ww_launch(WW_PDL_KERNEL(static_cast<MxSumFn>(mx_sum<Pdl>)), (ny+255)/256, 256, 0, ds_stream(), static_cast<const float*>(parts),y,ny,splits,round_output != 0);
    CUDA(cudaGetLastError());
    return 0;
  }
  const void *a = x;
  auto kind = CUDA_R_32F;
  if (mode && !fused && !fold_prep) {
    if (c->short_input.resize(nx * 2))
      return -1;
    const unsigned prep_ctas = unsigned((nx + 255) / 256);
    if (req && req->spin && !req->spin_done && !ds_hop_spin_fits(c->device, prep_ctas, 256))
      CUDA(cudaError_t(flush_spin(WW_FUSE_DECLINE_GRID)));
    if (req && req->spin && !req->spin_done) {
      // `hop`: the TP-input poller folded into this `prepare`.
      ww_launch(WW_PDL_KERNEL(static_cast<PrepareSpinFn>(prepare<Pdl>)), prep_ctas, 256, 0, ds_stream(), FuseSpin{},
                *req->spin, (const float *)a, (__nv_bfloat16 *)c->short_input.ptr, nx,
                bool(prefill && (mode == 2 || mode == 4) && batch > 128));
      CUDA(cudaGetLastError());
      req->spin_done = true;
      ds_fuse_count(WW_FUSE_HOP);
    } else {
      ww_launch(WW_PDL_KERNEL(static_cast<PrepareFn>(prepare<Pdl>)), (nx + 255) / 256, 256, 0, ds_stream(), (const float *)a,
                (__nv_bfloat16 *)c->short_input.ptr, nx,
                bool(prefill && (mode == 2 || mode == 4) && batch > 128));
      CUDA(cudaGetLastError());
    }
    a = c->short_input.ptr;
    kind = CUDA_R_16BF;
  }
  if (mode == 4 || mode == 7) {
    int splits=mx_splits(full_rows, cols);
    if(c->partial.resize(size_t(splits)*ny*sizeof(float)))return -1;
    auto weights=static_cast<const uint2*>(w);
    auto scales=static_cast<const unsigned char*>(w)+size_t(rows)*cols;
    auto values=static_cast<const __nv_bfloat16*>(a);
    auto parts=static_cast<float*>(c->partial.ptr);
    // Head verification and large backbone batches can each reuse a decoded
    // weight across independent eight-token fragments.
    const int tiles = (mode == 7 || batch >= 32) ? mx_tiles : 1;
    // Eight tiles exist for the vocabulary head only (`WW_HEAD_TOKEN_TILES`);
    // any other count would launch a grid the kernels do not cover.
    if (tiles != 1 && tiles != 2 && tiles != 4 && !(mode == 7 && tiles == 8)) {
      snprintf(error_message, sizeof(error_message), "unsupported MXFP8 token tiles %d (mode %d)", tiles, mode);
      return -1;
    }
    dim3 grid(rows / 64, (batch + tiles * 8 - 1) / (tiles * 8), splits);
    if (fused) {
      // One launch: FP32 input rounded in the kernel, split partials summed
      // by the last CTA of each tile (`prepare` + `mx_project` + `mx_sum`).
      const size_t slots = size_t(grid.x) * grid.y * sizeof(int);
      if (c->counters.cap < slots) {
        if (c->counters.resize(slots)) return -1;
        CUDA(cudaMemsetAsync(c->counters.ptr, 0, c->counters.cap, ds_stream()));
      }
      auto counters = static_cast<int *>(c->counters.ptr);
      const int round = round_output || mode == 7;
      if (mode == 7 && tiles == 8)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,8,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (mode == 7 && tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,4,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (mode == 7 && tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,2,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (mode == 7)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,1,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,4,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else if (tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,2,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      else
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,1,true,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,nullptr,parts,rows,cols,batch,groups,splits,x,y,counters,round);
      CUDA(cudaGetLastError());
      if (tiles == 8) head_tiles8_launches.fetch_add(1, std::memory_order_relaxed);
      return 0;
    }
    if (fold_prep) {
      // `prep`: no `prepare`; the projection reads `x` and rounds it per
      // element. `hop`: a pending TP-input wait spins at its start (mode 4).
      const unsigned long long ctas = (unsigned long long)grid.x * grid.y * grid.z;
      if (req && req->spin && !req->spin_done && (mode != 4 || !ds_hop_spin_fits(c->device, ctas, 128)))
        CUDA(cudaError_t(flush_spin(mode != 4 ? WW_FUSE_DECLINE_PATH : WW_FUSE_DECLINE_GRID)));
      const bool spin = req && req->spin && !req->spin_done;
      const HopSpin none{};
      const HopSpin &s = spin ? *req->spin : none;
      if (mode == 7 && tiles == 8)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<true,8,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (mode == 7 && tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<true,4,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (mode == 7 && tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<true,2,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (mode == 7)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<true,1,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (tiles == 4 && spin)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,4,true,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,4,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (tiles == 2 && spin)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,2,true,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,2,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else if (spin)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,1,true,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      else
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectRoundFn>(mx_project<false,1,false,Pdl>)), grid, 128, 0, ds_stream(), FuseRound{},s,weights,scales,x,parts,rows,cols,batch,groups,splits);
      CUDA(cudaGetLastError());
      ds_fuse_count(WW_FUSE_PREP);
      if (spin) {
        req->spin_done = true;
        ds_fuse_count(WW_FUSE_HOP);
      }
    } else if (mode == 7 && tiles == 8)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,8,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else if (mode == 7 && tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,4,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else if (mode == 7 && tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,2,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else if (mode == 7)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<true,1,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else if (tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,4,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else if (tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,2,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    else
        ww_launch(WW_PDL_KERNEL(static_cast<MxProjectFn>(mx_project<false,1,false,Pdl>)), grid, 128, 0, ds_stream(), weights,scales,values,parts,rows,cols,batch,groups,splits,nullptr,nullptr,nullptr,0);
    CUDA(cudaGetLastError());
    if (tiles == 8) head_tiles8_launches.fetch_add(1, std::memory_order_relaxed);
    if (req && req->pub) {
      // `hop`: the signal of this output (the direct TP return) published by
      // the split sum's last CTA.
      ww_launch(WW_PDL_KERNEL(static_cast<MxSumPublishFn>(mx_sum<Pdl>)), (ny+255)/256, 256, 0, ds_stream(), FusePublish{},
                *req->pub, static_cast<const float*>(c->partial.ptr),y,ny,splits,bool(round_output || mode==7));
      CUDA(cudaGetLastError());
      req->pub_done = true;
      ds_fuse_count(WW_FUSE_HOP);
      return 0;
    }
    if (FuseTail *t = sum_tail()) {
      CUDA(cudaError_t(launch_tail(t, static_cast<const float *>(c->partial.ptr), splits, round_output || mode == 7)));
      return 0;
    }
    ww_launch(WW_PDL_KERNEL(static_cast<MxSumFn>(mx_sum<Pdl>)), (ny+255)/256, 256, 0, ds_stream(), static_cast<const float*>(c->partial.ptr),y,ny,splits,bool(round_output || mode==7));
    CUDA(cudaGetLastError());
    return 0;
  }
  int block = rows / groups;
  float alpha = 1, beta = 0;
  BLAS(cublasSetStream(c->blas, ds_stream()));
  // cublasSetStream put the handle back on cuBLAS's default pool.
  if (c->workspace.ptr)
    BLAS(cublasSetWorkspace(c->blas, c->workspace.ptr, c->workspace.cap));
  for (int g = 0; g < groups; ++g) {
    const size_t item = mode ? 2 : 4;
    BLAS(cublasGemmEx(c->blas, CUBLAS_OP_T, CUBLAS_OP_N, block, batch, cols,
                      &alpha, (char *)w + size_t(g) * block * cols * item, kind,
                      cols, (char *)a + size_t(g) * cols * item, kind,
                      groups * cols, &beta, y + g * block, CUDA_R_32F, rows,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }
  if (round_output) {
    round_bf16<<<(ny + 255) / 256, 256, 0, ds_stream()>>>(y, ny);
    CUDA(cudaGetLastError());
  }
  return 0;
}

// `WW_DENSE_GROUPED=1`: independent decode projections that read one FP32
// input buffer (each job its own rows of it) in one launch sequence
// (native/mxfp8.cuh, `DenseGrouped`). Rust mirror: `runtime::DenseJob`.
//   mode 4 (packed MXFP8): one `prepare` over the whole input (elementwise,
//     so each job's rows hold `ds_project`'s BF16 values), one grouped
//     `mx_project`, one grouped `mx_sum` — instead of three launches per job.
//   modes 5/6 (FP32/BF16 stable dots, `WW_STABLE_DOT_WS=1` only): one
//     grouped weight-stationary `stable_dot`, one grouped `mx_sum`.
// Every job keeps its standalone launch's split count (`mx_splits(rows, cols)`
// or ceil(cols / 1024)), token tiling, partial layout and rounding, so its
// outputs are `ds_project`'s bits. Returns -2 (nothing launched) when the jobs
// cannot share a launch: the caller then runs them one by one.
struct DsDenseJob {
  const void *w;
  float *y;
  long long in_offset;
  int rows, cols, batch, round, mx_tiles;
};
static std::atomic<unsigned long long> dense_grouped_launches{0};
extern "C" unsigned long long ds_dense_grouped_launches() { return dense_grouped_launches.load(); }
namespace {
struct GroupedPlan {
  int kernel = 0;       // mode 4: token tiles; modes 5/6: WS rows per CTA (R)
  int tokens = 0;       // modes 5/6: WS tokens per CTA (TB)
  size_t parts = 0;     // partial floats over all jobs
  size_t input = 0;     // BF16 input bytes (mode 4)
};
int grouped_splits(int mode, int rows, int cols) {
  return mode == 4 ? mx_splits(rows, cols) : (cols + 1023) / 1024;
}
// 0 and `plan` filled when the jobs can share a launch, else -2.
int grouped_plan(const DsDenseJob *jobs, int n, size_t x_elems, int mode, GroupedPlan *plan) {
  if (n < 1 || n > kDenseGroupJobs || !jobs || (mode != 4 && mode != 5 && mode != 6) || fused_gemv_on())
    return -2;
  if (mode != 4 && !stable_dot_ws_on()) return -2;
  const int cols = jobs[0].cols;
  long long ctas = 0;
  for (int k = 0; k < n; ++k) {
    const DsDenseJob &j = jobs[k];
    if (!j.w || !j.y || j.rows <= 0 || j.cols != cols || cols <= 0 || j.batch < 1 || j.batch > 128 ||
        j.in_offset < 0 || size_t(j.in_offset) + size_t(j.batch) * cols > x_elems)
      return -2;
    int kernel;
    long long job_ctas;
    if (mode == 4) {
      if (j.rows % 64 || cols % 32) return -2;
      // `ds_project`'s tile rule for mode 4 (at most 128 rows: no prompt paths).
      kernel = j.batch >= 32 ? j.mx_tiles : 1;
      if (kernel != 1 && kernel != 2 && kernel != 4) return -2;
      job_ctas = (long long)(j.rows / 64) * ((j.batch + 8 * kernel - 1) / (8 * kernel)) *
                 grouped_splits(mode, j.rows, cols);
    } else {
      kernel = stable_dot_ws_rows(j.rows, 1, j.batch);
      if (!kernel) return -2;
      const int tb = stable_dot_ws_tokens();
      job_ctas = (long long)(j.rows / kernel) * grouped_splits(mode, j.rows, cols) * ((j.batch + tb - 1) / tb);
      plan->tokens = tb;
    }
    if (k && kernel != plan->kernel) return -2;
    plan->kernel = kernel;
    ctas += job_ctas;
    plan->parts += size_t(grouped_splits(mode, j.rows, cols)) * j.rows * j.batch;
  }
  if (ctas > (1ll << 30)) return -2;
  plan->input = mode == 4 ? x_elems * sizeof(__nv_bfloat16) : 0;
  return 0;
}
} // namespace
// `growth` non-null: plan only (no launch); *growth = the net scratch bytes
// the launch would allocate on this context (as `ds_dense_growth`).
extern "C" int ds_project_grouped(Context *c, const float *x, size_t x_elems, const DsDenseJob *jobs, int n,
                                  int mode, size_t *growth) {
  GroupedPlan plan;
  if (grouped_plan(jobs, n, x_elems, mode, &plan)) return -2;
  if (growth) {
    const size_t parts = plan.parts * sizeof(float);
    *growth = (plan.input > c->short_input.cap ? plan.input - c->short_input.cap : 0) +
              (parts > c->partial.cap ? parts - c->partial.cap : 0);
    return 0;
  }
  CUDA(cudaSetDevice(c->device));
  // Same one-shot flags as `ds_project`: none of them applies to these paths.
  c->reuse_input = false;
  if (c->y_bf16) {
    c->y_bf16 = false;
    snprintf(error_message, sizeof(error_message), "BF16 output requested for a grouped projection");
    return -1;
  }
  if (c->partial.resize(plan.parts * sizeof(float))) return -1;
  auto base = static_cast<float *>(c->partial.ptr);
  SumGroup sums{};
  sums.count = n;
  int sum_blocks = 0;
  size_t offset = 0;
  if (mode == 4) {
    if (c->short_input.resize(plan.input)) return -1;
    auto values = static_cast<__nv_bfloat16 *>(c->short_input.ptr);
    ww_launch(WW_PDL_KERNEL(static_cast<PrepareFn>(prepare<Pdl>)), (x_elems + 255) / 256, 256, 0, ds_stream(), x, values, x_elems, false);
    CUDA(cudaGetLastError());
    MxGroup g{};
    g.count = n;
    int ctas = 0;
    for (int k = 0; k < n; ++k) {
      const DsDenseJob &j = jobs[k];
      const int splits = grouped_splits(mode, j.rows, j.cols);
      auto &m = g.job[k];
      m.weights = static_cast<const uint2 *>(j.w);
      m.scales = static_cast<const unsigned char *>(j.w) + size_t(j.rows) * j.cols;
      m.input = values + j.in_offset;
      m.partial = base + offset;
      m.rows = j.rows;
      m.cols = j.cols;
      m.batch = j.batch;
      m.splits = splits;
      m.gx = j.rows / 64;
      m.gy = (j.batch + 8 * plan.kernel - 1) / (8 * plan.kernel);
      m.first = ctas;
      ctas += m.gx * m.gy * splits;
      const size_t count = size_t(j.rows) * j.batch;
      sums.job[k] = {base + offset, j.y, count, splits, j.round, sum_blocks};
      sum_blocks += int((count + 255) / 256);
      offset += size_t(splits) * count;
    }
    CUDA(ds_grouped_mx_project(g, plan.kernel, ctas));
  } else {
    DotGroup g{};
    g.count = n;
    int ctas = 0;
    for (int k = 0; k < n; ++k) {
      const DsDenseJob &j = jobs[k];
      const int splits = grouped_splits(mode, j.rows, j.cols);
      auto &d = g.job[k];
      d.weights = j.w;
      d.x = x + j.in_offset;
      d.parts = base + offset;
      d.rows = j.rows;
      d.cols = j.cols;
      d.batch = j.batch;
      d.gx = j.rows / plan.kernel;
      d.gy = splits;
      d.first = ctas;
      ctas += d.gx * d.gy * ((j.batch + plan.tokens - 1) / plan.tokens);
      const size_t count = size_t(j.rows) * j.batch;
      sums.job[k] = {base + offset, j.y, count, splits, j.round, sum_blocks};
      sum_blocks += int((count + 255) / 256);
      offset += size_t(splits) * count;
    }
    CUDA(ds_grouped_stable_dot(g, mode, plan.kernel, plan.tokens, ctas));
    stable_dot_ws_tile_launches[ws_tile_index(plan.kernel, plan.tokens)].fetch_add(1, std::memory_order_relaxed);
  }
  CUDA(ds_grouped_mx_sum(sums, sum_blocks));
  dense_grouped_launches.fetch_add(1, std::memory_order_relaxed);
  return 0;
}

// Head-parallel prefill: groups [first, first+count) of a wide MXFP8 grouped
// projection. Only the prefill cuBLASLt path has per-group plans; other modes
// report -2 so the caller keeps the full projection.
extern "C" int ds_project_groups(Context *c, const void *w, const float *x, float *y,
                                 int rows, int cols, int batch, int groups, int first, int count,
                                 int mode, int round_output, int prefill) {
  LANE_CHECK(c);
  CUDA(cudaSetDevice(c->device));
  const bool x_bf16 = c->x_bf16;
  c->x_bf16 = false;
  mode = projection_mode(c, mode, batch, prefill);
  if (!(c->wide_mx && mode==4 && prefill && batch>128)) return -2;
  return c->lt.multiply_groups(w,x,y,rows,cols,batch,groups,first,count,round_output,false,x_bf16);
}

// Host entry point used by the small standalone numeric test.
extern "C" int ds_gemm(Context *c, const void *w, const float *x, float *y,
                       int rows, int cols, int batch, int groups, int mode) {
  CUDA(cudaSetDevice(c->device));
  size_t nx = size_t(cols) * groups * batch, ny = size_t(rows) * batch;
  if (c->input.resize(nx * 4) || c->output.resize(ny * 4))
    return -1;
  CUDA(cudaMemcpy(c->input.ptr, x, nx * 4, cudaMemcpyHostToDevice));
  if (ds_project(c, w, (const float *)c->input.ptr, (float *)c->output.ptr,
                 rows, cols, batch, groups, mode, 0, mode != 5 && mode != 6, 1, rows))
    return -1;
  CUDA(cudaMemcpy(y, c->output.ptr, ny * 4, cudaMemcpyDeviceToHost));
  return 0;
}

extern "C" void ds_dense_y_bf16_once(Context *c) { if (c) c->y_bf16 = true; }
// Drop a pending `ds_dense_y_bf16_once` that no projection consumed (the
// caller failed before the call, e.g. a dense scratch prepare that could not
// be recovered): a stale flag would make the next wide prompt GEMM on this
// context write BF16 into an FP32 output.
extern "C" void ds_dense_y_bf16_clear(Context *c) { if (c) c->y_bf16 = false; }
extern "C" void ds_dense_x_bf16_once(Context *c) { if (c) c->x_bf16 = true; }

// Print the release trace on demand (tests, future signal handlers).
extern "C" void ds_release_trace_dump_now(const char *why) { ds_trace::dump(why ? why : "requested", __FILE__, __LINE__); }
// Rust-side allocations and releases, recorded under the caller's tag.
extern "C" int ds_trace_cuda_malloc(void **ptr, size_t bytes, const char *tag) {
    return int(ds_trace_cudaMalloc(ptr, bytes, tag, 0));
}
extern "C" int ds_trace_cuda_free(void *ptr, const char *tag) { return int(ds_trace_cudaFree(ptr, tag, 0)); }
extern "C" int ds_trace_cuda_host_alloc(void **ptr, size_t bytes, unsigned flags, const char *tag) {
    return int(ds_trace_cudaHostAlloc(ptr, bytes, flags, tag, 0));
}
extern "C" int ds_trace_cuda_free_host(void *ptr, const char *tag) { return int(ds_trace_cudaFreeHost(ptr, tag, 0)); }
