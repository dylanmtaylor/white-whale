// Coordinate two output-row shards without synchronizing the inference thread.
// Dense kernels run on each device's legacy default stream. A nonblocking copy
// stream on the destination of each transfer keeps the other shard runnable.
#include "env_flag.cuh"
#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <new>
#include <cstdlib>
#include <mutex>
#include <vector>
#include <algorithm>
#include <string>
#include "decode_fuse.cuh"

struct Context;
extern "C" int ds_project(Context *ctx, const void *w, const float *x, float *y,
                          int rows, int cols, int batch, int groups, int mode,
                          int round_output, int prefill, int mx_tiles, int full_rows);
extern "C" int ds_project_fused(Context *ctx, const void *w, const float *x, float *y,
                                int rows, int cols, int batch, int groups, int mode,
                                int round_output, int prefill, int mx_tiles, int full_rows,
                                const HopSpin *spin, const HopPublish *pub);
namespace {
struct Fence {
  int device = -1;
  cudaEvent_t done = nullptr;
  cudaStream_t transfer = nullptr;
  ~Fence() {
    if (device < 0) return;
    cudaSetDevice(device);
    if (transfer) ds_destroy_stream(transfer);
    if (done) cudaEventDestroy(done);
  }
  cudaError_t init(int d) {
    device = d;
    auto e = cudaSetDevice(d);
    if (e == cudaSuccess)
      e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming);
    if (e == cudaSuccess)
      e = ds_create_stream(&transfer, cudaStreamNonBlocking);
    return e;
  }
};
struct Link {
  Fence owner, peer;
  cudaEvent_t input_ready = nullptr, output_ready = nullptr;
  // Concurrent halves exchange: per-direction packed/sent events, created on
  // the device whose streams record them (home: h_*, peer: p_*).
  cudaEvent_t h_packed = nullptr, h_sent = nullptr, p_packed = nullptr, p_sent = nullptr;
  // `WW_WOB_SLICES`: per token slice, input halves sent (h/p), peer result
  // packed (pd) and landed on the owner (od).
  cudaEvent_t hs[8] = {}, ps[8] = {}, pd[8] = {}, od[8] = {};
  ~Link() {
    if (input_ready) { cudaSetDevice(peer.device); cudaEventDestroy(input_ready); }
    if (output_ready) { cudaSetDevice(owner.device); cudaEventDestroy(output_ready); }
  }
};
cudaError_t enable(int dev, int peer) {
  int available = 0;
  auto e = cudaDeviceCanAccessPeer(&available, dev, peer);
  if (e != cudaSuccess) return e;
  if (!available) return cudaErrorPeerAccessUnsupported;
  if ((e = cudaSetDevice(dev)) != cudaSuccess) return e;
  e = cudaDeviceEnablePeerAccess(peer, 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    cudaGetLastError();
    return cudaSuccess;
  }
  return e;
}

__global__ void pack_bf16(const float *src, __nv_bfloat16 *dst, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[i]=__float2bfloat16_rn(src[i]);
}
// Widen a contiguous [batch, half] bf16 block into columns [offset,
// offset+half) of a [batch, cols] fp32 matrix.
__global__ void unpack_cols(const __nv_bfloat16 *src, float *dst, int half, int cols, int offset, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[(i/half)*cols + offset + i%half]=__bfloat162float(src[i]);
}
__global__ void unpack_bf16(const __nv_bfloat16 *src, float *dst, size_t count) {
  size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i<count) dst[i]=__bfloat162float(src[i]);
}
__global__ void interleave(const float *parts, float *out, int half, int elements, bool packed) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elements) return;
  int token = i / half;
  size_t at = size_t(token) * 2 * half + i % half;
  out[at] = parts[i];
  out[at + half] = packed ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(parts+elements)[i]) : parts[elements + i];
}
// `interleave` over the element range [i0, i1) only (one landed token slice
// of `ds_tp_project_sliced`): the same element operations, so the slices
// together write exactly what one `interleave` over [0, elements) writes.
__global__ void interleave_range(const float *parts, float *out, int half, int elements, bool packed,
                                 int i0, int i1) {
  int i = i0 + int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= i1) return;
  int token = i / half;
  size_t at = size_t(token) * 2 * half + i % half;
  out[at] = parts[i];
  out[at + half] = packed ? __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(parts+elements)[i]) : parts[elements + i];
}
} // namespace

// Live links, for the decode-graph check that no transfer stream was left in
// capture mode (`ds_tp_transfer_capturing`).
std::mutex &links_mutex() { static std::mutex m; return m; }
std::vector<Link *> &live_links() { static std::vector<Link *> v; return v; }
extern "C" int ds_tp_new(int owner, int peer, void **output) {
  auto *l = new (std::nothrow) Link;
  if (!l) return cudaErrorMemoryAllocation;
  auto e = enable(owner, peer);
  if (e == cudaSuccess) e = enable(peer, owner);
  if (e == cudaSuccess) e = l->peer.init(peer);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&l->input_ready, cudaEventDisableTiming);
  if (e == cudaSuccess) e = l->owner.init(owner);
  if (e == cudaSuccess) e = cudaEventCreateWithFlags(&l->output_ready, cudaEventDisableTiming);
  if (e != cudaSuccess) { delete l; cudaSetDevice(owner); return e; }
  *output = l;
  {
    std::lock_guard<std::mutex> lock(links_mutex());
    live_links().push_back(l);
  }
  return cudaSetDevice(owner);
}
extern "C" void ds_tp_destroy(Link *l) {
  int current;
  if (cudaGetDevice(&current) != cudaSuccess) return;
  {
    std::lock_guard<std::mutex> lock(links_mutex());
    auto &v = live_links();
    v.erase(std::remove(v.begin(), v.end(), l), v.end());
  }
  delete l;
  cudaSetDevice(current);
}

#define TRY(call) do { cudaError_t e = (call); if (e != cudaSuccess) return int(e); } while (0)
// Head-parallel prefill: like ds_tp_project, but each device keeps its half
// of the output rows (out_home on the owner, out_peer on the peer) instead of
// gathering the peer half. The owner's stream still waits for the peer's
// projection, so reuse of the shared peer staging stays ordered as before.
extern "C" int ds_tp_project_split(Link *l, Context *home_ctx, Context *peer_ctx,
                                   const void *w_home, const void *w_peer, const float *x,
                                   float *out_home, float *x_peer, float *out_peer,
                                   __nv_bfloat16 *home_wire, __nv_bfloat16 *peer_wire,
                                   int rows, int cols, int batch, int mode, int round_output,
                                   int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const size_t x_bytes = size_t(batch) * cols * sizeof(float);
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    const bool packed = home_wire != nullptr;
    if (packed) {
      pack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(x,home_wire,x_bytes/4);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(l->peer.transfer, l->owner.done));
    if (packed)
      TRY(cudaMemcpyPeerAsync(peer_wire,peer,home_wire,home,x_bytes/2,l->peer.transfer));
    else
      TRY(cudaMemcpyPeerAsync(x_peer,peer,x,home,x_bytes,l->peer.transfer));
    TRY(cudaEventRecord(l->input_ready, l->peer.transfer));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(peer_wire,x_peer,x_bytes/4);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaEventRecord(l->peer.done, ds_stream()));
    TRY(cudaSetDevice(home));
    if (ds_project(home_ctx, w_home, x, out_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(ds_stream(), l->peer.done));
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// `WW_HALVES_CONCURRENT` (default 0): the two packed input halves cross the
// link at the same time on each side's transfer stream. On the null streams
// the second push started only after the first finished (legacy-stream
// ordering of peer copies), costing one 67 MB transfer per layer.
static bool halves_concurrent() {
  static const bool on = [] {
    const char *v = ds_getenv_flag("WW_HALVES_CONCURRENT");
    return v && v[0] == '1';
  }();
  return on;
}
// `WW_WOB_SLICES` (1..8): token slices of a concurrent halves call of at
// least 2048 tokens.
static int halves_slices(int batch) {
  static const int slices_env = [] {
    const char *v = ds_getenv_flag("WW_WOB_SLICES");
    int n = v ? std::atoi(v) : 1;
    return n < 1 ? 1 : (n > 8 ? 8 : n);
  }();
  return batch >= 2048 ? slices_env : 1;
}
// The largest token count one `ds_project` call of `ds_tp_project_halves`
// gets for this batch (the slice length when it slices), so the caller
// grows the dense scratch to exactly what the slices use.
extern "C" int ds_tp_halves_rows(int batch, int packed) {
  if (!packed || !halves_concurrent()) return batch;
  const int ns = halves_slices(batch);
  return ns > 1 ? (batch + ns - 1) / ns : batch;
}

// Head-parallel prefill: the input arrives as two column halves, x_home on
// the owner and x_peer_half on the peer (each [batch, cols/2]). Assemble the
// full input on both devices with exact fp32 copies, then compute and gather
// exactly as ds_tp_project does.
extern "C" int ds_tp_project_halves(Link *l, Context *home_ctx, Context *peer_ctx,
                                    const void *w_home, const void *w_peer,
                                    const float *x_home, const float *x_peer_half,
                                    float *x_full, float *out, float *parts_home,
                                    float *x_peer, float *out_peer,
                                    __nv_bfloat16 *home_send, __nv_bfloat16 *home_receive,
                                    __nv_bfloat16 *peer_send, __nv_bfloat16 *peer_receive,
                                    __nv_bfloat16 *peer_result,
                                    int rows, int cols, int batch, int mode, int round_output,
                                    int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2, hc = cols / 2;
  const int n = batch * half;
  const size_t m = size_t(batch) * hc;
  const size_t row = size_t(cols) * sizeof(float), part = size_t(hc) * sizeof(float);
  // Rounded outputs are bf16 values, so a bf16 wire is exact (as ds_tp_project).
  const bool packed = round_output && home_send && peer_send;
  if (packed && halves_concurrent()) {
    auto make = [](int dev, cudaEvent_t &e) -> cudaError_t {
      if (e) return cudaSuccess;
      auto r = cudaSetDevice(dev);
      return r == cudaSuccess ? cudaEventCreateWithFlags(&e, cudaEventDisableTiming) : r;
    };
    TRY(make(home, l->h_packed)); TRY(make(home, l->h_sent));
    TRY(make(peer, l->p_packed)); TRY(make(peer, l->p_sent));
    const int ns = halves_slices(batch);
    if (ns > 1) {
      for (int k = 0; k < ns; ++k) {
        TRY(make(home, l->hs[k])); TRY(make(home, l->od[k]));
        TRY(make(peer, l->ps[k])); TRY(make(peer, l->pd[k]));
      }
      const int per = (batch + ns - 1) / ns;
      auto sl = [&](int k, int &a, int &b) { a = std::min(batch, k * per); b = std::min(batch, a + per); };
      auto enqueue3 = [&]() -> int {
        // Inputs: each side's half crosses slice by slice on its transfer stream.
        TRY(cudaSetDevice(home));
        TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
        pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(l->h_packed, ds_stream()));
        TRY(cudaStreamWaitEvent(l->owner.transfer, l->h_packed));
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          if (b > a)
            TRY(cudaMemcpyPeerAsync(peer_receive + size_t(a) * hc, peer, home_send + size_t(a) * hc, home,
                                    size_t(b - a) * hc * 2, l->owner.transfer));
          TRY(cudaEventRecord(l->hs[k], l->owner.transfer));
        }
        TRY(cudaSetDevice(peer));
        TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                              cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
        pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
        TRY(cudaGetLastError());
        TRY(cudaEventRecord(l->p_packed, ds_stream()));
        TRY(cudaStreamWaitEvent(l->peer.transfer, l->p_packed));
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          if (b > a)
            TRY(cudaMemcpyPeerAsync(home_receive + size_t(a) * hc, home, peer_send + size_t(a) * hc, peer,
                                    size_t(b - a) * hc * 2, l->peer.transfer));
          TRY(cudaEventRecord(l->ps[k], l->peer.transfer));
        }
        // Peer: per slice unpack, project, pack; the owner pulls each result.
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(ds_stream(), l->hs[k]));
          if (b > a) {
            const size_t ms = size_t(b - a) * hc, nsl = size_t(b - a) * half;
            unpack_cols<<<(ms+255)/256, 256, 0, ds_stream()>>>(peer_receive + size_t(a) * hc, x_peer + size_t(a) * cols, hc, cols, 0, ms);
            TRY(cudaGetLastError());
            if (ds_project(peer_ctx, w_peer, x_peer + size_t(a) * cols, out_peer + size_t(a) * half, half, cols, b - a, 1,
                           mode, round_output, prefill, mx_tiles, rows)) return -1;
            pack_bf16<<<(nsl+255)/256, 256, 0, ds_stream()>>>(out_peer + size_t(a) * half, peer_result + size_t(a) * half, nsl);
            TRY(cudaGetLastError());
          }
          TRY(cudaEventRecord(l->pd[k], ds_stream()));
        }
        // peer_send is rewritten by the next call: the peer's pushes must be done.
        TRY(cudaStreamWaitEvent(ds_stream(), l->ps[ns - 1]));
        TRY(cudaEventRecord(l->peer.done, ds_stream()));
        TRY(cudaSetDevice(home));
        auto *landing = reinterpret_cast<__nv_bfloat16 *>(parts_home + n);
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(l->owner.transfer, l->pd[k]));
          if (b > a)
            TRY(cudaMemcpyPeerAsync(landing + size_t(a) * half, home, peer_result + size_t(a) * half, peer,
                                    size_t(b - a) * half * 2, l->owner.transfer));
          TRY(cudaEventRecord(l->od[k], l->owner.transfer));
        }
        for (int k = 0; k < ns; ++k) {
          int a, b; sl(k, a, b);
          TRY(cudaStreamWaitEvent(ds_stream(), l->ps[k]));
          if (b > a) {
            const size_t ms = size_t(b - a) * hc;
            unpack_cols<<<(ms+255)/256, 256, 0, ds_stream()>>>(home_receive + size_t(a) * hc, x_full + size_t(a) * cols, hc, cols, hc, ms);
            TRY(cudaGetLastError());
            if (ds_project(home_ctx, w_home, x_full + size_t(a) * cols, parts_home + size_t(a) * half, half, cols, b - a, 1,
                           mode, round_output, prefill, mx_tiles, rows)) return -1;
          }
        }
        TRY(cudaStreamWaitEvent(ds_stream(), l->hs[ns - 1]));
        TRY(cudaStreamWaitEvent(ds_stream(), l->od[ns - 1]));
        interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
        return cudaGetLastError();
      };
      int result = enqueue3();
      if (result != 0) {
        cudaSetDevice(peer); cudaDeviceSynchronize();
        cudaSetDevice(home); cudaDeviceSynchronize();
      }
      return result;
    }
    auto enqueue2 = [&]() -> int {
      // Home: local half, pack, push on its transfer stream.
      TRY(cudaSetDevice(home));
      TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->h_packed, ds_stream()));
      TRY(cudaStreamWaitEvent(l->owner.transfer, l->h_packed));
      TRY(cudaMemcpyPeerAsync(peer_receive,peer,home_send,home,m*2,l->owner.transfer));
      TRY(cudaEventRecord(l->h_sent, l->owner.transfer));
      // Peer: the same in the other direction.
      TRY(cudaSetDevice(peer));
      TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                            cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->p_packed, ds_stream()));
      TRY(cudaStreamWaitEvent(l->peer.transfer, l->p_packed));
      TRY(cudaMemcpyPeerAsync(home_receive,home,peer_send,peer,m*2,l->peer.transfer));
      TRY(cudaEventRecord(l->p_sent, l->peer.transfer));
      // Peer computes once the home half has arrived (and its own push is
      // done, so peer_send can be rewritten by the next call).
      TRY(cudaStreamWaitEvent(ds_stream(), l->h_sent));
      TRY(cudaStreamWaitEvent(ds_stream(), l->p_sent));
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(peer_receive,x_peer,hc,cols,0,m);
      TRY(cudaGetLastError());
      if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                     mode, round_output, prefill, mx_tiles, rows)) return -1;
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_result,n);
      TRY(cudaGetLastError());
      TRY(cudaEventRecord(l->peer.done, ds_stream()));
      // Home likewise.
      TRY(cudaSetDevice(home));
      TRY(cudaStreamWaitEvent(ds_stream(), l->p_sent));
      TRY(cudaStreamWaitEvent(ds_stream(), l->h_sent));
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(home_receive,x_full,hc,cols,hc,m);
      TRY(cudaGetLastError());
      if (ds_project(home_ctx, w_home, x_full, parts_home, half, cols, batch, 1,
                     mode, round_output, prefill, mx_tiles, rows)) return -1;
      TRY(cudaStreamWaitEvent(l->owner.transfer, l->peer.done));
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,peer_result,peer,size_t(n)*2,l->owner.transfer));
      TRY(cudaEventRecord(l->output_ready, l->owner.transfer));
      TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
      interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
      return cudaGetLastError();
    };
    int result = enqueue2();
    if (result != 0) {
      cudaSetDevice(peer); cudaDeviceSynchronize();
      cudaSetDevice(home); cudaDeviceSynchronize();
    }
    return result;
  }
  auto enqueue = [&]() -> int {
    // Every cross-device copy is pushed by the stream that owns its source,
    // so frees of either half stay ordered behind the copy on its own device.
    TRY(cudaSetDevice(home));
    TRY(cudaMemcpy2DAsync(x_full, row, x_home, part, part, batch, cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
    if (packed) {
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_home,home_send,m);
      TRY(cudaGetLastError());
      TRY(cudaMemcpyPeerAsync(peer_receive, peer, home_send, home, m*2, ds_stream()));
    } else {
      TRY(cudaMemcpy2DAsync(x_peer, row, x_home, part, part, batch, cudaMemcpyDefault, ds_lane_or_legacy()));
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_peer) + part, row, x_peer_half, part, part, batch,
                          cudaMemcpyDeviceToDevice, ds_lane_or_legacy()));
    if (packed) {
      pack_bf16<<<(m+255)/256, 256, 0, ds_stream()>>>(x_peer_half,peer_send,m);
      TRY(cudaGetLastError());
      TRY(cudaMemcpyPeerAsync(home_receive, home, peer_send, peer, m*2, ds_stream()));
    } else {
      TRY(cudaMemcpy2DAsync(reinterpret_cast<char *>(x_full) + part, row, x_peer_half, part, part, batch,
                            cudaMemcpyDefault, ds_lane_or_legacy()));
    }
    TRY(cudaEventRecord(l->input_ready, ds_stream()));
    TRY(cudaStreamWaitEvent(ds_stream(), l->owner.done));
    if (packed) {
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(peer_receive,x_peer,hc,cols,0,m);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    if (packed) {
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_result,n);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->peer.done, ds_stream()));
    TRY(cudaSetDevice(home));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_cols<<<(m+255)/256, 256, 0, ds_stream()>>>(home_receive,x_full,hc,cols,hc,m);
      TRY(cudaGetLastError());
    }
    if (ds_project(home_ctx, w_home, x_full, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(l->owner.transfer, l->peer.done));
    if (packed)
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,peer_result,peer,size_t(n)*2,l->owner.transfer));
    else
      TRY(cudaMemcpyPeerAsync(parts_home+n,home,out_peer,peer,size_t(n)*4,l->owner.transfer));
    TRY(cudaEventRecord(l->output_ready, l->owner.transfer));
    TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
    interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed);
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

extern "C" int ds_dg_capturing();
extern "C" cudaStream_t ds_dg_side_stream(int device);
// 1 when any live link's (registered) transfer stream is in capture mode.
// Decode-graph recordings never fork them (they use the recording thread's
// unregistered side streams), so this is a post-capture sanity check.
extern "C" int ds_tp_transfer_capturing() {
  int current = -1;
  cudaGetDevice(&current);
  int any = 0;
  std::lock_guard<std::mutex> lock(links_mutex());
  for (Link *l : live_links()) {
    for (Fence *f : {&l->owner, &l->peer}) {
      if (!f->transfer) continue;
      cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
      cudaSetDevice(f->device);
      if (cudaStreamIsCapturing(f->transfer, &status) != cudaSuccess ||
          status != cudaStreamCaptureStatusNone)
        any = 1;
    }
  }
  if (current >= 0) cudaSetDevice(current);
  return any;
}
// Inside a decode-graph recording (native/decode_graph.cu) the decode
// projection's cross-device copies are recorded as UVA memcpy nodes; outside
// one they are the usual peer copies (same bytes either way).
static cudaError_t tp_peer_copy(void *dst, int dst_dev, const void *src, int src_dev, size_t bytes,
                                cudaStream_t stream) {
  if (ds_dg_capturing()) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, stream);
  return cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, stream);
}

extern "C" int ds_tp_project(Link *l, Context *home_ctx, Context *peer_ctx,
                            const void *w_home, const void *w_peer,
                            const float *x, float *out, float *parts_home,
                            float *x_peer, float *out_peer,
                            __nv_bfloat16 *home_wire, __nv_bfloat16 *peer_wire, int rows, int cols, int batch, int mode,
                            int round_output, int prefill, int mx_tiles) {
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const size_t x_bytes = size_t(batch) * cols * sizeof(float);
  const int n = batch * half;
  // Inside a decode-graph recording the copies run on the recording
  // thread's unregistered side streams: the registered transfer streams take
  // part in the allocator's all-stream fences (`join_readers`), which another
  // thread could issue while they would be capturing.
  cudaStream_t owner_tx = l->owner.transfer, peer_tx = l->peer.transfer;
  if (ds_dg_capturing()) {
    owner_tx = ds_dg_side_stream(home);
    peer_tx = ds_dg_side_stream(peer);
    if (!owner_tx || !peer_tx) return int(cudaErrorStreamCaptureUnsupported);
  }
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    const bool packed = home_wire != nullptr;
    const bool packed_output = packed && round_output;
    if (packed) {
      pack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(x,home_wire,x_bytes/4);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(peer_tx, l->owner.done));
    if (packed)
      TRY(tp_peer_copy(peer_wire,peer,home_wire,home,x_bytes/2,peer_tx));
    else
      TRY(tp_peer_copy(x_peer,peer,x,home,x_bytes,peer_tx));
    TRY(cudaEventRecord(l->input_ready, peer_tx));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(peer_wire,x_peer,x_bytes/4);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    if (packed_output) {
      pack_bf16<<<(n+255)/256, 256, 0, ds_stream()>>>(out_peer,peer_wire,n);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->peer.done, ds_stream()));

    TRY(cudaSetDevice(home));
    TRY(cudaStreamWaitEvent(owner_tx, l->peer.done));
    if (packed_output)
      TRY(tp_peer_copy(parts_home+n,home,peer_wire,peer,size_t(n)*2,owner_tx));
    else
      TRY(tp_peer_copy(parts_home+n,home,out_peer,peer,size_t(n)*4,owner_tx));
    TRY(cudaEventRecord(l->output_ready, owner_tx));
    if (ds_project(home_ctx, w_home, x, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    TRY(cudaStreamWaitEvent(ds_stream(), l->output_ready));
    interleave<<<(n+255)/256, 256, 0, ds_stream()>>>(parts_home,out,half,n,packed_output);
    return cudaGetLastError();
  };
  int result = enqueue();
  if (result != 0) {
    // No queued access may survive an error when Rust returns activations to
    // the shared buffer pool. Normal dispatch only installs stream dependencies.
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// ---- `WW_ENGRAM_RETURN_SLICED=1`: the TP return in token slices ----
// docs/notes/prompt-owner-rebalance-2026-12-08.md §4. `ds_tp_project` with the
// peer's result returned in token slices `bounds[k]..bounds[k+1]` (k <
// slices <= 8). Identical to `ds_tp_project` up to and including the peer's
// projection (same buffers, same launches, same order); then, per slice, the
// peer packs that slice's rows (`pack_bf16` over a sub-range: the same
// element operation) and records pd[k], and the owner's transfer stream waits
// pd[k], copies the slice and records od[k]. The owner's own projection is
// enqueued where `ds_tp_project` enqueues it. The GEMMs are not sliced.
// Nothing is queued on the owner's legacy stream after its projection: the
// caller lands every slice with `ds_tp_land_slice` (in order, before any
// other call on this link) and runs the slice's consumer in between.
// Prompt chunks only: refused inside a decode-graph recording.
extern "C" int ds_tp_project_sliced(Link *l, Context *home_ctx, Context *peer_ctx,
                                    const void *w_home, const void *w_peer,
                                    const float *x, float *parts_home,
                                    float *x_peer, float *out_peer,
                                    __nv_bfloat16 *home_wire, __nv_bfloat16 *peer_wire, int rows, int cols, int batch,
                                    int mode, int round_output, int prefill, int mx_tiles,
                                    const int *bounds, int slices) {
  if (!l || !bounds || slices < 1 || slices > 8 || batch <= 0 || bounds[0] != 0 || bounds[slices] != batch)
    return int(cudaErrorInvalidValue);
  for (int k = 0; k < slices; ++k)
    if (bounds[k + 1] <= bounds[k]) return int(cudaErrorInvalidValue);
  if (ds_dg_capturing()) return int(cudaErrorStreamCaptureUnsupported);
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const size_t x_bytes = size_t(batch) * cols * sizeof(float);
  const int n = batch * half;
  cudaStream_t owner_tx = l->owner.transfer, peer_tx = l->peer.transfer;
  auto make = [](int dev, cudaEvent_t &e) -> cudaError_t {
    if (e) return cudaSuccess;
    auto r = cudaSetDevice(dev);
    return r == cudaSuccess ? cudaEventCreateWithFlags(&e, cudaEventDisableTiming) : r;
  };
  for (int k = 0; k < slices; ++k) {
    TRY(make(peer, l->pd[k]));
    TRY(make(home, l->od[k]));
  }
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    const bool packed = home_wire != nullptr;
    const bool packed_output = packed && round_output;
    if (packed) {
      pack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(x,home_wire,x_bytes/4);
      TRY(cudaGetLastError());
    }
    TRY(cudaEventRecord(l->owner.done, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(peer_tx, l->owner.done));
    if (packed)
      TRY(tp_peer_copy(peer_wire,peer,home_wire,home,x_bytes/2,peer_tx));
    else
      TRY(tp_peer_copy(x_peer,peer,x,home,x_bytes,peer_tx));
    TRY(cudaEventRecord(l->input_ready, peer_tx));
    TRY(cudaStreamWaitEvent(ds_stream(), l->input_ready));
    if (packed) {
      unpack_bf16<<<(x_bytes/4+255)/256, 256, 0, ds_stream()>>>(peer_wire,x_peer,x_bytes/4);
      TRY(cudaGetLastError());
    }
    if (ds_project(peer_ctx, w_peer, x_peer, out_peer, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    for (int k = 0; k < slices; ++k) {
      const size_t e0 = size_t(bounds[k]) * half, e1 = size_t(bounds[k + 1]) * half;
      if (packed_output) {
        pack_bf16<<<(e1-e0+255)/256, 256, 0, ds_stream()>>>(out_peer + e0, peer_wire + e0, e1 - e0);
        TRY(cudaGetLastError());
      }
      TRY(cudaEventRecord(l->pd[k], ds_stream()));
    }
    TRY(cudaEventRecord(l->peer.done, ds_stream()));

    TRY(cudaSetDevice(home));
    for (int k = 0; k < slices; ++k) {
      const size_t e0 = size_t(bounds[k]) * half, e1 = size_t(bounds[k + 1]) * half;
      TRY(cudaStreamWaitEvent(owner_tx, l->pd[k]));
      if (packed_output)
        TRY(tp_peer_copy(reinterpret_cast<__nv_bfloat16 *>(parts_home + n) + e0, home, peer_wire + e0, peer,
                         (e1 - e0) * 2, owner_tx));
      else
        TRY(tp_peer_copy(parts_home + n + e0, home, out_peer + e0, peer, (e1 - e0) * 4, owner_tx));
      TRY(cudaEventRecord(l->od[k], owner_tx));
    }
    TRY(cudaEventRecord(l->output_ready, owner_tx));
    if (ds_project(home_ctx, w_home, x, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    return 0;
  };
  int result = enqueue();
  if (result != 0) {
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// Land slice k of `ds_tp_project_sliced`: the owner's stream (`ds_stream()`)
// waits od[k] and interleaves the slice's tokens [t0, t1) into `out`
// (`interleave` restricted to elements [t0 * half, t1 * half)). `packed`:
// the return was the bf16 wire (round_output and a packed call).
extern "C" int ds_tp_land_slice(Link *l, int k, const float *parts_home, float *out, int rows, int batch,
                                int t0, int t1, int packed) {
  if (!l || k < 0 || k >= 8 || !l->od[k] || t0 < 0 || t1 <= t0 || t1 > batch) return int(cudaErrorInvalidValue);
  const int half = rows / 2, n = batch * half;
  TRY(cudaSetDevice(l->owner.device));
  TRY(cudaStreamWaitEvent(ds_stream(), l->od[k]));
  const int i0 = t0 * half, i1 = t1 * half;
  interleave_range<<<(i1 - i0 + 255) / 256, 256, 0, ds_stream()>>>(parts_home, out, half, n, packed != 0, i0, i1);
  return int(cudaGetLastError());
}

// Error unwind of a sliced call whose slices were not all landed: nothing
// queued on either device may outlive the caller's buffers.
extern "C" void ds_tp_drain_pair(Link *l) {
  if (!l) return;
  int old = -1;
  cudaGetDevice(&old);
  cudaSetDevice(l->peer.device); cudaDeviceSynchronize();
  cudaSetDevice(l->owner.device); cudaDeviceSynchronize();
  if (old >= 0) cudaSetDevice(old);
}

extern "C" int ds_hop_push(int consumer, int kind, int side, int n, const void *const *src,
                           const unsigned long long *offset, const unsigned long long *bytes);
extern "C" int ds_hop_signal(int consumer, int kind);
extern "C" int ds_hop_wait(int consumer, int kind);
extern "C" void *ds_hop_landing(int consumer, int kind);
extern "C" unsigned long long ds_hop_capacity(int consumer, int kind);
extern "C" int ds_hop_interleave_split(const float *home, const float *peer, float *out, int half, int elements);
extern "C" int ds_hop_wait_take(int consumer, int kind, HopSpin *out, int *taken);
extern "C" int ds_hop_signal_take(int consumer, int kind, HopPublish *out, int *taken);
extern "C" int ds_hop_interleave_split_spin(const HopSpin *spin, const float *home, const float *peer, float *out,
                                            int half, int elements);

// R4-9 stage 3 (`WW_HOP_FUSION=tp`): the decode form of `ds_tp_project`
// with both wires fused (docs/notes/r4-9-hop-fusion-2026-12-06.md §2.1).
//   owner legacy: push x (fp32, raw) into the peer's TP-input landing, publish;
//   peer legacy:  poll; project its half reading the landing into its local
//                 `out_peer` and push it into the owner's TP-return landing
//                 (default, every mode); with `WW_HOP_FUSION_TP_RETURN=direct`
//                 modes 3/4/7 store the result straight into the owner's
//                 landing (the last writer, `mx_sum` / fused `mx_project` /
//                 `head_gemv`, is a plain store of the same value; `out_peer`
//                 is just the P2P address) and a one-thread signal publishes;
//                 mode 2 (cuBLAS + `round_bf16`, a read-modify-write) always
//                 projects locally and pushes;
//   owner legacy: its own half into `parts_home`; poll; `interleave` with the
//                 peer half read from the landing.
// `x_direct` (`WW_HOP_FUSION_TP_INPUT=direct`, docs/r4-9 §10.13): the input's
// producer (the `wq_b` q norm, `ds4_attn_normalize_to`) already stored `x`
// into the peer's TP-input landing earlier on the owner's legacy stream; the
// input push is replaced by a one-thread signal kernel at the same position
// (stage 0's `store-signal-kernel` pattern). Everything else is unchanged.
// Same input bytes, same kernels, launch shapes and reduction order on both
// halves, same output stores: bit-identical to the copy path. Decode only
// (the BF16 wire is prompt-only, `packed` is never set here). The caller has
// checked the capacities; they are re-checked before anything is issued.
// Producers are always enqueued before their pollers (host order below).
extern "C" int ds_tp_project_fused(Link *l, Context *home_ctx, Context *peer_ctx,
                                   const void *w_home, const void *w_peer,
                                   const float *x, float *out, float *parts_home, float *out_peer,
                                   int rows, int cols, int batch, int mode,
                                   int round_output, int prefill, int mx_tiles, int x_direct) {
  constexpr int TP_IN = 1, TP_RET = 2;
  const int home = l->owner.device, peer = l->peer.device, half = rows / 2;
  const unsigned long long x_bytes = (unsigned long long)batch * cols * sizeof(float);
  const int n = batch * half;
  const unsigned long long ret_bytes = (unsigned long long)n * sizeof(float);
  if (ds_dg_capturing() || ds_hop_capacity(peer, TP_IN) < x_bytes || ds_hop_capacity(home, TP_RET) < ret_bytes)
    return int(cudaErrorInvalidValue);
  auto *x_landing = static_cast<float *>(ds_hop_landing(peer, TP_IN));
  auto *ret_landing = static_cast<float *>(ds_hop_landing(home, TP_RET));
  // `WW_HOP_FUSION_TP_RETURN` (default `push`): every mode projects into
  // `out_peer` and pushes it; the push's own CTAs fence and publish, so the
  // payload-before-flag order follows from the PTX memory model alone.
  // `direct` (modes 3/4/7 only) stores the projection straight into the
  // owner's landing and publishes from a separate one-thread signal kernel:
  // that order rests on the producing kernel's peer stores being visible
  // system-wide at the kernel boundary, which the PTX model does not state.
  // Opt-in until stage 0's `store-signal-kernel` mode has shown it on this
  // platform (review 2026-12-06).
  static const bool direct_on = [] {
    const char *v = ds_getenv_flag("WW_HOP_FUSION_TP_RETURN");
    return v && std::string(v) == "direct";
  }();
  const bool direct = direct_on && (mode == 3 || mode == 4 || mode == 7);
  // `WW_DECODE_FUSE=hop` (native/decode_fuse.cuh): the peer's input wait is
  // handed to its projection's first launch, the direct return's signal to
  // its last launch, and the owner's return wait to the interleave; each runs
  // as the plain poller / signal where the receiving launch cannot take it.
  // Same stream positions, same flag words, sequence numbers and memory
  // order. `*_take` hands nothing over (taken = 0) unless the group is armed.
  auto enqueue = [&]() -> int {
    TRY(cudaSetDevice(home));
    if (x_direct) {
      if (int rc = ds_hop_signal(peer, TP_IN)) return rc;
    } else {
      const void *src[1] = {x};
      const unsigned long long offset[1] = {0}, bytes[1] = {x_bytes};
      if (int rc = ds_hop_push(peer, TP_IN, 0, 1, src, offset, bytes)) return rc;
    }
    HopSpin in_spin{};
    int in_taken = 0;
    if (int rc = ds_hop_wait_take(peer, TP_IN, &in_spin, &in_taken)) return rc;
    if (!in_taken)
      if (int rc = ds_hop_wait(peer, TP_IN)) return rc;
    TRY(cudaSetDevice(peer));
    HopPublish ret_pub{};
    int ret_taken = 0;
    if (direct)
      if (int rc = ds_hop_signal_take(home, TP_RET, &ret_pub, &ret_taken)) return rc;
    if (ds_project_fused(peer_ctx, w_peer, x_landing, direct ? ret_landing : out_peer, half, cols, batch, 1,
                         mode, round_output, prefill, mx_tiles, rows, in_taken ? &in_spin : nullptr,
                         ret_taken ? &ret_pub : nullptr)) return -1;
    if (direct) {
      if (!ret_taken)
        if (int rc = ds_hop_signal(home, TP_RET)) return rc;
    } else {
      const void *src[1] = {out_peer};
      const unsigned long long offset[1] = {0}, bytes[1] = {ret_bytes};
      if (int rc = ds_hop_push(home, TP_RET, 0, 1, src, offset, bytes)) return rc;
    }
    TRY(cudaSetDevice(home));
    if (ds_project(home_ctx, w_home, x, parts_home, half, cols, batch, 1,
                   mode, round_output, prefill, mx_tiles, rows)) return -1;
    HopSpin ret_spin{};
    int ret_wait_taken = 0;
    if (int rc = ds_hop_wait_take(home, TP_RET, &ret_spin, &ret_wait_taken)) return rc;
    if (ret_wait_taken) return ds_hop_interleave_split_spin(&ret_spin, parts_home, ret_landing, out, half, n);
    if (int rc = ds_hop_wait(home, TP_RET)) return rc;
    return ds_hop_interleave_split(parts_home, ret_landing, out, half, n);
  };
  int result = enqueue();
  if (result != 0) {
    // As ds_tp_project: nothing queued may outlive an error return.
    cudaSetDevice(peer); cudaDeviceSynchronize();
    cudaSetDevice(home); cudaDeviceSynchronize();
  }
  return result;
}

// BF16-exact activations (the residual streams) cross the link as BF16:
// pack on the source, one peer copy, widen on the destination. Synchronous
// with respect to the destination's null stream, like ds_copy_peer_f32.
extern "C" int ds_copy_peer_bf16(int dst_dev, float *dst, int src_dev, const float *src,
                                 void *src_wire, void *dst_wire, size_t n) {
  TRY(cudaSetDevice(src_dev));
  pack_bf16<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(src, static_cast<__nv_bfloat16 *>(src_wire), n);
  TRY(cudaGetLastError());
  TRY(cudaStreamSynchronize(ds_lane_or_legacy()));
  TRY(cudaSetDevice(dst_dev));
  TRY(cudaMemcpyPeerAsync(dst_wire, dst_dev, src_wire, src_dev, n * sizeof(__nv_bfloat16), ds_stream()));
  unpack_bf16<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(static_cast<const __nv_bfloat16 *>(dst_wire), dst, n);
  TRY(cudaGetLastError());
  TRY(cudaStreamSynchronize(ds_lane_or_legacy()));
  return 0;
}
