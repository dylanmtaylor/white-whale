// Four-stream manifold hyper-connections. Each token keeps its previous
// pre-weights until its branch input has been collapsed.
#include "env_flag.cuh"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include "stream.cuh"
#include "pdl.cuh"
#include "decode_fuse.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

// Deferred MoE finish slices (native/moe.cu, `WW_DEFER_FINISH`).
extern "C" int ds_moe_deferred_take(int dev, const float *out, int *ns, int *per);
extern "C" int ds_moe_deferred_slice(int dev, int k);
extern "C" int ds_moe_deferred_flush(int dev);

namespace {
constexpr int width = 5120;
constexpr int threads = 256;
constexpr int channels = 4;
constexpr int controls = 24;
constexpr float eps = 1e-6f;

__device__ float bf(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float inverse_rms(float energy, int count) {
  return 1.f / sqrtf(energy / count + 1e-20f);
}

// Input magnitudes and their squares are FP32. Rust accumulates in channel
// and feature order; a warp-tree sum can change BF16 rounding downstream.
__device__ float add_squares(float sum, const float *squares) {
#pragma unroll 16
  for (int d = 0; d < width; ++d)
    sum = __fadd_rn(sum, squares[d]);
  return sum;
}

__device__ float logit(const float *projection, float inverse,
                       const float *scale, const float *base, int i, int group) {
  return __fadd_rn(__fmul_rn(__fmul_rn(projection[i], inverse), scale[group]),
                   base[i]);
}

// Lanes 0..15 hold one 4x4 matrix, row major. Use the same four-term
// addition order as the scalar implementation for each row and column.
template <bool Column>
__device__ float sum4(float x, int i) {
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < channels; ++j) {
    int source = Column ? j * channels + i % channels : (i / channels) * channels + j;
    sum += __shfl_sync(0xffff, x, source);
  }
  return sum;
}

__device__ void update_mix(const float *projection, float inverse,
                           const float *scale, const float *base, float *mix) {
  const int tid = threadIdx.x;
  if (tid < 8) {
    const float v = logit(projection, inverse, scale, base, tid, tid / 4);
    const float denom = 1.f + float(exp(-double(v)));
    mix[tid] = tid < 4 ? 1.f / denom + eps : 2.f / denom;
  }
  if (tid >= 32 && tid < 48) {
    const int i = tid - 32;
    const float v = logit(projection, inverse, scale, base, 8 + i, 2);
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      mx = fmaxf(mx, __shfl_sync(0xffff, v, i / channels * channels + j));
    float a = float(exp(double(v - mx)));
    a = a / sum4<false>(a, i) + eps;
    for (int round = 0; round < 20; ++round) {
      if (round)
        a /= sum4<false>(a, i) + eps;
      a /= sum4<true>(a, i) + eps;
    }
    mix[8 + i] = a;
  }
}

__device__ float warp_sum(float x) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    x += __shfl_down_sync(0xffffffff, x, offset);
  return x;
}

// Residual-stream storage: fp32 or BF16 (the values are BF16-exact either way).
__device__ __forceinline__ float ldh(const float *p) { return *p; }
__device__ __forceinline__ float ldh(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
__device__ __forceinline__ void sth(float *p, float v) { *p = v; }
__device__ __forceinline__ void sth(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }

// `V2` (`WW_EXPAND_PREPARE_V2=1`, docs/notes/expand-prepare-v2-2026-12-07.md):
// the norm weights of the final loop are loaded into registers up front, so
// the 20 load -> store iterations of the output loop no longer wait one full
// load latency each (a store to `out`/`remote` may alias the next `norm`
// load unless the pointers are restrict). Same arithmetic in the same order.
template <bool UpdateMix, bool ParallelRms, bool V2, typename H>
__device__ __forceinline__ void prepare_body(const H *h, float *mix, const float *projection,
                                             const float *scale, const float *base,
                                             const float *norm, float *out, float *remote) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  h += t * channels * width;
  mix += t * controls;
  out += t * width;
  float weight[V2 ? width / threads : 1];
  if constexpr (V2) {
#pragma unroll
    for (int j = 0; j < width / threads; ++j)
      weight[j] = norm[tid + j * threads];
  }
  __shared__ float squares[ParallelRms ? 1 : width];
  __shared__ float warp_h[threads / 32], warp_collapsed[threads / 32];
  __shared__ float h_inv, collapsed_inv;
  float values[width / threads] = {};
  float energy = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    const float p = mix[c];
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
      int d = tid + j * threads;
      float v = ldh(&h[c * width + d]);
      values[j] = __fadd_rn(values[j], __fmul_rn(p, v));
      if constexpr (UpdateMix) {
        const float square = __fmul_rn(v, v);
        if constexpr (ParallelRms)
          energy += square;
        else
          squares[d] = square;
      }
    }
    if constexpr (UpdateMix && !ParallelRms) {
      __syncthreads();
      if (tid == 0)
        energy = add_squares(energy, squares);
      __syncthreads();
    }
  }
  float collapsed_energy = 0.f;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    float v = bf(values[j]);
    values[j] = v;
    const float square = __fmul_rn(v, v);
    if constexpr (ParallelRms)
      collapsed_energy += square;
    else
      squares[tid + j * threads] = square;
  }
  if constexpr (ParallelRms) {
    if constexpr (UpdateMix)
      energy = warp_sum(energy);
    collapsed_energy = warp_sum(collapsed_energy);
    if (tid % 32 == 0) {
      if constexpr (UpdateMix)
        warp_h[tid / 32] = energy;
      warp_collapsed[tid / 32] = collapsed_energy;
    }
    __syncthreads();
    if (tid == 0) {
      energy = collapsed_energy = 0.f;
#pragma unroll
      for (int w = 0; w < threads / 32; ++w) {
        if constexpr (UpdateMix)
          energy += warp_h[w];
        collapsed_energy += warp_collapsed[w];
      }
      if constexpr (UpdateMix)
        h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(collapsed_energy, width);
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      if constexpr (UpdateMix)
        h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(add_squares(0.f, squares), width);
    }
  }
  __syncthreads();
  if constexpr (UpdateMix)
    update_mix(projection + t * controls, h_inv, scale, base, mix);
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    int d = tid + j * threads;
    const float v = bf(__fmul_rn(__fmul_rn(values[j], collapsed_inv), V2 ? weight[j] : norm[d]));
    out[d] = v;
    // `WW_HOP_FUSION_STAGING=direct`: the same value, once, with a plain
    // store into the peer's staging landing (row t); null: no remote store.
    if (remote)
      remote[size_t(t) * width + d] = v;
  }
}

template <bool UpdateMix, bool ParallelRms, typename H = float, bool Pdl>
__global__ void prepare(const H *h, float *mix, const float *projection,
                        const float *scale, const float *base,
                        const float *norm, float *out, float *remote) {
  ww_pdl_wait<Pdl>();  // PDL: before h / mix / projection (upstream) are read and out / remote written
  prepare_body<UpdateMix, ParallelRms, false>(h, mix, projection, scale, base, norm, out, remote);
  ww_pdl_trigger<Pdl>();
}

// Every caller passes disjoint buffers: h (streams), mix (this row's
// controls, read then rewritten only through `mix`), projection (a fresh
// buffer), scale/base/norm (weights), out (a fresh buffer), remote (the peer
// device's staging landing). See the aliasing table in the v2 doc.
template <bool UpdateMix, bool ParallelRms, typename H = float, bool Pdl>
__global__ void __launch_bounds__(threads)
prepare_v2(const H *__restrict__ h, float *__restrict__ mix, const float *__restrict__ projection,
           const float *__restrict__ scale, const float *__restrict__ base,
           const float *__restrict__ norm, float *__restrict__ out, float *__restrict__ remote) {
  ww_pdl_wait<Pdl>();  // PDL: before h / mix / projection (upstream) are read and out / remote written
  prepare_body<UpdateMix, ParallelRms, true>(h, mix, projection, scale, base, norm, out, remote);
  ww_pdl_trigger<Pdl>();
}

// Fused residual expand of one branch and the prepare of the next. The new
// streams are computed in registers and written once; the collapsed input,
// the energies and the normalized output follow in prepare's exact order.
// The next branch's mix update needs the hyper-connection projection of the
// new streams (a GEMM between the two kernels), so it runs in mix_update.
//
// `V2` (`WW_EXPAND_PREPARE_V2=1`, docs/notes/expand-prepare-v2-2026-12-07.md):
// every global input of the row (x, the four old streams, the norm weights)
// is loaded into registers before the first store. In v1 each iteration's
// stores to `h` may alias the next iteration's `x` load (no restrict), so
// the 20 iterations each wait one full load latency, and the same holds for
// `norm` against the `out`/`remote` stores of the output loop. Values,
// operations and their order are unchanged; only the load schedule moves.
template <bool ParallelRms, bool V2, typename H, typename Y>
__device__ __forceinline__ void expand_prepare_body(H *h, const Y *x, const float *mix,
                                                    const float *norm, float *out,
                                                    float *h_inv_out, float *remote) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  h += t * channels * width;
  x += t * width;
  mix += t * controls;
  out += t * width;
  __shared__ float m[controls];
  __shared__ float squares[ParallelRms ? 1 : width];
  __shared__ float warp_h[threads / 32], warp_collapsed[threads / 32];
  __shared__ float h_inv, collapsed_inv;
  constexpr int n = V2 ? width / threads : 1;
  float early_y[n], early_old[channels][n], weight[n];
  if constexpr (V2) {
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
      const int d = tid + j * threads;
      early_y[j] = ldh(&x[d]);
#pragma unroll
      for (int c = 0; c < channels; ++c)
        early_old[c][j] = ldh(&h[c * width + d]);
    }
#pragma unroll
    for (int j = 0; j < width / threads; ++j)
      weight[j] = norm[tid + j * threads];
  }
  if (tid < controls)
    m[tid] = mix[tid];
  __syncthreads();
  float fresh[channels][width / threads];
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    const int d = tid + j * threads;
    float y;
    float old[channels];
    if constexpr (V2) {
      y = early_y[j];
#pragma unroll
      for (int c = 0; c < channels; ++c)
        old[c] = early_old[c][j];
    } else {
      y = ldh(&x[d]);
#pragma unroll
      for (int c = 0; c < channels; ++c)
        old[c] = ldh(&h[c * width + d]);
    }
#pragma unroll
    for (int c = 0; c < channels; ++c) {
      float sum = 0.f;
#pragma unroll
      for (int k = 0; k < channels; ++k)
        sum = __fadd_rn(sum, __fmul_rn(old[k], m[8 + channels * k + c]));
      const float v = bf(__fadd_rn(__fmul_rn(y, m[4 + c]), sum));
      fresh[c][j] = v;
      sth(&h[c * width + d], v);
    }
  }
  float values[width / threads] = {};
  float energy = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    const float p = m[c];
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
      const float v = fresh[c][j];
      values[j] = __fadd_rn(values[j], __fmul_rn(p, v));
      const float square = __fmul_rn(v, v);
      if constexpr (ParallelRms)
        energy += square;
      else
        squares[tid + j * threads] = square;
    }
    if constexpr (!ParallelRms) {
      __syncthreads();
      if (tid == 0)
        energy = add_squares(energy, squares);
      __syncthreads();
    }
  }
  float collapsed_energy = 0.f;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    float v = bf(values[j]);
    values[j] = v;
    const float square = __fmul_rn(v, v);
    if constexpr (ParallelRms)
      collapsed_energy += square;
    else
      squares[tid + j * threads] = square;
  }
  if constexpr (ParallelRms) {
    energy = warp_sum(energy);
    collapsed_energy = warp_sum(collapsed_energy);
    if (tid % 32 == 0) {
      warp_h[tid / 32] = energy;
      warp_collapsed[tid / 32] = collapsed_energy;
    }
    __syncthreads();
    if (tid == 0) {
      energy = collapsed_energy = 0.f;
#pragma unroll
      for (int w = 0; w < threads / 32; ++w) {
        energy += warp_h[w];
        collapsed_energy += warp_collapsed[w];
      }
      h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(collapsed_energy, width);
    }
  } else {
    __syncthreads();
    if (tid == 0) {
      h_inv = inverse_rms(energy, channels * width);
      collapsed_inv = inverse_rms(add_squares(0.f, squares), width);
    }
  }
  __syncthreads();
  if (tid == 0)
    h_inv_out[t] = h_inv;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    const int d = tid + j * threads;
    const float v = bf(__fmul_rn(__fmul_rn(values[j], collapsed_inv), V2 ? weight[j] : norm[d]));
    out[d] = v;
    // `WW_HOP_FUSION_STAGING=direct`: the final FFN input, also stored once
    // (plain store) into the peer's staging landing; null: no remote store.
    if (remote)
      remote[size_t(t) * width + d] = v;
  }
}

template <bool ParallelRms, typename H = float, typename Y = float, bool Pdl>
__global__ void expand_prepare(H *h, const Y *x, const float *mix, const float *norm,
                               float *out, float *h_inv_out, float *remote) {
  ww_pdl_wait<Pdl>();  // PDL: before x (the branch output) and the streams h are read and rewritten
  expand_prepare_body<ParallelRms, false>(h, x, mix, norm, out, h_inv_out, remote);
  ww_pdl_trigger<Pdl>();
}

// Every caller passes disjoint buffers: h (the streams, read and rewritten
// in place only through `h`, each element by the thread that read it), x
// (the branch output), mix (read only), norm (weights), out and h_inv_out
// (fresh buffers), remote (the peer device's staging landing). See the
// aliasing table in the v2 doc.
template <bool ParallelRms, typename H = float, typename Y = float, bool Pdl>
__global__ void __launch_bounds__(threads)
expand_prepare_v2(H *__restrict__ h, const Y *__restrict__ x, const float *__restrict__ mix,
                  const float *__restrict__ norm, float *__restrict__ out,
                  float *__restrict__ h_inv_out, float *__restrict__ remote) {
  ww_pdl_wait<Pdl>();  // PDL: before x (the branch output) and the streams h are read and rewritten
  expand_prepare_body<ParallelRms, true>(h, x, mix, norm, out, h_inv_out, remote);
  ww_pdl_trigger<Pdl>();
}

// The deferred mix update of expand_prepare, once the projection exists.
template <bool Pdl>
__global__ void mix_update(float *mix, const float *projection, const float *h_inv,
                           const float *scale, const float *base) {
  ww_pdl_wait<Pdl>();  // PDL: before the HC projection (mx_sum output) and h_inv are read
  // PDL early trigger (src/pdl_tests.rs EARLY_TRIGGER): right after the wait,
  // not at exit. Exact: a dependent's own griddepcontrol.wait waits for this
  // whole grid to complete and flush, wherever the trigger sits. A trailing
  // trigger keeps every thread alive to the end, which costs nvcc the early
  // exit of the threads outside the shuffle warp: +355 instructions of
  // divergence fallbacks per shuffle site (review pdl-lean F2).
  ww_pdl_trigger<Pdl>();
  const int t = blockIdx.x;
  update_mix(projection + t * controls, h_inv[t], scale, base, mix + t * controls);
}

// `WW_DECODE_FUSE=entry`: `update_mix` for the thread `tid` of a 64-thread
// group: a verbatim copy of its body with `tid` a parameter instead of
// `threadIdx.x` (the original is unchanged; src/decode_fuse_tests.rs
// compares the two texts).
__device__ void update_mix_at(const int tid, const float *projection, float inverse,
                              const float *scale, const float *base, float *mix) {
  if (tid < 8) {
    const float v = logit(projection, inverse, scale, base, tid, tid / 4);
    const float denom = 1.f + float(exp(-double(v)));
    mix[tid] = tid < 4 ? 1.f / denom + eps : 2.f / denom;
  }
  if (tid >= 32 && tid < 48) {
    const int i = tid - 32;
    const float v = logit(projection, inverse, scale, base, 8 + i, 2);
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      mx = fmaxf(mx, __shfl_sync(0xffff, v, i / channels * channels + j));
    float a = float(exp(double(v - mx)));
    a = a / sum4<false>(a, i) + eps;
    for (int round = 0; round < 20; ++round) {
      if (round)
        a /= sum4<false>(a, i) + eps;
      a /= sum4<true>(a, i) + eps;
    }
    mix[8 + i] = a;
  }
}

// `WW_DECODE_FUSE=entry`: the HC projection's split sum (`mx_sum`) and the
// mix update in one launch of a single CTA of 64 x batch threads (batch <=
// `WW_FUSE_MIX_ROWS`; the projection is 24 x batch elements, one per thread
// as in `mx_sum`, `fuse_sum_elem`). After the CTA's sums are visible
// (`fuse_last_cta`, a group of one), the 64-thread group t updates token t
// (`update_mix_at` with the group-local thread index): the separate launch's
// block t, all tokens in parallel. Early trigger as `mix_update`.
template <bool Pdl>
__global__ void mix_update(FuseSum, const float *parts, float *projection, size_t count, int splits, bool round,
                           int *counter, float *mix, const float *h_inv, const float *scale, const float *base) {
  ww_pdl_wait<Pdl>();  // PDL: before the split partials and h_inv are read
  ww_pdl_trigger<Pdl>();  // early, as `mix_update` (src/pdl_tests.rs EARLY_TRIGGER)
  fuse_sum_elem(parts, projection, count, splits, round);
  if (!fuse_last_cta(counter, int(gridDim.x))) return;
  const int t = threadIdx.x / 64;
  update_mix_at(threadIdx.x % 64, projection + t * controls, h_inv[t], scale, base, mix + t * controls);
}
using MixFn = void (*)(float *, const float *, const float *, const float *, const float *);
using MixSumFn = void (*)(FuseSum, const float *, float *, size_t, int, bool, int *, float *, const float *,
                          const float *, const float *);

template <typename H = float>
__global__ void expand(H *h, const float *x, const float *mix) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  const float y = x[t * width + d];
  mix += t * controls;
  float old[channels];
#pragma unroll
  for (int j = 0; j < channels; ++j)
    old[j] = ldh(&h[j * width]);
#pragma unroll
  for (int c = 0; c < channels; ++c) {
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < channels; ++j)
      sum = __fadd_rn(sum, __fmul_rn(old[j], mix[8 + channels * j + c]));
    sth(&h[c * width], bf(__fadd_rn(__fmul_rn(y, mix[4 + c]), sum)));
  }
}

// Each feature is the BF16 mean of the four input streams at one of the
// last three target layers, concatenated in layer order for each token.
template <typename H = float>
__global__ void capture_features(const H *h, float *features, int slot) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  float sum = 0.f;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sum += ldh(&h[c * width]);
  features[(t * 3 + slot) * width + d] = bf(sum / channels);
}

// Token embeddings gathered straight from the pinned BF16 table (host memory
// read over PCIe): no host-side conversion or staging copy per chunk.
template <typename H = float>
__global__ void gather_embed(const unsigned short *table, const unsigned int *ids, H *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  const unsigned short bits = table[size_t(ids[t]) * width + d];
  const float x = __uint_as_float(static_cast<unsigned int>(bits) << 16);
  h += t * channels * width + d;
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sth(&h[c * width], x);
}

template <typename H = float>
__global__ void broadcast(const float *embedding, H *h) {
  const int t = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= width)
    return;
  h += t * channels * width + d;
  const float x = embedding[t * width + d];
#pragma unroll
  for (int c = 0; c < channels; ++c)
    sth(&h[c * width], x);
}
} // namespace

// ---- `WW_EXPAND_PREPARE_V2` (default off): kernel selection ----
// "1" selects the load-hoisted kernels (expand_prepare_v2, prepare_v2) for
// every fused expand/prepare and every branch prepare; unset or anything else
// keeps v1. Read once per process. The selection functions below are the only
// place the launches pick a kernel, so the CPU tests exercise the real table.
extern "C" int ds_hc_v2_parse(const char *value) {
  return value && value[0] == '1' && value[1] == '\0';
}

// Runtime override (`POST /admin/flags`, src/runtime_flags.rs): -1 = follow
// the environment (read once, as before), 0 = v1, 1 = v2. Written only between
// steps on the inference thread.
static std::atomic<int> hc_v2_forced{-1};
extern "C" void ds_set_flag_expand_prepare_v2(int v) { hc_v2_forced.store(v, std::memory_order_relaxed); }

extern "C" int ds_hc_expand_prepare_v2_enabled() {
  const int f = hc_v2_forced.load(std::memory_order_relaxed);
  if (f >= 0) return f != 0;
  static const int on = ds_hc_v2_parse(ds_getenv_flag("WW_EXPAND_PREPARE_V2"));
  return on;
}

namespace {
template <typename H, typename Y>
using ExpandPrepareFn = void (*)(H *, const Y *, const float *, const float *, float *, float *, float *);
template <typename H>
using PrepareFn = void (*)(const H *, float *, const float *, const float *, const float *,
                           const float *, float *, float *);

template <typename H, typename Y, bool Pdl>
ExpandPrepareFn<H, Y> expand_prepare_kernel(bool v2, bool parallel_rms) {
  if (v2)
    return parallel_rms ? expand_prepare_v2<true, H, Y, Pdl> : expand_prepare_v2<false, H, Y, Pdl>;
  return parallel_rms ? expand_prepare<true, H, Y, Pdl> : expand_prepare<false, H, Y, Pdl>;
}

template <typename H, bool Pdl>
PrepareFn<H> prepare_kernel(bool v2, bool parallel_rms) {
  if (v2)
    return parallel_rms ? prepare_v2<true, true, H, Pdl> : prepare_v2<true, false, H, Pdl>;
  return parallel_rms ? prepare<true, true, H, Pdl> : prepare<true, false, H, Pdl>;
}

// One fused launch over `rows` rows starting at the given row pointers.
template <typename H, typename Y>
cudaError_t launch_expand_prepare(bool v2, bool parallel_rms, int rows, H *h, const Y *x,
                                  const float *mix, const float *norm, float *out, float *h_inv,
                                  float *remote) {
  ww_launch(WW_PDL_KERNEL(expand_prepare_kernel<H, Y, Pdl>(v2, parallel_rms)), rows, threads, 0, ds_stream(), h, x, mix, norm, out,
            h_inv, remote);
  return cudaGetLastError();
}
} // namespace

// The kernel a launch with these arguments selects (CPU dispatch tests).
// h16/y16: BF16 streams / BF16 branch output (y16 requires h16).
extern "C" const void *ds_hc_expand_prepare_kernel(int v2, int parallel_rms, int h16, int y16) {
  if (!h16)
    return y16 ? nullptr : reinterpret_cast<const void *>(expand_prepare_kernel<float, float, false>(v2, parallel_rms));
  if (y16)
    return reinterpret_cast<const void *>(expand_prepare_kernel<__nv_bfloat16, __nv_bfloat16, false>(v2, parallel_rms));
  return reinterpret_cast<const void *>(expand_prepare_kernel<__nv_bfloat16, float, false>(v2, parallel_rms));
}

extern "C" const void *ds_hc_prepare_kernel(int v2, int parallel_rms, int h16) {
  return h16 ? reinterpret_cast<const void *>(prepare_kernel<__nv_bfloat16, false>(v2, parallel_rms))
             : reinterpret_cast<const void *>(prepare_kernel<float, false>(v2, parallel_rms));
}

// Explicit-variant entries (the GPU identity test runs v1 and v2 side by
// side; the production entries call them with the process flag).
extern "C" int ds_hc_expand_prepare_variant(int device, void *h, const void *x, const float *mix,
                                            const float *norm, float *out, float *h_inv, int batch,
                                            int parallel_rms, int h16, int y16, float *remote,
                                            int v2) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (!h16) {
    if (y16)
      return cudaErrorInvalidValue;
    return launch_expand_prepare(v2, parallel_rms, batch, static_cast<float *>(h),
                                 static_cast<const float *>(x), mix, norm, out, h_inv, remote);
  }
  auto *hb = static_cast<__nv_bfloat16 *>(h);
  if (y16)
    return launch_expand_prepare(v2, parallel_rms, batch, hb, static_cast<const __nv_bfloat16 *>(x),
                                 mix, norm, out, h_inv, remote);
  return launch_expand_prepare(v2, parallel_rms, batch, hb, static_cast<const float *>(x), mix, norm,
                               out, h_inv, remote);
}

extern "C" int ds_hc_prepare_variant(int device, const void *h, float *mix, const float *projection,
                                     const float *scale, const float *base, const float *norm,
                                     float *out, int batch, int parallel_rms, int h16, float *remote,
                                     int v2) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  if (h16)
    ww_launch(WW_PDL_KERNEL(prepare_kernel<__nv_bfloat16, Pdl>(v2, parallel_rms)), batch, threads, 0, ds_stream(),
              static_cast<const __nv_bfloat16 *>(h), mix, projection, scale, base, norm, out, remote);
  else
    ww_launch(WW_PDL_KERNEL(prepare_kernel<float, Pdl>(v2, parallel_rms)), batch, threads, 0, ds_stream(), static_cast<const float *>(h),
              mix, projection, scale, base, norm, out, remote);
  return cudaGetLastError();
}

// `remote` (null: none): the peer staging landing's x region; the kernel
// stores each output element there too (`WW_HOP_FUSION_STAGING=direct`).
extern "C" int ds_hc_prepare_to(int device, const float *h, float *mix, const float *projection,
                                const float *scale, const float *base,
                                const float *norm, float *out, int batch, int parallel_rms,
                                float *remote) {
  return ds_hc_prepare_variant(device, h, mix, projection, scale, base, norm, out, batch,
                               parallel_rms, 0, remote, ds_hc_expand_prepare_v2_enabled());
}

extern "C" int ds_hc_prepare(int device, const float *h, float *mix, const float *projection,
                             const float *scale, const float *base,
                             const float *norm, float *out, int batch, int parallel_rms) {
  return ds_hc_prepare_to(device, h, mix, projection, scale, base, norm, out, batch, parallel_rms, nullptr);
}

extern "C" int ds_hc_expand(int device, float *h, const float *x, const float *mix, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  expand<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(h, x, mix);
  return cudaGetLastError();
}

extern "C" int ds_hc_final(int device, const float *h, float *mix, const float *norm,
                           float *out, int start, int rows, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  h += start * channels * width;
  mix += start * controls;
  ww_launch(WW_PDL_KERNEL(parallel_rms ? prepare<false, true, float, Pdl> : prepare<false, false, float, Pdl>), rows, threads, 0, ds_stream(), h,
            mix, nullptr, nullptr, nullptr, norm, out, nullptr);
  return cudaGetLastError();
}

extern "C" int ds_hc_capture(int device, const float *h, float *features,
                             int slot, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  capture_features<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(h, features, slot);
  return cudaGetLastError();
}

extern "C" int ds_hc_broadcast(int device, const float *embedding, float *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  broadcast<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(embedding, h);
  return cudaGetLastError();
}

// Pinned, portable, mapped copy of the token embedding table. Returns the
// pointer kernels on either GPU use (identical to the host pointer under UVA).
extern "C" int ds_embed_table(const void *src, size_t bytes, void **out) {
  void *host = nullptr;
  if (auto status = cudaHostAlloc(&host, bytes, cudaHostAllocPortable | cudaHostAllocMapped);
      status != cudaSuccess)
    return status;
  memcpy(host, src, bytes);
  void *dev = nullptr;
  if (auto status = cudaHostGetDevicePointer(&dev, host, 0); status != cudaSuccess)
    return status;
  *out = dev;
  return cudaSuccess;
}

extern "C" int ds_hc_gather_embed(int device, const void *table, const unsigned int *ids,
                                  float *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  gather_embed<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const unsigned short *>(table), ids, h);
  return cudaGetLastError();
}

extern "C" int ds_hc_expand_prepare_to(int device, float *h, const float *x, const float *mix,
                                       const float *norm, float *out, float *h_inv, int batch,
                                       int parallel_rms, float *remote) {
  return ds_hc_expand_prepare_variant(device, h, x, mix, norm, out, h_inv, batch, parallel_rms, 0, 0,
                                      remote, ds_hc_expand_prepare_v2_enabled());
}

extern "C" int ds_hc_expand_prepare(int device, float *h, const float *x, const float *mix,
                                    const float *norm, float *out, float *h_inv, int batch,
                                    int parallel_rms) {
  return ds_hc_expand_prepare_to(device, h, x, mix, norm, out, h_inv, batch, parallel_rms, nullptr);
}

extern "C" int ds_hc_mix_update(int device, float *mix, const float *projection,
                                const float *h_inv, const float *scale, const float *base,
                                int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess)
    return status;
  ww_launch(WW_PDL_KERNEL(static_cast<MixFn>(mix_update<Pdl>)), batch, 64, 0, ds_stream(), mix, projection, h_inv, scale, base);
  return cudaGetLastError();
}

// `WW_DECODE_FUSE=entry` (native/decode_fuse.cuh): the HC projection's split
// sum launches `mix_update(FuseSum, ...)` instead of `mx_sum`, and the caller
// skips `ds_hc_mix_update` (same mix, h_inv, scale, base, rows). The counter
// slot follows the stream the sum runs on (legacy or the HC side stream).
static int mix_tail_launch(const FuseTail &t, const float *parts, float *y, size_t count, int splits, bool round) {
  int *counter = ds_fuse_counter(t.device, 2);
  if (!counter) return int(cudaErrorInvalidValue);
  auto *mix = const_cast<float *>(static_cast<const float *>(t.p[0]));
  const auto *h_inv = static_cast<const float *>(t.p[1]);
  const auto *scale = static_cast<const float *>(t.p[2]);
  const auto *base = static_cast<const float *>(t.p[3]);
  ww_launch(WW_PDL_KERNEL(static_cast<MixSumFn>(mix_update<Pdl>)), 1, unsigned(64 * t.batch), 0, ds_stream(),
            FuseSum{}, parts, y, count, splits, round, counter, mix, h_inv, scale, base);
  return int(cudaGetLastError());
}
// Register the mix update as the entry tail of the coming HC projection
// (`controls` x `batch`) on `device`: 1 = registered (call
// `ds_fuse_tail_finish` after the projection; 1 there = updated, skip
// `ds_hc_mix_update`), 0 = not.
extern "C" int ds_hc_mix_tail(int device, float *mix, const float *h_inv, const float *scale, const float *base,
                              int batch) {
  if (!mix || !h_inv || !scale || !base || batch <= 0) return 0;
  if (batch > WW_FUSE_MIX_ROWS) {
    if (ds_fuse_on(WW_FUSE_ENTRY)) ds_fuse_decline(WW_FUSE_DECLINE_PATH);
    return 0;
  }
  FuseTail t;
  t.launch = mix_tail_launch;
  t.device = device;
  t.rows = controls;
  t.batch = batch;
  t.p[0] = mix;
  t.p[1] = h_inv;
  t.p[2] = scale;
  t.p[3] = base;
  return ds_fuse_tail_set(t);
}
// Load this unit's `WW_DECODE_FUSE` instantiations on the current device (boot).
extern "C" int ds_hc_fuse_preload() {
  cudaFuncAttributes attr;
  if (cudaError_t e = cudaFuncGetAttributes(&attr, static_cast<MixSumFn>(mix_update<false>))) return int(e);
  if (cudaError_t e = cudaFuncGetAttributes(&attr, static_cast<MixSumFn>(mix_update<true>))) return int(e);
  return 0;
}

// ---- `WW_HC_SIDE_STREAM=1` (decode): hyper-connection tail on a side stream ----
// At a fused residual boundary the next branch input comes out of
// expand_prepare; the hyper-connection projection of the new streams (GEMM +
// split sum) and the deferred mix update are only read by the next residual
// op. ds_hc_side_begin redirects this device's launches (`ds_stream()`) to a
// per-device non-blocking side stream that waits for everything issued on the
// legacy stream so far; ds_hc_side_end records `done` there and restores the
// legacy stream; ds_hc_side_join makes the legacy stream wait for `done`.
// The caller (src/residual.rs) joins before any later op that reads mix or
// writes h and keeps the side's buffers alive until then. Same kernels, same
// inputs: the results are bit-identical. docs/notes/c1-levers-2026-12-06.md.
// One issuing thread (the decode engine thread) per device; never while a
// decode graph is being captured (that thread's capture stream is set).
namespace {
struct HcSide {
  cudaStream_t stream = nullptr;
  cudaEvent_t src = nullptr, done = nullptr;
  bool open = false, pending = false;
};
HcSide hc_side[16];
struct DeviceRestore {
  int old = -1;
  DeviceRestore() { cudaGetDevice(&old); }
  ~DeviceRestore() { if (old >= 0) cudaSetDevice(old); }
};
} // namespace

// Boot (`WW_HC_SIDE_STREAM=1`, Runtime::open): create the side stream and
// its two events now instead of at the first ds_hc_side_begin of the first
// decode step. Same objects, same flags; begin creates any that are missing.
extern "C" int ds_hc_side_prepare(int device) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  auto &s = hc_side[device];
  DeviceRestore restore;
  auto rc = cudaSetDevice(device);
  if (rc == cudaSuccess && !s.stream) rc = ds_create_stream(&s.stream, cudaStreamNonBlocking);
  if (rc == cudaSuccess && !s.src) rc = cudaEventCreateWithFlags(&s.src, cudaEventDisableTiming);
  if (rc == cudaSuccess && !s.done) rc = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming);
  return rc;
}

extern "C" int ds_hc_side_begin(int device) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  auto &s = hc_side[device];
  // A previous tail must be joined first, and a capture stream must not be
  // replaced (its launches belong to a graph being recorded).
  if (s.open || s.pending || ds_capture_streams[device]) return cudaErrorInvalidValue;
  DeviceRestore restore;
  auto rc = cudaSetDevice(device);
  if (rc == cudaSuccess && !s.stream) rc = ds_create_stream(&s.stream, cudaStreamNonBlocking);
  if (rc == cudaSuccess && !s.src) rc = cudaEventCreateWithFlags(&s.src, cudaEventDisableTiming);
  if (rc == cudaSuccess && !s.done) rc = cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming);
  // The legacy stream has the expand (h) and every earlier mix writer queued.
  if (rc == cudaSuccess) rc = cudaEventRecord(s.src, nullptr);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(s.stream, s.src, 0);
  if (rc != cudaSuccess) return rc;
  ds_capture_streams[device] = s.stream;
  s.open = true;
  return 0;
}

// Restores the legacy stream whatever happens. On success the tail is pending
// until ds_hc_side_join. If `done` cannot be recorded the side stream is
// drained instead (nothing stays unjoined); the record error is returned and
// the tail is not pending.
extern "C" int ds_hc_side_end(int device) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  auto &s = hc_side[device];
  if (!s.open) return cudaErrorInvalidValue;
  ds_capture_streams[device] = nullptr;
  s.open = false;
  DeviceRestore restore;
  auto rc = cudaSetDevice(device);
  if (rc == cudaSuccess) rc = cudaEventRecord(s.done, s.stream);
  if (rc == cudaSuccess) {
    s.pending = true;
    return 0;
  }
  cudaSetDevice(device);
  cudaStreamSynchronize(s.stream);
  return rc;
}

// Legacy stream waits for the pending tail (no-op if none). If the wait cannot
// be enqueued the side stream is drained; 0 means the tail is ordered before
// (or finished before) every later legacy-stream op, so its buffers may go.
extern "C" int ds_hc_side_join(int device) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  auto &s = hc_side[device];
  if (s.open) return cudaErrorInvalidValue;
  if (!s.pending) return 0;
  DeviceRestore restore;
  auto rc = cudaSetDevice(device);
  if (rc == cudaSuccess) rc = cudaStreamWaitEvent(nullptr, s.done, 0);
  if (rc != cudaSuccess && cudaSetDevice(device) == cudaSuccess) rc = cudaStreamSynchronize(s.stream);
  if (rc == cudaSuccess) s.pending = false;
  return rc;
}

// Whether a tail is pending (tests and diagnostics).
extern "C" int ds_hc_side_pending(int device) {
  return device >= 0 && device < 16 && hc_side[device].pending;
}

// Host-synchronous drain before the side dense context is destroyed.
extern "C" int ds_hc_side_drain(int device) {
  if (device < 0 || device >= 16) return cudaErrorInvalidDevice;
  auto &s = hc_side[device];
  if (!s.stream) return 0;
  DeviceRestore restore;
  auto rc = cudaSetDevice(device);
  if (rc == cudaSuccess) rc = cudaStreamSynchronize(s.stream);
  if (rc == cudaSuccess) s.pending = false;
  return rc;
}

// ---- BF16 residual-stream entry points (`WW_H_BF16`, prompt path) ----
namespace {
// Hyper-connection projection of BF16 streams: out[t][n] = sum_k h[t][k] W[n][k]
// with K = 4 * width. 32 tokens per block (lane = token), warp w owns outputs
// 3w..3w+2; K split in hc_splits ordered parts summed by hc_proj_sum.
constexpr int hc_k = channels * width, hc_tt = 64, hc_kc = 128, hc_splits = 4;
// 64 tokens per block: lane owns tokens lane and lane+32, warp w owns outputs
// 3w..3w+2; each W pair is loaded once (float2) for both tokens.
template <bool Pdl>
__global__ void hc_proj_parts(const __nv_bfloat16 *h, const float *w, float *parts, int batch) {
  ww_pdl_wait<Pdl>();  // PDL: before the streams h (expand_prepare output) are read
  __shared__ unsigned hs[hc_tt][hc_kc / 2 + 1];
  __shared__ __align__(16) float ws[controls][hc_kc];
  const int t0 = blockIdx.x * hc_tt, split = blockIdx.y;
  const int kbeg = split * (hc_k / hc_splits), kend = kbeg + hc_k / hc_splits;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float acc[2][3] = {};
  for (int k0 = kbeg; k0 < kend; k0 += hc_kc) {
    for (int i = threadIdx.x; i < hc_tt * hc_kc / 8; i += blockDim.x) {
      const int r = i / (hc_kc / 8), c = (i % (hc_kc / 8)) * 8, t = t0 + r;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (t < batch) v = *reinterpret_cast<const uint4 *>(h + size_t(t) * hc_k + k0 + c);
      hs[r][c / 2] = v.x; hs[r][c / 2 + 1] = v.y; hs[r][c / 2 + 2] = v.z; hs[r][c / 2 + 3] = v.w;
    }
    for (int i = threadIdx.x; i < controls * hc_kc / 4; i += blockDim.x) {
      const int r = i / (hc_kc / 4), c = (i % (hc_kc / 4)) * 4;
      *reinterpret_cast<float4 *>(&ws[r][c]) = *reinterpret_cast<const float4 *>(w + size_t(r) * hc_k + k0 + c);
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < hc_kc; k += 2) {
      const unsigned p0 = hs[lane][k / 2], p1 = hs[lane + 32][k / 2];
      const float a0 = __uint_as_float(p0 << 16), a1 = __uint_as_float(p0 & 0xffff0000u);
      const float b0 = __uint_as_float(p1 << 16), b1 = __uint_as_float(p1 & 0xffff0000u);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float2 wv = *reinterpret_cast<const float2 *>(&ws[warp * 3 + i][k]);
        acc[0][i] = fmaf(a0, wv.x, acc[0][i]);
        acc[0][i] = fmaf(a1, wv.y, acc[0][i]);
        acc[1][i] = fmaf(b0, wv.x, acc[1][i]);
        acc[1][i] = fmaf(b1, wv.y, acc[1][i]);
      }
    }
    __syncthreads();
  }
  for (int u = 0; u < 2; ++u) {
    const int t = t0 + lane + 32 * u;
    if (t < batch)
      for (int i = 0; i < 3; ++i) parts[(size_t(split) * batch + t) * controls + warp * 3 + i] = acc[u][i];
  }
  ww_pdl_trigger<Pdl>();
}
template <bool Pdl>
__global__ void hc_proj_sum(const float *parts, float *out, int batch) {
  ww_pdl_wait<Pdl>();  // PDL: before the split parts (hc_proj_parts output) are read
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t n = size_t(batch) * controls;
  if (i >= n) return;
  float v = 0.f;
  for (int s = 0; s < hc_splits; ++s) v += parts[size_t(s) * n + i];
  out[i] = v;
  ww_pdl_trigger<Pdl>();
}
} // namespace

extern "C" size_t ds_hc_proj_parts_floats(int batch) { return size_t(hc_splits) * batch * controls; }
extern "C" int ds_hc_proj_b(int device, const void *h, const float *w, float *parts, float *out, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  ww_launch(WW_PDL_KERNEL(hc_proj_parts<Pdl>), dim3((batch + hc_tt - 1) / hc_tt, hc_splits), 256, 0, ds_stream(),
            static_cast<const __nv_bfloat16 *>(h), w, parts, batch);
  if (auto status = cudaGetLastError(); status != cudaSuccess) return status;
  ww_launch(WW_PDL_KERNEL(hc_proj_sum<Pdl>), unsigned((size_t(batch) * controls + 255) / 256), 256, 0, ds_stream(), parts, out, batch);
  return cudaGetLastError();
}
extern "C" int ds_hc_prepare_b_to(int device, const void *h, float *mix, const float *projection,
                                  const float *scale, const float *base, const float *norm, float *out,
                                  int batch, int parallel_rms, float *remote) {
  return ds_hc_prepare_variant(device, h, mix, projection, scale, base, norm, out, batch, parallel_rms,
                               1, remote, ds_hc_expand_prepare_v2_enabled());
}
extern "C" int ds_hc_prepare_b(int device, const void *h, float *mix, const float *projection,
                               const float *scale, const float *base, const float *norm, float *out,
                               int batch, int parallel_rms) {
  return ds_hc_prepare_b_to(device, h, mix, projection, scale, base, norm, out, batch, parallel_rms, nullptr);
}
extern "C" int ds_hc_expand_b(int device, void *h, const float *x, const float *mix, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  if (int rc = ds_moe_deferred_flush(device)) return rc;
  expand<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(static_cast<__nv_bfloat16 *>(h), x, mix);
  return cudaGetLastError();
}
extern "C" int ds_hc_expand_prepare_b_to(int device, void *h, const float *x, const float *mix,
                                         const float *norm, float *out, float *h_inv, int batch,
                                         int parallel_rms, int y16, float *remote) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  auto *hb = static_cast<__nv_bfloat16 *>(h);
  const bool v2 = ds_hc_expand_prepare_v2_enabled();
  if (y16) {
    if (int rc = ds_moe_deferred_flush(device)) return rc;
    auto *xb = reinterpret_cast<const __nv_bfloat16 *>(x);
    return launch_expand_prepare(v2, parallel_rms, batch, hb, xb, mix, norm, out, h_inv, remote);
  }
  int ns = 0, per = 0;
  if (ds_moe_deferred_take(device, x, &ns, &per)) {
    // The MoE finish of `x` is pending in token slices: finish slice k, then
    // expand/prepare slice k, as each slice of the peer sums lands.
    for (int k = 0; k < ns; ++k) {
      if (int rc = ds_moe_deferred_slice(device, k)) return rc;
      const int a = k * per < batch ? k * per : batch, b = a + per < batch ? a + per : batch;
      if (b <= a) continue;
      auto *hs = hb + size_t(a) * channels * width;
      const float *xs = x + size_t(a) * width, *ms = mix + size_t(a) * controls;
      float *os = out + size_t(a) * width, *is = h_inv + a;
      if (auto status = launch_expand_prepare(v2, parallel_rms, b - a, hs, xs, ms, norm, os, is,
                                              remote ? remote + size_t(a) * width : nullptr);
          status != cudaSuccess)
        return status;
    }
    return cudaGetLastError();
  }
  return launch_expand_prepare(v2, parallel_rms, batch, hb, x, mix, norm, out, h_inv, remote);
}
extern "C" int ds_hc_expand_prepare_b(int device, void *h, const float *x, const float *mix,
                                      const float *norm, float *out, float *h_inv, int batch,
                                      int parallel_rms, int y16) {
  return ds_hc_expand_prepare_b_to(device, h, x, mix, norm, out, h_inv, batch, parallel_rms, y16, nullptr);
}
extern "C" int ds_hc_final_b(int device, const void *h, float *mix, const float *norm,
                             float *out, int start, int rows, int parallel_rms) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  auto *hb = static_cast<const __nv_bfloat16 *>(h) + size_t(start) * channels * width;
  mix += start * controls;
  ww_launch(WW_PDL_KERNEL(parallel_rms ? prepare<false, true, __nv_bfloat16, Pdl> : prepare<false, false, __nv_bfloat16, Pdl>), rows, threads, 0,
            ds_stream(), hb, mix, nullptr, nullptr, nullptr, norm, out, nullptr);
  return cudaGetLastError();
}
extern "C" int ds_hc_capture_b(int device, const void *h, float *features, int slot, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  capture_features<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const __nv_bfloat16 *>(h), features, slot);
  return cudaGetLastError();
}
extern "C" int ds_hc_gather_embed_b(int device, const void *table, const unsigned int *ids, void *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  gather_embed<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(
      static_cast<const unsigned short *>(table), ids, static_cast<__nv_bfloat16 *>(h));
  return cudaGetLastError();
}
extern "C" int ds_hc_broadcast_b(int device, const float *embedding, void *h, int batch) {
  if (auto status = cudaSetDevice(device); status != cudaSuccess) return status;
  broadcast<<<dim3((width + threads - 1) / threads, batch), threads, 0, ds_stream()>>>(embedding, static_cast<__nv_bfloat16 *>(h));
  return cudaGetLastError();
}
