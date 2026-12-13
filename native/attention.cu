#include "env_flag.cuh"
#include <cuda_runtime.h>
#include "stream.cuh"
#include "pdl.cuh"
#include "decode_fuse.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#if __has_include(<cub/device/device_topk.cuh>)
#include <cub/device/device_topk.cuh>
#endif
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <mutex>
#include <new>
#include <type_traits>

namespace {
constexpr int dim = 512, heads = 64, win = 128, top = 512;
constexpr int ih = 32, idim = 128;
// Retains up to 129 tentative rows alongside the 127 committed rows needed by attention.
constexpr int ring_rows = 2 * win;
constexpr int block = 256;
constexpr int align = 256;

inline int attention_error(cudaError_t status, const char *call, int line) {
    if (status == cudaErrorMemoryAllocation)
        std::fprintf(stderr, "attention OOM at line %d: %s\n", line, call);
    return int(status);
}
#define TRY(call) do { cudaError_t rc_ = (call); if (rc_ != cudaSuccess) return attention_error(rc_, #call, __LINE__); } while (0)

struct Buffer {
    void *ptr = nullptr;
    size_t capacity = 0;
    cudaEvent_t flash_copied = nullptr, flash_dst_ready = nullptr;
    // `WW_PREFILL_COPY_HIDE`: the owner legacy point the hidden mirror's copy
    // stream waits for (`ds4_attn_flash_peer_rot_hidden`).
    cudaEvent_t flash_src_ready = nullptr;
    ~Buffer() {
        if (ptr) cudaFree(ptr);
        if (flash_copied) cudaEventDestroy(flash_copied);
        if (flash_dst_ready) cudaEventDestroy(flash_dst_ready);
        if (flash_src_ready) cudaEventDestroy(flash_src_ready);
    }

    cudaError_t grow(size_t bytes, size_t preserve = 0, bool exact = false, int *malloc_oom = nullptr) {
        if (bytes <= capacity) return cudaSuccess;
        size_t n = exact ? bytes : std::max(bytes, capacity + capacity / 2);
        void *next = nullptr;
        cudaError_t rc = cudaMalloc(&next, n);
        if (rc != cudaSuccess) {
            // An allocation failure is recoverable for another live session.
            // Consume only the matching last error to keep later launches clean.
            if (malloc_oom) *malloc_oom = rc == cudaErrorMemoryAllocation;
            if (rc == cudaErrorMemoryAllocation && cudaPeekAtLastError() == rc) cudaGetLastError();
            return rc;
        }
        if (preserve) {
            rc = cudaMemcpy(next, ptr, preserve, cudaMemcpyDeviceToDevice);
            if (rc != cudaSuccess) { cudaFree(next); return rc; }
        }
        if (ptr) cudaFree(ptr);
        ptr = next;
        capacity = n;
        return cudaSuccess;
    }
};

// A single scratch allocation per session/device, with 256-byte aligned slices.
struct Layout {
    size_t used = 0;
    template<typename T> size_t slice(size_t count) {
        const size_t offset = used;
        used += (sizeof(T) * count + align - 1) / align * align;
        return offset;
    }
};

template<typename T> T *at(Buffer *b, size_t offset) {
    return reinterpret_cast<T *>(static_cast<char *>(b->ptr) + offset);
}

__device__ float fp8_value(uint8_t code) {
    __nv_fp8_e4m3 v; v.__x = code; return float(v);
}

__device__ float bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// The CPU reference accumulates squares in feature order without contraction.
// Compute the products in parallel, then preserve that order for the single sum.
template<bool RoundInput>
__global__ void normalize_rows(float *x, const float *gamma, int width, float *remote) {
    extern __shared__ float squares[];
    __shared__ float inv;
    float *row = x + size_t(blockIdx.x) * width;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = RoundInput ? bf16(row[j]) : row[j];
        squares[j] = __fmul_rn(v, v);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int j = 0; j < width; ++j) sum = __fadd_rn(sum, squares[j]);
        inv = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(width)), 1e-20f)));
    }
    __syncthreads();
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = bf16(__fmul_rn(__fmul_rn(RoundInput ? bf16(row[j]) : row[j], inv), gamma[j]));
        row[j] = v;
        // `WW_HOP_FUSION_TP_INPUT=direct`: the same value, once, plain store
        // into the peer's TP-input landing (null: none).
        if (remote) remote[size_t(blockIdx.x) * width + j] = v;
    }
}

// One block per head. The sine/cosine pairs come from the same host sin_cos
// implementation as the compressed source. Quantization groups span whole warps.
__global__ void transform_heads(float *data, __nv_bfloat16 *window, const float2 *freqs,
                                int nheads, int cols, int group, bool inverse) {
    __shared__ float row[dim];
    const size_t off = size_t(blockIdx.x) * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) row[j] = bf16(data[off + j]);
    __syncthreads();
    if (threadIdx.x < 32) {
        const int k = cols - 64 + threadIdx.x * 2;
        const float2 f = freqs[size_t(blockIdx.x / nheads) * 32 + threadIdx.x];
        const float s = inverse ? -f.x : f.x;
        const float a = row[k], b = row[k + 1];
        row[k] = bf16(__fsub_rn(__fmul_rn(a, f.y), __fmul_rn(b, s)));
        row[k + 1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, f.y)));
    }
    __syncthreads();
    const int quant_cols = window ? cols - 64 : cols;
    if (group) {
        const int lane = threadIdx.x % 32;
        for (int start = (threadIdx.x / 32) * group; start < quant_cols;
             start += (blockDim.x / 32) * group) {
            float peak = 1e-4f;
            for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(row[start+j]));
            for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
            const unsigned bits = __float_as_uint(__fmul_rn(peak, 1.f / 448.f));
            const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
            for (int j = lane; j < group; j += 32) {
                const float v = __fdiv_rn(row[start+j], scale);
                row[start+j] = float(__nv_fp8_e4m3(v)) * scale;
            }
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        if (window) window[off+j] = __float2bfloat16_rn(row[j]);
        else data[off+j] = row[j];
    }
}

// Fused prompt-attention query/output passes (`WW_FLASH_ROT`): the same
// per-row arithmetic as transform_heads (q: rotate, no quantization; output:
// inverse rotate + 32-column FP8 QDQ), fused with the BF16 casts around the
// flash kernel so the 32-head fp32 tensors are read and written once.
__device__ void rope_row(float *row, const float2 *freqs, int nheads, bool inverse) {
    if (threadIdx.x < 32) {
        const int k = dim - 64 + threadIdx.x * 2;
        const float2 f = freqs[size_t(blockIdx.x / nheads) * 32 + threadIdx.x];
        const float s = inverse ? -f.x : f.x;
        const float a = row[k], b = row[k + 1];
        row[k] = bf16(__fsub_rn(__fmul_rn(a, f.y), __fmul_rn(b, s)));
        row[k + 1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, f.y)));
    }
}
__device__ __forceinline__ float qload(const float *p) { return bf16(*p); }
__device__ __forceinline__ float qload(const __nv_bfloat16 *p) { return __bfloat162float(*p); }
template <typename Q>
__global__ void rot_cast_q(const Q *data, const float2 *freqs, int nheads, __nv_bfloat16 *dst) {
    __shared__ float row[dim];
    const size_t off = size_t(blockIdx.x) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) row[j] = qload(&data[off + j]);
    __syncthreads();
    rope_row(row, freqs, nheads, false);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x) dst[off + j] = __float2bfloat16_rn(row[j]);
}
__device__ __forceinline__ void ostore(float *p, float v) { *p = v; }
__device__ __forceinline__ void ostore(__nv_bfloat16 *p, float v) { *p = __float2bfloat16_rn(v); }
template <typename O>
__global__ void cast_rot_out(const __nv_bfloat16 *src, const float2 *freqs, int nheads, O *out) {
    __shared__ float row[dim];
    constexpr int group = 32;
    const size_t off = size_t(blockIdx.x) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) row[j] = bf16(__bfloat162float(src[off + j]));
    __syncthreads();
    rope_row(row, freqs, nheads, true);
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int start = (threadIdx.x / 32) * group; start < dim; start += (blockDim.x / 32) * group) {
        float peak = 1e-4f;
        for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(row[start+j]));
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        const unsigned bits = __float_as_uint(__fmul_rn(peak, 1.f / 448.f));
        const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
        for (int j = lane; j < group; j += 32) {
            const float v = __fdiv_rn(row[start+j], scale);
            row[start+j] = float(__nv_fp8_e4m3(v)) * scale;
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x) ostore(&out[off + j], row[j]);
}

// Two-token compressor softmax, independent for every feature. Carry holds
// [KV, gate] of the preceding unpaired row, when present. The elementary
// FP32 operations follow pool_pairs exactly; round exp from FP64 to avoid
// extra approximation in CUDA's single-precision expf implementation.
// carry_gate: the carried row's gates (null = carry + dim, one [kv; gates] row).
__global__ void pool_pair_rows(const float *kv, const float *gate, const float *carry, float *out,
                               const float *carry_gate = nullptr) {
    int pair = blockIdx.x;
    int second = 2 * pair + (carry ? 0 : 1);
    const float *right = kv + size_t(second)*dim, *gr = gate + size_t(second)*dim;
    const float *left = second ? right-dim : carry;
    const float *gl = second ? gr-dim : (carry_gate ? carry_gate : carry+dim);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float m = fmaxf(gl[j], gr[j]);
        float da = __fsub_rn(gl[j],m), db = __fsub_rn(gr[j],m);
        float a = da == 0.f ? 1.f : __double2float_rn(exp(double(da)));
        float b = db == 0.f ? 1.f : __double2float_rn(exp(double(db)));
        float num = __fadd_rn(__fmul_rn(left[j],a),__fmul_rn(right[j],b));
        out[size_t(pair)*dim+j] = __fdiv_rn(num,__fadd_rn(a,b));
    }
}

// Match the checkpoint's record layout. One warp quantizes a 128-column
// index key or a 64-column non-rotary key/value group.
__global__ void pack_compressor(const float *values,const float *keys,uint8_t *value_bytes,uint8_t *key_bytes) {
    int row=blockIdx.x, warp=threadIdx.x/32, lane=threadIdx.x%32;
    auto *value=value_bytes+size_t(row)*584;
    auto *index=key_bytes+size_t(row)*132;
    const float *src=warp==7 ? keys+size_t(row)*128 : values+size_t(row)*512+warp*64;
    int width=warp==7 ? 128 : 64;
    float peak=1e-4f;
    for(int j=lane;j<width;j+=32) peak=fmaxf(peak,fabsf(src[j]));
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    unsigned bits=(__float_as_uint(__fmul_rn(peak,1.f/448.f))+0x7fffffu)&0x7f800000u;
    float scale=__uint_as_float(bits);
    uint8_t *dst=warp==7 ? index : value+warp*64;
    for(int j=lane;j<width;j+=32) dst[j]=__nv_fp8_e4m3(__fdiv_rn(src[j],scale)).__x;
    if (!lane) {
        if (warp==7) { *reinterpret_cast<float *>(index+128)=scale; value[583]=0; }
        else value[576+warp]=bits>>23;
    }
    if(threadIdx.x<64) reinterpret_cast<__nv_bfloat16 *>(value+448)[threadIdx.x]=
        __float2bfloat16_rn(values[size_t(row)*512+448+threadIdx.x]);
}

__device__ float unpack_value(const uint8_t *row, int col) {
    if (col < 448) {
        const float scale = __uint_as_float(unsigned(row[576+col/64]) << 23);
        return fp8_value(row[col])*scale;
    }
    const auto *rope = reinterpret_cast<const __nv_bfloat16 *>(row + 448);
    return __bfloat162float(rope[col-448]);
}

__global__ void gather(const uint8_t *compressed, const int *picks, int width,
                       __nv_bfloat16 *selected, int count) {
    int row = blockIdx.x;
    if (row >= count) return;
    int id = picks[row];
    if (id < 0) return;
    const uint8_t *src = compressed + size_t(id) * 584;
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        selected[size_t(row) * dim + j] = __float2bfloat16(unpack_value(src, j));
}

__device__ float warp_sum(float v) {
    for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
    return v;
}

__device__ const __nv_bfloat16 *window_row(const __nv_bfloat16 *prior, const __nv_bfloat16 *current,
                                        int pos, int token) {
    return token < pos ? prior + (token % ring_rows) * dim : current + size_t(token - pos) * dim;
}
// WW_TREE_LOWCONF (grouped decode, FastTok::pad): a tree verification row's
// tentative ancestors after the block's anchor live `shift` rows further
// into `current` (its branch's nodes are contiguous). shift 0 is window_row:
// the same row for every token, so a chain block reads exactly as before.
__device__ __forceinline__ const __nv_bfloat16 *window_row_tree(const __nv_bfloat16 *prior,
        const __nv_bfloat16 *current, int pos, int token, int shift) {
    return token > pos ? current + size_t(token - pos + shift) * dim : window_row(prior, current, pos, token);
}

__global__ void attend(const float *queries, const __nv_bfloat16 *prior,
                       const __nv_bfloat16 *current, int pos, int tile, int span, bool decode,
                       const __nv_bfloat16 *selected, const int *picks, int width,
                       const float *sink, float *out) {
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const int end = pos + tile + t + 1;
    const int nwindow = min(win, end);
    // The reference reserves window columns before compressed columns, even
    // while the ring is filling. Prefill pads on the right. Decode traverses
    // the ring oldest-first, putting unfilled slots on the left.
    const int first = decode ? span - nwindow : 0;
    const int n = span + width;
    const __nv_bfloat16 *c = width ? selected + size_t(t) * width * dim : nullptr;
    const size_t qoff = (size_t(t) * heads + h) * dim;
    __shared__ float q[dim], scores[win + top], probs[win + top], divisor;
    q[tid] = queries[qoff + tid]; q[tid + block] = queries[qoff + tid + block];
    __syncthreads();
    for (int p = warp; p < n; p += block / 32) {
        float dot = 0.f;
        bool valid = (p >= first && p < first + nwindow) || (p >= span && picks[t * width + p - span] >= 0);
        if (valid) {
            const __nv_bfloat16 *k = p < span ? window_row(prior, current, pos, end - nwindow + p - first) : c + (p-span) * dim;
            for (int j = lane; j < dim; j += 32) dot = fmaf(q[j], __bfloat162float(k[j]), dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) scores[p] = valid ? dot * rsqrtf(float(dim)) : -INFINITY;
    }
    __syncthreads();
    // Match the reference's blockwise BF16 probability casts and FP32 denominator.
    // The extra sink is a logit with a zero value vector.
    __shared__ float maxima[(win + top + 63) / 64], final_max;
    if (tid < (n + 63) / 64) {
        float m = -INFINITY;
        for (int p = tid * 64; p < min(n, (tid + 1) * 64); ++p) m = fmaxf(m, scores[p]);
        maxima[tid] = m;
    }
    __syncthreads();
    if (!tid) {
        float m = -1e30f;
        for (int i = 0; i < (n + 63) / 64; ++i) { m = fmaxf(m, maxima[i]); maxima[i] = m; }
        final_max = fmaxf(m, sink[h]);
    }
    __syncthreads();
    float sum = 0;
    for (int p = tid; p < n; p += block) {
        const float max_tile = maxima[p / 64];
        const float e = expf(scores[p] - max_tile);
        probs[p] = __bfloat162float(__float2bfloat16(e)) * expf(max_tile - final_max);
        sum += expf(scores[p] - final_max);
    }
    __shared__ float partial[block / 32];
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (!tid) {
        sum = expf(sink[h] - final_max);
        for (int i = 0; i < block / 32; ++i) sum += partial[i];
        divisor = sum;
    }
    __syncthreads();
    float a = 0, b = 0;
    for (int p = 0; p < n; ++p) {
        if (probs[p] == 0) continue;
        const __nv_bfloat16 *v = p < span ? window_row(prior, current, pos, end - nwindow + p - first) : c + (p-span) * dim;
        a = fmaf(probs[p], __bfloat162float(v[tid]), a);
        b = fmaf(probs[p], __bfloat162float(v[tid + block]), b);
    }
    out[qoff + tid] = __bfloat162float(__float2bfloat16(a / divisor));
    out[qoff + tid + block] = __bfloat162float(__float2bfloat16(b / divisor));
}

#include "attention_fast.cuh"
#include "attention_fast_v2.cuh"
#include "attention_fast_v3.cuh"

// One warp scores one compressed index position against all 32 query heads.
__global__ void score_keys(const uint8_t *keys, const float *queries, const float *weights,
                           const int *ids, int width, float *scores) {
    const int t = blockIdx.y, lane = threadIdx.x % 32;
    const int slot = blockIdx.x * (block / 32) + threadIdx.x / 32;
    if (slot >= width) return;
    const int k = ids ? ids[t * width + slot] : slot;
    if (k < 0) { if (!lane) scores[t * width + slot] = -INFINITY; return; }
    const uint8_t *row = keys + size_t(k) * 132;
    float key[4];
    for (int j = 0; j < 4; ++j) key[j] = fp8_value(row[lane + 32*j]) * *reinterpret_cast<const float *>(row + 128);
    float score = 0;
    for (int h = 0; h < ih; ++h) {
        const float *q = queries + (size_t(t) * ih + h) * idim;
        float dot = 0;
        for (int j = 0; j < 4; ++j) dot = fmaf(key[j], q[lane + j*32], dot);
        dot = warp_sum(dot);
        if (!lane) {
            score = fmaf(fmaxf(0, dot), bf16(bf16(weights[t * ih + h]) / 64.f), score);
        }
    }
    if (!lane) scores[t * width + slot] = score;
}
#include "attention_score.cuh"
#include "attention_index.cuh"
#ifdef DS4_FLASHINFER_PREFILL
#include "attention_flash.cuh"
#endif
} // namespace

extern "C" void *ds4_attn_buffer_new() { return new(std::nothrow) Buffer; }
extern "C" void ds4_attn_buffer_free(int dev, void *buffer) {
    int prior;
    if (cudaGetDevice(&prior) != cudaSuccess) return;
    if (cudaSetDevice(dev) != cudaSuccess) return;
    delete static_cast<Buffer *>(buffer);
    if (prior != dev) cudaSetDevice(prior);
}
extern "C" int ds_pinned_h2d(int device, void *dst, const void *src, size_t bytes);
extern "C" int ds4_attn_upload(int dev, void *buffer, const uint8_t *bytes,
                                size_t old, size_t n) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(buffer);
    TRY(b->grow(old + n, old));
    if (n && ds_pinned_h2d(dev, at<uint8_t>(b, old), bytes, n) != 0)
        TRY(cudaMemcpy(at<uint8_t>(b, old), bytes, n, cudaMemcpyHostToDevice));
    return 0;
}

extern "C" void *ds4_attn_data(void *handle) {
    return static_cast<Buffer *>(handle)->ptr;
}

extern "C" int ds4_attn_read(int dev, const void *src, void *dst, size_t bytes) {
    TRY(cudaSetDevice(dev));
    TRY(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    return 0;
}

// The persistent BF16 window is indexed by absolute token position modulo ring_rows.
// Only its live suffix is serialized. Prefill chunks may exceed ring capacity.
extern "C" int ds4_attn_window(int dev, void *handle, int start, int rows,
                               void *data, cudaMemcpyKind kind) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(handle);
    constexpr size_t row_bytes = dim * sizeof(__nv_bfloat16);
    TRY(b->grow(ring_rows * row_bytes));
    auto *ring = at<uint8_t>(b, 0);
    auto *chunk = static_cast<uint8_t *>(data);
    const int slot = start % ring_rows;
    const int first = std::min(rows, ring_rows - slot);
    auto copy = [&](int offset, int slot, int n) {
        if (!n) return cudaSuccess;
        void *r = ring + slot * row_bytes, *c = chunk + offset * row_bytes;
        if (kind == cudaMemcpyDeviceToHost) return cudaMemcpy(c, r, n * row_bytes, kind);
        if (kind == cudaMemcpyDeviceToDevice) return cudaMemcpyAsync(r, c, n * row_bytes, kind, ds_stream());
        return cudaMemcpy(r, c, n * row_bytes, kind);
    };
    TRY(copy(0, slot, first));
    TRY(copy(first, 0, rows - first));
    return 0;
}

// ---- `WW_PREFIX_STORE_ASYNC=1`: prefix-checkpoint stores on a copy stream ----
// docs/notes/prompt-owner-rebalance-2026-12-08.md §3. A store copies a session's
// window rings and compressed rows D2H into one pinned image laid out exactly
// as `encode_snapshot` writes it. Per device: `ds4_store_begin` makes the
// device's store stream wait for everything queued on the legacy stream so
// far (the producers of every stored byte). The stream is deliberately NOT
// registered with ds_create_stream: it touches only session-owned attention
// buffers (freed by cudaFree, which waits for the device) and pinned host
// memory, never a pooled or transient allocation, so it needs no part in the
// allocator's all-stream fences; registered, every pooled buffer freed after
// a store point would make its next user wait for the whole store copy. The window
// copies follow; `ds4_store_mark(guard = 1)` records an event after them and
// makes the legacy stream wait for it, so the next chunk's ring writes come
// after the ring reads; the compressed-row copies follow (those rows are
// append-only: the next chunk writes only above the stored length, and a
// growth frees through cudaFree, which waits for the device); a last
// `ds4_store_mark(guard = 0)` gives the caller the event it waits for on the
// host before the image is assembled and published.
namespace {
struct StoreSide {
    cudaStream_t stream = nullptr;
    cudaEvent_t src = nullptr;
};
StoreSide store_side[16];
}

extern "C" int ds4_store_begin(int dev) {
    if (dev < 0 || dev >= 16) return int(cudaErrorInvalidDevice);
    auto &s = store_side[dev];
    TRY(cudaSetDevice(dev));
    if (!s.stream) TRY(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    if (!s.src) TRY(cudaEventCreateWithFlags(&s.src, cudaEventDisableTiming));
    TRY(cudaEventRecord(s.src, nullptr));
    TRY(cudaStreamWaitEvent(s.stream, s.src, 0));
    return 0;
}

// The window's live suffix (`rows` rows ending before position start + rows)
// in chronological order, as `ds4_attn_window(.., DEVICE_TO_HOST)` reads it,
// into pinned `host`, on the store stream. The ring must exist.
extern "C" int ds4_store_window(int dev, void *handle, int start, int rows, void *host) {
    if (dev < 0 || dev >= 16 || !store_side[dev].stream || rows < 0 || start < 0) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(handle);
    constexpr size_t row_bytes = dim * sizeof(__nv_bfloat16);
    if (!b || !b->ptr || b->capacity < ring_rows * row_bytes || rows > ring_rows) return int(cudaErrorInvalidValue);
    auto *ring = at<uint8_t>(b, 0);
    auto *chunk = static_cast<uint8_t *>(host);
    const int slot = start % ring_rows;
    const int first = std::min(rows, ring_rows - slot);
    if (first)
        TRY(cudaMemcpyAsync(chunk, ring + size_t(slot) * row_bytes, size_t(first) * row_bytes,
                            cudaMemcpyDeviceToHost, store_side[dev].stream));
    if (rows - first)
        TRY(cudaMemcpyAsync(chunk + size_t(first) * row_bytes, ring, size_t(rows - first) * row_bytes,
                            cudaMemcpyDeviceToHost, store_side[dev].stream));
    return 0;
}

extern "C" int ds4_store_copy(int dev, const void *src, void *host, size_t bytes) {
    if (dev < 0 || dev >= 16 || !store_side[dev].stream) return int(cudaErrorInvalidValue);
    if (!bytes) return 0;
    TRY(cudaSetDevice(dev));
    TRY(cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, store_side[dev].stream));
    return 0;
}

// A fresh event recorded on the store stream after everything queued there;
// `guard`: the legacy stream also waits for it.
extern "C" int ds4_store_mark(int dev, void **event, int guard) {
    if (dev < 0 || dev >= 16 || !store_side[dev].stream || !event) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(dev));
    cudaEvent_t e = nullptr;
    TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    auto rc = cudaEventRecord(e, store_side[dev].stream);
    if (rc == cudaSuccess && guard) rc = cudaStreamWaitEvent(nullptr, e, 0);
    if (rc != cudaSuccess) { cudaEventDestroy(e); return int(rc); }
    *event = e;
    return 0;
}

// Host wait for a mark, then release it.
extern "C" int ds4_store_wait(void *event) {
    if (!event) return int(cudaErrorInvalidValue);
    auto rc = cudaEventSynchronize(static_cast<cudaEvent_t>(event));
    cudaEventDestroy(static_cast<cudaEvent_t>(event));
    return int(rc);
}

// Error unwind: wait for everything queued on the device's store stream.
extern "C" int ds4_store_drain(int dev) {
    if (dev < 0 || dev >= 16 || !store_side[dev].stream) return 0;
    TRY(cudaSetDevice(dev));
    return int(cudaStreamSynchronize(store_side[dev].stream));
}

// Pinned, portable host staging for the store images (grow-only slots).
extern "C" int ds4_store_pinned_alloc(void **out, size_t bytes) {
    return int(cudaHostAlloc(out, bytes, cudaHostAllocPortable));
}
extern "C" void ds4_store_pinned_free(void *ptr) {
    if (ptr) cudaFreeHost(ptr);
}

// Grouped window-ring writes: one block per row, (dst, src) pairs of BF16 rows.
__global__ void window_rows(const unsigned long long *pairs) {
    auto *dst = reinterpret_cast<uint4 *>(pairs[2 * blockIdx.x]);
    const auto *src = reinterpret_cast<const uint4 *>(pairs[2 * blockIdx.x + 1]);
    constexpr int words = dim * sizeof(__nv_bfloat16) / sizeof(uint4);
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}
extern "C" int ds4_attn_window_rows(int dev, const void *pairs, int rows) {
    TRY(cudaSetDevice(dev));
    if (rows) window_rows<<<rows, 64, 0, ds_stream()>>>(static_cast<const unsigned long long *>(pairs));
    return (int)cudaGetLastError();
}

// WW_TREE_LOWCONF: stream-ordered device copy (index-key swaps around a tree
// branch's selection, committed-row moves).
extern "C" int ds4_attn_tree_copy(int dev, void *dst, const void *src, size_t bytes) {
    TRY(cudaSetDevice(dev));
    if (bytes) TRY(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, ds_stream()));
    return 0;
}
// WW_TREE_LOWCONF: a tree branch's picks were selected over logical compressed
// indices; the `count` (<= 2) indices from `first` are its own rows, stored at
// physical rows to0 / to1. Every other pick (committed rows, -1) is unchanged.
__global__ void tree_remap_picks(int *picks, int n, int first, int count, int to0, int to1) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = picks[i];
    const int j = p - first;
    if (p >= 0 && j >= 0 && j < count) picks[i] = j == 0 ? to0 : to1;
}
extern "C" int ds4_attn_tree_remap_picks(int dev, int *picks, int n, int first, int count, int to0, int to1) {
    if (n < 0 || count < 0 || count > 2 || first < 0) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(dev));
    if (n && count) tree_remap_picks<<<(n + 255) / 256, 256, 0, ds_stream()>>>(picks, n, first, count, to0, to1);
    return (int)cudaGetLastError();
}

// `remote` (null: none): the peer's TP-input landing; each normalized element
// is also stored there (the fused `wq_b` input, `WW_HOP_FUSION_TP_INPUT=direct`).
extern "C" int ds4_attn_normalize_to(int dev, float *x, const float *gamma, int width, int batch, float *remote) {
    TRY(cudaSetDevice(dev));
    if (width < 1 || width > 5120) return (int)cudaErrorInvalidValue;
    normalize_rows<true><<<batch, 256, width * sizeof(float), ds_stream()>>>(x, gamma, width, remote);
    return (int)cudaGetLastError();
}
extern "C" int ds4_attn_normalize(int dev, float *x, const float *gamma, int width, int batch) {
    return ds4_attn_normalize_to(dev, x, gamma, width, batch, nullptr);
}

extern "C" int ds4_attn_transform(int dev, float *x, uint16_t *window, const float *freqs,
                                   int nheads, int cols, int group, int inverse, int batch) {
    TRY(cudaSetDevice(dev));
    transform_heads<<<batch * nheads, 128, 0, ds_stream()>>>(x, reinterpret_cast<__nv_bfloat16 *>(window),
        reinterpret_cast<const float2 *>(freqs), nheads, cols, group, inverse != 0);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------------------
namespace {
// `WW_QKV_PREP_FUSE=1` (docs/notes/qkv-prep-fuse-2026-12-07.md). New kernels only;
// normalize_rows / transform_heads / window_rows above are untouched so the
// A/B compares like with like. Every element sees the same FP32 operations,
// in the same order, with the same rounding points as the old kernels:
//  - norm_row: normalize_rows<RoundInput>. Each thread keeps its inputs (and
//    gamma) in registers instead of reloading them (same values: the row is
//    only written in the last phase, by the thread that read it); thread 0
//    still sums the squares serially in feature order from 0, with __fadd_rn,
//    only with the loop fully unrolled so the shared loads run ahead.
//  - head_rotate / head_quant: transform_heads' body, parameterized by the
//    logical block index instead of blockIdx.x.
// The q norm stays a separate launch: it normalizes `qr` (wq_a's output, the
// `wq_b` input and, with WW_HOP_FUSION_TP_INPUT=direct, the TP wire), while
// the q rotation acts on wq_b's output; a GEMM sits between them.
template <bool RoundInput, int Width, int Threads>
__device__ __forceinline__ void norm_row(float *row, const float *gamma, float *remote,
                                         float *squares, float *inv_s, float (&out)[Width / Threads]) {
    static_assert(Width % Threads == 0 && Width % 32 == 0, "norm_row partition");
    constexpr int per = Width / Threads;
    float v[per], g[per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int j = threadIdx.x + k * Threads;
        v[k] = RoundInput ? bf16(row[j]) : row[j];
        g[k] = gamma[j];
        squares[j] = __fmul_rn(v[k], v[k]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Fully unrolled so the scheduler can issue the shared loads ahead
        // of the dependent __fadd_rn chain; the chain itself is unchanged.
        const float4 *s4 = reinterpret_cast<const float4 *>(squares);
        float sum = 0;
#pragma unroll
        for (int i = 0; i < Width / 4; ++i) {
            const float4 q = s4[i];
            sum = __fadd_rn(sum, q.x);
            sum = __fadd_rn(sum, q.y);
            sum = __fadd_rn(sum, q.z);
            sum = __fadd_rn(sum, q.w);
        }
        *inv_s = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(Width)), 1e-20f)));
    }
    __syncthreads();
    const float inv = *inv_s;
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int j = threadIdx.x + k * Threads;
        out[k] = bf16(__fmul_rn(__fmul_rn(v[k], inv), g[k]));
        row[j] = out[k];
        if (remote) remote[j] = out[k];
    }
}

// transform_heads' rotation of the last 64 columns; `f` = the logical block's
// frequency row (blockIdx.x / nheads there).
__device__ __forceinline__ void head_rotate(float *row, const float2 *f, int cols, bool inverse) {
    if (threadIdx.x < 32) {
        const int k = cols - 64 + threadIdx.x * 2;
        const float2 p = f[threadIdx.x];
        const float s = inverse ? -p.x : p.x;
        const float a = row[k], b = row[k + 1];
        row[k] = bf16(__fsub_rn(__fmul_rn(a, p.y), __fmul_rn(b, s)));
        row[k + 1] = bf16(__fadd_rn(__fmul_rn(a, s), __fmul_rn(b, p.y)));
    }
}
// transform_heads' group FP8 QDQ (one warp per group; blockDim.x = 128 as there).
__device__ __forceinline__ void head_quant(float *row, int quant_cols, int group) {
    const int lane = threadIdx.x % 32;
    for (int start = (threadIdx.x / 32) * group; start < quant_cols;
         start += (blockDim.x / 32) * group) {
        float peak = 1e-4f;
        for (int j = lane; j < group; j += 32) peak = fmaxf(peak, fabsf(row[start+j]));
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
        const unsigned bits = __float_as_uint(__fmul_rn(peak, 1.f / 448.f));
        const float scale = __uint_as_float((bits + 0x7fffffu) & 0x7f800000u);
        for (int j = lane; j < group; j += 32) {
            const float v = __fdiv_rn(row[start+j], scale);
            row[start+j] = float(__nv_fp8_e4m3(v)) * scale;
        }
    }
}
// One transform_heads block (window null) at logical index `b`.
__device__ __forceinline__ void head_block(float *data, const float2 *freqs, int b, int nheads,
                                           int group, bool inverse, float *row) {
    const size_t off = size_t(b) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) row[j] = bf16(data[off + j]);
    __syncthreads();
    head_rotate(row, freqs + size_t(b / nheads) * 32, dim, inverse);
    __syncthreads();
    if (group) {
        head_quant(row, dim, group);
        __syncthreads();
    }
    for (int j = threadIdx.x; j < dim; j += blockDim.x) data[off + j] = row[j];
}

// q norm (normalize_rows<true>, width 1280) with the TP-input `remote` store
// at the same point as normalize_rows (null: none).
template <int Width, int Threads, bool Pdl>
__global__ void __launch_bounds__(Threads) normalize_rows_v2(float *x, const float *gamma, float *remote) {
    ww_pdl_wait<Pdl>();  // PDL: before x (the q projection, mx_sum output) is read and rewritten
    __shared__ __align__(16) float squares[Width];
    __shared__ float inv;
    float out[Width / Threads];
    norm_row<true, Width, Threads>(x + size_t(blockIdx.x) * Width, gamma,
                                   remote ? remote + size_t(blockIdx.x) * Width : nullptr, squares, &inv, out);
    ww_pdl_trigger<Pdl>();
}

// `WW_DECODE_FUSE=entry`: the q projection's split sum (`mx_sum`) and the q
// norm in one launch. Every CTA sums its 256 elements of `x` as `mx_sum`
// (`fuse_sum_elem`, `Threads` = 256 = `mx_sum`'s block); a row is
// `Width / Threads` whole CTAs, and the last of them to finish
// (`fuse_last_cta` on the row's counter) normalizes that row with the
// separate kernel's row body (`norm_row`): one block per row, all rows in
// parallel, as the separate launch.
template <int Width, int Threads, bool Pdl>
__global__ void __launch_bounds__(Threads) normalize_rows_v2(FuseSum, const float *parts, float *x, size_t count,
                                                             int splits, bool round, int *counter,
                                                             const float *gamma, float *remote) {
    ww_pdl_wait<Pdl>();  // PDL: before the split partials are read
    static_assert(Width % Threads == 0, "a row is whole CTAs of the split sum");
    fuse_sum_elem(parts, x, count, splits, round);
    const int b = int(blockIdx.x) / (Width / Threads);
    if (!fuse_last_cta(counter + b, Width / Threads)) return;
    __shared__ __align__(16) float squares[Width];
    __shared__ float inv;
    float out[Width / Threads];
    norm_row<true, Width, Threads>(x + size_t(b) * Width, gamma, remote ? remote + size_t(b) * Width : nullptr,
                                   squares, &inv, out);
    ww_pdl_trigger<Pdl>();
}
using QNormSumFn = void (*)(FuseSum, const float *, float *, size_t, int, bool, int *, const float *, float *);
using QNormFn = void (*)(float *, const float *, float *);

constexpr int prep_threads = 128;
// Grouped decode q/kv preparation in one launch over rows * (1 + nheads)
// blocks: blocks [0, rows) = the window key row (normalize_rows<true> over
// `dim` in place, then transform_heads(kv, window, freqs, 1, dim, 64, 0)),
// blocks [rows, rows * (1 + nheads)) = transform_heads(q, null, freqs,
// nheads, dim, 0, 0) head blocks in their original order. The key blocks
// come first: they carry the serial norm sum, the longest chain.
template <bool Pdl>
__global__ void __launch_bounds__(prep_threads)
qkv_prep(float *q, int nheads, float *kv, const float *gamma, __nv_bfloat16 *window,
         const float2 *freqs, int rows) {
    ww_pdl_wait<Pdl>();  // PDL: before q / kv (the projections' mx_sum outputs) are read
    __shared__ __align__(16) float row[dim];
    __shared__ float inv;
    if (int(blockIdx.x) >= rows) {
        head_block(q, freqs, int(blockIdx.x) - rows, nheads, 0, false, row);
        return;
    }
    const int r = blockIdx.x;
    float out[dim / prep_threads];
    norm_row<true, dim, prep_threads>(kv + size_t(r) * dim, gamma, nullptr, row, &inv, out);
    __syncthreads();  // thread 0's last reads of `row` (the squares) are done
    // transform_heads reads the stored row back and rounds it to BF16 again.
#pragma unroll
    for (int k = 0; k < dim / prep_threads; ++k) row[threadIdx.x + k * prep_threads] = bf16(out[k]);
    __syncthreads();
    head_rotate(row, freqs + size_t(r) * 32, dim, false);
    __syncthreads();
    head_quant(row, dim - 64, 64);
    __syncthreads();
    for (int j = threadIdx.x; j < dim; j += blockDim.x) window[size_t(r) * dim + j] = __float2bfloat16_rn(row[j]);
    ww_pdl_trigger<Pdl>();
}

// Grouped decode tail in one launch: blocks [0, pairs) = window_rows (BF16
// row copies, (dst, src) pairs), blocks [pairs, pairs + rows * nheads) =
// transform_heads(o, null, freqs, nheads, dim, 32, 1). The two touch
// disjoint memory (window ring rows vs the attention output).
template <bool Pdl>
__global__ void __launch_bounds__(prep_threads)
window_out_rot(const unsigned long long *pairs, int npairs, float *o, const float2 *freqs, int nheads) {
    ww_pdl_wait<Pdl>();  // PDL: before the attention output o and the window rows are read
    __shared__ __align__(16) float row[dim];
    if (int(blockIdx.x) < npairs) {
        auto *dst = reinterpret_cast<uint4 *>(pairs[2 * blockIdx.x]);
        const auto *src = reinterpret_cast<const uint4 *>(pairs[2 * blockIdx.x + 1]);
        constexpr int words = dim * sizeof(__nv_bfloat16) / sizeof(uint4);
        for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
        return;
    }
    head_block(o, freqs, int(blockIdx.x) - npairs, nheads, 32, true, row);
    ww_pdl_trigger<Pdl>();
}
} // namespace

// Launch geometry (CPU-testable): grids[0] = q/kv prep blocks, grids[1] =
// window + output-rotation blocks, grids[2] = threads per block.
extern "C" int ds4_attn_qkv_prep_plan(int rows, int nheads, int npairs, int *grids) {
    if (rows < 1 || nheads < 1 || npairs < 0) return (int)cudaErrorInvalidValue;
    grids[0] = rows * (1 + nheads);
    grids[1] = npairs + rows * nheads;
    grids[2] = prep_threads;
    return 0;
}
extern "C" int ds4_attn_normalize_to_v2(int dev, float *x, const float *gamma, int width, int batch, float *remote) {
    if (width != 1280) return ds4_attn_normalize_to(dev, x, gamma, width, batch, remote);
    TRY(cudaSetDevice(dev));
    ww_launch(WW_PDL_KERNEL(static_cast<QNormFn>(normalize_rows_v2<1280, 256, Pdl>)), batch, 256, 0, ds_stream(), x, gamma, remote);
    return (int)cudaGetLastError();
}

// `WW_DECODE_FUSE=entry` (native/decode_fuse.cuh): the q projection's split
// sum launches `normalize_rows_v2(FuseSum, ...)` instead of `mx_sum`, and the
// caller skips `ds4_attn_normalize_to_v2` (same gamma, remote and rows).
static int qnorm_tail_launch(const FuseTail &t, const float *parts, float *y, size_t count, int splits, bool round) {
    int *counter = ds_fuse_counter(t.device, 0);
    if (!counter) return int(cudaErrorInvalidValue);
    const auto *gamma = static_cast<const float *>(t.p[0]);
    auto *remote = const_cast<float *>(static_cast<const float *>(t.p[1]));
    ww_launch(WW_PDL_KERNEL(static_cast<QNormSumFn>(normalize_rows_v2<1280, 256, Pdl>)), unsigned((count + 255) / 256),
              256, 0, ds_stream(), FuseSum{}, parts, y, count, splits, round, counter, gamma, remote);
    return int(cudaGetLastError());
}
// Register the q norm (width 1280, the `normalize_rows_v2` path) as the entry
// tail of the coming q projection on `dev`: 1 = registered (call
// `ds_fuse_tail_finish` after the projection; 1 there = normalized, skip the
// norm launch), 0 = not.
extern "C" int ds4_attn_qnorm_tail(int dev, const float *gamma, float *remote, int batch) {
    if (!gamma || batch <= 0) return 0;
    if (batch > WW_FUSE_COUNTER_ROWS) {
        if (ds_fuse_on(WW_FUSE_ENTRY)) ds_fuse_decline(WW_FUSE_DECLINE_PATH);
        return 0;
    }
    FuseTail t;
    t.launch = qnorm_tail_launch;
    t.device = dev;
    t.rows = 1280;
    t.batch = batch;
    t.p[0] = gamma;
    t.p[1] = remote;
    return ds_fuse_tail_set(t);
}
// Load this unit's `WW_DECODE_FUSE` instantiations on the current device (boot).
extern "C" int ds4_attn_fuse_preload() {
    cudaFuncAttributes attr;
    TRY(cudaFuncGetAttributes(&attr, static_cast<QNormSumFn>(normalize_rows_v2<1280, 256, false>)));
    TRY(cudaFuncGetAttributes(&attr, static_cast<QNormSumFn>(normalize_rows_v2<1280, 256, true>)));
    return 0;
}
extern "C" int ds4_attn_qkv_prep(int dev, float *q, int nheads, float *kv, const float *gamma, uint16_t *window,
                                 const float *freqs, int rows) {
    int g[3];
    if (int rc = ds4_attn_qkv_prep_plan(rows, nheads, 0, g)) return rc;
    TRY(cudaSetDevice(dev));
    ww_launch(WW_PDL_KERNEL(qkv_prep<Pdl>), g[0], g[2], 0, ds_stream(), q, nheads, kv, gamma, reinterpret_cast<__nv_bfloat16 *>(window),
              reinterpret_cast<const float2 *>(freqs), rows);
    return (int)cudaGetLastError();
}
extern "C" int ds4_attn_window_out_rot(int dev, const void *pairs, int npairs, float *o, const float *freqs,
                                       int nheads, int rows) {
    int g[3];
    if (int rc = ds4_attn_qkv_prep_plan(rows, nheads, npairs, g)) return rc;
    TRY(cudaSetDevice(dev));
    ww_launch(WW_PDL_KERNEL(window_out_rot<Pdl>), g[1], g[2], 0, ds_stream(), static_cast<const unsigned long long *>(pairs), npairs, o,
              reinterpret_cast<const float2 *>(freqs), nheads);
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_sparse(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *out) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(scratch);
    const size_t np = size_t(batch) * width;
    __nv_bfloat16 *selected = nullptr;
    if (np) {
        TRY(b->grow(np * dim * sizeof(__nv_bfloat16)));
        selected = at<__nv_bfloat16>(b, 0);
        const auto *kv = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
        gather<<<unsigned(np), block, 0, ds_stream()>>>(kv, ids, width, selected, int(np));
        TRY(cudaGetLastError());
    }
    attend<<<dim3(heads,batch), block, 0, ds_stream()>>>(queries, reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current), pos, tile, span, decode != 0,
        selected, ids, width, sinks, out);
    return (int)cudaGetLastError();
}

struct FastWorkspace {
    Layout layout;
    int tiles, cols;
    size_t ko, so, po, mo, no;
    FastWorkspace(int span, int width, int batch) {
        tiles = (span + width + 63) / 64;
        cols = tiles * 64;
        const size_t nh = size_t(batch)*heads;
        ko = layout.slice<__nv_bfloat16>(size_t(batch)*cols*dim);
        so = layout.slice<float>(nh*cols);
        po = layout.slice<__nv_bfloat16>(nh*cols);
        mo = layout.slice<float>(nh*tiles);
        no = layout.slice<float>(nh);
    }
};
extern "C" size_t ds4_attn_sparse_bytes(int fast, int span, int width, int batch) {
    return fast ? FastWorkspace(span,width,batch).layout.used : size_t(batch)*width*dim*sizeof(__nv_bfloat16);
}
extern "C" int ds4_attn_sparse_fast(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *out) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,tile,span,decode,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,tile,span,decode,cols,sinks,probs,scales,norm,nullptr);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,norm,cols,out);
    return (int)cudaGetLastError();
}

// WW_FAST_ATTN_V2=1 (default off): the grouped decode core runs the stage-A
// data-movement kernels of attention_fast_v2.cuh (bit-identical, see there).
extern "C" int ds4_attn_fast_v2_mode(const char *v) { return v && std::strcmp(v, "1") == 0; }
// Runtime overrides (`POST /admin/flags`, src/runtime_flags.rs): -1 = follow
// the environment (the boot value), 0 = off, 1 = on. Written only between
// steps on the inference thread; every launch of a step sees one value.
static std::atomic<int> fast_attn_v2_forced{-1}, fast_attn_v3_forced{-1};
extern "C" void ds_set_flag_fast_attn_v2(int v) { fast_attn_v2_forced.store(v, std::memory_order_relaxed); }
extern "C" void ds_set_flag_fast_attn_v3(int v) { fast_attn_v3_forced.store(v, std::memory_order_relaxed); }
static bool fast_attn_v2_env() {
    static const bool on = ds4_attn_fast_v2_mode(ds_getenv_flag("WW_FAST_ATTN_V2"));
    return on;
}
static bool fast_attn_v2() {
    const int f = fast_attn_v2_forced.load(std::memory_order_relaxed);
    return f < 0 ? fast_attn_v2_env() : f != 0;
}
// WW_FAST_ATTN_V3=1 (default off): head-group sharing (attention_fast_v3.cuh)
// on top of v2's gather and v1's softmax. Only "1" enables it; it wins over
// WW_FAST_ATTN_V2 (v3 reuses fast_keys_g2, so V2 need not be set).
extern "C" int ds4_attn_fast_v3_mode(const char *v) { return v && std::strcmp(v, "1") == 0; }
extern "C" int ds4_attn_fast_version(int v2, int v3) { return v3 ? 3 : v2 ? 2 : 1; }
static int fast_version() {
    const int f2 = fast_attn_v2_forced.load(std::memory_order_relaxed);
    const int f3 = fast_attn_v3_forced.load(std::memory_order_relaxed);
    static const bool v3_env = ds4_attn_fast_v3_mode(ds_getenv_flag("WW_FAST_ATTN_V3"));
    if (f2 < 0 && f3 < 0) {
        static const int version = ds4_attn_fast_version(fast_attn_v2_env(), v3_env);
        return version;
    }
    return ds4_attn_fast_version(fast_attn_v2(), f3 < 0 ? v3_env : f3 != 0);
}
// Host-only probe for the runtime-flag tests: the version the next grouped
// launch would run.
extern "C" int ds4_attn_fast_version_now() { return fast_version(); }
// WW_FAST_ATTN_V3_MIN_ROWS=<n> (default unset = 0 = no threshold): with v3
// selected, a grouped launch of fewer than n rows runs v2 instead (v3 launches
// 4x fewer CTAs and under-fills the SMs at C1's ~7-10 rows). Both are
// bit-identical to v1, so this is a per-launch dispatch rule only. Accepted:
// decimal 0..=4096; anything else counts as unset (the Rust side validates
// runtime values; `ds4_attn_fast_v3_min_rows_parse` is its reference).
extern "C" int ds4_attn_fast_v3_min_rows_parse(const char *v) {
    if (!v || !*v || std::strlen(v) > 4) return 0;
    int n = 0;
    for (const char *c = v; *c; ++c) {
        if (*c < '0' || *c > '9') return 0;
        n = n * 10 + (*c - '0');
    }
    return n <= 4096 ? n : 0;
}
// Force cell as for V2 / V3: -1 = environment, else the threshold.
static std::atomic<int> fast_attn_v3_min_rows_forced{-1};
extern "C" void ds_set_flag_fast_attn_v3_min_rows(int v) {
    fast_attn_v3_min_rows_forced.store(v, std::memory_order_relaxed);
}
static int fast_attn_v3_min_rows() {
    static const int env = ds4_attn_fast_v3_min_rows_parse(ds_getenv_flag("WW_FAST_ATTN_V3_MIN_ROWS"));
    const int f = fast_attn_v3_min_rows_forced.load(std::memory_order_relaxed);
    return f < 0 ? env : f;
}
// The row rule: v3 stays v3 only at `rows >= min_rows` (0 = always); below it
// the launch runs v2. Versions 1 and 2 are unchanged.
extern "C" int ds4_attn_fast_version_rows(int version, int rows, int min_rows) {
    return version == 3 && min_rows > 0 && rows < min_rows ? 2 : version;
}
static int fast_version_for(int rows) {
    return ds4_attn_fast_version_rows(fast_version(), rows, fast_attn_v3_min_rows());
}
// Host-only probe: the version a grouped launch of `rows` rows would run now.
extern "C" int ds4_attn_fast_version_for_rows(int rows) { return fast_version_for(rows); }
// Grouped launches per kernel version (host counters, incremented at issue;
// a captured graph counts once at capture, not per replay). /metrics
// `fast_attn_v3_launches` / `fast_attn_v2_launches`.
static std::atomic<unsigned long long> fast_launches_v2{0}, fast_launches_v3{0};
extern "C" void ds4_attn_fast_launch_counts(unsigned long long *v2, unsigned long long *v3) {
    *v2 = fast_launches_v2.load(std::memory_order_relaxed);
    *v3 = fast_launches_v3.load(std::memory_order_relaxed);
}
// Host-only plan probe for tests: grids (x, y, z) of keys, qk, softmax, pv and
// the static shared memory of qk / pv for `version` (1, 2 or 3). Returns 0
// when the shape is launchable.
extern "C" int ds4_attn_fast_group_plan(int version, int cols, int total, int nheads, int *grids, int *smem) {
    if (cols <= 0 || cols % 64 || total <= 0 || nheads <= 0 || nheads > heads || nheads % 16) return 1;
    if (version < 1 || version > 3) return 1;
    const int tiles = cols / 64, groups = nheads / 16;
    const int keys_x = version >= 2 ? cols / fast2::keys_per_cta : cols;
    const int gy = version == 3 ? 1 : groups;  // v3: one CTA covers every head group
    const int g[12] = {keys_x, total, 1, tiles, gy, total, nheads, total, 1, dim / 64, gy, total};
    std::memcpy(grids, g, sizeof g);
    smem[0] = version == 3 ? fast3::qk_smem(groups) : version == 2 ? fast2::qk_smem : 0;
    smem[1] = version == 3 ? fast3::pv_smem(groups) : version == 2 ? fast2::pv_smem : 0;
    return 0;
}
// v3 qk, v1's softmax, v3 pv for G = nheads / 16 head groups (grids (x, 1, rows)).
template <int G>
static int fast_v3_core(const FastTok *d, const __nv_bfloat16 *keys, int cols, int tiles, int total,
                        float *scores, __nv_bfloat16 *probs, float *scales, float *norm) {
    fast_qk_g3<G><<<dim3(tiles, 1, total), block, 0, ds_stream()>>>(d, keys, cols, scores);
    TRY(cudaGetLastError());
    fast_softmax_g<<<dim3(16 * G, total), block, 0, ds_stream()>>>(d, scores, cols, probs, scales, norm);
    TRY(cudaGetLastError());
    fast_pv_g3<G><<<dim3(dim / 64, 1, total), block, 0, ds_stream()>>>(d, keys, probs, scales, norm, cols);
    return (int)cudaGetLastError();
}
// Grouped launch of the four core kernels over `nheads` heads; version 2
// selects the stage-A kernels for keys, qk and pv (softmax is shared);
// version 3 = v2's keys, then the head-group-sharing qk / pv (v1's softmax).
static int fast_group_launch(int dev, void *scratch, const void *tok, int total, int cols, int nheads,
                             int version) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(cols, 0, total);
    int tiles = work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    auto *d = static_cast<const FastTok *>(tok);
    if (version == 3 && cols % 64 == 0) {
        fast_launches_v3.fetch_add(1, std::memory_order_relaxed);
        fast_keys_g2<<<dim3(cols / fast2::keys_per_cta, total), block, 0, ds_stream()>>>(d, keys, cols);
        TRY(cudaGetLastError());
        switch (nheads / 16) {
        case 1: return fast_v3_core<1>(d, keys, cols, tiles, total, scores, probs, scales, norm);
        case 2: return fast_v3_core<2>(d, keys, cols, tiles, total, scores, probs, scales, norm);
        case 3: return fast_v3_core<3>(d, keys, cols, tiles, total, scores, probs, scales, norm);
        default: return fast_v3_core<4>(d, keys, cols, tiles, total, scores, probs, scales, norm);
        }
    }
    if (version == 2 && cols % 64 == 0) {
        fast_launches_v2.fetch_add(1, std::memory_order_relaxed);
        fast_keys_g2<<<dim3(cols / fast2::keys_per_cta, total), block, 0, ds_stream()>>>(d, keys, cols);
        TRY(cudaGetLastError());
        fast_qk_g2<<<dim3(tiles,nheads/16,total), block, 0, ds_stream()>>>(d, keys, cols, scores);
        TRY(cudaGetLastError());
        fast_softmax_g<<<dim3(nheads,total), block, 0, ds_stream()>>>(d, scores, cols, probs, scales, norm);
        TRY(cudaGetLastError());
        fast_pv_g2<<<dim3(dim/64,nheads/16,total), block, 0, ds_stream()>>>(d, keys, probs, scales, norm, cols);
        return (int)cudaGetLastError();
    }
    fast_keys_g<<<dim3(cols,total), block, 0, ds_stream()>>>(d, keys);
    TRY(cudaGetLastError());
    fast_qk_g<<<dim3(tiles,nheads/16,total), block, 0, ds_stream()>>>(d, keys, cols, scores);
    TRY(cudaGetLastError());
    fast_softmax_g<<<dim3(nheads,total), block, 0, ds_stream()>>>(d, scores, cols, probs, scales, norm);
    TRY(cudaGetLastError());
    fast_pv_g<<<dim3(dim/64,nheads/16,total), block, 0, ds_stream()>>>(d, keys, probs, scales, norm, cols);
    return (int)cudaGetLastError();
}

extern "C" size_t ds4_attn_sparse_group_bytes(int cols, int total) {
    return FastWorkspace(cols, 0, total).layout.used;
}
// Host-only scratch layout probe for tests: byte offsets of the packed keys,
// scores, probs, tile scales and divisors.
extern "C" void ds4_attn_sparse_group_layout(int cols, int total, size_t *offsets) {
    const FastWorkspace w(cols, 0, total);
    offsets[0] = w.ko; offsets[1] = w.so; offsets[2] = w.po; offsets[3] = w.mo; offsets[4] = w.no;
}
// Grouped decode attention over the step's sessions (see FastTok); `cols` is
// the common padded column count (the maximum over the tokens).
extern "C" int ds4_attn_sparse_fast_group(int dev, void *scratch, const void *tok, int total, int cols) {
    return fast_group_launch(dev, scratch, tok, total, cols, heads, fast_version_for(total));
}

// Tensor-parallel decode: the same grouped launch over `nheads` heads (each
// descriptor's q/out/sink already point at this device's half).
extern "C" int ds4_attn_sparse_fast_group_heads(int dev, void *scratch, const void *tok, int total, int cols,
                                                int nheads) {
    if (nheads <= 0 || nheads > heads || nheads % 16) return (int)cudaErrorInvalidValue;
    return fast_group_launch(dev, scratch, tok, total, cols, nheads, fast_version_for(total));
}

// Test entry: the grouped launch with an explicit kernel version (1, 2 or 3),
// independent of WW_FAST_ATTN_V2 / _V3, so one process can compare them.
extern "C" int ds4_attn_sparse_fast_group_version(int dev, void *scratch, const void *tok, int total, int cols,
                                                  int nheads, int version) {
    if (nheads <= 0 || nheads > heads || nheads % 16 || version < 1 || version > 3)
        return (int)cudaErrorInvalidValue;
    return fast_group_launch(dev, scratch, tok, total, cols, nheads, version);
}

// Tree verification: `n_tent` tentative node rows in `current` (by node
// index), `depth[t]` and ancestor bitmasks `anc[t]` (bit j = node j visible,
// including the node itself). The window has `span - n_tent` committed columns.
extern "C" int ds4_attn_sparse_fast_tree(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int span, int n_tent, const int *depth, const unsigned *anc,
        const void *cache, const int *ids, int width, const float *sinks, int batch, float *out) {
    if (n_tent <= 0 || n_tent > 32 || span < n_tent || batch != n_tent) return (int)cudaErrorInvalidValue;
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo), *norm = at<float>(buf,work.no);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys_tree<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,span,n_tent,depth,anc,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax_tree<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,span,n_tent,depth,anc,cols,sinks,probs,scales,norm);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,norm,cols,out);
    return (int)cudaGetLastError();
}

// Partial pass over a key subset (context-parallel attention): the same
// pipeline, but it exports per (row, head) the maximum and divisor and leaves
// the output unnormalized (fp32). A pass that must not see the sink passes
// sinks of -inf. `ds4_attn_merge` combines two passes.
extern "C" int ds4_attn_sparse_fast_partial(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int tile, int span, int decode, const void *cache,
        const int *ids, int width, const float *sinks, int batch, float *maxes, float *divisors, float *out) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FastWorkspace work(span,width,batch);
    int cols=work.cols, tiles=work.tiles;
    TRY(buf->grow(work.layout.used));
    auto *keys = at<__nv_bfloat16>(buf,work.ko), *probs = at<__nv_bfloat16>(buf,work.po);
    auto *scores = at<float>(buf,work.so), *scales = at<float>(buf,work.mo);
    const auto *kv = width ? static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr) : nullptr;
    fast_keys<<<dim3(cols,batch), block, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),kv,ids,width,pos,tile,span,decode,keys);
    TRY(cudaGetLastError());
    fast_qk<<<dim3(tiles,heads/16,batch), block, 0, ds_stream()>>>(queries,keys,cols,scores);
    TRY(cudaGetLastError());
    fast_softmax<<<dim3(heads,batch), block, 0, ds_stream()>>>(scores,ids,width,pos,tile,span,decode,cols,sinks,probs,scales,divisors,maxes);
    TRY(cudaGetLastError());
    fast_pv<<<dim3(dim/64,heads/16,batch), block, 0, ds_stream()>>>(keys,probs,scales,nullptr,cols,out);
    return (int)cudaGetLastError();
}

extern "C" int ds4_attn_merge(int dev, const float *m0, const float *l0, const float *o0,
        const float *m1, const float *l1, const float *o1, int entries, float *out) {
    TRY(cudaSetDevice(dev));
    const size_t n = size_t(entries) * dim;
    fast_merge<<<unsigned((n + 255) / 256), 256, 0, ds_stream()>>>(m0, l0, o0, m1, l1, o1, entries, out);
    return (int)cudaGetLastError();
}

#ifdef DS4_FLASHINFER_PREFILL
extern "C" cudaError_t ds4_flash_launch(const __nv_bfloat16 *, const uint8_t *,
        const int *, const int *, const uint8_t *, const int *, const int *, int, int,
        const float *, __nv_bfloat16 *, float *, int);
extern "C" size_t ds4_flash_lse_floats(int rows, int heads);

// The launch's LSE writes for a tile of `rows` must stay inside the LSE
// slice; the window-index slice follows it and is read by the same launch.
static bool flash_lse_fits(const FlashWorkspace &w, int rows, int nheads) {
    return rows <= w.queries && w.lse + ds4_flash_lse_floats(rows, nheads) * sizeof(float) <= w.swa_ids;
}
// Host-only layout probe for tests: slice offsets in bytes and the largest
// LSE write end over every query tile of the call.
extern "C" void ds4_attn_flash_lse_layout(int pos, int batch, int compressed_rows, int width, int nheads,
        size_t *lse, size_t *swa_ids, size_t *lse_end) {
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    *lse = w.lse;
    *swa_ids = w.swa_ids;
    *lse_end = w.lse;
    for (int t = 0; t < batch; t += flash_tile)
        *lse_end = std::max(*lse_end, w.lse + ds4_flash_lse_floats(std::min(flash_tile, batch-t), nheads) * sizeof(float));
}

extern "C" size_t ds4_attn_flash_bytes(int pos, int batch, int compressed_rows, int width) {
    return FlashWorkspace(pos,batch,compressed_rows,width).layout.used;
}
// Head-parallel prefill builds the window and compressed pages once, mirrors
// them to the peer GPU, and runs each half of the query heads where its
// queries were projected. Page offsets precede every head-sized slice, so a
// 32-head workspace shares the page layout of the 64-head one.
extern "C" size_t ds4_attn_flash_bytes_heads(int pos, int batch, int compressed_rows, int width, int nheads) {
    return FlashWorkspace(pos,batch,compressed_rows,width,nheads).layout.used;
}
extern "C" int ds4_attn_flash_pages(int dev, void *scratch, const uint16_t *prior, const uint16_t *current,
        int pos, int batch, const void *cache, int compressed_rows, int width, int nheads) {
    TRY(cudaSetDevice(dev));
    auto *buf = static_cast<Buffer *>(scratch);
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    TRY(buf->grow(w.layout.used));
    auto swa = at<uint8_t>(buf,w.swa), compressed = at<uint8_t>(buf,w.compressed);
    flash_window_pages<<<w.history + batch + 1, 256, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(prior),
        reinterpret_cast<const __nv_bfloat16 *>(current),pos,w.history,swa);
    TRY(cudaGetLastError());
    if (width) {
        auto records = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
        flash_compressed_pages<<<compressed_rows+1, 128, 0, ds_stream()>>>(records,compressed);
        TRY(cudaGetLastError());
    }
    return 0;
}
extern "C" int ds4_attn_flash_heads_rot(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads,
        const float *freqs, bool q_b16, bool o_b16, uint8_t *store);
extern "C" int ds4_attn_flash_heads(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads) {
    return ds4_attn_flash_heads_rot(dev, scratch, queries, pos, batch, compressed_rows, picks, width, sink,
                                    out, nheads, nullptr, false, false, nullptr);
}
// `freqs` non-null: queries arrive unrotated and outputs leave rotated and
// quantized (the transform_heads passes are fused into the casts).
extern "C" int ds4_attn_flash_heads_rot(int dev, void *scratch, const float *queries, int pos, int batch,
        int compressed_rows, const int *picks, int width, const float *sink, float *out, int nheads,
        const float *freqs, bool q_b16, bool o_b16, uint8_t *store) {
    TRY(cudaSetDevice(dev));
    if ((q_b16 || o_b16) && !freqs) return (int)cudaErrorInvalidValue;
    auto *buf = static_cast<Buffer *>(scratch);
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    TRY(buf->grow(w.layout.used));
    auto swa = at<uint8_t>(buf,w.swa), compressed = at<uint8_t>(buf,w.compressed);
    if (store) compressed = store;
    auto q = at<__nv_bfloat16>(buf,w.q), result = at<__nv_bfloat16>(buf,w.result);
    auto si = at<int>(buf,w.swa_ids), ei = at<int>(buf,w.extra_ids);
    auto sl = at<int>(buf,w.swa_len), el = at<int>(buf,w.extra_len);
    for (int t = 0; t < batch; t += flash_tile) {
        int rows = std::min(flash_tile, batch-t), count = rows * nheads * dim;
        size_t off = size_t(t) * nheads * dim;
        const auto *f2 = reinterpret_cast<const float2 *>(freqs) + size_t(t) * 32;
        if (freqs && q_b16)
            rot_cast_q<<<rows * nheads, 128, 0, ds_stream()>>>(reinterpret_cast<const __nv_bfloat16 *>(queries) + off, f2, nheads, q);
        else if (freqs) rot_cast_q<<<rows * nheads, 128, 0, ds_stream()>>>(queries+off, f2, nheads, q);
        else flash_cast<<<(count+255)/256, 256, 0, ds_stream()>>>(queries+off,q,count);
        TRY(cudaGetLastError());
        flash_indices<<<rows, 32, 0, ds_stream()>>>(w.history,t,width,w.extra_width,compressed_rows,picks,si,ei,sl,el);
        TRY(cudaGetLastError());
        if (!flash_lse_fits(w, rows, nheads)) {
            std::fprintf(stderr, "FlashInfer LSE writes for %d rows x %d heads overlap the window indices\n", rows, nheads);
            return (int)cudaErrorInvalidValue;
        }
        TRY(ds4_flash_launch(q,swa,si,sl,compressed,ei,el,w.extra_width,rows,sink,result,at<float>(buf,w.lse),nheads));
        if (freqs && o_b16)
            cast_rot_out<<<rows * nheads, 128, 0, ds_stream()>>>(result, f2, nheads, reinterpret_cast<__nv_bfloat16 *>(out) + off);
        else if (freqs) cast_rot_out<<<rows * nheads, 128, 0, ds_stream()>>>(result, f2, nheads, out+off);
        else flash_cast<<<(count+255)/256, 256, 0, ds_stream()>>>(result,out+off,count);
        TRY(cudaGetLastError());
    }
    return 0;
}
extern "C" size_t ds4_attn_flash_page_bytes(int rows) {
    return size_t((rows + 1 + 63) / 64) * flash_page * flash_record;
}
extern "C" int ds4_attn_flash_mirror(int dst_dev, void *dst_scratch, int src_dev, const void *src_scratch,
        int pos, int batch, int compressed_rows, int width, int nheads, cudaEvent_t peer_done,
        int *dst_picks, const int *src_picks, uint8_t *store, int mirrored) {
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    if (!width) store = nullptr;
    TRY(cudaSetDevice(dst_dev));
    auto *dst = static_cast<Buffer *>(dst_scratch);
    TRY(dst->grow(w.layout.used));
    // Picks and new page stores come from the peer's shared scratch pool.
    // Their previous use can be later than the last attention launch.
    if (!dst->flash_dst_ready)
        TRY(cudaEventCreateWithFlags(&dst->flash_dst_ready, cudaEventDisableTiming));
    TRY(cudaEventRecord(dst->flash_dst_ready, ds_stream()));
    TRY(cudaSetDevice(src_dev));
    TRY(cudaStreamWaitEvent(ds_stream(), dst->flash_dst_ready, 0));
    if (peer_done) TRY(cudaStreamWaitEvent(ds_stream(), peer_done, 0));
    auto *src = static_cast<Buffer *>(const_cast<void *>(src_scratch));
    if (store) {
        // Window pages as before; compressed pages from the first page with a
        // row the store does not hold yet (finalized rows never change).
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), dst_dev, at<uint8_t>(src,w.swa), src_dev, w.compressed - w.swa, ds_stream()));
        const size_t page_bytes = size_t(flash_page) * flash_record;
        const size_t from = size_t(std::min(mirrored, compressed_rows) + 1) / flash_page * page_bytes;
        const size_t end = ds4_attn_flash_page_bytes(compressed_rows);
        if (end > from)
            TRY(cudaMemcpyPeerAsync(store + from, dst_dev, at<uint8_t>(src,w.compressed) + from, src_dev, end - from, ds_stream()));
    } else {
        size_t pages = w.q - w.swa; // swa and compressed pages are the leading slices
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), dst_dev, at<uint8_t>(src,w.swa), src_dev, pages, ds_stream()));
    }
    if (width && dst_picks && src_picks)
        TRY(cudaMemcpyPeerAsync(dst_picks, dst_dev, src_picks, src_dev, size_t(batch) * width * sizeof(int), ds_stream()));
    return 0;
}
// A partial mirror or heads launch can leave writes on the owner and reads
// on the peer even when recording the completion event failed.
extern "C" void ds4_attn_drain_pair(int owner, int peer) {
    for (int dev : {owner, peer}) {
        auto rc = cudaSetDevice(dev);
        if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
        if (rc != cudaSuccess) {
            std::fprintf(stderr, "Unable to retire attention on device %d (status=%d)\n", dev, int(rc));
            ds_release_trace_exit(__FILE__, __LINE__);
        }
    }
    if (cudaSetDevice(owner) != cudaSuccess) ds_release_trace_exit(__FILE__, __LINE__);
}
extern "C" int ds4_attn_flash_peer_rot(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads, const float *freqs, bool q_b16, bool o_b16, uint8_t *store, int mirrored);
extern "C" int ds4_attn_flash_peer(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads) {
    int status = ds4_attn_flash_peer_rot(dev, scratch, peer, peer_scratch, pos, batch, compressed_rows, picks,
                                   peer_picks, width, queries, sink, out, nheads, nullptr, false, false, nullptr, 0);
    if (status) ds4_attn_drain_pair(dev, peer);
    return status;
}
extern "C" int ds4_attn_flash_peer_rot(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads, const float *freqs, bool q_b16, bool o_b16, uint8_t *store, int mirrored) {
    auto &copied = static_cast<Buffer *>(scratch)->flash_copied;
    if (dev < 0 || dev >= 16 || peer < 0 || peer >= 16) return int(cudaErrorInvalidDevice);
    TRY(cudaSetDevice(dev));
    if (!copied) TRY(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    if (int e = ds4_attn_flash_mirror(peer, peer_scratch, dev, scratch, pos, batch, compressed_rows, width,
                                      nheads, nullptr, peer_picks, picks, store, mirrored)) return e;
    TRY(cudaSetDevice(dev));
    TRY(cudaEventRecord(copied, ds_stream()));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(ds_stream(), copied, 0));
    if (int e = ds4_attn_flash_heads_rot(peer, peer_scratch, queries, pos, batch, compressed_rows,
                                         width ? peer_picks : nullptr, width, sink, out, nheads, freqs, q_b16, o_b16, store)) return e;
    TRY(cudaSetDevice(dev));
    return 0;
}
extern "C" int ds4_attn_flash(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int batch, const void *cache, int compressed_rows,
        const int *picks, int width, const float *sink, float *out) {
    if (int e = ds4_attn_flash_pages(dev,scratch,prior,current,pos,batch,cache,compressed_rows,width,heads)) return e;
    return ds4_attn_flash_heads(dev,scratch,queries,pos,batch,compressed_rows,picks,width,sink,out,heads);
}
extern "C" int ds4_attn_flash_rot(int dev, void *scratch, const float *queries, const uint16_t *prior,
        const uint16_t *current, int pos, int batch, const void *cache, int compressed_rows,
        const int *picks, int width, const float *sink, float *out, const float *freqs) {
    if (int e = ds4_attn_flash_pages(dev,scratch,prior,current,pos,batch,cache,compressed_rows,width,heads)) return e;
    return ds4_attn_flash_heads_rot(dev,scratch,queries,pos,batch,compressed_rows,picks,width,sink,out,heads,freqs,false,false,nullptr);
}
// `WW_PREFILL_COPY_HIDE=1` (docs/notes/prefill-copy-hiding-2026-12-08.md): the
// head-parallel mirror of `ds4_attn_flash_peer_rot` (window / compressed pages
// and the index picks, owner -> peer) on a registered non-blocking copy stream
// of the owner instead of the owner's legacy stream, where it ran between the
// owner's page build and its own heads (r78: 7.3 MB + 25.2 MB per layer, both
// GPUs idle). Ordering:
//   copy stream waits flash_src_ready (owner legacy: pages, picks) and
//     flash_dst_ready (peer legacy: earlier readers of the destinations);
//   the copies `ds4_attn_flash_mirror` makes, except the picks when
//     `copy_picks` is 0 (the caller's persistent peer picks already hold the
//     same bytes: same picks buffer, no index selection since its copy);
//   flash_copied on the copy stream; the peer legacy stream waits it before
//     its heads (same consumers as before).
// The owner's legacy stream no longer waits for the peer or the copies: its
// heads read the same pages and picks concurrently (reads only; the copy
// reads the page slices, the heads also write their q / result / lse slices,
// which the copy does not touch). The caller joins with
// `ds4_attn_flash_peer_join` after queueing the local heads, so every later
// owner writer of the sources (the next layer's pages, the next selection)
// is ordered after the copy. A peer scratch growth first drains the copy
// streams that may still write the old peer buffer.
// Indexed [ds_lane_slot()][dev] (`WW_PROMPT_LANES=2`: one mirror stream per lane).
static cudaStream_t mirror_streams[2][16];
extern "C" void ds_copy_hide_add(int index, unsigned long long n);
extern "C" int ds_copy_hide_fault();
// The hidden mirror alone (also the mock harness's entry point): everything
// up to the peer legacy stream's wait for `flash_copied`.
extern "C" int ds4_attn_flash_mirror_hidden(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width, int nheads,
        uint8_t *store, int mirrored, int copy_picks) {
    if (dev < 0 || dev >= 16 || peer < 0 || peer >= 16 || dev == peer) return int(cudaErrorInvalidDevice);
    auto *own = static_cast<Buffer *>(scratch);
    auto *dst = static_cast<Buffer *>(peer_scratch);
    FlashWorkspace w(pos,batch,compressed_rows,width,nheads);
    if (!width) store = nullptr;
    TRY(cudaSetDevice(dev));
    if (!mirror_streams[ds_lane_slot()][dev]) TRY(ds_create_stream(&mirror_streams[ds_lane_slot()][dev], cudaStreamNonBlocking));
    cudaStream_t s = mirror_streams[ds_lane_slot()][dev];
    if (!own->flash_copied) TRY(cudaEventCreateWithFlags(&own->flash_copied, cudaEventDisableTiming));
    if (!own->flash_src_ready) TRY(cudaEventCreateWithFlags(&own->flash_src_ready, cudaEventDisableTiming));
    TRY(cudaEventRecord(own->flash_src_ready, ds_stream()));
    TRY(cudaStreamWaitEvent(s, own->flash_src_ready, 0));
    TRY(cudaSetDevice(peer));
    if (w.layout.used > dst->capacity) {
        // The old peer buffer may still be the target of a queued mirror.
        for (int l = 0; l < 2; ++l)
            for (int d = 0; d < 16; ++d) {
                if (!mirror_streams[l][d]) continue;
                TRY(cudaSetDevice(d));
                TRY(cudaStreamSynchronize(mirror_streams[l][d]));
            }
        TRY(cudaSetDevice(peer));
    }
    TRY(dst->grow(w.layout.used));
    if (!dst->flash_dst_ready) TRY(cudaEventCreateWithFlags(&dst->flash_dst_ready, cudaEventDisableTiming));
    TRY(cudaEventRecord(dst->flash_dst_ready, ds_stream()));
    TRY(cudaSetDevice(dev));
    TRY(cudaStreamWaitEvent(s, dst->flash_dst_ready, 0));
    if (store) {
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), peer, at<uint8_t>(own,w.swa), dev, w.compressed - w.swa, s));
        const size_t page_bytes = size_t(flash_page) * flash_record;
        const size_t from = size_t(std::min(mirrored, compressed_rows) + 1) / flash_page * page_bytes;
        const size_t end = ds4_attn_flash_page_bytes(compressed_rows);
        if (end > from)
            TRY(cudaMemcpyPeerAsync(store + from, peer, at<uint8_t>(own,w.compressed) + from, dev, end - from, s));
    } else {
        size_t pages = w.q - w.swa;
        TRY(cudaMemcpyPeerAsync(at<uint8_t>(dst,w.swa), peer, at<uint8_t>(own,w.swa), dev, pages, s));
    }
    const bool send_picks = width && peer_picks && picks;
    if (ds_copy_hide_fault() == 3) {
        // Negative control (mock harness only): the peer is released before
        // the picks copy.
        TRY(cudaEventRecord(own->flash_copied, s));
        TRY(cudaSetDevice(peer));
        TRY(cudaStreamWaitEvent(ds_stream(), own->flash_copied, 0));
        TRY(cudaSetDevice(dev));
        if (send_picks && copy_picks)
            TRY(cudaMemcpyPeerAsync(peer_picks, peer, picks, dev, size_t(batch) * width * sizeof(int), s));
        return 0;
    }
    if (send_picks && copy_picks)
        TRY(cudaMemcpyPeerAsync(peer_picks, peer, picks, dev, size_t(batch) * width * sizeof(int), s));
    TRY(cudaEventRecord(own->flash_copied, s));
    TRY(cudaSetDevice(peer));
    TRY(cudaStreamWaitEvent(ds_stream(), own->flash_copied, 0));
    TRY(cudaSetDevice(dev));
    ds_copy_hide_add(2, 1);
    if (send_picks) ds_copy_hide_add(copy_picks ? 3 : 4, 1);
    return 0;
}
extern "C" int ds4_attn_flash_peer_rot_hidden(int dev, void *scratch, int peer, void *peer_scratch,
        int pos, int batch, int compressed_rows, const int *picks, int *peer_picks, int width,
        const float *queries, const float *sink, float *out, int nheads, const float *freqs, bool q_b16, bool o_b16,
        uint8_t *store, int mirrored, int copy_picks) {
    if (int e = ds4_attn_flash_mirror_hidden(dev, scratch, peer, peer_scratch, pos, batch, compressed_rows, picks,
                                             peer_picks, width, nheads, store, mirrored, copy_picks)) return e;
    if (!width) store = nullptr;
    if (int e = ds4_attn_flash_heads_rot(peer, peer_scratch, queries, pos, batch, compressed_rows,
                                         width ? peer_picks : nullptr, width, sink, out, nheads, freqs, q_b16, o_b16, store)) return e;
    TRY(cudaSetDevice(dev));
    return 0;
}
// The owner's legacy stream waits for the last hidden mirror of `scratch`
// (queued after the owner's own heads, so the heads overlap the copy).
extern "C" int ds4_attn_flash_peer_join(int dev, void *scratch) {
    auto *own = static_cast<Buffer *>(scratch);
    if (!own || !own->flash_copied) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(dev));
    TRY(cudaStreamWaitEvent(ds_stream(), own->flash_copied, 0));
    return 0;
}
#endif
extern "C" size_t ds4_attn_fp8_query_bytes(int rows) {
    Layout l;
    l.slice<IndexFp8Query>(rows);
    return l.used;
}

extern "C" int ds4_attn_scores(int dev, void *scratch, const void *cache, const float *queries,
        const float *weights, const int *ids, int width, int batch, float *out, int score_mode) {
    TRY(cudaSetDevice(dev));
    auto *b = static_cast<Buffer *>(scratch);
    Layout l;
    const size_t ns = size_t(batch) * width;
    auto io=l.slice<int>(ids ? ns : 0), so=l.slice<float>(ns);
    auto qo=l.slice<IndexFp8Query>(index_mode_fp8(score_mode) ? batch : 0);
    TRY(b->grow(l.used));
    if (ids) TRY(cudaMemcpy(at<int>(b,io),ids,ns*4,cudaMemcpyHostToDevice));
    auto *keys = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
    TRY(launch_index_scores(score_mode,keys,queries,weights,ids ? at<int>(b,io) : nullptr,
                        width,batch,at<float>(b,so),index_mode_fp8(score_mode) ? at<IndexFp8Query>(b,qo) : nullptr, ids == nullptr));
    TRY(cudaMemcpy(out,at<float>(b,so),ns*4,cudaMemcpyDeviceToHost));
    return 0;
}

// Test fixture: score `rows` dense rows on the device with the causal ids that
// select_index_data builds (`pos < 0`: no ids, every key visible).
extern "C" int ds4_attn_index_score_rows(int dev, const void *cache, const float *queries,
        const float *weights, int *ids, int width, int pos, int ratio, int rows, float *scores, int score_mode) {
    TRY(cudaSetDevice(dev));
    if (pos >= 0) {
        index_ids<<<dim3((width+block-1)/block,rows), block, 0, ds_stream()>>>(nullptr,ids,width,pos,ratio);
        TRY(cudaGetLastError());
    }
    auto *keys = static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
    TRY(launch_index_scores(score_mode,keys,queries,weights,pos >= 0 ? ids : nullptr,width,rows,scores,nullptr,true));
    return 0;
}

// The Rust caller reserves the full next allocation before growth. Both copies
// coexist until the preserved prefix has moved to the larger allocation.
extern "C" size_t ds4_attn_capacity(void *handle) {
    return static_cast<const Buffer *>(handle)->capacity;
}
extern "C" size_t ds4_attn_growth(void *handle, size_t request) {
    auto capacity=static_cast<const Buffer *>(handle)->capacity;
    return request <= capacity ? 0 : std::max(request,capacity+capacity/2);
}

extern "C" int ds4_attn_index_bytes(int width, int rows, size_t *bytes) {
    // Fixtures can execute any scorer or request candidate blocks. Reserve the
    // maximum without requiring each fixture to know the dispatch policy.
    IndexWorkspace full, sampled;
    TRY(full.plan(width,rows,0,true));
    TRY(sampled.plan(width,rows,3,true));
    *bytes=std::max(full.bytes,sampled.bytes);
    return 0;
}

// `WW_PROMPT_INDEX_V2` (internal score modes 8 and 9): dense causal prompt
// tiles, `attention_prompt_index.cuh` (included below).
static inline bool prompt_v2_mode(int score_mode) { return score_mode == 8 || score_mode == 9; }
static int prompt_index_v2_bytes(int width, int rows, size_t *bytes);
static int prompt_index_v2(int dev, uint8_t *work, const uint8_t *keys, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode);

extern "C" int ds4_attn_scan_bytes(int width,int rows,int score_mode,int out_blocks,size_t *bytes) {
    if (prompt_v2_mode(score_mode))
        return out_blocks ? int(cudaErrorInvalidValue) : prompt_index_v2_bytes(width,rows,bytes);
    IndexWorkspace plan;
    TRY(plan.plan(width,rows,score_mode,out_blocks!=0));
    *bytes=plan.bytes;
    return 0;
}

extern "C" int ds4_attn_index_ids(int dev, int *out, int width, int pos, int ratio, int rows) {
    TRY(cudaSetDevice(dev));
    index_ids<<<dim3((width+block-1)/block,rows), block, 0, ds_stream()>>>(nullptr,out,width,pos,ratio);
    return cudaGetLastError();
}

// Exact top-`keep` of `rows` rank rows of `stride` keys into `sorted`. The
// segmented sort needs `offsets` (rows + 1) and `temp`; the tiled selection
// borrows `winners` (the consumed id rows) for its tile winners.
static cudaError_t select_rank_rows(unsigned long long *rank, unsigned long long *sorted,
        unsigned long long *winners, int *offsets, uint8_t *temp, size_t temp_bytes,
        int stride, int rows, int keep) {
    if (use_tiled_selection(stride,rows,keep)) {
        // rank_positions has consumed ids; its storage now holds tile winners.
        return tiled_selection(rank,sorted,winners,stride,rows,keep);
    }
    if (!wide_index_sort(stride,rows)) {
        index_bounds<<<(rows+block)/block, block, 0, ds_stream()>>>(offsets,stride,rows);
        auto e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
    }
    size_t available=temp_bytes;
    return sort_index_rows(temp,available,rank,sorted,stride,rows,offsets,keep);
}

// Layer 20's candidate blocks: the best 2048 eight-position blocks of every
// scored row (each block ranked by its best visible score; the block holding
// the causal boundary always qualifies), in chronological order.
static cudaError_t select_index_blocks(const float *scores, unsigned long long *rank,
        unsigned long long *sorted, unsigned long long *winners, int *offsets, uint8_t *temp,
        size_t temp_bytes, int width, int pos, int ratio, int rows, int *out_blocks) {
    int count=(width+index_block-1)/index_block;
    rank_blocks<<<dim3((count+block-1)/block,rows), block, 0, ds_stream()>>>(scores,rank,width,pos,ratio);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    e=select_rank_rows(rank,sorted,winners,offsets,temp,temp_bytes,count,rows,candidate_limit);
    if (e!=cudaSuccess) return e;
    chronological_ids<candidate_limit><<<rows, block, 0, ds_stream()>>>(sorted,count,out_blocks);
    return cudaGetLastError();
}

// The selection half of `select_index_data`: ids and scores are in place at
// the plan's offsets.
static int select_scored(uint8_t *work, const IndexWorkspace &s, int width, int pos, int ratio,
        int rows, int *picks, int *out_blocks, int score_mode) {
    auto *ids=reinterpret_cast<int *>(work+s.ids);
    auto *scores=reinterpret_cast<float *>(work+s.scores);
    auto *rank=reinterpret_cast<unsigned long long *>(work+s.ranks);
    auto *sorted=reinterpret_cast<unsigned long long *>(work+s.sorted);
    auto *offsets=reinterpret_cast<int *>(work+s.offsets);
    auto *winners=reinterpret_cast<unsigned long long *>(ids);
    dim3 grid((width+block-1)/block,rows);
    if (prompt_sampled_topk(score_mode,width,rows)) {
        // Only rescue rows need to write the full 64-bit rank matrix. After
        // materialization the original IDs can serve as temporary storage.
        TRY(sampled_selection(PositionRanks{scores,ids},rank,sorted,
                              reinterpret_cast<unsigned long long *>(ids),width,rows,
                              reinterpret_cast<unsigned long long *>(work+s.temp),offsets));
    } else {
        rank_positions<<<grid, block, 0, ds_stream()>>>(scores,ids,rank,width);
        TRY(cudaGetLastError());
        TRY(select_rank_rows(rank,sorted,winners,offsets,work+s.temp,s.temp_bytes,width,rows,top));
    }
    chronological_ids<top><<<rows, block, 0, ds_stream()>>>(sorted,width,picks);
    TRY(cudaGetLastError());
    if(out_blocks)
        TRY(select_index_blocks(scores,rank,sorted,winners,offsets,work+s.temp,s.temp_bytes,
                                width,pos,ratio,rows,out_blocks));
    return 0;
}

static int select_index_data(int dev, uint8_t *work, const uint8_t *packed, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode) {
    if (prompt_v2_mode(score_mode))
        return prompt_index_v2(dev,work,packed,queries,weights,candidates,width,pos,ratio,rows,picks,out_blocks,score_mode);
    TRY(cudaSetDevice(dev));
    IndexWorkspace s;
    TRY(s.plan(width,rows,score_mode,out_blocks!=nullptr));
    auto *ids=reinterpret_cast<int *>(work+s.ids);
    auto *scores=reinterpret_cast<float *>(work+s.scores);
    auto *rank=reinterpret_cast<unsigned long long *>(work+s.ranks);
    dim3 grid((width+block-1)/block,rows);
    index_ids<<<grid, block, 0, ds_stream()>>>(candidates,ids,width,pos,ratio);
    TRY(cudaGetLastError());
    // The adjacent rank/sorted buffers are idle until scoring has completed.
    // Tiny fixtures without enough storage use the BF16 path.
    auto *q8 = size_t(width)*2*sizeof(*rank) >= sizeof(IndexFp8Query)
        ? reinterpret_cast<IndexFp8Query *>(rank) : nullptr;
    TRY(launch_index_scores(score_mode,packed,queries,weights,ids,width,rows,scores,q8,candidates == nullptr));
    return select_scored(work,s,width,pos,ratio,rows,picks,out_blocks,score_mode);
}

extern "C" int ds4_attn_pool_pairs(int dev, const float *kv, const float *gates,
                                   const float *carry, int pairs, float *out) {
    TRY(cudaSetDevice(dev));
    pool_pair_rows<<<pairs, 256, 0, ds_stream()>>>(kv,gates,carry,out);
    return cudaGetLastError();
}
extern "C" int ds4_attn_pool_pairs_split(int dev, const float *kv, const float *gates,
                                         const float *carry_kv, const float *carry_gate, int pairs, float *out) {
    TRY(cudaSetDevice(dev));
    pool_pair_rows<<<pairs, 256, 0, ds_stream()>>>(kv,gates,carry_kv,out,carry_gate);
    return cudaGetLastError();
}
extern "C" int ds4_attn_index_select(int dev, uint8_t *work, const void *cache, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode) {
    auto *packed=static_cast<const uint8_t *>(static_cast<const Buffer *>(cache)->ptr);
    return select_index_data(dev,work,packed,queries,weights,candidates,width,pos,ratio,rows,picks,out_blocks,score_mode);
}

#include "attention_index_batch.cuh"
#include "attention_prompt_index.cuh"

#ifndef DS4_SELECTION_FIXTURE
#include "attention_peer_index.cuh"
#include "attention_cp_index.cuh"
#endif

extern "C" int ds4_attn_normalize_raw(int dev, float *x, const float *g, int n) {
    TRY(cudaSetDevice(dev));
    normalize_rows<false><<<n, block, dim*sizeof(float), ds_stream()>>>(x,g,dim,nullptr);
    return cudaGetLastError();
}
extern "C" int ds4_attn_prepare_buffer(int dev, void *cache, size_t capacity, size_t preserve, int *malloc_oom) {
    *malloc_oom = 0;
    TRY(cudaSetDevice(dev));
    return static_cast<Buffer *>(cache)->grow(capacity, preserve, true, malloc_oom);
}
extern "C" int ds4_attn_prepare_tail(int dev,void *cache,size_t old,size_t bytes) {
    TRY(cudaSetDevice(dev));
    return static_cast<Buffer *>(cache)->grow(old+bytes,old,true);
}
extern "C" int ds4_attn_pack_compressed(int dev,const float *values,const float *keys,
        uint8_t *value_bytes,uint8_t *key_bytes,int n) {
    TRY(cudaSetDevice(dev));
    pack_compressor<<<n, block, 0, ds_stream()>>>(values,keys,value_bytes,key_bytes);
    return cudaGetLastError();
}

extern "C" int ds4_attn_zero(int dev,float *dst,size_t len) {
    TRY(cudaSetDevice(dev));
    return cudaMemsetAsync(dst, 0, len*sizeof(float), ds_stream());
}

// Tensor-parallel decode helpers. Copies run on the source device's stream
// (after the writes that produced the data); `fork` makes the destination
// stream wait for everything queued on the source so far.
extern "C" int ds4_peer_copy(int src_dev, void *dst, int dst_dev, const void *src, size_t bytes) {
    if (!bytes) return 0;
    TRY(cudaSetDevice(src_dev));
    return (int)cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, ds_stream());
}
extern "C" int ds4_peer_fork(int src_dev, int dst_dev) {
    cudaEvent_t e;
    TRY(cudaSetDevice(src_dev));
    TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    TRY(cudaEventRecord(e, ds_stream()));
    TRY(cudaSetDevice(dst_dev));
    TRY(cudaStreamWaitEvent(ds_stream(), e, 0));
    TRY(cudaEventDestroy(e));
    return 0;
}
