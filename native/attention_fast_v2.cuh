// WW_FAST_ATTN_V2 (stage A of the attention-core plan): data-movement rewrite
// of the grouped decode attention core (`fast_keys_g`, `fast_qk_g`, `fast_pv_g`
// in attention_fast.cuh). Every output element sees the identical sequence of
// value-touching operations as the v1 kernel:
//   - keys: the same per-element conversion (`fp8 * 2^e` then BF16 RN; rope
//     BF16 -> FP32 -> BF16 RN; window rows copied bit for bit; zeros);
//   - qk: the same BF16 RN conversion of the same FP32 q elements, the same key
//     bits, the same mma.sync per (head lane, key) in the same d order
//     (0, 16, ..., 496) into one accumulator, the same `c * rsqrtf(dim)`;
//   - pv: the same BF16 probs and V bits into the same mma.sync per (head
//     lane, feature) in the same key order (j = 0, 16, 32, 48 per 64-key tile,
//     c reset per tile), the same per-tile `fmaf(c, scale, acc)` and the same
//     final `bf16(acc / divisor)`.
// Only where the operands come from changes: q is converted to BF16 once per
// CTA into shared memory, K and V/P tiles are staged with 16-byte cp.async and
// read with ldmatrix (V with .trans), and the key gather moves 8-16 bytes per
// lane instead of 1-2. `fast_softmax_g` is reused unchanged.
// Fragment layout of mma.m16n8k16 (row.col): lane = 4 * g + q holds A(row g /
// g + 8, k 2q..2q+1 / 2q+8..2q+9) and B(k 2q..2q+1 / 2q+8.., col g), which is
// exactly what ldmatrix.x4 returns for the matrices addressed below.

namespace fast2 {
// Keys gathered per warp in fast_keys_g2 (a CTA of 8 warps covers 32 keys).
constexpr int keys_per_warp = 4;
constexpr int keys_per_cta = (block / 32) * keys_per_warp;
// fast_qk_g2: 16 heads x 512 BF16 of q (16,384 B), plus per warp two stages of
// 8 keys x 64 dims (1,024 B each): 16,384 B. Total 32,768 B: three CTAs per SM
// fit the 100 KB sm_120 shared-memory budget (3 x (32 KB + 1 KB reserved)).
constexpr int qk_chunk = 64;
constexpr int qk_q_bytes = 16 * dim * 2;
constexpr int qk_k_bytes = (block / 32) * 2 * 8 * qk_chunk * 2;
constexpr int qk_smem = qk_q_bytes + qk_k_bytes;
// fast_pv_g2: two stages of (V: 32 keys x 64 features, 4,096 B; P: 16 heads x
// 32 keys padded to 40, 1,280 B) = 10,752 B: six CTAs per SM (the thread limit).
constexpr int pv_keys = 32;
constexpr int pv_p_chunks = pv_keys / 8 + 1;
constexpr int pv_v_bytes = pv_keys * 64 * 2;
constexpr int pv_p_bytes = 16 * pv_p_chunks * 16;
constexpr int pv_smem = 2 * (pv_v_bytes + pv_p_bytes);
static_assert(dim % qk_chunk == 0 && dim / qk_chunk >= 2, "qk pipeline needs two chunks");
static_assert(qk_smem <= 48 * 1024 && pv_smem <= 48 * 1024, "static shared memory limit");
static_assert(pv_keys * 8 == block, "one V cp.async per thread");
static_assert(dim == 32 * 16, "fast_keys_g2: 16 elements per lane");

__device__ __forceinline__ unsigned smem_addr(const void *p) {
    return unsigned(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp16(void *s, const void *g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr(s)), "l"(__cvta_generic_to_global(g)) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template<int N> __device__ __forceinline__ void wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(unsigned (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)) : "memory");
}
__device__ __forceinline__ void ldsm4t(unsigned (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr(p)) : "memory");
}
__device__ __forceinline__ bool aligned(const void *p, unsigned bytes) {
    return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}
// v1's compressed-row element (unpack_value + __float2bfloat16_rn), from the
// fp8 code and the row's exponent byte for this 64-column group.
__device__ __forceinline__ unsigned short nope_bits(unsigned code, unsigned exponent) {
    const float scale = __uint_as_float(exponent << 23);
    return __bfloat16_as_ushort(__float2bfloat16_rn(fp8_value(uint8_t(code)) * scale));
}
// v1's rope element: BF16 -> FP32 -> BF16 RN (kept, not a raw copy, so a NaN
// payload is canonicalised exactly as before).
__device__ __forceinline__ unsigned short rope_bits(unsigned short raw) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(raw))));
}
__device__ __forceinline__ unsigned lo16(unsigned w) { return w & 0xffffu; }
__device__ __forceinline__ unsigned hi16(unsigned w) { return w >> 16; }
}  // namespace fast2

// Key gather: one warp per key (4 keys per warp, loads for all four issued
// before any conversion), 16 consecutive elements per lane. Compressed rows
// (584 B, 8-byte aligned) are read as 8-byte vectors: lanes 0-27 take 16 fp8
// codes + their exponent byte, lanes 28-31 16 rope BF16. Window rows (1 KB)
// are copied as 16-byte vectors. Each lane stores 2 x 16 bytes. Misaligned
// sources (never produced by the engine) take v1's scalar loop.
__global__ void __launch_bounds__(block, 4) fast_keys_g2(const FastTok *__restrict__ tok,
                                                      __nv_bfloat16 *__restrict__ packed, int cols) {
    using namespace fast2;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, gt = blockIdx.y;
    const FastTok d = tok[gt];
    const int end = d.pos + d.tile + 1;
    const int nwindow = min(win, end), first = d.decode ? d.span - nwindow : 0;
    const int p0 = blockIdx.x * keys_per_cta + warp * keys_per_warp;
    // kind: 0 zero, 1 window (vector), 2 compressed (vector), 3 window scalar, 4 compressed scalar
    int kind[keys_per_warp];
    uint4 raw[keys_per_warp][2];
    unsigned exponent[keys_per_warp];
    // The picks of all four keys first (independent loads), so the row loads
    // wait for one round trip instead of four. `valid` is fast_valid's.
    int pick[keys_per_warp];
#pragma unroll
    for (int i = 0; i < keys_per_warp; ++i) {
        const int p = p0 + i;
        pick[i] = p >= d.span && p < d.span + d.width ? __ldg(d.picks + (p - d.span)) : -1;
    }
#pragma unroll
    for (int i = 0; i < keys_per_warp; ++i) {
        const int p = p0 + i;
        kind[i] = 0; exponent[i] = 0;
        raw[i][0] = raw[i][1] = make_uint4(0, 0, 0, 0);
        const bool valid = p < d.span ? p >= first && p < first + nwindow : pick[i] >= 0;
        if (valid && p < d.span) {
            const auto *v = window_row_tree(d.prior, d.current, d.pos, end - nwindow + p - first, d.pad);
            if (aligned(v, 16)) {
                kind[i] = 1;
                const auto *w = reinterpret_cast<const uint4 *>(v) + 2 * lane;
                raw[i][0] = __ldg(w); raw[i][1] = __ldg(w + 1);
            } else {
                kind[i] = 3;
            }
        } else if (valid) {
            const auto *v = d.cache + size_t(pick[i]) * 584;
            if (aligned(v, 8)) {
                kind[i] = 2;
                if (lane < 28) {
                    const auto *w = reinterpret_cast<const uint2 *>(v + 16 * lane);
                    const uint2 a = __ldg(w), b = __ldg(w + 1);
                    raw[i][0] = make_uint4(a.x, a.y, b.x, b.y);
                    exponent[i] = __ldg(v + 576 + lane / 4);
                } else {
                    const auto *w = reinterpret_cast<const uint2 *>(v + 448 + 32 * (lane - 28));
                    const uint2 a = __ldg(w), b = __ldg(w + 1), c = __ldg(w + 2), e = __ldg(w + 3);
                    raw[i][0] = make_uint4(a.x, a.y, b.x, b.y);
                    raw[i][1] = make_uint4(c.x, c.y, e.x, e.y);
                }
            } else {
                kind[i] = 4;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < keys_per_warp; ++i) {
        auto *out = packed + (size_t(gt) * cols + p0 + i) * dim;
        auto *o = reinterpret_cast<uint4 *>(out) + 2 * lane;
        if (kind[i] == 0) {
            const unsigned z = __bfloat16_as_ushort(__float2bfloat16_rn(0.f));
            o[0] = o[1] = make_uint4(z | z << 16, z | z << 16, z | z << 16, z | z << 16);
        } else if (kind[i] == 1) {
            o[0] = raw[i][0]; o[1] = raw[i][1];
        } else if (kind[i] == 2) {
            unsigned w[8];
            if (lane < 28) {
                const unsigned in[4] = {raw[i][0].x, raw[i][0].y, raw[i][0].z, raw[i][0].w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const unsigned word = in[k / 2], shift = (k % 2) * 16;
                    w[k] = unsigned(nope_bits((word >> shift) & 0xff, exponent[i])) |
                           (unsigned(nope_bits((word >> (shift + 8)) & 0xff, exponent[i])) << 16);
                }
            } else {
                const unsigned in[8] = {raw[i][0].x, raw[i][0].y, raw[i][0].z, raw[i][0].w,
                                        raw[i][1].x, raw[i][1].y, raw[i][1].z, raw[i][1].w};
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    w[k] = unsigned(rope_bits(lo16(in[k]))) | (unsigned(rope_bits(hi16(in[k]))) << 16);
            }
            o[0] = make_uint4(w[0], w[1], w[2], w[3]);
            o[1] = make_uint4(w[4], w[5], w[6], w[7]);
        } else if (kind[i] == 3) {  // v1's window copy, source recomputed
            const auto *v = window_row_tree(d.prior, d.current, d.pos, end - nwindow + p0 + i - first, d.pad);
            for (int e = lane; e < dim; e += 32) out[e] = v[e];
        } else {                    // v1's compressed unpack, source recomputed
            const auto *v = d.cache + size_t(d.picks[p0 + i - d.span]) * 584;
            for (int e = lane; e < dim; e += 32) out[e] = __float2bfloat16_rn(unpack_value(v, e));
        }
    }
}

// QK: grid (cols / 64, nheads / 16, rows) as v1; warp w owns keys p..p+7 of the
// CTA's 64-key tile. q (16 heads) is converted to BF16 once into shared memory
// (16-byte FP32 loads, row h's 16-byte chunk c stored at c ^ (h & 7)); each
// warp streams its 8 keys through a private two-stage buffer (8 x 64 dims per
// stage, cp.async, chunk c of key r at c ^ r). A and B fragments come from
// ldmatrix.x4; the MMA sequence is v1's.
__global__ void __launch_bounds__(block) fast_qk_g2(const FastTok *__restrict__ tok,
                                                    const __nv_bfloat16 *__restrict__ keys, int cols,
                                                    float *__restrict__ scores) {
    using namespace fast2;
    constexpr int qrow = dim / 8;          // 16-byte chunks per q row
    constexpr int chunks = dim / qk_chunk; // 8
    __shared__ __align__(128) uint4 qs[16 * qrow];
    __shared__ __align__(128) uint4 ks[block / 32][2][8 * 8];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, gt = blockIdx.z;
    const int head0 = blockIdx.y * 16, p = blockIdx.x * 64 + warp * 8;
    const __nv_bfloat16 *kg = keys + (size_t(gt) * cols + p) * dim;
    auto issue = [&](int chunk, int stage) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = lane + 32 * i, r = idx >> 3, c = idx & 7;
            cp16(&ks[warp][stage][r * 8 + (c ^ r)], kg + size_t(r) * dim + chunk * qk_chunk + c * 8);
        }
        commit();
    };
    issue(0, 0);
    issue(1, 1);
    const float *q = tok[gt].q + size_t(head0) * dim;
    auto put = [&](int h, int e, unsigned pair) {  // e even: BF16 pair (e, e + 1) of head h
        auto *row = reinterpret_cast<unsigned *>(&qs[h * qrow]);
        row[(((e / 8) ^ (h & 7)) * 8 + e % 8) / 2] = pair;
    };
    if (aligned(q, 16)) {
        for (int i = tid; i < 16 * dim / 4; i += block) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(q) + i);
            const int h = i / (dim / 4), e = (i % (dim / 4)) * 4;
            put(h, e, fast_bf_pair(v.x, v.y));
            put(h, e + 2, fast_bf_pair(v.z, v.w));
        }
    } else {
        for (int i = tid; i < 16 * dim / 2; i += block) {
            const int h = i / (dim / 2), e = (i % (dim / 2)) * 2;
            put(h, e, fast_bf_pair(q[h * dim + e], q[h * dim + e + 1]));
        }
    }
    __syncthreads();
    const int r = lane & 7, m = lane >> 3;
    const int ah = r + 8 * (m & 1);  // A row (head) this lane addresses
    float c[4] = {};
#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) wait<1>(); else wait<0>();
        __syncwarp();
        const uint4 *kb = ks[warp][chunk & 1];
#pragma unroll
        for (int kk = 0; kk < qk_chunk; kk += 32) {
            unsigned b[4], a[4];
            ldsm4(b, &kb[r * 8 + ((kk / 8 + m) ^ r)]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int cc = (chunk * qk_chunk + kk + 16 * half) / 8 + (m >> 1);
                ldsm4(a, &qs[ah * qrow + (cc ^ r)]);
                fast_mma(a[0], a[1], a[2], a[3], b[2 * half], b[2 * half + 1], c);
            }
        }
        __syncwarp();
        if (chunk + 2 < chunks) issue(chunk + 2, chunk & 1);
    }
    const int head = head0 + lane / 4;
    auto *out = scores + (size_t(gt) * heads + head) * cols + p + 2 * (lane % 4);
    out[0] = c[0] * rsqrtf(float(dim)); out[1] = c[1] * rsqrtf(float(dim));
    out[8*cols] = c[2] * rsqrtf(float(dim)); out[8*cols+1] = c[3] * rsqrtf(float(dim));
}

// PV: grid (dim / 64, nheads / 16, rows) as v1; warp w owns features f0 + 8w..
// The CTA streams the keys in 32-key sub-tiles (two per v1 64-key tile)
// through a two-stage shared buffer: V (32 keys x 64 features, cp.async 16 B,
// chunk c of key r at c ^ (r & 7)) and P (16 heads x 32 keys, rows padded to
// 80 B). B fragments come from ldmatrix.x4.trans on V, A from ldmatrix.x4 on
// P. Per 64-key tile: c reset, MMAs at keys 0/16 (first sub-tile) and 32/48
// (second), then v1's scale fmaf.
__global__ void __launch_bounds__(block) fast_pv_g2(const FastTok *__restrict__ tok,
                                                    const __nv_bfloat16 *__restrict__ keys,
                                                    const __nv_bfloat16 *__restrict__ probs,
                                                    const float *__restrict__ scales,
                                                    const float *__restrict__ divisors, int cols) {
    using namespace fast2;
    __shared__ __align__(128) uint4 vs[2][pv_keys * 8];
    __shared__ __align__(128) uint4 ps[2][16 * pv_p_chunks];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, gt = blockIdx.z;
    const int f0 = blockIdx.x * 64, head0 = blockIdx.y * 16;
    const size_t row0 = size_t(gt) * heads + head0;
    const int tiles = cols / 64, subs = 2 * tiles;
    auto issue = [&](int s, int stage) {
        const int k0 = s * pv_keys;
        {
            const int r = tid >> 3, c = tid & 7;
            cp16(&vs[stage][r * 8 + (c ^ (r & 7))], keys + (size_t(gt) * cols + k0 + r) * dim + f0 + c * 8);
        }
        if (tid < 16 * (pv_keys / 8)) {
            const int r = tid / (pv_keys / 8), c = tid % (pv_keys / 8);
            cp16(&ps[stage][r * pv_p_chunks + c], probs + (row0 + r) * cols + k0 + c * 8);
        }
        commit();
    };
    issue(0, 0);
    if (subs > 1) issue(1, 1);
    const size_t row = row0 + lane / 4;
    const int r = lane & 7, m = lane >> 3;
    const int ah = r + 8 * (m & 1);
    float acc[4] = {}, c[4] = {};
#pragma unroll 1
    for (int s = 0; s < subs; ++s) {
        // The tile's scales (written by fast_softmax_g) are loaded before the
        // wait so their latency overlaps it; the values are v1's.
        float sa = 0.f, sb = 0.f;
        if (s % 2 == 1) { sa = scales[row*tiles+s/2]; sb = scales[(row+8)*tiles+s/2]; }
        if (s + 1 < subs) wait<1>(); else wait<0>();
        __syncthreads();
        if (s % 2 == 0) c[0] = c[1] = c[2] = c[3] = 0.f;
        unsigned b[4];
        ldsm4t(b, &vs[s & 1][(8 * m + r) * 8 + (warp ^ r)]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned a[4];
            ldsm4(a, &ps[s & 1][ah * pv_p_chunks + 2 * half + (m >> 1)]);
            fast_mma(a[0], a[1], a[2], a[3], b[2 * half], b[2 * half + 1], c);
        }
        if (s % 2 == 1) {
            acc[0] = fmaf(c[0],sa,acc[0]); acc[1] = fmaf(c[1],sa,acc[1]);
            acc[2] = fmaf(c[2],sb,acc[2]); acc[3] = fmaf(c[3],sb,acc[3]);
        }
        __syncthreads();
        if (s + 2 < subs) issue(s + 2, s & 1);
    }
    const int head = head0 + lane / 4;
    auto *out = tok[gt].out + size_t(head) * dim + f0 + warp * 8 + 2*(lane%4);
    out[0] = bf16(acc[0]/divisors[row]); out[1] = bf16(acc[1]/divisors[row]);
    out[8*dim] = bf16(acc[2]/divisors[row+8]); out[8*dim+1] = bf16(acc[3]/divisors[row+8]);
}
