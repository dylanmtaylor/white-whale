// DS4_FAST_ATTN_V3 (attention core "stage B-lite", head-group sharing): the
// v2 kernels' MMAs regrouped so that one CTA covers every head group of the
// launch (G = nheads / 16; 4 at 64 heads, 2 on the TP half). v2 ran one CTA
// per (tile, 16-head group, row), and each of the G CTAs re-read the same K
// (qk) or V (pv) rows from L2. Here each K / V tile crosses L2 -> SMEM once
// per (tile, row) and feeds G accumulator sets.
//
// Per output element nothing value-touching changes against v2 (= v1):
//   - qk: accumulator c[g] of head lane (head - 16g) sees the same BF16 RN
//     q pair conversions (`fast_bf_pair` of the same FP32 elements), the same
//     key bits and the same mma.sync sequence d = 0, 16, ..., 496 as v2's CTA
//     with head0 = 16g; the A fragments for group g are v2's mapping applied
//     to q rows 16g .. 16g + 15. Same `c * rsqrtf(dim)` stores.
//   - pv: c[g] / acc[g] see v2's MMA order (keys 0/16 then 32/48 per 64-key
//     tile, c reset per tile), the same scale fmaf per tile and the same
//     final `bf16(acc / divisor)`; P rows 16g .. 16g + 15 replace v2's head0.
//   - keys (`fast_keys_g2`) and softmax (`fast_softmax_g`) are reused as is.
// The difference to v2 is data movement only: q is streamed in 64-dim chunks
// (64 rows x 64 dims BF16 per stage) next to the K chunk instead of being
// held whole for 16 heads, and P is staged for 16G heads next to one V tile.
// tools/check_attention_v2_fragments.py (check_qk3 / check_pv3) models every
// operand register and the ring protocol.

namespace fast3 {
constexpr int max_groups = heads / 16;
// fast_qk_g3: per stage q (16G rows x 64 dims BF16, 2,048 G B) and K (64 keys
// x 64 dims, 8,192 B); two stages. G = 4: 32,768 B (3 CTAs per SM).
constexpr int qk_chunk = 64;
constexpr int qk_k_stage = 64 * qk_chunk * 2;
constexpr int qk_q_stage(int g) { return 16 * g * qk_chunk * 2; }
constexpr int qk_smem(int g) { return 2 * (qk_q_stage(g) + qk_k_stage); }
// fast_pv_g3: per stage V (32 keys x 64 features, 4,096 B) and P (16G heads x
// 32 keys, rows padded to 80 B, 1,280 G B); two stages. G = 4: 18,432 B.
constexpr int pv_keys = 32;
constexpr int pv_p_chunks = pv_keys / 8 + 1;
constexpr int pv_v_stage = pv_keys * 64 * 2;
constexpr int pv_p_stage(int g) { return 16 * g * pv_p_chunks * 16; }
constexpr int pv_smem(int g) { return 2 * (pv_v_stage + pv_p_stage(g)); }
static_assert(dim % qk_chunk == 0 && dim / qk_chunk >= 2, "qk pipeline needs two chunks");
static_assert(qk_smem(max_groups) <= 48 * 1024 && pv_smem(max_groups) <= 48 * 1024, "static shared memory limit");
static_assert(64 * qk_chunk / 8 == 2 * block, "two K cp.async per thread per chunk");
static_assert(pv_keys * 8 == block, "one V cp.async per thread");
}  // namespace fast3

// QK: grid (cols / 64, 1, rows); warp w owns keys p0 + 8w .. + 7 of the CTA's
// 64-key tile for all G head groups. Per 64-dim chunk the CTA stages K (64
// keys, cp.async, chunk c of key r at c ^ (r & 7)) and q (16G heads, FP32
// loaded one chunk ahead into registers, converted with fast_bf_pair, chunk c
// of head h at c ^ (h & 7)) in a two-stage ring. Per 32 dims one ldmatrix.x4
// gives the warp's B fragments (as v2); per 16 dims and group one ldmatrix.x4
// gives A for heads 16g .. 16g + 15 (v2's address with row + 16g).
template <int G>
__global__ void __launch_bounds__(block, 3) fast_qk_g3(const FastTok *__restrict__ tok,
                                                       const __nv_bfloat16 *__restrict__ keys, int cols,
                                                       float *__restrict__ scores) {
    using namespace fast2;
    constexpr int chunks = dim / fast3::qk_chunk;  // 8
    constexpr int rows = 16 * G;                  // q rows per stage
    static_assert(rows * fast3::qk_chunk / 4 == G * block, "G float4 of q per thread per chunk");
    __shared__ __align__(128) uint4 qs[2][rows * 8];
    __shared__ __align__(128) uint4 ks[2][64 * 8];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, gt = blockIdx.z;
    const int p0 = blockIdx.x * 64;
    const __nv_bfloat16 *kg = keys + (size_t(gt) * cols + p0) * dim;
    auto issue = [&](int chunk, int stage) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + block * i, r = idx >> 3, c = idx & 7;
            cp16(&ks[stage][r * 8 + (c ^ (r & 7))], kg + size_t(r) * dim + chunk * fast3::qk_chunk + c * 8);
        }
        commit();
    };
    issue(0, 0);
    issue(1, 1);
    // q: thread tid owns float4 i = tid + 256 j (j < G) of each chunk, i.e.
    // head i / 16, dims chunk * 64 + 4 (i % 16) .. + 3. An unaligned q (never
    // produced by the engine) takes four scalar loads of the same elements.
    const float *q = tok[gt].q;
    const bool qa = aligned(q, 16);
    float4 qr[G];
    auto load = [&](int chunk) {
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const int i = tid + block * j;
            const float *s = q + size_t(i >> 4) * dim + chunk * fast3::qk_chunk + (i & 15) * 4;
            qr[j] = qa ? __ldg(reinterpret_cast<const float4 *>(s))
                       : make_float4(__ldg(s), __ldg(s + 1), __ldg(s + 2), __ldg(s + 3));
        }
    };
    auto store = [&](int stage) {
#pragma unroll
        for (int j = 0; j < G; ++j) {
            const int i = tid + block * j, h = i >> 4, c4 = i & 15;
            auto *row = reinterpret_cast<uint2 *>(&qs[stage][h * 8]);
            row[((c4 >> 1) ^ (h & 7)) * 2 + (c4 & 1)] =
                make_uint2(fast_bf_pair(qr[j].x, qr[j].y), fast_bf_pair(qr[j].z, qr[j].w));
        }
    };
    load(0);
    store(0);
    load(1);
    const int r = lane & 7, m = lane >> 3;
    const int ah = r + 8 * (m & 1);  // A row (head lane) this lane addresses
    float c[G][4] = {};
#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        if (chunk + 1 < chunks) wait<1>(); else wait<0>();
        // K(chunk) has landed for every thread and q(chunk) is stored; stage
        // (chunk + 1) & 1 was last read in the previous iteration.
        __syncthreads();
        if (chunk + 1 < chunks) {
            store((chunk + 1) & 1);
            if (chunk + 2 < chunks) load(chunk + 2);
        }
        const uint4 *kb = ks[chunk & 1], *qb = qs[chunk & 1];
#pragma unroll
        for (int kk = 0; kk < fast3::qk_chunk; kk += 32) {
            unsigned b[4];
            ldsm4(b, &kb[(8 * warp + r) * 8 + ((kk / 8 + m) ^ r)]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int cc = (kk + 16 * half) / 8 + (m >> 1);
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    unsigned a[4];
                    ldsm4(a, &qb[(16 * g + ah) * 8 + (cc ^ r)]);
                    fast_mma(a[0], a[1], a[2], a[3], b[2 * half], b[2 * half + 1], c[g]);
                }
            }
        }
        __syncthreads();  // every read of stage chunk & 1 is done
        if (chunk + 2 < chunks) issue(chunk + 2, chunk & 1);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int head = 16 * g + lane / 4;
        auto *out = scores + (size_t(gt) * heads + head) * cols + p0 + warp * 8 + 2 * (lane % 4);
        out[0] = c[g][0] * rsqrtf(float(dim)); out[1] = c[g][1] * rsqrtf(float(dim));
        out[8*cols] = c[g][2] * rsqrtf(float(dim)); out[8*cols+1] = c[g][3] * rsqrtf(float(dim));
    }
}

// PV: grid (dim / 64, 1, rows); warp w owns features f0 + 8w .. + 7 for all G
// head groups. The CTA streams 32-key sub-tiles through a two-stage ring of V
// (32 keys x 64 features, chunk c of key r at c ^ (r & 7), as v2) and P (16G
// heads x 32 keys, rows padded to 80 B). One ldmatrix.x4.trans on V gives the
// B fragments for every group; per group two ldmatrix.x4 on P rows 16g .. give
// A. Per 64-key tile and group: c reset, MMAs at keys 0/16 then 32/48, v2's
// scale fmaf.
template <int G>
__global__ void __launch_bounds__(block, 3) fast_pv_g3(const FastTok *__restrict__ tok,
                                                       const __nv_bfloat16 *__restrict__ keys,
                                                       const __nv_bfloat16 *__restrict__ probs,
                                                       const float *__restrict__ scales,
                                                       const float *__restrict__ divisors, int cols) {
    using namespace fast2;
    constexpr int pk = fast3::pv_keys, pc = fast3::pv_p_chunks;
    __shared__ __align__(128) uint4 vs[2][pk * 8];
    __shared__ __align__(128) uint4 ps[2][16 * G * pc];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, gt = blockIdx.z;
    const int f0 = blockIdx.x * 64;
    const size_t row0 = size_t(gt) * heads;
    const int tiles = cols / 64, subs = 2 * tiles;
    auto issue = [&](int s, int stage) {
        const int k0 = s * pk;
        {
            const int r = tid >> 3, c = tid & 7;
            cp16(&vs[stage][r * 8 + (c ^ (r & 7))], keys + (size_t(gt) * cols + k0 + r) * dim + f0 + c * 8);
        }
        if (tid < 16 * G * (pk / 8)) {
            const int r = tid / (pk / 8), c = tid % (pk / 8);
            cp16(&ps[stage][r * pc + c], probs + (row0 + r) * cols + k0 + c * 8);
        }
        commit();
    };
    issue(0, 0);
    if (subs > 1) issue(1, 1);
    const int r = lane & 7, m = lane >> 3;
    const int ah = r + 8 * (m & 1);
    float acc[G][4] = {}, c[G][4] = {};
#pragma unroll 1
    for (int s = 0; s < subs; ++s) {
        // The tile's scales are loaded before the wait (as v2); same values.
        float sa[G] = {}, sb[G] = {};
        if (s % 2 == 1) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const size_t row = row0 + 16 * g + lane / 4;
                sa[g] = scales[row * tiles + s / 2]; sb[g] = scales[(row + 8) * tiles + s / 2];
            }
        }
        if (s + 1 < subs) wait<1>(); else wait<0>();
        __syncthreads();
        if (s % 2 == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) c[g][0] = c[g][1] = c[g][2] = c[g][3] = 0.f;
        }
        unsigned b[4];
        ldsm4t(b, &vs[s & 1][(8 * m + r) * 8 + (warp ^ r)]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                unsigned a[4];
                ldsm4(a, &ps[s & 1][(16 * g + ah) * pc + 2 * half + (m >> 1)]);
                fast_mma(a[0], a[1], a[2], a[3], b[2 * half], b[2 * half + 1], c[g]);
            }
        }
        if (s % 2 == 1) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                acc[g][0] = fmaf(c[g][0],sa[g],acc[g][0]); acc[g][1] = fmaf(c[g][1],sa[g],acc[g][1]);
                acc[g][2] = fmaf(c[g][2],sb[g],acc[g][2]); acc[g][3] = fmaf(c[g][3],sb[g],acc[g][3]);
            }
        }
        __syncthreads();
        if (s + 2 < subs) issue(s + 2, s & 1);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int head = 16 * g + lane / 4;
        const size_t row = row0 + head;
        auto *out = tok[gt].out + size_t(head) * dim + f0 + warp * 8 + 2*(lane%4);
        out[0] = bf16(acc[g][0]/divisors[row]); out[1] = bf16(acc[g][1]/divisors[row]);
        out[8*dim] = bf16(acc[g][2]/divisors[row+8]); out[8*dim+1] = bf16(acc[g][3]/divisors[row+8]);
    }
}
