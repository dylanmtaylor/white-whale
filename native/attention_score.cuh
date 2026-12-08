// Blackwell's packed FP32 instructions round each half independently. Every
// half follows score_keys' four FMAs, warp tree and ordered sum over heads.
using ScorePair = unsigned long long;
constexpr int score_pairs = 4, score_threads = 128;

__device__ __forceinline__ ScorePair pack_scores(float low, float high) {
    ScorePair result;
    asm("mov.b64 %0, {%1,%2};" : "=l"(result) : "f"(low), "f"(high));
    return result;
}
__device__ __forceinline__ ScorePair pair_fma(ScorePair a, ScorePair b, ScorePair sum) {
    ScorePair result;
    asm("fma.rn.f32x2 %0,%1,%2,%3;" : "=l"(result) : "l"(a), "l"(b), "l"(sum));
    return result;
}
__device__ __forceinline__ ScorePair pair_add(ScorePair a, ScorePair b) {
    ScorePair result;
    asm("add.rn.f32x2 %0,%1,%2;" : "=l"(result) : "l"(a), "l"(b));
    return result;
}
__device__ __forceinline__ float low_score(ScorePair x) {
    return __uint_as_float(static_cast<unsigned>(x));
}
__device__ __forceinline__ float high_score(ScorePair x) {
    return __uint_as_float(static_cast<unsigned>(x >> 32));
}

// Each group computes the same 32 virtual lanes as the scalar reference.
// The first reduction levels happen in registers; the remaining levels use
// subwarp shuffles. Incomplete groups stay active in every warp instruction.
template<int lanes>
__global__ void score_packed_keys(const uint8_t *keys, const float *queries,
        const float *weights, const int *ids, int width, float *scores) {
    static_assert(lanes == 8 || lanes == 16);
    constexpr int fragments = 32 / lanes;
    constexpr int pairs = score_pairs / fragments;
    const int row = blockIdx.y;
    const int lane = threadIdx.x % lanes;
    const int first = (blockIdx.x * (score_threads / lanes) + threadIdx.x / lanes) * (2 * pairs);
    int indices[pairs][2];
    ScorePair key[pairs][fragments][4], sums[pairs] = {};
    #pragma unroll
    for (int p = 0; p < pairs; ++p) {
        const int slot = first + p * 2;
        auto index = [&](int col) {
            return col < width ? (ids ? ids[size_t(row) * width + col] : col) : -1;
        };
        const int low = indices[p][0] = index(slot);
        const int high = indices[p][1] = index(slot + 1);
        const uint8_t *a = keys + size_t(max(0, low)) * 132;
        const uint8_t *b = keys + size_t(max(0, high)) * 132;
        const float scale_a = *reinterpret_cast<const float *>(a + idim);
        const float scale_b = *reinterpret_cast<const float *>(b + idim);
        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + f * lanes + j * 32;
                key[p][f][j] = pack_scores(fp8_value(a[k]) * scale_a, fp8_value(b[k]) * scale_b);
            }
        }
    }
    #pragma unroll 2
    for (int h = 0; h < ih; ++h) {
        const float *q = queries + (size_t(row) * ih + h) * idim + lane;
        ScorePair dots[pairs][fragments] = {};
        #pragma unroll
        for (int f = 0; f < fragments; ++f) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = q[f * lanes + j * 32];
                const ScorePair query = pack_scores(v, v);
                #pragma unroll
                for (int p = 0; p < pairs; ++p)
                    dots[p][f] = pair_fma(key[p][f][j], query, dots[p][f]);
            }
        }
        #pragma unroll
        for (int p = 0; p < pairs; ++p) {
            #pragma unroll
            for (int distance = fragments / 2; distance; distance /= 2) {
                #pragma unroll
                for (int f = 0; f < distance; ++f)
                    dots[p][f] = pair_add(dots[p][f], dots[p][f+distance]);
            }
            ScorePair sum = dots[p][0];
            #pragma unroll
            for (int delta = lanes / 2; delta; delta /= 2)
                sum = pair_add(sum, __shfl_down_sync(0xffffffffu, sum, delta, lanes));
            if (!lane) {
                const float weight = bf16(bf16(weights[row * ih + h]) / 64.f);
                const ScorePair positive = pack_scores(fmaxf(0.f, low_score(sum)), fmaxf(0.f, high_score(sum)));
                sums[p] = pair_fma(positive, pack_scores(weight, weight), sums[p]);
            }
        }
    }
    if (!lane) {
        #pragma unroll
        for (int p = 0; p < pairs; ++p) {
            const int slot = first + 2 * p;
            if (slot < width)
                scores[size_t(row) * width + slot] = indices[p][0] < 0 ? -INFINITY : low_score(sums[p]);
            if (slot + 1 < width)
                scores[size_t(row) * width + slot+1] = indices[p][1] < 0 ? -INFINITY : high_score(sums[p]);
        }
    }
}

// Each warp scores 16 candidate keys against all 32 query heads. A prompt
// query has already been rounded to E4M3 times a power of two, so BF16
// represents it exactly. Keep each key unscaled through the MMA and apply
// its FP32 scale before ReLU. Production key scales are also powers of two.
constexpr int mma_warps = 8, mma_tiles = 2;
__device__ __forceinline__ unsigned index_key_pair(const uint8_t *p) {
    const auto value = __nv_cvt_fp8x2_to_bf162raw(*reinterpret_cast<const uint16_t *>(p), __NV_E4M3);
    return (unsigned(value.y) << 16) | value.x;
}

// Transpose quantized queries once per row into the B-register layout of
// m16n8k32. The normal transform already produces E4M3 times a power of two.
// Reconstruct the scale and require an exact round trip for every component.
struct IndexFp8Query {
    unsigned q[4][4][2][32];
    float scales[ih];
    int compatible;
};

__global__ void prepare_index_fp8(const float *queries, IndexFp8Query *packed) {
    int t = blockIdx.x, h = threadIdx.x / 32, lane = threadIdx.x % 32;
    const float4 v = reinterpret_cast<const float4 *>(queries + (size_t(t)*ih+h)*idim)[lane];
    float peak = fmaxf(1e-4f, fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w))));
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu,peak,i));
    float scale = __uint_as_float((__float_as_uint(peak * (1.f/448.f)) + 0x7fffffu) & 0x7f800000u);
    const float in[4] = {v.x,v.y,v.z,v.w};
    bool exact = isfinite(scale);
    unsigned word = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_fp8_e4m3 code(__fdiv_rn(in[j],scale));
        exact = exact && float(code)*scale == in[j];
        word |= unsigned(code.__x) << (8*j);
    }
    packed[t].q[h/8][lane/8][(lane/4)%2][(h%8)*4+lane%4] = word;
    if (!lane) packed[t].scales[h] = scale;
    int compatible = __syncthreads_and(exact);
    if (!threadIdx.x) packed[t].compatible = compatible;
}

__device__ __forceinline__ void index_fp8_mma(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1, float (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

template<bool TryFp8, bool IncompatibleOnly = false>
__global__ void score_mma_keys(const uint8_t *keys, const float *queries,
        const float *weights, const int *ids, int width, float *scores, const IndexFp8Query *packed,
        const uint8_t *const *row_keys) {
    const int t = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // Context-parallel batches: each row scores its own session's keys.
    if (row_keys) keys = row_keys[t];
    if constexpr (IncompatibleOnly) {
        if (packed[t].compatible) return;
    }
    // Arrange query pairs in the order of MMA's B registers. All warps
    // then load contiguous words for each 8-head, 16-feature fragment.
    __shared__ unsigned q[4][8][2][32];
    __shared__ float query_scales[ih], weight[ih], dots[mma_warps][ih][20];
    const bool use_fp8 = TryFp8 && packed[t].compatible;
    auto *q8 = reinterpret_cast<unsigned (*)[4][2][32]>(q);
    if (use_fp8) {
        for (int i = threadIdx.x; i < ih*idim/4; i += blockDim.x)
            reinterpret_cast<unsigned *>(q8)[i] = reinterpret_cast<const unsigned *>(packed[t].q)[i];
        if (threadIdx.x < ih) query_scales[threadIdx.x] = packed[t].scales[threadIdx.x];
    } else {
        for (int i = threadIdx.x; i < ih * idim / 2; i += blockDim.x) {
            const int h = i / (idim / 2), k = i % (idim / 2);
            const float2 pair = reinterpret_cast<const float2 *>(queries + size_t(t) * ih * idim)[i];
            q[h / 8][k / 8][(k / 4) % 2][(h % 8) * 4 + k % 4] = fast_bf_pair(pair.x, pair.y);
        }
    }
    if (threadIdx.x < ih)
        weight[threadIdx.x] = bf16(bf16(weights[t * ih + threadIdx.x]) / 64.f);
    __syncthreads();

    for (int tile = 0; tile < mma_tiles; ++tile) {
        const int first = ((blockIdx.x * mma_tiles + tile) * mma_warps + warp) * 16;
        if (first >= width) return;
        const int slot = first + lane;
        const int id = lane < 16 && slot < width ? (ids ? ids[size_t(t)*width + slot] : slot) : -1;
        const int lo = __shfl_sync(0xffffffffu, id, lane / 4);
        const int hi = __shfl_sync(0xffffffffu, id, lane / 4 + 8);
        // Masked lanes read the first allocated row for their MMA fragment.
        // A masked result is never committed as a score or used by another key.
        const auto *low = keys + size_t(max(0, lo)) * 132;
        const auto *high = keys + size_t(max(0, hi)) * 132;
        float c[4][4] = {};
        if (use_fp8) {
            const auto *a = reinterpret_cast<const unsigned *>(low) + lane%4;
            const auto *b = reinterpret_cast<const unsigned *>(high) + lane%4;
            #pragma unroll
            for (int k = 0; k < idim/32; ++k) {
                unsigned a0=a[k*8], a1=b[k*8], a2=a[k*8+4], a3=b[k*8+4];
                #pragma unroll
                for (int g = 0; g < ih/8; ++g)
                    index_fp8_mma(a0,a1,a2,a3,q8[g][k][0][lane],q8[g][k][1][lane],c[g]);
            }
        } else {
            const auto *a = low + 2*(lane%4), *b = high + 2*(lane%4);
            #pragma unroll
            for (int k = 0; k < idim / 16; ++k) {
                unsigned a0 = index_key_pair(a + k*16), a1 = index_key_pair(b + k*16);
                unsigned a2 = index_key_pair(a + k*16+8), a3 = index_key_pair(b + k*16+8);
                #pragma unroll
                for (int g = 0; g < ih / 8; ++g)
                    fast_mma(a0,a1,a2,a3,q[g][k][0][lane],q[g][k][1][lane],c[g]);
            }
        }
        // Transpose the output within the warp so one lane accumulates each
        // key's heads in reference order. A stride of 20 makes the writes
        // by the four two-head lane groups land in distinct shared banks.
        #pragma unroll
        for (int g = 0; g < ih / 8; ++g) {
            const int h = 8*g + 2*(lane%4), key = lane / 4;
            if (use_fp8) {
                // Restore the query exponent before the key scale. Applying
                // key scales to raw FP8 dots can overflow on otherwise finite data.
                c[g][0] *= query_scales[h];   c[g][1] *= query_scales[h+1];
                c[g][2] *= query_scales[h];   c[g][3] *= query_scales[h+1];
            }
            dots[warp][h][key] = c[g][0];     dots[warp][h+1][key] = c[g][1];
            dots[warp][h][key+8] = c[g][2];   dots[warp][h+1][key+8] = c[g][3];
        }
        __syncwarp();
        if (lane < 16 && slot < width) {
            float score = -INFINITY;
            if (id >= 0) {
                const float scale = *reinterpret_cast<const float *>(keys + size_t(id)*132 + idim);
                score = 0.f;
                #pragma unroll
                for (int h = 0; h < ih; ++h)
                    score = fmaf(fmaxf(0.f, dots[warp][h][lane] * scale), weight[h], score);
            }
            scores[size_t(t)*width + slot] = score;
        }
        __syncwarp();
    }
}

// Multi-row decode scorer (`DS4_DECODE_INDEX_MMA=3`, internal score mode 5).
// Mode 2 (`score_mma_keys<false>`) runs one block row per query row, so every
// row gathers and converts the same dense keys again. Here one warp loads the
// A fragments of a 16-key tile once and keeps them in registers while it
// scores the tile against every query row of its CTA.
//
// Exactness against mode 2, per (row, key):
//  * A: the same key bytes, loaded as the same E4M3 pairs and converted by the
//    same instruction. Dense keys only: an unmasked id equals its slot.
//  * B: the row's FP32 query converted by fast_bf_pair into the same register
//    layout, read from shared memory.
//  * The same mma.sync m16n8k16 sequence per head group, k = 0..7 in order,
//    each chain starting from zero. MMA elements are independent per (key,
//    head), so neither the other rows of A nor the block decomposition change
//    a score. Masked keys may differ in A (here the key at their slot, in mode
//    2 key 0) but their result is discarded as -inf in both kernels.
//  * The epilogue moves the dots by shuffles instead of the shared transpose
//    and then runs mode 2's FP32 chain unchanged: one lane per key, heads in
//    order, fmaf(max(0, dot * scale), weight, score) from 0.
constexpr int multirow_warps = 16, multirow_rows = 8;
constexpr int multirow_row_bytes = ih * idim / 2 * sizeof(unsigned) + ih * sizeof(float);

__device__ __forceinline__ unsigned index_key_bits(uint16_t bits) {
    const auto value = __nv_cvt_fp8x2_to_bf162raw(bits, __NV_E4M3);
    return (unsigned(value.y) << 16) | value.x;
}

__global__ void __launch_bounds__(multirow_warps * 32, 1)
score_mma_rows(const uint8_t *keys, const float *queries, const float *weights,
               const int *ids, int width, int rows, int per_cta, float *scores) {
    extern __shared__ __align__(16) unsigned char multirow_smem[];
    using QueryTile = unsigned[ih / 8][idim / 16][2][32];
    auto *q = reinterpret_cast<QueryTile *>(multirow_smem);
    auto *weight = reinterpret_cast<float (*)[ih]>(multirow_smem + size_t(per_cta) * sizeof(QueryTile));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_row = blockIdx.y * per_cta;
    const int count = min(per_cta, rows - first_row);
    if (count <= 0) return;
    // Same B layout and conversion as score_mma_keys, one tile per row.
    for (int i = threadIdx.x; i < count * ih * idim / 2; i += blockDim.x) {
        const int j = i / (ih * idim / 2), e = i % (ih * idim / 2);
        const int h = e / (idim / 2), k = e % (idim / 2);
        const float2 pair = reinterpret_cast<const float2 *>(queries + size_t(first_row + j) * ih * idim)[e];
        q[j][h / 8][k / 8][(k / 4) % 2][(h % 8) * 4 + k % 4] = fast_bf_pair(pair.x, pair.y);
    }
    for (int i = threadIdx.x; i < count * ih; i += blockDim.x) {
        const int j = i / ih, h = i % ih;
        weight[j][h] = bf16(bf16(weights[(first_row + j) * ih + h]) / 64.f);
    }
    __syncthreads();

    const int tiles = (width + 15) / 16;
    for (int tile = blockIdx.x * multirow_warps + warp; tile < tiles; tile += gridDim.x * multirow_warps) {
        const int first = tile * 16;
        const int slot = first + lane;
        // Dense keys: every slot below width is a written key (it is visible to
        // the call's last row); lanes past the end read key 0 as in mode 2.
        const int key = lane < 16 && slot < width ? slot : -1;
        const int lo = __shfl_sync(0xffffffffu, key, lane / 4);
        const int hi = __shfl_sync(0xffffffffu, key, lane / 4 + 8);
        const auto *low = keys + size_t(max(0, lo)) * 132 + 2 * (lane % 4);
        const auto *high = keys + size_t(max(0, hi)) * 132 + 2 * (lane % 4);
        unsigned a[idim / 16][4];
        #pragma unroll
        for (int k = 0; k < idim / 16; ++k) {
            a[k][0] = index_key_bits(*reinterpret_cast<const uint16_t *>(low + k * 16));
            a[k][1] = index_key_bits(*reinterpret_cast<const uint16_t *>(high + k * 16));
            a[k][2] = index_key_bits(*reinterpret_cast<const uint16_t *>(low + k * 16 + 8));
            a[k][3] = index_key_bits(*reinterpret_cast<const uint16_t *>(high + k * 16 + 8));
        }
        const float scale = key >= 0 ? *reinterpret_cast<const float *>(keys + size_t(key) * 132 + idim) : 0.f;
        // Lane L < 16 owns key L. Its head h sits in lane 4 * (L % 8) + (h % 8) / 2,
        // element h % 2 for keys 0..7 and 2 + h % 2 for keys 8..15.
        const int source = 4 * (lane % 8);
        for (int j = 0; j < count; ++j) {
            const int row = first_row + j;
            float c[ih / 8][4] = {};
            #pragma unroll
            for (int k = 0; k < idim / 16; ++k) {
                #pragma unroll
                for (int g = 0; g < ih / 8; ++g)
                    fast_mma(a[k][0], a[k][1], a[k][2], a[k][3], q[j][g][k][0][lane], q[j][g][k][1][lane], c[g]);
            }
            float score = 0.f;
            #pragma unroll
            for (int h = 0; h < ih; ++h) {
                const float upper = __shfl_sync(0xffffffffu, c[h / 8][h % 2], source + (h % 8) / 2);
                const float lower = __shfl_sync(0xffffffffu, c[h / 8][2 + h % 2], source + (h % 8) / 2);
                score = fmaf(fmaxf(0.f, (lane < 8 ? upper : lower) * scale), weight[j][h], score);
            }
            if (key >= 0) {
                const int id = ids ? ids[size_t(row) * width + slot] : slot;
                scores[size_t(row) * width + slot] = id < 0 ? -INFINITY : score;
            }
        }
    }
}

// Quad-relay epilogue for the multi-row scorer (`DS4_INDEX_SCORE_EPILOGUE=2`,
// internal score mode 6; `=3`, mode 7, is the variant without the column
// permutation). Same scores as `score_mma_rows` above, bit for bit.
//
// Mode 5's epilogue gathers each key's 32 head dots into one lane with 64
// shuffles per row and tile (two per head, half of them discarded) and leaves
// lanes 16..31 idle in the FP32 chain. Here the dots stay where the MMA put
// them, and the chain score = fmaf(max(0, dot_h * scale), w_h, score), h =
// 0..31 from 0, travels instead: a relay inside each quad of lanes, which
// holds every head of keys L / 4 (C elements 0, 1) and L / 4 + 8 (2, 3).
//  * Permuted (mode 6): the B columns are permuted so that column n of head
//    group g carries head 8 (n / 2) + 2 g + n % 2. Lane L then holds heads
//    8 (L % 4) .. 8 (L % 4) + 7, its k-th in c[k / 2][k % 2] (+2). Four stages
//    of eight heads, three hand-offs: 6 shuffles per tile and row.
//  * In place (mode 7): mode 5's B layout, lane L holds heads 8 g + 2 (L % 4)
//    + e, its k-th (by head) again in c[k / 2][k % 2] (+2). Sixteen stages of
//    two heads, 15 hand-offs: 30 shuffles per tile and row.
// The lane 4 k + 3 runs the last stage in both and commits the score.
//
// Exactness against mode 5, per (row, key, head): the same A registers and
// the same B values (mode 6 moves a head to another column of the m16n8k16 B
// tile), the same k = 0..7 MMA chain from zero, so the same FP32 dot; the same
// scale, fmul, fmaxf and weight; the same fmaf chain over h = 0..31 in order
// from 0. Shuffles move bits. Mode 6 assumes that an MMA output element does
// not depend on its column position; mode 7 does not need that. The GPU
// identity test checks both against mode 5.
template<bool Permuted> struct QuadRelay {};

template<bool Permuted>
__global__ void __launch_bounds__(multirow_warps * 32, 1)
score_mma_rows(QuadRelay<Permuted>, const uint8_t *keys, const float *queries, const float *weights,
               const int *ids, int width, int rows, int per_cta, float *scores) {
    extern __shared__ __align__(16) unsigned char multirow_smem[];
    // Same size as mode 5's tile. A lane's four B words of MMA k steps 2 s and
    // 2 s + 1 are adjacent, so one 16-byte load feeds two MMAs.
    using QueryTile = uint4[ih / 8][idim / 32][32];
    static_assert(sizeof(QueryTile) == ih * idim / 2 * sizeof(unsigned));
    auto *q = reinterpret_cast<QueryTile *>(multirow_smem);
    auto *weight = reinterpret_cast<float (*)[ih]>(multirow_smem + size_t(per_cta) * sizeof(QueryTile));
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_row = blockIdx.y * per_cta;
    const int count = min(per_cta, rows - first_row);
    if (count <= 0) return;
    // Mode 5's B values. Head h goes to group g, column n (mode 5: h / 8,
    // h % 8). Feature pair k feeds k step k / 8, register (k / 4) % 2 of lane
    // 4 n + k % 4, as in mode 5.
    for (int i = threadIdx.x; i < count * ih * idim / 2; i += blockDim.x) {
        const int j = i / (ih * idim / 2), e = i % (ih * idim / 2);
        const int h = e / (idim / 2), k = e % (idim / 2), step = k / 8;
        const int g = Permuted ? (h % 8) / 2 : h / 8;
        const int n = Permuted ? 2 * (h / 8) + h % 2 : h % 8;
        const float2 pair = reinterpret_cast<const float2 *>(queries + size_t(first_row + j) * ih * idim)[e];
        reinterpret_cast<unsigned *>(&q[j][g][step / 2][n * 4 + k % 4])[2 * (step % 2) + (k / 4) % 2] =
            fast_bf_pair(pair.x, pair.y);
    }
    for (int i = threadIdx.x; i < count * ih; i += blockDim.x) {
        const int j = i / ih, h = i % ih;
        weight[j][h] = bf16(bf16(weights[(first_row + j) * ih + h]) / 64.f);
    }
    __syncthreads();

    // Heads per stage; the lane's k-th head (ascending) and the lane that ran
    // the previous stage.
    constexpr int run = Permuted ? 8 : 2, stages = ih / run;
    const int quad = lane % 4, pair = lane / 4;
    auto head = [&](int k) { return Permuted ? 8 * quad + k : 8 * (k / 2) + 2 * quad + k % 2; };
    const int tiles = (width + 15) / 16;
    for (int tile = blockIdx.x * multirow_warps + warp; tile < tiles; tile += gridDim.x * multirow_warps) {
        const int first = tile * 16;
        const int slot = first + lane;
        const int key = lane < 16 && slot < width ? slot : -1;
        const int lo = __shfl_sync(0xffffffffu, key, lane / 4);
        const int hi = __shfl_sync(0xffffffffu, key, lane / 4 + 8);
        const auto *low = keys + size_t(max(0, lo)) * 132 + 2 * (lane % 4);
        const auto *high = keys + size_t(max(0, hi)) * 132 + 2 * (lane % 4);
        unsigned a[idim / 16][4];
        #pragma unroll
        for (int k = 0; k < idim / 16; ++k) {
            a[k][0] = index_key_bits(*reinterpret_cast<const uint16_t *>(low + k * 16));
            a[k][1] = index_key_bits(*reinterpret_cast<const uint16_t *>(high + k * 16));
            a[k][2] = index_key_bits(*reinterpret_cast<const uint16_t *>(low + k * 16 + 8));
            a[k][3] = index_key_bits(*reinterpret_cast<const uint16_t *>(high + k * 16 + 8));
        }
        const float scale = key >= 0 ? *reinterpret_cast<const float *>(keys + size_t(key) * 132 + idim) : 0.f;
        // This lane's keys: `pair` (C elements 0, 1) and `pair + 8` (2, 3),
        // with mode 5's scale (0 for a key past the end, never committed).
        const float scale_lo = __shfl_sync(0xffffffffu, scale, pair);
        const float scale_hi = __shfl_sync(0xffffffffu, scale, pair + 8);
        const int slot_lo = first + pair, slot_hi = first + pair + 8;
        for (int j = 0; j < count; ++j) {
            const int row = first_row + j;
            // Mode 5's MMA sequence: per group, k = 0..7 in order from zero.
            float c[ih / 8][4] = {};
            #pragma unroll
            for (int s = 0; s < idim / 32; ++s) {
                #pragma unroll
                for (int g = 0; g < ih / 8; ++g) {
                    const uint4 b = q[j][g][s][lane];
                    fast_mma(a[2*s][0], a[2*s][1], a[2*s][2], a[2*s][3], b.x, b.y, c[g]);
                    fast_mma(a[2*s+1][0], a[2*s+1][1], a[2*s+1][2], a[2*s+1][3], b.z, b.w, c[g]);
                }
            }
            // The lane's k-th head is element k % 2 (key pair) or 2 + k % 2
            // (key pair + 8) of group k / 2 in both layouts.
            float x_lo[8], x_hi[8], w[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                x_lo[k] = fmaxf(0.f, c[k / 2][k % 2] * scale_lo);
                x_hi[k] = fmaxf(0.f, c[k / 2][2 + k % 2] * scale_hi);
                w[k] = weight[j][head(k)];
            }
            // Stage t runs on lane quad t % 4 over its heads (t / 4) run + i,
            // i < run, i.e. heads t run .. t run + run - 1.
            float score_lo = 0.f, score_hi = 0.f;
            #pragma unroll
            for (int t = 0; t < stages; ++t) {
                const int from = (lane & ~3) | ((t + 3) % 4);
                float s_lo = t ? __shfl_sync(0xffffffffu, score_lo, from) : 0.f;
                float s_hi = t ? __shfl_sync(0xffffffffu, score_hi, from) : 0.f;
                if (quad == t % 4) {
                    #pragma unroll
                    for (int i = 0; i < run; ++i) {
                        s_lo = fmaf(x_lo[(t / 4) * run + i], w[(t / 4) * run + i], s_lo);
                        s_hi = fmaf(x_hi[(t / 4) * run + i], w[(t / 4) * run + i], s_hi);
                    }
                    score_lo = s_lo;
                    score_hi = s_hi;
                }
            }
            static_assert((stages - 1) % 4 == 3);
            if (quad == 3) {
                if (slot_lo < width) {
                    const int id = ids ? ids[size_t(row) * width + slot_lo] : slot_lo;
                    scores[size_t(row) * width + slot_lo] = id < 0 ? -INFINITY : score_lo;
                }
                if (slot_hi < width) {
                    const int id = ids ? ids[size_t(row) * width + slot_hi] : slot_hi;
                    scores[size_t(row) * width + slot_hi] = id < 0 ? -INFINITY : score_hi;
                }
            }
        }
    }
}

#include "attention_mqa.cuh"
#include "stream.cuh"

constexpr int index_mode_multirow = 5, index_mode_multirow_relay = 6, index_mode_multirow_inplace = 7;
inline bool index_mode_fp8(int mode) { return mode == 3 || mode == 4; }

// Row chunks per CTA and the resident CTA count. Long scans keep up to eight
// rows per CTA; short ones split rows so that the grid still covers the GPU.
struct MultirowShape { int per_cta, chunks, blocks; };
// `Kernel` is the score_mma_rows overload that will run (mode 5 or the
// quad-relay epilogue of mode 6); each one gets its own shared-memory opt-in
// and occupancy table.
template<class Kernel>
inline cudaError_t multirow_shape(Kernel kernel, int width, int rows, MultirowShape &shape) {
    int device = 0;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    if (device < 0 || device >= 64) return cudaErrorInvalidDevice;
    static std::atomic<int> sm_count[64]{}, resident[64][multirow_rows + 1]{};
    static std::mutex init;
    int sms = sm_count[device].load(std::memory_order_acquire);
    if (!sms) {
        std::lock_guard<std::mutex> lock(init);
        sms = sm_count[device].load(std::memory_order_relaxed);
        if (!sms) {
            rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            if (rc == cudaSuccess)
                rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          multirow_rows * multirow_row_bytes);
            for (int r = 1; rc == cudaSuccess && r <= multirow_rows; ++r) {
                int blocks = 0;
                rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel,
                        multirow_warps * 32, size_t(r) * multirow_row_bytes);
                resident[device][r].store(std::max(1, blocks), std::memory_order_relaxed);
            }
            if (rc != cudaSuccess) return rc;
            sm_count[device].store(sms, std::memory_order_release);
        }
    }
    const int block_tiles = (width + 16 * multirow_warps - 1) / (16 * multirow_warps);
    int chunks = (rows + multirow_rows - 1) / multirow_rows;
    if (block_tiles * chunks < sms)
        chunks = std::max(chunks, std::min((rows + 1) / 2, (sms + block_tiles - 1) / block_tiles));
    shape.per_cta = (rows + chunks - 1) / chunks;
    shape.chunks = (rows + shape.per_cta - 1) / shape.per_cta;
    const int slots = sms * resident[device][shape.per_cta].load(std::memory_order_relaxed);
    shape.blocks = std::min(block_tiles, std::max(1, (slots + shape.chunks - 1) / shape.chunks));
    return cudaSuccess;
}

cudaError_t launch_index_scores(int mode, const uint8_t *keys, const float *queries,
        const float *weights, const int *ids, int width, int rows, float *scores, IndexFp8Query *packed, bool dense_keys) {
    if (mode == index_mode_multirow || mode == index_mode_multirow_relay || mode == index_mode_multirow_inplace) {
        // Only dense scans share keys between rows. Gathered candidate rows and
        // single rows use mode 2, which produces the same bits.
        if (dense_keys && rows >= 2 && width > 0) {
            MultirowShape shape;
            auto relay = [&](auto tag) {
                using Relay = void (*)(decltype(tag), const uint8_t *, const float *, const float *,
                                       const int *, int, int, int, float *);
                const Relay kernel = score_mma_rows;
                auto rc = multirow_shape(kernel, width, rows, shape);
                if (rc != cudaSuccess) return rc;
                kernel<<<dim3(shape.blocks, shape.chunks), multirow_warps * 32,
                         size_t(shape.per_cta) * multirow_row_bytes, ds_stream()>>>(
                    tag, keys, queries, weights, ids, width, rows, shape.per_cta, scores);
                return cudaGetLastError();
            };
            if (mode == index_mode_multirow_relay) return relay(QuadRelay<true>{});
            if (mode == index_mode_multirow_inplace) return relay(QuadRelay<false>{});
            using Multirow = void (*)(const uint8_t *, const float *, const float *,
                                      const int *, int, int, int, float *);
            const Multirow multirow = score_mma_rows;
            auto rc = multirow_shape(multirow, width, rows, shape);
            if (rc != cudaSuccess) return rc;
            score_mma_rows<<<dim3(shape.blocks, shape.chunks), multirow_warps * 32,
                             size_t(shape.per_cta) * multirow_row_bytes, ds_stream()>>>(
                keys, queries, weights, ids, width, rows, shape.per_cta, scores);
            return cudaGetLastError();
        }
        mode = 2;
    }
    if (mode >= 2) {
        constexpr int slots = mma_warps * mma_tiles * 16;
        dim3 grid((width + slots - 1) / slots, rows);
        if (index_mode_fp8(mode) && packed) {
            prepare_index_fp8<<<rows, ih*32, 0, ds_stream()>>>(queries,packed);
            auto rc = cudaGetLastError();
            if (rc != cudaSuccess) return rc;
            if (mode == 4 && dense_keys && rows >= 2) {
                constexpr int key_span = mqa_keys * mqa_key_tiles;
                dim3 mqa_grid((width+key_span-1)/key_span, (rows+mqa_queries-1)/mqa_queries);
                score_batched_mqa<<<mqa_grid, mma_warps*32, 0, ds_stream()>>>(keys,packed,weights,ids,width,rows,scores);
                rc = cudaGetLastError();
                if (rc != cudaSuccess) return rc;
                score_mma_keys<false,true><<<grid, mma_warps*32, 0, ds_stream()>>>(keys,queries,weights,ids,width,scores,packed,nullptr);
            } else {
                score_mma_keys<true><<<grid, mma_warps*32, 0, ds_stream()>>>(keys,queries,weights,ids,width,scores,packed,nullptr);
            }
        } else {
            score_mma_keys<false><<<grid, mma_warps*32, 0, ds_stream()>>>(keys,queries,weights,ids,width,scores,nullptr,nullptr);
        }
    } else if (mode == 1) {
        constexpr int slots = score_threads / 32 * 2 * score_pairs;
        dim3 grid((width + slots - 1) / slots, rows);
        // Long scans amortize the extra query loads in the smaller group.
        if (rows >= 4 && width >= 65536 && int64_t(width) * rows >= 524288)
            score_packed_keys<8><<<grid, score_threads, 0, ds_stream()>>>(keys, queries, weights, ids, width, scores);
        else
            score_packed_keys<16><<<grid, score_threads, 0, ds_stream()>>>(keys, queries, weights, ids, width, scores);
    } else {
        constexpr int slots = block / 32;
        score_keys<<<dim3((width + slots - 1) / slots, rows), block, 0, ds_stream()>>>(
            keys, queries, weights, ids, width, scores);
    }
    return cudaGetLastError();
}
