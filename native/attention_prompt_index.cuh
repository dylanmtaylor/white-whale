// Prompt index v2 (`WW_PROMPT_INDEX_V2`, docs/notes/prompt-indexer-v2-2026-12-08.md).
//
// A prompt tile's dense causal scan (the owner index layers 2, 8 and 14: no
// candidate positions, no candidate blocks) in internal score mode 8 (9: the
// relay without the B column permutation). Today the same tile runs mode 3:
// `index_ids`, `prepare_index_fp8`, `score_mma_keys<true>` (one CTA row per
// query row, every row gathers the same keys again) and the sampled top-512
// (sample, collect, finish, materialize, three rescue passes, chronological
// ids): eleven launches of which seven are latency-bound grids of one CTA per
// row. Here:
//
//  1. `prepare_index_fp8`, unchanged (the same packed E4M3 queries, scales
//     and round-trip flag per row).
//  2. `score_fp8_rows`: mode 3's FP8 arithmetic with one 16-key A tile per
//     warp kept in registers across up to eight rows of its CTA, and the
//     quad-relay epilogue of `WW_INDEX_SCORE_EPILOGUE=2` (mode 6). Rows
//     whose query does not round-trip through scaled E4M3 are skipped.
//  3. `score_bf16_rows_fallback`: mode 3's BF16 branch for exactly those rows
//     (every other CTA returns at once).
//  4. The radix select of `WW_INDEX_SELECT_RADIX` (`ib_hist`, `ib_rcollect`,
//     `ib_rfinish`) on the scores, with the causal ids computed in place.
//
// The causal ids of a dense row are `index_ids`' (slot k < (pos + row + 1) /
// ratio, else masked), so no ids array is written or read. Without the ids
// (4 B per key) and the sampled path's full-width 64-bit rank and sort
// buffers (16 B per key) a tile needs ~4 B per key plus a fixed ~290 KB per
// row, so the planner (`attention::prompt_v2_rows`) packs ~3.8x more rows into
// a tile of the same workspace, and every launch above covers them.
//
// Exactness against mode 3 + the sampled selection: see the doc, section 4.
// Per (row, key): the same A bytes (raw E4M3 words), the same B words (the
// packed query; mode 8 only moves a head to another B column), the same
// m16n8k32 chain k = 0..3 from zero per head group, then fmul by the query
// scale, fmul by the key scale, fmaxf(0, .), fmaf with the BF16 weight / 64
// over heads 0..31 in order from 0; masked slots are -inf. The picks are the
// ascending ids of the unique top-512 rank set, whichever exact selection
// finds it.

namespace {

constexpr int index_mode_prompt_v2 = 8, index_mode_prompt_v2_inplace = 9;
constexpr int pv2_warps = 16, pv2_rows = 8;
constexpr int pv2_fallback_ctas = 16;   // per row; only non-round-trip rows do work

// One query row in shared memory. B words: lane `slot` of head group g holds,
// for k steps 2 s and 2 s + 1, {b0, b1} of each (16 bytes, one load per two
// MMAs). Query scales and weights by head.
struct Pv2Row {
    uint4 b[ih / 8][idim / 64][32];
    float scale[ih], weight[ih];
    int compatible, pad[3];
};
static_assert(sizeof(Pv2Row) % 16 == 0, "rows stay 16-byte aligned");

template<bool Permuted>
__global__ void __launch_bounds__(pv2_warps * 32, 2)
score_fp8_rows(const uint8_t *keys, const IndexFp8Query *packed, const float *weights,
               int width, int pos, int ratio, int rows, int per_cta, float *scores) {
    extern __shared__ __align__(16) unsigned char pv2_smem[];
    auto *tile = reinterpret_cast<Pv2Row *>(pv2_smem);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int first_row = blockIdx.y * per_cta;
    const int count = min(per_cta, rows - first_row);
    if (count <= 0) return;
    // Mode 3's B words (`prepare_index_fp8`: q[h / 8][step][half][(h % 8) * 4 + tq]).
    // Target column n of group g carries head h: mode 3's own (8 g + n) in
    // place, 8 (n / 2) + 2 g + n % 2 permuted, as in mode 6.
    for (int i = threadIdx.x; i < count * ih * idim / 4; i += blockDim.x) {
        const int j = i / (ih * idim / 4), e = i % (ih * idim / 4);
        const int el = e % 4, slot = (e / 4) % 32, s = (e / 128) % 2, g = e / 256;
        const int n = slot / 4, tq = slot % 4;
        const int h = Permuted ? 8 * (n / 2) + 2 * g + n % 2 : 8 * g + n;
        reinterpret_cast<unsigned *>(&tile[j].b[g][s][slot])[el] =
            packed[first_row + j].q[h / 8][2 * s + el / 2][el % 2][(h % 8) * 4 + tq];
    }
    for (int i = threadIdx.x; i < count * ih; i += blockDim.x) {
        const int j = i / ih, h = i % ih;
        tile[j].scale[h] = packed[first_row + j].scales[h];
        tile[j].weight[h] = bf16(bf16(weights[(first_row + j) * ih + h]) / 64.f);
    }
    if (threadIdx.x < count) tile[threadIdx.x].compatible = packed[first_row + threadIdx.x].compatible;
    __syncthreads();

    // The lane's k-th head (ascending) is C element k % 2 (key `pair`) or
    // 2 + k % 2 (key `pair + 8`) of group k / 2 in both layouts.
    constexpr int run = Permuted ? 8 : 2, stages = ih / run;
    const int quad = lane % 4, pair = lane / 4;
    auto head = [&](int k) { return Permuted ? 8 * quad + k : 8 * (k / 2) + 2 * quad + k % 2; };
    const int tiles = (width + 15) / 16;
    for (int t16 = blockIdx.x * pv2_warps + warp; t16 < tiles; t16 += gridDim.x * pv2_warps) {
        const int first = t16 * 16;
        const int slot = first + lane;
        // Dense keys: every slot below width is a written key (visible to the
        // tile's last row). Lanes past the end read key 0; never committed.
        const int key = lane < 16 && slot < width ? slot : -1;
        const int lo = __shfl_sync(0xffffffffu, key, lane / 4);
        const int hi = __shfl_sync(0xffffffffu, key, lane / 4 + 8);
        // Mode 3's A registers: raw E4M3 words of the 132-byte records.
        const auto *low = reinterpret_cast<const unsigned *>(keys + size_t(max(0, lo)) * 132) + lane % 4;
        const auto *high = reinterpret_cast<const unsigned *>(keys + size_t(max(0, hi)) * 132) + lane % 4;
        unsigned a[idim / 32][4];
        #pragma unroll
        for (int k = 0; k < idim / 32; ++k) {
            a[k][0] = low[k * 8];
            a[k][1] = high[k * 8];
            a[k][2] = low[k * 8 + 4];
            a[k][3] = high[k * 8 + 4];
        }
        const float scale = key >= 0 ? *reinterpret_cast<const float *>(keys + size_t(key) * 132 + idim) : 0.f;
        const float scale_lo = __shfl_sync(0xffffffffu, scale, pair);
        const float scale_hi = __shfl_sync(0xffffffffu, scale, pair + 8);
        const int slot_lo = first + pair, slot_hi = first + pair + 8;
        for (int j = 0; j < count; ++j) {
            const Pv2Row &r = tile[j];
            if (!r.compatible) continue;   // score_bf16_rows_fallback
            const int row = first_row + j;
            // Mode 3: per group, k = 0..3 in order from zero.
            float c[ih / 8][4] = {};
            #pragma unroll
            for (int s = 0; s < idim / 64; ++s) {
                #pragma unroll
                for (int g = 0; g < ih / 8; ++g) {
                    const uint4 b = r.b[g][s][lane];
                    index_fp8_mma(a[2 * s][0], a[2 * s][1], a[2 * s][2], a[2 * s][3], b.x, b.y, c[g]);
                    index_fp8_mma(a[2 * s + 1][0], a[2 * s + 1][1], a[2 * s + 1][2], a[2 * s + 1][3], b.z, b.w, c[g]);
                }
            }
            // Mode 3's epilogue per (key, head): the query exponent first,
            // then the key scale, ReLU and the head's weight.
            float x_lo[8], x_hi[8], w[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float qs = r.scale[head(k)];
                const float d_lo = c[k / 2][k % 2] * qs, d_hi = c[k / 2][2 + k % 2] * qs;
                x_lo[k] = fmaxf(0.f, d_lo * scale_lo);
                x_hi[k] = fmaxf(0.f, d_hi * scale_hi);
                w[k] = r.weight[head(k)];
            }
            // Mode 6's relay: stage t runs on quad t % 4 over heads t run ..
            // t run + run - 1, the fmaf chain from 0 in head order.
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
                // `index_ids`' causal mask of a dense row.
                const int visible = (pos + row + 1) / ratio;
                float *out = scores + size_t(row) * width;
                if (slot_lo < width) out[slot_lo] = slot_lo < visible ? score_lo : -INFINITY;
                if (slot_hi < width) out[slot_hi] = slot_hi < visible ? score_hi : -INFINITY;
            }
        }
    }
}

// Mode 3's BF16 branch (`score_mma_keys<true>` on a row whose query does not
// round-trip through scaled E4M3), unchanged per (row, key), with the causal
// ids computed in place and a strided key loop: rows that round-trip return
// at once, so the launch is cheap when (as in practice) there are none.
__global__ void score_bf16_rows_fallback(const uint8_t *keys, const float *queries,
        const float *weights, const IndexFp8Query *packed, int width, int pos, int ratio, float *scores) {
    const int t = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (packed[t].compatible) return;
    __shared__ unsigned q[4][8][2][32];
    __shared__ float weight[ih], dots[mma_warps][ih][20];
    for (int i = threadIdx.x; i < ih * idim / 2; i += blockDim.x) {
        const int h = i / (idim / 2), k = i % (idim / 2);
        const float2 pair = reinterpret_cast<const float2 *>(queries + size_t(t) * ih * idim)[i];
        q[h / 8][k / 8][(k / 4) % 2][(h % 8) * 4 + k % 4] = fast_bf_pair(pair.x, pair.y);
    }
    if (threadIdx.x < ih)
        weight[threadIdx.x] = bf16(bf16(weights[t * ih + threadIdx.x]) / 64.f);
    __syncthreads();
    const int visible = (pos + t + 1) / ratio;
    constexpr int span = mma_tiles * mma_warps * 16;
    for (int base = blockIdx.x; base * span < width; base += gridDim.x) {
        for (int tile = 0; tile < mma_tiles; ++tile) {
            const int first = ((base * mma_tiles + tile) * mma_warps + warp) * 16;
            if (first >= width) break;
            const int slot = first + lane;
            const int id = lane < 16 && slot < width ? (slot < visible ? slot : -1) : -1;
            const int lo = __shfl_sync(0xffffffffu, id, lane / 4);
            const int hi = __shfl_sync(0xffffffffu, id, lane / 4 + 8);
            const auto *low = keys + size_t(max(0, lo)) * 132;
            const auto *high = keys + size_t(max(0, hi)) * 132;
            float c[4][4] = {};
            const auto *a = low + 2 * (lane % 4), *b = high + 2 * (lane % 4);
            #pragma unroll
            for (int k = 0; k < idim / 16; ++k) {
                unsigned a0 = index_key_pair(a + k * 16), a1 = index_key_pair(b + k * 16);
                unsigned a2 = index_key_pair(a + k * 16 + 8), a3 = index_key_pair(b + k * 16 + 8);
                #pragma unroll
                for (int g = 0; g < ih / 8; ++g)
                    fast_mma(a0, a1, a2, a3, q[g][k][0][lane], q[g][k][1][lane], c[g]);
            }
            #pragma unroll
            for (int g = 0; g < ih / 8; ++g) {
                const int h = 8 * g + 2 * (lane % 4), key = lane / 4;
                dots[warp][h][key] = c[g][0];     dots[warp][h + 1][key] = c[g][1];
                dots[warp][h][key + 8] = c[g][2]; dots[warp][h + 1][key + 8] = c[g][3];
            }
            __syncwarp();
            if (lane < 16 && slot < width) {
                float score = -INFINITY;
                if (id >= 0) {
                    const float scale = *reinterpret_cast<const float *>(keys + size_t(id) * 132 + idim);
                    score = 0.f;
                    #pragma unroll
                    for (int h = 0; h < ih; ++h)
                        score = fmaf(fmaxf(0.f, dots[warp][h][lane] * scale), weight[h], score);
                }
                scores[size_t(t) * width + slot] = score;
            }
            __syncwarp();
        }
    }
}

// Rows per CTA and grid of `score_fp8_rows`: `multirow_shape` with this
// kernel's row size (long scans keep eight rows per CTA; short ones split
// rows so the grid still covers the GPU).
struct Pv2Shape { int per_cta, chunks, blocks; };
template<class Kernel>
inline cudaError_t pv2_shape(Kernel kernel, int width, int rows, Pv2Shape &shape) {
    int device = 0;
    auto rc = cudaGetDevice(&device);
    if (rc != cudaSuccess) return rc;
    if (device < 0 || device >= 64) return cudaErrorInvalidDevice;
    static std::atomic<int> sm_count[64]{}, resident[64][pv2_rows + 1]{};
    static std::mutex init;
    int sms = sm_count[device].load(std::memory_order_acquire);
    if (!sms) {
        std::lock_guard<std::mutex> lock(init);
        sms = sm_count[device].load(std::memory_order_relaxed);
        if (!sms) {
            rc = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
            // Both instantiations are opted in at once (the table is shared).
            for (auto *k : {reinterpret_cast<const void *>(score_fp8_rows<true>),
                            reinterpret_cast<const void *>(score_fp8_rows<false>)})
                if (rc == cudaSuccess)
                    rc = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              pv2_rows * int(sizeof(Pv2Row)));
            for (int r = 1; rc == cudaSuccess && r <= pv2_rows; ++r) {
                int blocks = 0;
                rc = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, pv2_warps * 32,
                                                                   size_t(r) * sizeof(Pv2Row));
                resident[device][r].store(std::max(1, blocks), std::memory_order_relaxed);
            }
            if (rc != cudaSuccess) return rc;
            sm_count[device].store(sms, std::memory_order_release);
        }
    }
    const int block_tiles = (width + 16 * pv2_warps - 1) / (16 * pv2_warps);
    int chunks = (rows + pv2_rows - 1) / pv2_rows;
    if (block_tiles * chunks < sms)
        chunks = std::max(chunks, std::min((rows + 1) / 2, (sms + block_tiles - 1) / block_tiles));
    shape.per_cta = (rows + chunks - 1) / chunks;
    shape.chunks = (rows + shape.per_cta - 1) / shape.per_cta;
    const int slots = sms * resident[device][shape.per_cta].load(std::memory_order_relaxed);
    shape.blocks = std::min(block_tiles, std::max(1, (slots + shape.chunks - 1) / shape.chunks));
    return cudaSuccess;
}

// Workspace of one v2 tile: the radix front (per-row histograms and counters,
// zeroed per tile), the scores, the radix selection lists and the packed queries.
struct PromptV2Layout { size_t hist, counters, front, scores, sel, q8, bytes; };
inline bool prompt_v2_shape_ok(int width, int rows) {
    return width > 0 && rows > 0 && rows <= 65535 && int64_t(rows) * width <= (int64_t(1) << 31);
}
inline PromptV2Layout prompt_v2_layout(int width, int rows) {
    Layout l;
    PromptV2Layout p;
    p.hist = l.slice<unsigned>(size_t(rows) * ib_radix_bins);
    p.counters = l.slice<int>(size_t(rows) * ib_counter_words);
    p.front = l.used;
    p.scores = l.slice<float>(size_t(rows) * width);
    p.sel = l.slice<unsigned long long>(ib_radix_slots(rows, width, top));
    p.q8 = l.slice<IndexFp8Query>(rows);
    p.bytes = l.used;
    return p;
}

} // namespace

static int prompt_index_v2_bytes(int width, int rows, size_t *bytes) {
    if (!prompt_v2_shape_ok(width, rows)) return int(cudaErrorInvalidValue);
    *bytes = prompt_v2_layout(width, rows).bytes;
    return 0;
}

static int prompt_index_v2(int dev, uint8_t *work, const uint8_t *keys, const float *queries,
        const float *weights, const int *candidates, int width, int pos, int ratio, int rows,
        int *picks, int *out_blocks, int score_mode) {
    // Dense causal tiles only: candidate positions and blocks keep mode 3.
    if (candidates || out_blocks || !prompt_v2_shape_ok(width, rows) || ratio <= 0 || pos < 0 ||
        !(score_mode == index_mode_prompt_v2 || score_mode == index_mode_prompt_v2_inplace))
        return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(dev));
    const PromptV2Layout p = prompt_v2_layout(width, rows);
    auto *scores = reinterpret_cast<float *>(work + p.scores);
    auto *q8 = reinterpret_cast<IndexFp8Query *>(work + p.q8);
    TRY(cudaMemsetAsync(work, 0, p.front, ds_stream()));
    prepare_index_fp8<<<rows, ih * 32, 0, ds_stream()>>>(queries, q8);
    TRY(cudaGetLastError());
    auto score = [&](auto kernel) {
        Pv2Shape shape;
        auto rc = pv2_shape(kernel, width, rows, shape);
        if (rc != cudaSuccess) return rc;
        kernel<<<dim3(shape.blocks, shape.chunks), pv2_warps * 32, size_t(shape.per_cta) * sizeof(Pv2Row),
                 ds_stream()>>>(keys, q8, weights, width, pos, ratio, rows, shape.per_cta, scores);
        return cudaGetLastError();
    };
    TRY(score_mode == index_mode_prompt_v2 ? score(score_fp8_rows<true>) : score(score_fp8_rows<false>));
    constexpr int span = mma_tiles * mma_warps * 16;
    const int fallback = std::min(pv2_fallback_ctas, (width + span - 1) / span);
    score_bf16_rows_fallback<<<dim3(fallback, rows), mma_warps * 32, 0, ds_stream()>>>(
        keys, queries, weights, q8, width, pos, ratio, scores);
    TRY(cudaGetLastError());
    IbTable t{};
    t.count = 1;
    t.rows = rows;
    t.e[0] = IbEntry{scores, nullptr, reinterpret_cast<unsigned long long *>(work + p.sel), nullptr,
                     picks, nullptr, 0, rows, width, 0, pos, ratio};
    auto *hist = reinterpret_cast<unsigned *>(work + p.hist);
    auto *counters = reinterpret_cast<int *>(work + p.counters);
    dim3 grid((width + ib_radix_keys - 1) / ib_radix_keys, rows);
    ib_hist<false, true><<<grid, block, 0, ds_stream()>>>(t, hist);
    TRY(cudaGetLastError());
    ib_rcollect<false, true><<<grid, block, 0, ds_stream()>>>(t, hist, counters);
    TRY(cudaGetLastError());
    ib_rfinish<false, true><<<rows, block, 0, ds_stream()>>>(t, counters);
    return cudaGetLastError();
}

// Test fixture: where a v2 tile keeps its scores, and its workspace size.
extern "C" int ds4_attn_prompt_index_v2_layout(int width, int rows, size_t *scores, size_t *bytes) {
    if (!prompt_v2_shape_ok(width, rows)) return int(cudaErrorInvalidValue);
    const PromptV2Layout p = prompt_v2_layout(width, rows);
    *scores = p.scores;
    *bytes = p.bytes;
    return 0;
}
