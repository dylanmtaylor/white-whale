// Batched decode index selection (docs/notes/index-select-batch-2026-12-07.md).
//
// `WW_INDEX_SELECT_BATCH=1`: the top-512 selections of every session of one
// index layer run as one launch sequence. Each job (one session's scan tile,
// exactly what `device_select` passes to `ds4_attn_index_select`) keeps its
// own ids and scores, written by the unchanged per-job scorer; every selection
// kernel then covers all rows of all jobs, finding a row's job in a
// kernel-parameter table (`IbTable`, at most `ib_max_jobs` jobs).
//
// Stage 1 runs the sampled selection of `sampled_selection` per row (sample,
// merge, collect, finish, hierarchical tile rescue, chronological order).
// `WW_INDEX_SELECT_RADIX=1` (stage 2) replaces sample .. rescue with a radix
// select over the same 64-bit rank keys: a 12-bit histogram, one collect pass
// (rows' sure winners and the boundary bin), and one CTA per row that resolves
// the boundary digit by digit and writes the chronological ids.
//
// Both produce the selection of `select_index_data`: the rank keys are unique
// (the id is part of the key, zero only for masked slots), so a row's top 512
// is one set, and the output is that set's ids in ascending order with -1 for
// masked keys (`chronological_ids`). Layer 20's candidate blocks run per job
// with `select_index_blocks`, as before.
//
// Included by attention.cu after `select_index_data`, outside its anonymous
// namespace; the kernels get their own.

namespace {

constexpr int ib_max_jobs = 64;

// Rust `attention::index_batch::Job`.
struct IndexBatchJob {
    const void *keys;        // Buffer handle of the packed index keys
    const float *queries;    // rows x 32 x 128
    const float *weights;    // rows x 32
    const int *candidates;   // filtered rows: rows x 2048 candidate blocks, else null
    int *picks;              // rows x 512
    int *out_blocks;         // layer 20: rows x 2048 candidate blocks, else null
    int width, pos, ratio, rows, score_mode, pad;
};

// One rescue tile pass of `sampled_selection`: n keys -> its compact length.
__host__ __device__ inline int ib_compact(int n) {
    const int tiles = (n + sort_tile - 1) / sort_tile;
    const int last = n - (tiles - 1) * sort_tile;
    return (tiles - 1) * top + (last < top ? last : top);
}

// Sample parts of a row: 8 (wide rows, `sample_threshold<8>` + merge), 1, or
// 0 below the sampled path's 8,192-key floor (straight to tile selection).
__host__ __device__ inline int ib_parts(int width) {
    return width >= large_sample_width ? sample_parts : width >= 8192 ? 1 : 0;
}

// Stage 1 per-job scratch, in 64-bit slots: rows x [candidates (2048)],
// rows x [threshold], rows x [count], rows x [rescue ping (c1)], rows x [rescue pong (c2)].
__host__ __device__ inline void ib_rescue_dims(int width, int &c1, int &c2) {
    c1 = width > sort_tile ? ib_compact(width) : 0;
    c2 = c1 > sort_tile ? ib_compact(c1) : 0;
}
__host__ __device__ inline size_t ib_sampled_slots(int rows, int width) {
    int c1, c2;
    ib_rescue_dims(width, c1, c2);
    return size_t(rows) * (sample_size + 2 + c1 + c2);
}

// Stage 2: the first digit (bits 63..52) histogram, collected and refined.
constexpr int ib_radix_bins = 1 << 12;
constexpr int ib_digit_bins = 1 << 11;
constexpr int ib_radix_keys = 8192;       // keys per histogram / collect CTA
constexpr int ib_boundary_cap = 32768;    // boundary keys kept per row in global memory
constexpr int ib_counter_words = 4;       // per row: sure, boundary, first-digit bin, pad
__host__ __device__ inline int ib_boundary(int keys) { return keys < ib_boundary_cap ? keys : ib_boundary_cap; }
__host__ __device__ inline int ib_block_count(int width) { return (width + index_block - 1) / index_block; }
// Per job: rows x [sure winners (k)], rows x [boundary list].
__host__ __device__ inline size_t ib_radix_slots(int rows, int keys, int k) {
    return size_t(rows) * (k + ib_boundary(keys));
}

struct IbEntry {
    const float *scores;      // rows x width
    const int *ids;           // rows x width
    unsigned long long *sel;  // the job's selection scratch
    unsigned long long *bsel; // radix: the candidate-block selection's scratch
    int *picks;               // rows x top
    int *out_blocks;          // layer 20: rows x candidate_limit, else null
    int first, rows, width, parts, pos, ratio;
};
struct IbTable {
    int count, rows;
    IbEntry e[ib_max_jobs];
};
struct IbIdsEntry {
    int *ids;
    const int *candidates;
    int first, rows, width, pos, ratio, pad;
};
struct IbIdsTable {
    int count, rows;
    IbIdsEntry e[ib_max_jobs];
};

// The job owning compact row r (first rows ascending; block-uniform).
template<class Table>
__device__ inline int ib_find(const Table &t, int r) {
    int k = 0;
    while (k + 1 < t.count && t.e[k + 1].first <= r) ++k;
    return k;
}

// Stage 1 row views.
struct IbRow {
    unsigned long long *cand, *thr, *temp, *temp2;
    int *count;
};
__device__ inline IbRow ib_row(const IbEntry &e, int row) {
    int c1, c2;
    ib_rescue_dims(e.width, c1, c2);
    const size_t rows = e.rows;
    IbRow v;
    v.cand = e.sel + size_t(row) * sample_size;
    v.thr = e.sel + rows * sample_size + row;
    v.count = reinterpret_cast<int *>(e.sel + rows * (sample_size + 1)) + row;
    v.temp = e.sel + rows * (sample_size + 2) + size_t(row) * c1;
    v.temp2 = e.sel + rows * (sample_size + 2 + c1) + size_t(row) * c2;
    return v;
}
__device__ inline PositionRanks ib_ranks(const IbEntry &e, int row) {
    const size_t base = size_t(row) * e.width;
    return PositionRanks{e.scores + base, e.ids + base};
}

// `index_ids` over every job: the same candidate expansion and causal mask.
__global__ void ib_index_ids(const __grid_constant__ IbIdsTable t) {
    const int r = blockIdx.y;
    const IbIdsEntry &e = t.e[ib_find(t, r)];
    const int row = r - e.first, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= e.width) return;
    const int *blocks = e.candidates;
    int k = blocks ? blocks[row * candidate_limit + col / index_block] * index_block + col % index_block : col;
    e.ids[size_t(row) * e.width + col] = k < (e.pos + row + 1) / e.ratio ? k : -1;
}

// ---------------------------------------------------------------------------
// Stage 1: `sampled_selection` per row.

using IbSampleSort = cub::BlockRadixSort<unsigned long long, block, sample_size / block>;

// `sample_threshold<parts>`: parts == 1 sets the row threshold; parts == 8
// keeps each part's best 128 samples in the candidate row for the merge.
__global__ void ib_sample(const __grid_constant__ IbTable t) {
    __shared__ typename IbSampleSort::TempStorage storage;
    const int r = blockIdx.y;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int row = r - e.first, parts = e.parts, width = e.width;
    const IbRow v = ib_row(e, row);
    if (!parts) {
        // Below the sampled floor: every row takes the exact tile selection.
        if (!blockIdx.x && !threadIdx.x) *v.count = -1;
        return;
    }
    if (int(blockIdx.x) >= parts) return;
    const PositionRanks rank = ib_ranks(e, row);
    unsigned long long values[sample_size / block];
    for (int i = 0; i < sample_size / block; ++i) {
        int index = (i * block + threadIdx.x) * parts + blockIdx.x;
        values[i] = rank((size_t(index) * width + width / 2) / (sample_size * parts));
    }
    IbSampleSort(storage).SortDescendingBlockedToStriped(values);
    if (parts == 1) {
        int wanted = max(0, sample_size * (2 * top) / width - 1);
        if (threadIdx.x == wanted % block) *v.thr = values[wanted / block];
        if (!threadIdx.x) *v.count = 0;
    } else {
        if (threadIdx.x < keep_sample) v.cand[blockIdx.x * keep_sample + threadIdx.x] = values[0];
    }
}

// `merge_thresholds` for the rows sampled in eight parts.
__global__ void ib_merge(const __grid_constant__ IbTable t) {
    constexpr int items = sample_parts * keep_sample / block;
    using Sort = cub::BlockRadixSort<unsigned long long, block, items>;
    __shared__ typename Sort::TempStorage storage;
    const int r = blockIdx.x;
    const IbEntry &e = t.e[ib_find(t, r)];
    if (e.parts != sample_parts) return;
    const int row = r - e.first;
    const IbRow v = ib_row(e, row);
    unsigned long long values[items];
    for (int i = 0; i < items; ++i) values[i] = v.cand[i * block + threadIdx.x];
    Sort(storage).SortDescendingBlockedToStriped(values);
    int wanted = max(0, sample_parts * sample_size * (2 * top) / e.width - 1);
    if (threadIdx.x == wanted % block) *v.thr = values[wanted / block];
    if (!threadIdx.x) *v.count = 0;
}

// `collect_above_threshold`: every rank at or above the row threshold.
__global__ void ib_collect(const __grid_constant__ IbTable t) {
    const int r = blockIdx.y;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int width = e.width;
    if (!e.parts || int(blockIdx.x) * int(blockDim.x) * 4 >= width) return;
    const int row = r - e.first;
    const IbRow v = ib_row(e, row);
    const PositionRanks rank = ib_ranks(e, row);
    const int first = blockIdx.x * blockDim.x * 4 + threadIdx.x;
    const auto threshold = *v.thr;
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = first + j * blockDim.x;
        auto key = i < width ? rank(i) : 0ull;
        unsigned mask = __ballot_sync(0xffffffffu, i < width && key >= threshold);
        if (mask) {
            int offset = lane == 0 ? atomicAdd(v.count, __popc(mask)) : 0;
            offset = __shfl_sync(0xffffffffu, offset, 0) + __popc(mask & ((1u << lane) - 1));
            if ((mask & (1u << lane)) && offset < sample_size) v.cand[offset] = key;
        }
    }
}

// `finish_compact_top`: rows with 512..2048 qualifiers sort them.
__global__ void ib_finish(const __grid_constant__ IbTable t) {
    __shared__ typename IbSampleSort::TempStorage storage;
    const int r = blockIdx.x;
    const IbEntry &e = t.e[ib_find(t, r)];
    if (!e.parts) return;
    const IbRow v = ib_row(e, r - e.first);
    const int count = *v.count;
    if (count < top || count > sample_size) return;
    unsigned long long values[sample_size / block];
    for (int i = 0; i < sample_size / block; ++i) {
        int at = i * block + threadIdx.x;
        values[i] = at < count ? v.cand[at] : 0;
    }
    IbSampleSort(storage).SortDescendingBlockedToStriped(values);
    for (int i = 0; i < top / block; ++i) v.cand[i * block + threadIdx.x] = values[i];
}

// The rescue chain of `sampled_selection` for rows whose sample missed:
// pass p >= 0 keeps every 4096-key tile's best 512 (p = 0 reads the ranks,
// later passes the previous compact row); pass -1 is each row's final
// selection of at most 4096 keys into the candidate row.
__global__ void ib_rescue(const __grid_constant__ IbTable t, int pass) {
    using Sort = cub::BlockRadixSort<unsigned long long, block, sort_tile / block>;
    __shared__ typename Sort::TempStorage storage;
    const int r = blockIdx.y;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int row = r - e.first;
    const IbRow v = ib_row(e, row);
    if (e.parts) {
        const int count = *v.count;
        if (count >= top && count <= sample_size) return;
    }
    int n = e.width, p = 0;
    while ((pass < 0 || p < pass) && n > sort_tile) {
        n = ib_compact(n);
        ++p;
    }
    if (pass >= 0 && (p < pass || n <= sort_tile)) return;
    const int tiles = pass < 0 ? 1 : (n + sort_tile - 1) / sort_tile;
    if (int(blockIdx.x) >= tiles) return;
    const int first = blockIdx.x * sort_tile;
    const int count = min(sort_tile, n - first);
    const PositionRanks rank = ib_ranks(e, row);
    const unsigned long long *src = p == 0 ? nullptr : (p % 2 ? v.temp : v.temp2);
    unsigned long long keys[sort_tile / block];
    #pragma unroll
    for (int i = 0; i < sort_tile / block; ++i) {
        int j = threadIdx.x + i * block;
        keys[i] = j < count ? (src ? src[first + j] : rank(first + j)) : 0;
    }
    Sort(storage).SortDescendingBlockedToStriped(keys);
    unsigned long long *dst = pass < 0 ? v.cand : (p % 2 ? v.temp2 : v.temp) + blockIdx.x * top;
    #pragma unroll
    for (int i = 0; i < sort_tile / block; ++i) {
        int j = threadIdx.x + i * block;
        if (j < min(count, top)) dst[j] = keys[i];
    }
}

// `chronological_ids<top>` of each row's candidate row.
__global__ void ib_chrono(const __grid_constant__ IbTable t) {
    constexpr int items = top / block;
    using Sort = cub::BlockRadixSort<unsigned, block, items>;
    __shared__ typename Sort::TempStorage storage;
    const int r = blockIdx.x;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int row = r - e.first;
    const IbRow v = ib_row(e, row);
    unsigned keys[items];
    for (int j = 0; j < items; ++j) {
        int slot = threadIdx.x * items + j;
        auto k = slot < e.width ? v.cand[slot] : 0ull;
        keys[j] = k ? ~unsigned(k) : 0xffffffffu;
    }
    Sort(storage).Sort(keys);
    for (int j = 0; j < items; ++j) e.picks[size_t(row) * top + threadIdx.x * items + j] = int(keys[j]);
}

// ---------------------------------------------------------------------------
// Stage 2: radix select over the same rank keys.

using IbScan = cub::BlockScan<unsigned, block>;

// The bin holding the `need`-th largest key of a histogram (bins scanned from
// the top): keys in higher bins `above` < need <= above + h[bin]. When the
// whole histogram holds fewer than `need` keys: bin 0, above = all others.
// Every thread of the block must call; the result is in shared memory.
template<int Bins, class Load>
__device__ void ib_find_bin(Load h, unsigned need, typename IbScan::TempStorage &scan,
        int &bin, unsigned &above) {
    constexpr int per = Bins / block;
    const int hi = Bins - int(threadIdx.x) * per;
    unsigned local[per], sum = 0;
    #pragma unroll
    for (int j = 0; j < per; ++j) {
        local[j] = h(hi - 1 - j);
        sum += local[j];
    }
    unsigned run;
    IbScan(scan).ExclusiveSum(sum, run);
    #pragma unroll
    for (int j = 0; j < per; ++j) {
        if (run < need && run + local[j] >= need) {
            bin = hi - 1 - j;
            above = run;
        }
        run += local[j];
    }
    if (threadIdx.x == block - 1 && run < need) {
        bin = 0;
        above = run - local[per - 1];
    }
    __syncthreads();
}

// The keys of one row: position ranks (`rank_positions`) or, for layer 20's
// candidate blocks, block ranks (`rank_blocks`: the best visible score of
// each eight-position block; the block holding the causal boundary always
// qualifies). Both are unique except for the zero of masked keys.
// `Causal` (prompt index v2, `attention_prompt_index.cuh`): a dense causal
// row without an ids array; slot i has id i when i < visible, else it is
// masked: the ids `index_ids` writes for a dense row (no candidates).
template<bool Causal = false>
struct IbKeysT {
    const float *scores;
    const int *ids;
    int visible;
    bool blocks;
    __device__ unsigned long long operator()(int i) const {
        if constexpr (Causal) return i < visible ? index_order(scores[i], i) : 0;
        if (!blocks) {
            const int id = ids[i];
            return id < 0 ? 0 : index_order(scores[i], id);
        }
        const int first = i * index_block;
        float peak = -INFINITY;
        for (int j = first; j < min(first + index_block, visible); ++j) peak = fmaxf(peak, scores[j]);
        if (first < visible && first + index_block >= visible) peak = INFINITY;
        return first < visible ? index_order(peak, i) : 0;
    }
};
using IbKeys = IbKeysT<>;

// Radix stage per selection: K winners of n keys per row.
template<bool Blocks, bool Causal = false> struct IbRadix {
    static_assert(!(Blocks && Causal), "causal rows have no candidate blocks");
    static constexpr int k = Blocks ? candidate_limit : top;
    static constexpr int smem_keys = Blocks ? 2048 : 3072;   // boundary keys kept in shared memory
    __device__ static bool active(const IbEntry &e) { return !Blocks || e.out_blocks; }
    __device__ static int keys(const IbEntry &e) { return Blocks ? ib_block_count(e.width) : e.width; }
    __device__ static IbKeysT<Causal> source(const IbEntry &e, int row) {
        const size_t base = size_t(row) * e.width;
        return IbKeysT<Causal>{e.scores + base, Causal ? nullptr : e.ids + base, (e.pos + row + 1) / e.ratio, Blocks};
    }
    __device__ static unsigned long long *sure(const IbEntry &e, int row) {
        return (Blocks ? e.bsel : e.sel) + size_t(row) * k;
    }
    __device__ static unsigned long long *bnd(const IbEntry &e, int row) {
        return (Blocks ? e.bsel : e.sel) + size_t(e.rows) * k + size_t(row) * ib_boundary(keys(e));
    }
    __device__ static int *out(const IbEntry &e, int row) {
        return Blocks ? e.out_blocks + size_t(row) * candidate_limit : e.picks + size_t(row) * top;
    }
};

// First-digit histogram of every row (counts zeroed by the caller).
template<bool Blocks, bool Causal = false>
__global__ void ib_hist(const __grid_constant__ IbTable t, unsigned *hist) {
    using R = IbRadix<Blocks, Causal>;
    __shared__ unsigned h[ib_radix_bins];
    const int r = blockIdx.y;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int n = R::keys(e), first = blockIdx.x * ib_radix_keys;
    if (!R::active(e) || first >= n) return;
    const int end = min(first + ib_radix_keys, n);
    for (int i = threadIdx.x; i < ib_radix_bins; i += block) h[i] = 0;
    __syncthreads();
    const auto key = R::source(e, r - e.first);
    for (int i = first + threadIdx.x; i < end; i += block) atomicAdd(&h[key(i) >> 52], 1u);
    __syncthreads();
    unsigned *g = hist + size_t(r) * ib_radix_bins;
    for (int i = threadIdx.x; i < ib_radix_bins; i += block)
        if (h[i]) atomicAdd(&g[i], h[i]);
}

// Keys above the boundary bin are winners ("sure", fewer than K); keys in
// it are kept for the refinement (the count is exact even past the cap).
template<bool Blocks, bool Causal = false>
__global__ void ib_rcollect(const __grid_constant__ IbTable t, const unsigned *hist, int *counters) {
    using R = IbRadix<Blocks, Causal>;
    __shared__ typename IbScan::TempStorage scan;
    __shared__ int s_bin;
    __shared__ unsigned s_above;
    const int r = blockIdx.y;
    const IbEntry &e = t.e[ib_find(t, r)];
    const int width = R::keys(e), first = blockIdx.x * ib_radix_keys;
    if (!R::active(e) || first >= width) return;
    const unsigned *g = hist + size_t(r) * ib_radix_bins;
    ib_find_bin<ib_radix_bins>([&](int b) { return g[b]; }, R::k, scan, s_bin, s_above);
    const unsigned long long bin = s_bin;
    const int row = r - e.first;
    int *n = counters + size_t(r) * ib_counter_words;
    if (!blockIdx.x && !threadIdx.x) n[2] = s_bin;
    const auto key = R::source(e, row);
    unsigned long long *sure = R::sure(e, row), *bnd = R::bnd(e, row);
    const int cap = ib_boundary(width), lane = threadIdx.x % 32;
    for (int j = 0; j < ib_radix_keys / block; ++j) {
        const int i = first + j * block + threadIdx.x;
        const bool valid = i < width;
        const unsigned long long k = valid ? key(i) : 0;
        const unsigned long long d = k >> 52;
        const bool is_sure = valid && d > bin, is_bnd = valid && d == bin;
        const unsigned below = (1u << lane) - 1;
        unsigned mask = __ballot_sync(0xffffffffu, is_sure);
        if (mask) {
            int offset = lane == 0 ? atomicAdd(n, __popc(mask)) : 0;
            offset = __shfl_sync(0xffffffffu, offset, 0) + __popc(mask & below);
            if (is_sure) sure[offset] = k;
        }
        mask = __ballot_sync(0xffffffffu, is_bnd);
        if (mask) {
            int offset = lane == 0 ? atomicAdd(n + 1, __popc(mask)) : 0;
            offset = __shfl_sync(0xffffffffu, offset, 0) + __popc(mask & below);
            if (is_bnd && offset < cap) bnd[offset] = k;
        }
    }
}

// Refinement digits below the first 12 bits: 51..41, 40..30, 29..19, 18..8, 7..0.
__device__ inline int ib_digit_shift(int level) { return level < 4 ? 41 - 11 * level : 0; }
__device__ inline unsigned ib_digit_mask(int level) { return level < 4 ? 0x7ffu : 0xffu; }

// One row: resolve the boundary bin to the exact `need` best keys (digits of
// 11 bits below the first 12; a digit whose bin holds exactly the remaining
// need ends early), then sort the K ids chronologically.
template<bool Blocks, bool Causal = false>
__global__ void ib_rfinish(const __grid_constant__ IbTable t, const int *counters) {
    using R = IbRadix<Blocks, Causal>;
    constexpr int K = R::k, items = K / block;
    using Sort = cub::BlockRadixSort<unsigned, block, items>;
    __shared__ union {
        typename IbScan::TempStorage scan;
        typename Sort::TempStorage sort;
    } storage;
    __shared__ unsigned long long keys[R::smem_keys];
    __shared__ unsigned h[ib_digit_bins];
    __shared__ unsigned out[K];
    __shared__ int s_bin, s_taken;
    __shared__ unsigned s_above;
    const int r = blockIdx.x;
    const IbEntry &e = t.e[ib_find(t, r)];
    if (!R::active(e)) return;
    const int row = r - e.first, width = R::keys(e);
    const int *n = counters + size_t(r) * ib_counter_words;
    const int sure_count = n[0], bnd_count = n[1];
    const unsigned long long bin = unsigned(n[2]);
    const int selected = min(width, K);
    const int need = selected - sure_count;
    const unsigned long long *sure = R::sure(e, row), *bnd = R::bnd(e, row);
    const auto key = R::source(e, row);
    const int cap = ib_boundary(width);
    const bool in_smem = bnd_count <= R::smem_keys, in_bnd = bnd_count <= cap;
    if (in_smem)
        for (int i = threadIdx.x; i < bnd_count; i += block) keys[i] = bnd[i];
    // Masked slots (key 0, the only keys that can be equal) and padding stay
    // -1; only nonzero winners are written.
    for (int i = threadIdx.x; i < K; i += block) out[i] = 0xffffffffu;
    __syncthreads();
    for (int i = threadIdx.x; i < sure_count; i += block) out[i] = ~unsigned(sure[i]);
    if (!threadIdx.x) s_taken = 0;
    __syncthreads();
    // Visit every boundary key: shared memory, the global list, or (past
    // the list's capacity) the row filtered by its first digit.
    auto visit = [&](auto fn) {
        if (in_smem) {
            for (int i = threadIdx.x; i < bnd_count; i += block) fn(keys[i]);
        } else if (in_bnd) {
            for (int i = threadIdx.x; i < bnd_count; i += block) fn(bnd[i]);
        } else {
            for (int i = threadIdx.x; i < width; i += block) {
                const unsigned long long k = key(i);
                if ((k >> 52) == bin) fn(k);
            }
        }
    };
    unsigned long long cutoff = 0;   // every nonzero boundary key >= cutoff wins
    if (need < bnd_count) {
        unsigned long long prefix = bin << 52, mask = 0xfffull << 52;
        unsigned remaining = need;
        for (int level = 0; level < 5; ++level) {
            const int shift = ib_digit_shift(level);
            const unsigned digit = ib_digit_mask(level);
            for (int i = threadIdx.x; i < ib_digit_bins; i += block) h[i] = 0;
            __syncthreads();
            visit([&](unsigned long long k) {
                if ((k & mask) == prefix) atomicAdd(&h[(k >> shift) & digit], 1u);
            });
            __syncthreads();
            ib_find_bin<ib_digit_bins>([&](int b) { return h[b]; }, remaining, storage.scan, s_bin, s_above);
            const unsigned d = s_bin;
            remaining -= s_above;
            prefix |= (unsigned long long)d << shift;
            mask |= (unsigned long long)digit << shift;
            const unsigned bucket = h[d];
            __syncthreads();
            if (bucket == remaining) break;
        }
        cutoff = prefix;
    }
    visit([&](unsigned long long k) {
        if (k && k >= cutoff) {
            const int slot = sure_count + atomicAdd(&s_taken, 1);
            if (slot < K) out[slot] = ~unsigned(k);
        }
    });
    __syncthreads();
    unsigned ids[items];
    for (int j = 0; j < items; ++j) ids[j] = out[threadIdx.x * items + j];
    Sort(storage.sort).Sort(ids);
    int *dst = R::out(e, row);
    for (int j = 0; j < items; ++j) dst[threadIdx.x * items + j] = int(ids[j]);
}

// ---------------------------------------------------------------------------
// Host side.

struct IbJobLayout {
    size_t ids, scores, sel, bsel, rank, sorted, offsets, temp, temp_bytes;
};
// Radix: front = per-row histograms and counters (zeroed per batch), the
// second set for the candidate blocks when any job writes them.
struct IbPlan {
    size_t hist = 0, counters = 0, bhist = 0, bcounters = 0, front = 0, bytes = 0;
    int rows = 0, max_width = 0;
    bool blocks = false;
    IbJobLayout job[ib_max_jobs];
};

inline cudaError_t ib_plan(const IndexBatchJob *jobs, int count, bool radix, IbPlan &p) {
    if (!jobs || count <= 0 || count > ib_max_jobs) return cudaErrorInvalidValue;
    int rows = 0, max_width = 0;
    for (int k = 0; k < count; ++k) {
        const auto &j = jobs[k];
        if (j.rows <= 0 || j.width <= 0 || j.ratio <= 0 || j.pos < 0 || !j.keys || !j.picks ||
            index_mode_fp8(j.score_mode) || int64_t(j.rows) * j.width > (int64_t(1) << 31) ||
            rows > 65535 - j.rows)
            return cudaErrorInvalidValue;
        rows += j.rows;
        max_width = std::max(max_width, j.width);
        p.blocks |= j.out_blocks != nullptr;
    }
    Layout l;
    p.rows = rows;
    p.max_width = max_width;
    if (radix) {
        p.hist = l.slice<unsigned>(size_t(rows) * ib_radix_bins);
        p.counters = l.slice<int>(size_t(rows) * ib_counter_words);
        if (p.blocks) {
            p.bhist = l.slice<unsigned>(size_t(rows) * ib_radix_bins);
            p.bcounters = l.slice<int>(size_t(rows) * ib_counter_words);
        }
    }
    p.front = l.used;
    for (int k = 0; k < count; ++k) {
        const auto &j = jobs[k];
        auto &o = p.job[k];
        const size_t n = size_t(j.rows) * j.width;
        o.ids = l.slice<int>(n);
        o.scores = l.slice<float>(n);
        o.sel = l.slice<unsigned long long>(radix ? ib_radix_slots(j.rows, j.width, top)
                                                  : ib_sampled_slots(j.rows, j.width));
        o.bsel = o.rank = o.sorted = o.offsets = o.temp = o.temp_bytes = 0;
        if (j.out_blocks && radix) {
            o.bsel = l.slice<unsigned long long>(ib_radix_slots(j.rows, ib_block_count(j.width), candidate_limit));
        } else if (j.out_blocks) {
            const int blocks = (j.width + index_block - 1) / index_block;
            o.rank = l.slice<unsigned long long>(size_t(j.rows) * blocks);
            o.sorted = l.slice<unsigned long long>(size_t(j.rows) * blocks);
            o.offsets = l.slice<int>(j.rows + 1);
            if (!use_tiled_selection(blocks, j.rows, candidate_limit)) {
                auto e = sort_index_rows(nullptr, o.temp_bytes, nullptr, nullptr, blocks, j.rows, nullptr,
                                         candidate_limit);
                if (e != cudaSuccess) return e;
            }
            o.temp = l.slice<uint8_t>(o.temp_bytes);
        }
    }
    p.bytes = l.used;
    return cudaSuccess;
}

} // namespace

extern "C" size_t ds4_attn_index_batch_job_bytes() { return sizeof(IndexBatchJob); }
extern "C" int ds4_attn_index_batch_max_jobs() { return ib_max_jobs; }

// Bytes of one batch's workspace (`flags` bit 0: radix).
extern "C" int ds4_attn_index_batch_bytes(const IndexBatchJob *jobs, int count, int flags, size_t *bytes) {
    IbPlan p;
    TRY(ib_plan(jobs, count, flags & 1, p));
    *bytes = p.bytes;
    return 0;
}

// Test fixture: where each job's ids and scores live in the workspace.
extern "C" int ds4_attn_index_batch_offsets(const IndexBatchJob *jobs, int count, int flags,
        size_t *ids, size_t *scores) {
    IbPlan p;
    TRY(ib_plan(jobs, count, flags & 1, p));
    for (int k = 0; k < count; ++k) {
        ids[k] = p.job[k].ids;
        scores[k] = p.job[k].scores;
    }
    return 0;
}

// Select the top 512 of every row of `count` jobs (and layer 20's candidate
// blocks) on `dev`'s stream. `flags` bit 0: radix select (stage 2); bit 1:
// the ids and scores are already in place (fixture: no ids, no scorer).
extern "C" int ds4_attn_index_batch(int dev, uint8_t *work, const IndexBatchJob *jobs, int count, int flags) {
    TRY(cudaSetDevice(dev));
    const bool radix = flags & 1, prepared = flags & 2;
    IbPlan p;
    TRY(ib_plan(jobs, count, radix, p));
    IbTable t{};
    IbIdsTable it{};
    t.count = it.count = count;
    t.rows = it.rows = p.rows;
    bool merged = false;
    int collect_blocks = 0, first = 0;
    for (int k = 0; k < count; ++k) {
        const auto &j = jobs[k];
        const auto &o = p.job[k];
        auto *ids = reinterpret_cast<int *>(work + o.ids);
        t.e[k] = IbEntry{reinterpret_cast<const float *>(work + o.scores), ids,
                         reinterpret_cast<unsigned long long *>(work + o.sel),
                         o.bsel ? reinterpret_cast<unsigned long long *>(work + o.bsel) : nullptr,
                         j.picks, j.out_blocks, first, j.rows, j.width, ib_parts(j.width), j.pos, j.ratio};
        it.e[k] = IbIdsEntry{ids, j.candidates, first, j.rows, j.width, j.pos, j.ratio, 0};
        merged |= t.e[k].parts == sample_parts;
        if (t.e[k].parts) collect_blocks = std::max(collect_blocks, (j.width + block * 4 - 1) / (block * 4));
        first += j.rows;
    }
    const int rows = p.rows;
    if (radix && p.front) TRY(cudaMemsetAsync(work, 0, p.front, ds_stream()));
    if (!prepared) {
        ib_index_ids<<<dim3((p.max_width + block - 1) / block, rows), block, 0, ds_stream()>>>(it);
        TRY(cudaGetLastError());
        for (int k = 0; k < count; ++k) {
            const auto &j = jobs[k];
            const auto *packed = static_cast<const uint8_t *>(static_cast<const Buffer *>(j.keys)->ptr);
            TRY(launch_index_scores(j.score_mode, packed, j.queries, j.weights,
                                    reinterpret_cast<int *>(work + p.job[k].ids), j.width, j.rows,
                                    reinterpret_cast<float *>(work + p.job[k].scores), nullptr,
                                    j.candidates == nullptr));
        }
    }
    if (radix) {
        auto *hist = reinterpret_cast<unsigned *>(work + p.hist);
        auto *counters = reinterpret_cast<int *>(work + p.counters);
        dim3 grid((p.max_width + ib_radix_keys - 1) / ib_radix_keys, rows);
        ib_hist<false><<<grid, block, 0, ds_stream()>>>(t, hist);
        TRY(cudaGetLastError());
        ib_rcollect<false><<<grid, block, 0, ds_stream()>>>(t, hist, counters);
        TRY(cudaGetLastError());
        ib_rfinish<false><<<rows, block, 0, ds_stream()>>>(t, counters);
        TRY(cudaGetLastError());
        if (p.blocks) {
            auto *bhist = reinterpret_cast<unsigned *>(work + p.bhist);
            auto *bcounters = reinterpret_cast<int *>(work + p.bcounters);
            dim3 bgrid((ib_block_count(p.max_width) + ib_radix_keys - 1) / ib_radix_keys, rows);
            ib_hist<true><<<bgrid, block, 0, ds_stream()>>>(t, bhist);
            TRY(cudaGetLastError());
            ib_rcollect<true><<<bgrid, block, 0, ds_stream()>>>(t, bhist, bcounters);
            TRY(cudaGetLastError());
            ib_rfinish<true><<<rows, block, 0, ds_stream()>>>(t, bcounters);
            TRY(cudaGetLastError());
        }
        return 0;
    } else {
        ib_sample<<<dim3(sample_parts, rows), block, 0, ds_stream()>>>(t);
        TRY(cudaGetLastError());
        if (merged) {
            ib_merge<<<rows, block, 0, ds_stream()>>>(t);
            TRY(cudaGetLastError());
        }
        if (collect_blocks) {
            ib_collect<<<dim3(collect_blocks, rows), block, 0, ds_stream()>>>(t);
            TRY(cudaGetLastError());
        }
        ib_finish<<<rows, block, 0, ds_stream()>>>(t);
        TRY(cudaGetLastError());
        // Tile passes: as many as the widest row needs, each as wide as its
        // widest row at that pass. Rows outside a pass return at once.
        for (int pass = 0;; ++pass) {
            int tiles = 0;
            for (int k = 0; k < count; ++k) {
                int n = jobs[k].width;
                for (int q = 0; q < pass && n > sort_tile; ++q) n = ib_compact(n);
                if (n > sort_tile) tiles = std::max(tiles, (n + sort_tile - 1) / sort_tile);
            }
            if (!tiles) break;
            ib_rescue<<<dim3(tiles, rows), block, 0, ds_stream()>>>(t, pass);
            TRY(cudaGetLastError());
        }
        ib_rescue<<<dim3(1, rows), block, 0, ds_stream()>>>(t, -1);
        TRY(cudaGetLastError());
        ib_chrono<<<rows, block, 0, ds_stream()>>>(t);
        TRY(cudaGetLastError());
    }
    for (int k = 0; k < count; ++k) {
        const auto &j = jobs[k];
        if (!j.out_blocks) continue;
        const auto &o = p.job[k];
        TRY(select_index_blocks(reinterpret_cast<const float *>(work + o.scores),
                                reinterpret_cast<unsigned long long *>(work + o.rank),
                                reinterpret_cast<unsigned long long *>(work + o.sorted),
                                reinterpret_cast<unsigned long long *>(work + o.ids),
                                reinterpret_cast<int *>(work + o.offsets), work + o.temp, o.temp_bytes,
                                j.width, j.pos, j.ratio, j.rows, j.out_blocks));
    }
    return 0;
}

// Test fixture: today's selection (`select_scored`) on given device ids and
// scores (`rows` x `width` each) in a `ds4_attn_scan_bytes` workspace.
extern "C" int ds4_attn_index_select_scored(int dev, uint8_t *work, const int *ids, const float *scores,
        int width, int pos, int ratio, int rows, int *picks, int *out_blocks, int score_mode) {
    TRY(cudaSetDevice(dev));
    IndexWorkspace s;
    TRY(s.plan(width, rows, score_mode, out_blocks != nullptr));
    const size_t n = size_t(rows) * width;
    TRY(cudaMemcpyAsync(work + s.ids, ids, n * sizeof(int), cudaMemcpyDeviceToDevice, ds_stream()));
    TRY(cudaMemcpyAsync(work + s.scores, scores, n * sizeof(float), cudaMemcpyDeviceToDevice, ds_stream()));
    return select_scored(work, s, width, pos, ratio, rows, picks, out_blocks, score_mode);
}
