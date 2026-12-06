// Context-parallel decode indexer (`DS4_CP_INDEX=1`), stage 1a: one exchange
// per layer for every session of the step.
//
// The compressed index keys of a source are split into alternating blocks of
// `block_rows` rows: device slot p of the pair owns the blocks with
// (row / block_rows) % 2 == p. The layer owner keeps its full key history and
// scores only its own blocks; the peer scores its blocks from a persistent
// compact shard per session (local row l holds global row global_of(l)).
// Each side keeps its best 512 rank keys per row (and, at the candidate layer,
// its best 2048 block keys); the peer pushes them into the owner's candidate
// buffer and the owner selects the global winners from the union. Rank keys
// encode score order and the earlier-position tie rule and every real key is
// unique, so the merge returns exactly the unsharded selection.
//
// A batch holds the rows of every session that splits this layer. Rows are
// described by `CpRow` (uploaded by the owner before begin): query, weights,
// both key histories, the row's causal limit and its output rows. Each side
// stages its rows' inputs once, then runs a few row tiles of the unchanged
// scorer (per-row key pointers) and selectors, padded to the tile's widest row.
//
// Ordering uses the MoE peer link: begin records the owner's legacy stream
// (keys appended, queries projected, descriptors uploaded) and the peer's
// legacy stream waits on it; every peer operation (shard sync, staging,
// scoring, the push into owner memory) runs on the peer's legacy stream; end
// records the peer and the owner's legacy stream waits before the merge.
// Owner buffers read by the peer are therefore joined before the issuing call
// returns. The only owner memory the peer writes is the link's persistent
// candidate buffer; the next use's peer writes wait on the next begin, which
// follows the previous merge on the owner stream.
extern "C" int ds_moe_peer_end(PeerEvents *link);

struct CpRow {
    const float *q, *w;          // owner memory
    const uint8_t *keys;         // owner: full key history
    const uint8_t *shard;        // peer: compact shard of the peer's blocks
    int *picks;                  // owner: this row's 512 picks
    int *blocks;                 // owner: this row's 2048 blocks (candidate layer) or null
    int visible, pad;
};
struct CpSync {
    const uint8_t *src;          // owner history
    uint8_t *dst;                // peer shard
    long long from, rows;        // local rows
};

namespace {
constexpr int cp_unavailable = -1099;

__host__ __device__ inline long long cp_local_count(long long rows, long long block, int parity) {
    long long pair = 2 * block, rest = rows % pair - parity * block;
    return rows / pair * block + (rest < 0 ? 0 : rest > block ? block : rest);
}
__host__ __device__ inline long long cp_global_of(long long local, long long block, int parity) {
    return local / block * 2 * block + parity * block + local % block;
}

// Staged per-row inputs of one side: queries, weights, key pointer, limit.
struct CpStage {
    size_t q, w, keys, visible, bytes;
    explicit CpStage(int rows) {
        Layout l;
        q = l.slice<float>(size_t(rows) * ih * idim);
        w = l.slice<float>(size_t(rows) * ih);
        keys = l.slice<const uint8_t *>(rows);
        visible = l.slice<int>(rows);
        bytes = l.used;
    }
};

__global__ void cp_stage_rows(const CpRow *rows, int compact, float *q, float *w,
        const uint8_t **keys, int *visible) {
    const int r = blockIdx.x;
    const CpRow row = rows[r];
    const auto *src = reinterpret_cast<const uint4 *>(row.q);
    auto *dst = reinterpret_cast<uint4 *>(q + size_t(r) * ih * idim);
    for (int i = threadIdx.x; i < ih * idim / 4; i += blockDim.x) dst[i] = src[i];
    if (threadIdx.x < ih) w[size_t(r) * ih + threadIdx.x] = row.w[threadIdx.x];
    if (threadIdx.x == 0) {
        keys[r] = compact ? row.shard : row.keys;
        visible[r] = row.visible;
    }
}

__global__ void cp_sync_rows(const CpSync *jobs, int count, int block_rows, int parity) {
    constexpr int words = 132 / 4;
    for (int j = blockIdx.y; j < count; j += gridDim.y) {
        const CpSync s = jobs[j];
        const auto *src = reinterpret_cast<const unsigned *>(s.src);
        auto *dst = reinterpret_cast<unsigned *>(s.dst);
        for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < s.rows * words;
                i += (long long)gridDim.x * blockDim.x) {
            long long local = s.from + i / words;
            long long g = cp_global_of(local, block_rows, parity);
            dst[local * words + i % words] = src[g * words + i % words];
        }
    }
}

// One id per local column: the key row to read (the compact local row on a
// shard, the global row on a full history) or -1 beyond the row's limit.
__global__ void cp_index_ids(int *ids, const int *visible, int width, int block_rows, int parity, int compact) {
    int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    long long g = cp_global_of(col, block_rows, parity);
    ids[size_t(t) * width + col] = g < visible[t] ? (compact ? col : int(g)) : -1;
}

__global__ void cp_rank_positions(const float *scores, const int *ids, unsigned long long *rank,
        int width, int block_rows, int parity) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    size_t off = size_t(blockIdx.y) * width + col;
    rank[off] = ids[off] < 0 ? 0 : index_order(scores[off], int(cp_global_of(col, block_rows, parity)));
}

// Local eight-row blocks never straddle a shard block (block_rows % 8 == 0),
// so every local block is one global candidate block with the same rows.
__global__ void cp_rank_blocks(const float *scores, unsigned long long *rank, const int *visible_rows,
        int width, int block_rows, int parity) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    int blocks = (width + index_block - 1) / index_block;
    if (id >= blocks) return;
    int visible = visible_rows[t], local = id * index_block;
    int first = int(cp_global_of(local, block_rows, parity));
    float peak = -INFINITY;
    for (int j = 0; j < index_block && local + j < width && first + j < visible; ++j)
        peak = fmaxf(peak, scores[size_t(t) * width + local + j]);
    if (first < visible && first + index_block >= visible) peak = INFINITY;
    rank[size_t(t) * blocks + id] = first < visible ? index_order(peak, first / index_block) : 0;
}

// Copy each row's best `keep` keys (the first `avail` of a selected row) into
// its candidate slot; the rest of the slot is masked. On the peer `dst` is
// owner memory written over the peer link.
__global__ void cp_copy_top(const unsigned long long *src, int src_stride, int avail,
        unsigned long long *dst, int dst_stride, int keep) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < keep; i += blockDim.x)
        dst[size_t(t) * dst_stride + i] = i < avail ? src[size_t(t) * src_stride + i] : 0;
}

// `chronological_ids` writing each row to its session's output.
template<int Limit>
__global__ void cp_chronological(const unsigned long long *rank, const CpRow *rows, int blocks) {
    constexpr int items = Limit / block;
    using Sort = cub::BlockRadixSort<unsigned, block, items>;
    __shared__ typename Sort::TempStorage storage;
    unsigned keys[items];
    for (int j = 0; j < items; ++j) {
        auto k = rank[size_t(blockIdx.x) * Limit + threadIdx.x * items + j];
        keys[j] = k ? ~unsigned(k) : 0xffffffffu;
    }
    Sort(storage).Sort(keys);
    int *out = blocks ? rows[blockIdx.x].blocks : rows[blockIdx.x].picks;
    for (int j = 0; j < items; ++j) out[threadIdx.x * items + j] = int(keys[j]);
}

struct CpIndexLink {
    int owner, peer;
    PeerEvents *events = nullptr;
    uint8_t *peer_work = nullptr;        // peer: staging + index workspace
    size_t peer_capacity = 0;
    unsigned long long *cand = nullptr;  // owner: candidates and merged keys
    size_t cand_capacity = 0;
    bool active = false;
};

struct CpRestore {
    int dev;
    ~CpRestore() { cudaSetDevice(dev); }
};

// Candidate buffer layout for n rows: [n x 2*top] pairs, [n x top] merged,
// then with blocks [n x 2*limit] pairs and [n x limit] merged.
size_t cp_cand_words(int rows, bool blocks) {
    return size_t(rows) * 3 * (top + (blocks ? candidate_limit : 0));
}

// One row tile of one side: score the local columns of rows [row0, row0+rows)
// (padded to `width`, the tile's widest local history), keep the best `top`
// rank keys (and `candidate_limit` block keys) and copy them into the rows'
// candidate slots of this side (`half`).
int cp_tile(int dev, uint8_t *work, const CpStage &stage, uint8_t *staged, int width, int row0, int rows,
        int block_rows, int parity, int compact, unsigned long long *cand, int total_rows, int half,
        int with_blocks) {
    TRY(cudaSetDevice(dev));
    constexpr int score_mode = 2;
    const auto *q = reinterpret_cast<const float *>(staged + stage.q) + size_t(row0) * ih * idim;
    const auto *w = reinterpret_cast<const float *>(staged + stage.w) + size_t(row0) * ih;
    const auto *keys = reinterpret_cast<const uint8_t *const *>(staged + stage.keys) + row0;
    const auto *visible = reinterpret_cast<const int *>(staged + stage.visible) + row0;
    auto *pairs = cand + size_t(row0) * 2 * top + half * top;
    auto *block_pairs = cand + size_t(total_rows) * 3 * top + size_t(row0) * 2 * candidate_limit + half * candidate_limit;
    if (width == 0) {
        cp_copy_top<<<rows, block, 0, ds_stream()>>>(nullptr, 0, 0, pairs, 2 * top, top);
        TRY(cudaGetLastError());
        if (with_blocks) {
            cp_copy_top<<<rows, block, 0, ds_stream()>>>(nullptr, 0, 0, block_pairs, 2 * candidate_limit, candidate_limit);
            TRY(cudaGetLastError());
        }
        return 0;
    }
    IndexWorkspace s;
    TRY(s.plan(width, rows, score_mode, with_blocks != 0));
    auto *ids = reinterpret_cast<int *>(work + s.ids);
    auto *scores = reinterpret_cast<float *>(work + s.scores);
    auto *rank = reinterpret_cast<unsigned long long *>(work + s.ranks);
    auto *sorted = reinterpret_cast<unsigned long long *>(work + s.sorted);
    auto *offsets = reinterpret_cast<int *>(work + s.offsets);
    dim3 grid((width + block - 1) / block, rows);
    cp_index_ids<<<grid, block, 0, ds_stream()>>>(ids, visible, width, block_rows, parity, compact);
    TRY(cudaGetLastError());
    // Score mode 2 (the BF16 MMA scorer): one score per key, independent of
    // the column, the tile width and the neighbouring keys.
    constexpr int slots = mma_warps * mma_tiles * 16;
    score_mma_keys<false><<<dim3((width + slots - 1) / slots, rows), mma_warps * 32, 0, ds_stream()>>>(
        nullptr, q, w, ids, width, scores, nullptr, keys);
    TRY(cudaGetLastError());
    cp_rank_positions<<<grid, block, 0, ds_stream()>>>(scores, ids, rank, width, block_rows, parity);
    TRY(cudaGetLastError());
    auto select = [&](int stride, int keep) -> cudaError_t {
        if (use_tiled_selection(stride, rows, keep))
            return tiled_selection(rank, sorted, reinterpret_cast<unsigned long long *>(ids), stride, rows, keep);
        if (!wide_index_sort(stride, rows)) {
            index_bounds<<<(rows + block) / block, block, 0, ds_stream()>>>(offsets, stride, rows);
            auto e = cudaGetLastError();
            if (e != cudaSuccess) return e;
        }
        size_t available = s.temp_bytes;
        return sort_index_rows(work + s.temp, available, rank, sorted, stride, rows, offsets, keep);
    };
    // Same selector choice as the unsharded scan; the ranks are materialized.
    if (prompt_sampled_topk(score_mode, width, rows)) {
        TRY(sampled_selection(MaterializedRanks{rank}, rank, sorted,
                              reinterpret_cast<unsigned long long *>(ids), width, rows,
                              reinterpret_cast<unsigned long long *>(work + s.temp), offsets));
    } else {
        TRY(select(width, top));
    }
    cp_copy_top<<<rows, block, 0, ds_stream()>>>(sorted, width, std::min(width, top), pairs, 2 * top, top);
    TRY(cudaGetLastError());
    if (with_blocks) {
        int count = (width + index_block - 1) / index_block;
        cp_rank_blocks<<<dim3((count + block - 1) / block, rows), block, 0, ds_stream()>>>(
            scores, rank, visible, width, block_rows, parity);
        TRY(cudaGetLastError());
        TRY(select(count, candidate_limit));
        cp_copy_top<<<rows, block, 0, ds_stream()>>>(sorted, count, std::min(count, candidate_limit),
                                                     block_pairs, 2 * candidate_limit, candidate_limit);
        TRY(cudaGetLastError());
    }
    return 0;
}

int cp_optional(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation || status == cudaErrorPeerAccessUnsupported ||
        status == cudaErrorTooManyPeers) {
        cudaGetLastError();
        return cp_unavailable;
    }
    return int(status);
}
}  // namespace

extern "C" int ds4_cp_index_new(int owner, int peer, CpIndexLink **out) {
    int supported = 0;
    TRY(cudaDeviceCanAccessPeer(&supported, peer, owner));
    if (!supported) return cp_unavailable;
    auto *link = new (std::nothrow) CpIndexLink{owner, peer};
    if (!link) return cp_unavailable;
    *out = link;
    return 0;
}

// Bytes the link holds on the peer (staging + workspace) and on the owner.
extern "C" void ds4_cp_index_bytes(const CpIndexLink *link, size_t *peer, size_t *owner) {
    *peer = link ? link->peer_capacity : 0;
    *owner = link ? link->cand_capacity : 0;
}
extern "C" size_t ds4_cp_index_local_rows(size_t rows, int block_rows, int parity) {
    return size_t(cp_local_count((long long)rows, block_rows, parity));
}
extern "C" size_t ds4_cp_index_stage_bytes(int rows) {
    return (CpStage(rows).bytes + align - 1) / align * align;
}
extern "C" size_t ds4_cp_index_row_bytes() { return sizeof(CpRow); }
extern "C" size_t ds4_cp_index_sync_bytes() { return sizeof(CpSync); }

// Bytes the next begin will allocate on the peer and on the owner.
extern "C" void ds4_cp_index_growth(const CpIndexLink *link, size_t peer_work, int rows, int blocks,
        size_t *peer_growth, size_t *owner_growth) {
    size_t peer = ds4_cp_index_stage_bytes(rows) + peer_work;
    size_t cand = cp_cand_words(rows, blocks != 0) * sizeof(unsigned long long);
    *peer_growth = peer > link->peer_capacity ? peer : 0;
    *owner_growth = cand > link->cand_capacity ? cand : 0;
}

// Grow the link's buffers, then open the link. Growth frees the old buffers
// only after the device has drained its earlier uses.
extern "C" int ds4_cp_index_begin(CpIndexLink *link, size_t peer_work, int rows, int blocks) {
    CpRestore restore{link->owner};
    if (link->active) return int(cudaErrorInvalidValue);
    size_t peer = ds4_cp_index_stage_bytes(rows) + peer_work;
    size_t cand = cp_cand_words(rows, blocks != 0) * sizeof(unsigned long long);
    if (peer > link->peer_capacity) {
        TRY(cudaSetDevice(link->peer));
        if (link->peer_work) {
            TRY(cudaStreamSynchronize(nullptr));
            TRY(cudaFree(link->peer_work));
            link->peer_work = nullptr;
            link->peer_capacity = 0;
        }
        auto rc = cudaMalloc(&link->peer_work, peer);
        if (rc != cudaSuccess) return cp_optional(rc);
        link->peer_capacity = peer;
    }
    if (cand > link->cand_capacity) {
        TRY(cudaSetDevice(link->owner));
        if (link->cand) {
            TRY(cudaStreamSynchronize(nullptr));
            TRY(cudaFree(link->cand));
            link->cand = nullptr;
            link->cand_capacity = 0;
        }
        auto rc = cudaMalloc(&link->cand, cand);
        if (rc != cudaSuccess) return cp_optional(rc);
        link->cand_capacity = cand;
    }
    int rc = ds_moe_peer_begin(&link->events, link->owner, link->peer);
    if (rc) return cp_optional(static_cast<cudaError_t>(rc));
    link->active = true;
    return 0;
}

// Peer stream: copy the new shard rows of every session from the owner
// histories (`syncs`: owner memory, `count` entries). One launch.
extern "C" int ds4_cp_index_sync(CpIndexLink *link, const void *syncs, int count, long long max_rows,
        int block_rows, int parity) {
    CpRestore restore{link->owner};
    if (!link->active) return int(cudaErrorInvalidValue);
    if (count == 0 || max_rows == 0) return 0;
    TRY(cudaSetDevice(link->peer));
    unsigned x = unsigned(std::min<long long>((max_rows * 33 + block - 1) / block, 2048));
    cp_sync_rows<<<dim3(x, std::min(count, 65535)), block, 0, ds_stream()>>>(
        static_cast<const CpSync *>(syncs), count, block_rows, parity);
    return int(cudaGetLastError());
}

// Owner (side 0) or peer (side 1) stream: stage the rows' inputs. The peer
// reads the descriptors, queries and weights from owner memory.
extern "C" int ds4_cp_index_stage(CpIndexLink *link, int side, uint8_t *owner_staging, const void *rows,
        int count) {
    CpRestore restore{link->owner};
    if (!link->active) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(side ? link->peer : link->owner));
    CpStage stage(count);
    uint8_t *staged = side ? link->peer_work : owner_staging;
    cp_stage_rows<<<count, block, 0, ds_stream()>>>(static_cast<const CpRow *>(rows), side,
        reinterpret_cast<float *>(staged + stage.q), reinterpret_cast<float *>(staged + stage.w),
        reinterpret_cast<const uint8_t **>(staged + stage.keys), reinterpret_cast<int *>(staged + stage.visible));
    return int(cudaGetLastError());
}

// One row tile of one side. Owner: `work` is its workspace and
// `owner_staging` its staged rows; peer: both live in the link.
extern "C" int ds4_cp_index_tile(CpIndexLink *link, int side, uint8_t *work, uint8_t *owner_staging,
        int count, int row0, int rows, int width, int block_rows, int parity, int with_blocks) {
    CpRestore restore{link->owner};
    if (!link->active) return int(cudaErrorInvalidValue);
    CpStage stage(count);
    if (side) {
        uint8_t *staged = link->peer_work;
        return cp_tile(link->peer, staged + ds4_cp_index_stage_bytes(count), stage, staged, width, row0, rows,
                       block_rows, parity, 1, link->cand, count, 1, with_blocks);
    }
    return cp_tile(link->owner, work, stage, owner_staging, width, row0, rows, block_rows, parity, 0,
                   link->cand, count, 0, with_blocks);
}

// Join: the owner's legacy stream waits for every peer operation since begin.
// On a failed event submission `ds_moe_peer_end` drains the peer device.
extern "C" int ds4_cp_index_end(CpIndexLink *link) {
    CpRestore restore{link->owner};
    if (!link->active) return 0;
    link->active = false;
    return ds_moe_peer_end(link->events);
}

// Owner stream, after end: per row the best `top` of its 2 x top candidates
// in chronological order into its session's picks, and at the candidate
// layer the best 2048 blocks. Two (four) launches for the whole batch.
extern "C" int ds4_cp_index_merge(CpIndexLink *link, const void *rows, int count, int with_blocks) {
    if (link->active) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(link->owner));
    const auto *desc = static_cast<const CpRow *>(rows);
    auto *pairs = link->cand;
    auto *merged = pairs + size_t(count) * 2 * top;
    static_assert(2 * top == block * 4, "candidate merge tile");
    select_tile<4><<<dim3(1, count), block, 0, ds_stream()>>>(pairs, merged, 2 * top, 2 * top, top, top);
    TRY(cudaGetLastError());
    cp_chronological<top><<<count, block, 0, ds_stream()>>>(merged, desc, 0);
    TRY(cudaGetLastError());
    if (with_blocks) {
        auto *block_pairs = pairs + size_t(count) * 3 * top;
        auto *block_merged = block_pairs + size_t(count) * 2 * candidate_limit;
        static_assert(2 * candidate_limit == block * 16, "block merge tile");
        select_tile<16><<<dim3(1, count), block, 0, ds_stream()>>>(block_pairs, block_merged, 2 * candidate_limit,
                                                                   2 * candidate_limit, candidate_limit, candidate_limit);
        TRY(cudaGetLastError());
        cp_chronological<candidate_limit><<<count, block, 0, ds_stream()>>>(block_merged, desc, 1);
        TRY(cudaGetLastError());
    }
    return 0;
}

// Releasing the link drains both legacy streams first: the peer may still be
// writing the candidate buffer or reading owner memory.
extern "C" void ds4_cp_index_free(CpIndexLink *link) {
    if (!link) return;
    int prior = link->owner;
    cudaGetDevice(&prior);
    if (link->active) ds4_cp_index_end(link);
    if (cudaSetDevice(link->peer) == cudaSuccess) {
        cudaStreamSynchronize(nullptr);
        if (link->peer_work) cudaFree(link->peer_work);
    }
    if (cudaSetDevice(link->owner) == cudaSuccess) {
        cudaStreamSynchronize(nullptr);
        if (link->cand) cudaFree(link->cand);
    }
    ds_moe_peer_free(link->events);
    delete link;
    cudaSetDevice(prior);
}
