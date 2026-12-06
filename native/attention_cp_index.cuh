// Context-parallel decode indexer, stage 1 (`DS4_CP_INDEX=1`).
//
// The compressed index keys of a source are split into alternating blocks of
// `block_rows` rows: device slot p of the pair owns the blocks with
// (row / block_rows) % 2 == p. The layer owner keeps its full key history in
// stage 1 and scores only its own blocks; the peer scores its blocks from a
// persistent compact shard (local row l holds global row global_of(l)).
// Each side keeps its best 512 rank keys per row (plus, at the candidate
// layer, its best 2048 block keys), the peer pushes them into the owner's
// candidate buffer, and the owner selects the global winners from the union.
// Rank keys encode score order and the earlier-position tie rule, and every
// real key is unique, so the union contains the unsharded winners and the
// merge returns exactly the unsharded selection.
//
// Ordering uses the MoE peer link: begin records the owner's legacy stream
// (keys appended, queries and weights projected) and the peer's legacy stream
// waits on it; every peer operation (shard sync, staging, scoring, the push
// into owner memory) runs on the peer's legacy stream; end records the peer
// and the owner's legacy stream waits before the merge. Owner buffers read by
// the peer (keys, queries, weights) are therefore joined before the issuing
// call returns. The only owner buffer the peer writes is the link's own
// persistent candidate buffer; the next use's peer writes wait on the next
// begin, which follows the previous merge on the owner stream.
extern "C" int ds_moe_peer_end(PeerEvents *link);

namespace {
constexpr int cp_unavailable = -1099;

__host__ __device__ inline long long cp_local_count(long long rows, long long block, int parity) {
    long long pair = 2 * block, rest = rows % pair - parity * block;
    return rows / pair * block + (rest < 0 ? 0 : rest > block ? block : rest);
}
__host__ __device__ inline long long cp_global_of(long long local, long long block, int parity) {
    return local / block * 2 * block + parity * block + local % block;
}

// One id per local column: the key row to read (the compact local row on a
// shard, the global row on a full history) or -1 beyond the row's causal limit.
__global__ void cp_index_ids(int *ids, int width, int pos, int ratio, int block_rows, int parity, int compact) {
    int t = blockIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    long long g = cp_global_of(col, block_rows, parity);
    ids[size_t(t) * width + col] = g < (pos + t + 1) / ratio ? (compact ? col : int(g)) : -1;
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
__global__ void cp_rank_blocks(const float *scores, unsigned long long *rank, int width, int pos, int ratio,
        int block_rows, int parity) {
    int id = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    int blocks = (width + index_block - 1) / index_block;
    if (id >= blocks) return;
    int visible = (pos + t + 1) / ratio, local = id * index_block;
    int first = int(cp_global_of(local, block_rows, parity));
    float peak = -INFINITY;
    for (int j = 0; j < index_block && local + j < width && first + j < visible; ++j)
        peak = fmaxf(peak, scores[size_t(t) * width + local + j]);
    if (first < visible && first + index_block >= visible) peak = INFINITY;
    rank[size_t(t) * blocks + id] = first < visible ? index_order(peak, first / index_block) : 0;
}

// Copy each row's best `keep` keys (the first `avail` of a selected row) into
// a candidate slot; the rest of the slot is masked. On the peer `dst` is owner
// memory written over the peer link.
__global__ void cp_copy_top(const unsigned long long *src, int src_stride, int avail,
        unsigned long long *dst, int dst_stride, int keep) {
    int t = blockIdx.x;
    for (int i = threadIdx.x; i < keep; i += blockDim.x)
        dst[size_t(t) * dst_stride + i] = i < avail ? src[size_t(t) * src_stride + i] : 0;
}

// The peer stages its tile inputs and shard rows from owner memory with
// kernels on its own stream (a peer copy on a legacy stream can hold the other
// device's legacy stream).
__global__ void cp_stage_words(const unsigned *src, unsigned *dst, size_t words) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < words; i += size_t(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}
__global__ void cp_gather_rows(const unsigned *owner_keys, unsigned *shard, long long from, long long rows,
        int block_rows, int parity) {
    constexpr int words = 132 / 4;
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < rows * words;
            i += (long long)gridDim.x * blockDim.x) {
        long long local = from + i / words;
        long long g = cp_global_of(local, block_rows, parity);
        shard[local * words + i % words] = owner_keys[g * words + i % words];
    }
}

struct CpIndexLink {
    int owner, peer;
    PeerEvents *events = nullptr;
    uint8_t *peer_work = nullptr;   // peer: staged queries/weights + index workspace
    size_t peer_capacity = 0;
    unsigned long long *cand = nullptr;  // owner: candidates and merged keys
    size_t cand_capacity = 0;
    bool active = false;
    size_t bytes() const { return peer_capacity + cand_capacity; }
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

// The tile selection shared by both sides: score the local columns, keep the
// best `top` rank keys (and `candidate_limit` block keys) per row and copy
// them into the candidate slots of rows [row0, row0 + rows).
int cp_tile(int dev, uint8_t *work, const uint8_t *keys, const float *queries, const float *weights,
        int global_width, int pos, int ratio, int rows, int block_rows, int parity, int compact,
        unsigned long long *cand, int total_rows, int row0, int half, int with_blocks, int score_mode) {
    TRY(cudaSetDevice(dev));
    const int width = int(cp_local_count(global_width, block_rows, parity));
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
    cp_index_ids<<<grid, block, 0, ds_stream()>>>(ids, width, pos, ratio, block_rows, parity, compact);
    TRY(cudaGetLastError());
    auto *q8 = size_t(width) * 2 * sizeof(*rank) >= sizeof(IndexFp8Query)
        ? reinterpret_cast<IndexFp8Query *>(rank) : nullptr;
    TRY(launch_index_scores(score_mode, keys, queries, weights, ids, width, rows, scores, q8, false));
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
            scores, rank, width, pos, ratio, block_rows, parity);
        TRY(cudaGetLastError());
        TRY(select(count, candidate_limit));
        cp_copy_top<<<rows, block, 0, ds_stream()>>>(sorted, count, std::min(count, candidate_limit),
                                                     block_pairs, 2 * candidate_limit, candidate_limit);
        TRY(cudaGetLastError());
    }
    return 0;
}

size_t cp_peer_stage_bytes(int rows) {
    return (size_t(rows) * ih * (idim + 1) * sizeof(float) + align - 1) / align * align;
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

extern "C" size_t ds4_cp_index_bytes(const CpIndexLink *link) { return link ? link->bytes() : 0; }

extern "C" size_t ds4_cp_index_local_rows(size_t rows, int block_rows, int parity) {
    return size_t(cp_local_count((long long)rows, block_rows, parity));
}

// Bytes the next begin will allocate on the peer and on the owner.
extern "C" void ds4_cp_index_growth(const CpIndexLink *link, size_t peer_work, int rows, int blocks,
        size_t *peer_growth, size_t *owner_growth) {
    size_t peer = cp_peer_stage_bytes(rows) + peer_work;
    size_t cand = cp_cand_words(rows, blocks != 0) * sizeof(unsigned long long);
    *peer_growth = peer > link->peer_capacity ? peer : 0;
    *owner_growth = cand > link->cand_capacity ? cand : 0;
}

// Grow the link's buffers, then open the link. Growth frees the old buffers
// only after both legacy streams have drained their earlier uses.
extern "C" int ds4_cp_index_begin(CpIndexLink *link, size_t peer_work, int rows, int blocks) {
    CpRestore restore{link->owner};
    if (link->active) return int(cudaErrorInvalidValue);
    size_t peer = cp_peer_stage_bytes(rows) + peer_work;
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

// Peer stream: copy shard rows [from, to) from the owner's full key history.
extern "C" int ds4_cp_index_sync(CpIndexLink *link, uint8_t *shard, const void *owner_keys,
        size_t from, size_t to, int block_rows, int parity) {
    CpRestore restore{link->owner};
    if (!link->active) return int(cudaErrorInvalidValue);
    if (to <= from) return 0;
    TRY(cudaSetDevice(link->peer));
    const auto *src = static_cast<const unsigned *>(static_cast<const Buffer *>(owner_keys)->ptr);
    long long rows = (long long)(to - from);
    unsigned grid = unsigned(std::min<long long>((rows * 33 + block - 1) / block, 4096));
    cp_gather_rows<<<grid, block, 0, ds_stream()>>>(src, reinterpret_cast<unsigned *>(shard),
                                                     (long long)from, rows, block_rows, parity);
    return int(cudaGetLastError());
}

// Owner stream: score this device's blocks of the full key history.
extern "C" int ds4_cp_index_owner_tile(CpIndexLink *link, uint8_t *work, const void *keys,
        const float *queries, const float *weights, int global_width, int pos, int ratio, int rows,
        int block_rows, int parity, int total_rows, int row0, int with_blocks, int score_mode) {
    if (!link->active) return int(cudaErrorInvalidValue);
    const auto *packed = static_cast<const uint8_t *>(static_cast<const Buffer *>(keys)->ptr);
    return cp_tile(link->owner, work, packed, queries, weights, global_width, pos, ratio, rows, block_rows,
                   parity, 0, link->cand, total_rows, row0, 0, with_blocks, score_mode);
}

// Peer stream: stage the tile's queries and weights, score the shard and push
// the best keys into the owner's candidate buffer.
extern "C" int ds4_cp_index_peer_tile(CpIndexLink *link, const uint8_t *shard, const float *queries,
        const float *weights, int global_width, int pos, int ratio, int rows, int block_rows, int parity,
        int total_rows, int row0, int with_blocks, int score_mode) {
    CpRestore restore{link->owner};
    if (!link->active) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(link->peer));
    auto *q = reinterpret_cast<float *>(link->peer_work);
    auto *w = q + size_t(rows) * ih * idim;
    size_t qwords = size_t(rows) * ih * idim, wwords = size_t(rows) * ih;
    cp_stage_words<<<unsigned(std::min<size_t>((qwords + block - 1) / block, 1024)), block, 0, ds_stream()>>>(
        reinterpret_cast<const unsigned *>(queries), reinterpret_cast<unsigned *>(q), qwords);
    TRY(cudaGetLastError());
    cp_stage_words<<<unsigned((wwords + block - 1) / block), block, 0, ds_stream()>>>(
        reinterpret_cast<const unsigned *>(weights), reinterpret_cast<unsigned *>(w), wwords);
    TRY(cudaGetLastError());
    return cp_tile(link->peer, link->peer_work + cp_peer_stage_bytes(rows), shard, q, w, global_width, pos,
                   ratio, rows, block_rows, parity, 1, link->cand, total_rows, row0, 1, with_blocks, score_mode);
}

// Join: the owner's legacy stream waits for every peer operation since begin.
extern "C" int ds4_cp_index_end(CpIndexLink *link) {
    CpRestore restore{link->owner};
    if (!link->active) return 0;
    link->active = false;
    return ds_moe_peer_end(link->events);
}

// Owner stream, after end: the best `top` of each row's 2 x top candidates in
// chronological order, and at the candidate layer the best 2048 blocks.
extern "C" int ds4_cp_index_merge(CpIndexLink *link, int rows, int *picks, int *blocks) {
    if (link->active) return int(cudaErrorInvalidValue);
    TRY(cudaSetDevice(link->owner));
    auto *pairs = link->cand;
    auto *merged = pairs + size_t(rows) * 2 * top;
    static_assert(2 * top == block * 4, "candidate merge tile");
    select_tile<4><<<dim3(1, rows), block, 0, ds_stream()>>>(pairs, merged, 2 * top, 2 * top, top, top);
    TRY(cudaGetLastError());
    chronological_ids<top><<<rows, block, 0, ds_stream()>>>(merged, top, picks);
    TRY(cudaGetLastError());
    if (blocks) {
        auto *block_pairs = pairs + size_t(rows) * 3 * top;
        auto *block_merged = block_pairs + size_t(rows) * 2 * candidate_limit;
        static_assert(2 * candidate_limit == block * 16, "block merge tile");
        select_tile<16><<<dim3(1, rows), block, 0, ds_stream()>>>(block_pairs, block_merged, 2 * candidate_limit,
                                                                  2 * candidate_limit, candidate_limit, candidate_limit);
        TRY(cudaGetLastError());
        chronological_ids<candidate_limit><<<rows, block, 0, ds_stream()>>>(block_merged, candidate_limit, blocks);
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
