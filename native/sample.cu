#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <curand_kernel.h>
#include <climits>
#include <new>

// Negative IDs propagate nonfinite logits. Equal scores prefer the smaller token.
struct Winner { float value; int id; };
__device__ Winner best(Winner a, Winner b) {
    if (a.id < 0 || b.id < 0) return {0.f,-1};
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}
__device__ Winner warp_best(Winner v) {
    for(int d=16; d; d/=2) {
        Winner n{__shfl_down_sync(0xffffffff,v.value,d),__shfl_down_sync(0xffffffff,v.id,d)};
        v=best(v,n);
    }
    return v;
}
__device__ void block_best(Winner v, Winner *out, float *id_out) {
    __shared__ Winner warps[8];
    v=warp_best(v);
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=v;
    __syncthreads();
    if (threadIdx.x<32) {
        v=threadIdx.x<8 ? warps[threadIdx.x] : Winner{-INFINITY,INT_MAX};
        v=warp_best(v);
        if (threadIdx.x==0) {
            if (out) *out=v;
            if (id_out) *id_out=float(v.id);
        }
    }
}
// One block's winner over its 256 columns of one row (`row_scores` = the
// row's first column). Column i is vocabulary id `offset + i`; `row` is the
// row within the selection call (the Gumbel key's second word). Shared by
// `score_parts` (one call = one row range) and `score_rows` (the batched
// split selection), so both compute every score with the same operations.
template<bool Sample>
__device__ __forceinline__ void score_block(const float *row_scores, Winner *out, int cols, int offset, unsigned row,
                                            float temperature, unsigned long long seed) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Winner v{-INFINITY,INT_MAX};
    if (i<cols) {
        int id=offset+i;
        float s=row_scores[i];
        if constexpr(Sample) {
            uint4 bits=curand_Philox4x32_10(make_uint4(id,row,0,0),make_uint2(unsigned(seed),unsigned(seed>>32)));
            // Midpoints of 2^23 bins, strictly inside (0,1) in binary32.
            float u=(float(bits.x>>9)+0.5f)*0x1p-23f;
            float noise=logf(-logf(u));
            s=temperature>=1.f ? s/temperature-noise : s-temperature*noise;
        }
        v={s,isfinite(s)?id:-1};
    }
    block_best(v,out,nullptr);
}
// One winner per 256 columns of `cols` columns per row (row stride `stride`).
// Column i is vocabulary id `offset + i`: the full-vocabulary call passes
// (vocab, vocab, 0); a tensor-parallel half (`WW_SPLIT_ARGMAX`) passes its
// half width, the half width and its first id. The Gumbel key is the global
// id, so a half scores every column exactly as the full call does.
template<bool Sample>
__global__ void score_parts(const float *scores, Winner *parts, int cols, int stride, int offset,
                            float temperature, unsigned long long seed) {
    score_block<Sample>(scores+size_t(blockIdx.y)*stride,&parts[size_t(blockIdx.y)*gridDim.x+blockIdx.x],
                        cols,offset,blockIdx.y,temperature,seed);
}
__global__ void finish_parts(const Winner *parts,int count,float *ids) {
    Winner w{-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<count;i+=blockDim.x)
        w=best(w,parts[size_t(blockIdx.x)*count+i]);
    block_best(w,nullptr,ids+blockIdx.x);
}
extern "C" int ds4_argmax(int device,const float *logits,float *scratch,float *ids,int rows,int cols) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(cols+255)/256;
    score_parts<false><<<dim3(parts,rows), 256, 0, ds_stream()>>>(logits,(Winner*)scratch,cols,cols,0,0,0);
    e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    finish_parts<<<rows, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids);
    return cudaGetLastError();
}

extern "C" int ds4_sample(int device,const float *logits,float *scratch,float *ids,int rows,int cols,float temperature,unsigned long long seed) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(cols+255)/256;
    score_parts<true><<<dim3(parts,rows), 256, 0, ds_stream()>>>(logits,(Winner*)scratch,cols,cols,0,temperature,seed);
    e=cudaGetLastError(); if(e!=cudaSuccess)return e;
    finish_parts<<<rows, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids); return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// `WW_SPLIT_ARGMAX` (docs/notes/split-argmax-2026-12-07.md): the vocabulary head is
// tensor-parallel (owner: ids [0, half), peer: ids [half, 2*half)). Instead of
// copying the peer's logits half to the owner and reducing the interleaved
// rows, each GPU reduces its own half with `score_parts` (global ids, the same
// Gumbel key), only the peer's per-block winners cross the link, and the
// owner merges both lists. `best` is a total order on (value desc, id asc)
// with an absorbing invalid id, so the winner does not depend on the
// partition: the merged id equals `ds4_argmax` / `ds4_sample` of the full row.
//
// Ordering (no host sync; persistent buffers, events like the TP wires), once
// per call over every row of every session in it (`ds4_split_select_batch`):
//   owner legacy: record `start`
//   peer legacy:  wait `start`; score_rows(peer half) -> peer_parts; record `peer_done`
//   owner copy:   wait `peer_done`; peer_parts -> landing (P2P); record `landed`
//   owner legacy: score_rows(owner half) -> home_parts; wait `landed`; finish_split
// `start` orders the peer's rewrite of `peer_parts` (and through `peer_done`
// the copy's rewrite of `landing`) after the previous call's copy and merge.
struct SplitSelect {
    int home = -1, peer = -1, max_rows = 0, half = 0;
    cudaEvent_t start = nullptr, peer_done = nullptr, landed = nullptr;
    cudaStream_t copy = nullptr;
    Winner *home_parts = nullptr, *peer_parts = nullptr, *landing = nullptr;
};
static int split_parts(int half) { return (half+255)/256; }

// Merge the owner's and the peer's per-block winners of one row. The two
// lists are reduced separately and combined with `best` (the full reduction
// is the same function of the multiset). `WrongTie` (tests only) combines the
// two half winners preferring the larger id on equal values: the negative
// control of the identity test.
template<bool WrongTie>
__global__ void finish_split(const Winner *home, int home_count, const Winner *peer, int peer_count, float *ids) {
    __shared__ Winner halves[2];
    Winner w{-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<home_count;i+=blockDim.x)
        w=best(w,home[size_t(blockIdx.x)*home_count+i]);
    block_best(w,&halves[0],nullptr);
    __syncthreads();
    w={-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<peer_count;i+=blockDim.x)
        w=best(w,peer[size_t(blockIdx.x)*peer_count+i]);
    block_best(w,&halves[1],nullptr);
    __syncthreads();
    if (threadIdx.x==0) {
        Winner h=halves[0], p=halves[1], r;
        if constexpr(WrongTie)
            r=(h.id<0||p.id<0) ? Winner{0.f,-1} : (p.value>=h.value ? p : h);
        else
            r=best(h,p);
        ids[blockIdx.x]=float(r.id);
    }
}

extern "C" void ds4_split_free(SplitSelect *s) {
    if (!s) return;
    int current=0;
    cudaGetDevice(&current);
    if (s->home>=0) {
        cudaSetDevice(s->home);
        if (s->copy) { cudaStreamSynchronize(s->copy); cudaStreamDestroy(s->copy); }
        if (s->start) cudaEventDestroy(s->start);
        if (s->landed) cudaEventDestroy(s->landed);
        if (s->home_parts) cudaFree(s->home_parts);
        if (s->landing) cudaFree(s->landing);
    }
    if (s->peer>=0) {
        cudaSetDevice(s->peer);
        if (s->peer_done) cudaEventDestroy(s->peer_done);
        if (s->peer_parts) cudaFree(s->peer_parts);
    }
    delete s;
    cudaSetDevice(current);
}

// Persistent state for one (owner, peer) pair: `max_rows` rows of a head
// whose halves are `half` columns wide. Plain cudaMalloc, never pooled.
extern "C" int ds4_split_new(int home, int peer, int max_rows, int half, SplitSelect **out) {
    if (!out || max_rows<=0 || half<=0) return int(cudaErrorInvalidValue);
    auto *s=new (std::nothrow) SplitSelect;
    if (!s) return int(cudaErrorMemoryAllocation);
    s->home=home; s->peer=peer; s->max_rows=max_rows; s->half=half;
    const size_t bytes=size_t(max_rows)*split_parts(half)*sizeof(Winner);
    cudaError_t e=cudaSetDevice(home);
    if (e==cudaSuccess) e=cudaEventCreateWithFlags(&s->start,cudaEventDisableTiming);
    if (e==cudaSuccess) e=cudaEventCreateWithFlags(&s->landed,cudaEventDisableTiming);
    if (e==cudaSuccess) e=cudaStreamCreateWithFlags(&s->copy,cudaStreamNonBlocking);
    if (e==cudaSuccess) e=cudaMalloc((void**)&s->home_parts,bytes);
    if (e==cudaSuccess) e=cudaMalloc((void**)&s->landing,bytes);
    if (e==cudaSuccess) e=cudaSetDevice(peer);
    if (e==cudaSuccess) e=cudaEventCreateWithFlags(&s->peer_done,cudaEventDisableTiming);
    if (e==cudaSuccess) e=cudaMalloc((void**)&s->peer_parts,bytes);
    if (e!=cudaSuccess) { ds4_split_free(s); cudaSetDevice(home); return int(e); }
    *out=s;
    return int(cudaSetDevice(home));
}

#define SPLIT_TRY(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) return int(e_); } while (0)

// Sessions one batched selection handles (`SplitRows` travels as a kernel
// parameter: 4 + 64 * 20 bytes, well inside the 4 KiB parameter limit).
#define SPLIT_MAX_SESSIONS 64
// The batched selection's per-session table. Session k owns the compact
// rows [first[k], first[k] + rows_k) of the call (its winners, its ids) and
// reads the logits rows [src[k], src[k] + rows_k) of the halves.
// `temperature[k]` 0 is the argmax, otherwise the Gumbel-max draw of
// `ds4_sample` with `seed[k]`; the Gumbel key's row is the row within the
// session (as one `ds4_sample` call per session).
struct SplitRows {
    int count;
    int first[SPLIT_MAX_SESSIONS];
    int src[SPLIT_MAX_SESSIONS];
    float temperature[SPLIT_MAX_SESSIONS];
    unsigned long long seed[SPLIT_MAX_SESSIONS];
};
// `score_parts` over the rows of several sessions in one launch: grid.y =
// every compact row of the call; each block finds its session (block-uniform,
// so the `__syncthreads` inside `block_best` stay uniform) and scores its
// 256 columns with that session's temperature and seed.
__global__ void score_rows(const float *scores, Winner *parts, int cols, int stride, int offset, SplitRows t) {
    const int r=blockIdx.y;
    int k=0;
    while (k+1<t.count && t.first[k+1]<=r) ++k;
    const int local=r-t.first[k];
    const float *row=scores+size_t(t.src[k]+local)*stride;
    Winner *out=&parts[size_t(r)*gridDim.x+blockIdx.x];
    if (t.temperature[k]!=0.f)
        score_block<true>(row,out,cols,offset,unsigned(local),t.temperature[k],t.seed[k]);
    else
        score_block<false>(row,out,cols,offset,unsigned(local),0.f,0);
}

// Token ids of the rows of `sessions` sessions whose logits are split in two
// halves: `home_logits` ([N, half] on the owner) holds ids [0, half),
// `peer_logits` ([N, half] on the peer) ids [half, 2*half); session k selects
// logits rows [src_row[k], src_row[k] + rows[k]) with `temperature[k]` /
// `seed[k]` into `ids[first_k ..]`, first_k = rows[0] + ... + rows[k-1].
// ONE peer launch over every row of every session, ONE candidate copy, ONE
// `landed`, ONE owner launch and ONE `finish_split` per call, whatever the
// session count (the per-session form put one event round trip per session
// on the step tail). Ends on the owner. Ordering as described above.
extern "C" int ds4_split_select_batch(SplitSelect *s, const float *home_logits, const float *peer_logits,
                                      int sessions, const int *src_row, const int *rows,
                                      const float *temperature, const unsigned long long *seed,
                                      float *ids, int wrong_tie) {
    if (!s || sessions<=0 || sessions>SPLIT_MAX_SESSIONS || !src_row || !rows || !temperature || !seed)
        return int(cudaErrorInvalidValue);
    SplitRows t{};
    t.count=sessions;
    int total=0;
    for (int k=0;k<sessions;++k) {
        if (rows[k]<=0 || src_row[k]<0 || rows[k]>s->max_rows-total) return int(cudaErrorInvalidValue);
        t.first[k]=total; t.src[k]=src_row[k]; t.temperature[k]=temperature[k]; t.seed[k]=seed[k];
        total+=rows[k];
    }
    const int half=s->half, parts=split_parts(half);
    auto enqueue=[&]() -> int {
        SPLIT_TRY(cudaSetDevice(s->home));
        SPLIT_TRY(cudaEventRecord(s->start,ds_stream()));
        SPLIT_TRY(cudaSetDevice(s->peer));
        SPLIT_TRY(cudaStreamWaitEvent(ds_stream(),s->start,0));
        score_rows<<<dim3(parts,total),256,0,ds_stream()>>>(peer_logits,s->peer_parts,half,half,half,t);
        SPLIT_TRY(cudaGetLastError());
        SPLIT_TRY(cudaEventRecord(s->peer_done,ds_stream()));
        SPLIT_TRY(cudaSetDevice(s->home));
        SPLIT_TRY(cudaStreamWaitEvent(s->copy,s->peer_done,0));
        SPLIT_TRY(cudaMemcpyPeerAsync(s->landing,s->home,s->peer_parts,s->peer,
                                      size_t(total)*parts*sizeof(Winner),s->copy));
        SPLIT_TRY(cudaEventRecord(s->landed,s->copy));
        score_rows<<<dim3(parts,total),256,0,ds_stream()>>>(home_logits,s->home_parts,half,half,0,t);
        SPLIT_TRY(cudaGetLastError());
        SPLIT_TRY(cudaStreamWaitEvent(ds_stream(),s->landed,0));
        if (wrong_tie)
            finish_split<true><<<total,256,0,ds_stream()>>>(s->home_parts,parts,s->landing,parts,ids);
        else
            finish_split<false><<<total,256,0,ds_stream()>>>(s->home_parts,parts,s->landing,parts,ids);
        return int(cudaGetLastError());
    };
    int result=enqueue();
    if (result!=0) {
        // As ds_tp_project: nothing queued may outlive an error return.
        cudaSetDevice(s->peer); cudaDeviceSynchronize();
        cudaSetDevice(s->home); cudaDeviceSynchronize();
    }
    return result;
}

// One session: `rows` rows of split logits (the halves' first row is the
// session's first row) with one temperature and seed. The batched call with
// one session.
extern "C" int ds4_split_select(SplitSelect *s, const float *home_logits, const float *peer_logits,
                                float *ids, int rows, float temperature, unsigned long long seed, int wrong_tie) {
    const int src=0;
    return ds4_split_select_batch(s,home_logits,peer_logits,1,&src,&rows,&temperature,&seed,ids,wrong_tie);
}

__global__ void split_interleave(const float *home, const float *peer, float *out, int half, int elements) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=elements) return;
    size_t at=size_t(i/half)*2*half+i%half;
    out[at]=home[i];
    out[at+half]=peer[i];
}
// Fallback (`WW_SPLIT_ARGMAX=greedy` with a sampled session): the full
// [rows, 2*half] logits on the owner, the bytes `ds_tp_project` gathers. The
// peer half is pushed by the peer's legacy stream (the stream that owns it)
// into `landing` ([rows, half] on the owner), after the owner's `start`.
extern "C" int ds4_split_gather(SplitSelect *s, const float *home_logits, const float *peer_logits,
                                float *landing, float *out, int rows) {
    if (!s || rows<=0) return int(cudaErrorInvalidValue);
    const int half=s->half, n=rows*half;
    auto enqueue=[&]() -> int {
        SPLIT_TRY(cudaSetDevice(s->home));
        SPLIT_TRY(cudaEventRecord(s->start,ds_stream()));
        SPLIT_TRY(cudaSetDevice(s->peer));
        SPLIT_TRY(cudaStreamWaitEvent(ds_stream(),s->start,0));
        SPLIT_TRY(cudaMemcpyPeerAsync(landing,s->home,peer_logits,s->peer,size_t(n)*sizeof(float),ds_stream()));
        SPLIT_TRY(cudaEventRecord(s->peer_done,ds_stream()));
        SPLIT_TRY(cudaSetDevice(s->home));
        SPLIT_TRY(cudaStreamWaitEvent(ds_stream(),s->peer_done,0));
        split_interleave<<<(n+255)/256,256,0,ds_stream()>>>(home_logits,landing,out,half,n);
        return int(cudaGetLastError());
    };
    int result=enqueue();
    if (result!=0) {
        cudaSetDevice(s->peer); cudaDeviceSynchronize();
        cudaSetDevice(s->home); cudaDeviceSynchronize();
    }
    return result;
}

// Each warp computes a rank-256 Markov bias for eight vocabulary entries.
// Previous predictions and both BF16 Markov tables stay on the device across K.
__global__ void markov_parts(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,
        const float *base,int vocab,int seed,const float *prior,Winner *out) {
    int source=prior ? int(*prior) : seed;
    if (source<0 || source>=vocab) {
        if (threadIdx.x==0) out[blockIdx.x]={0.f,-1};
        return;
    }
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float x[8];
    #pragma unroll
    for(int j=0;j<8;++j) x[j]=__bfloat162float(emb[size_t(source)*256+lane+j*32]);
    Winner w{-INFINITY,INT_MAX};
    for(int t=0;t<8;++t) {
        int id=blockIdx.x*64+t*8+warp;
        if (id>=vocab) continue;
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;++j)
            sum=fmaf(x[j],__bfloat162float(head[size_t(id)*256+lane+j*32]),sum);
        for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if (!lane) {
            float v=sum+base[id];
            w=best(w,{v,isfinite(v)?id:-1});
        }
    }
    block_best(w,out+blockIdx.x,nullptr);
}
// Best and second-best of the partial winners (the runner-up starts a draft
// branch). `parts` holds one winner per block; a second pass over the block
// that produced the best cannot recover its runner-up, so markov_parts2 keeps
// two winners per block.
struct Winner2 { Winner a, b; };
__device__ Winner2 best2(Winner2 x, Winner y) {
    if (y.id < 0) return x;
    if (x.a.id < 0 || y.value > x.a.value || (y.value == x.a.value && y.id < x.a.id)) return {y, x.a};
    if (x.b.id < 0 || y.value > x.b.value || (y.value == x.b.value && y.id < x.b.id)) return {x.a, y};
    return x;
}
__device__ Winner2 merge2(Winner2 x, Winner2 y) { x = best2(x, y.a); return best2(x, y.b); }
__global__ void markov_parts2(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,
        const float *base,int vocab,int source,Winner2 *out) {
    __shared__ Winner2 warps[8];
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    Winner2 w{{-INFINITY,-1},{-INFINITY,-1}};
    if (source>=0 && source<vocab) {
        float x[8];
        #pragma unroll
        for(int j=0;j<8;++j) x[j]=__bfloat162float(emb[size_t(source)*256+lane+j*32]);
        for(int t=0;t<8;++t) {
            int id=blockIdx.x*64+t*8+warp;
            if (id>=vocab) continue;
            float sum=0;
            #pragma unroll
            for(int j=0;j<8;++j)
                sum=fmaf(x[j],__bfloat162float(head[size_t(id)*256+lane+j*32]),sum);
            for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
            if (!lane) {
                float v=sum+base[id];
                if (isfinite(v)) w=best2(w,{v,id});
            }
        }
    }
    if (!lane) warps[warp]=w;
    __syncthreads();
    if (threadIdx.x==0) {
        Winner2 m=warps[0];
        for (int i=1;i<8;++i) m=merge2(m,warps[i]);
        out[blockIdx.x]=m;
    }
}
__global__ void finish_parts2(const Winner2 *parts,int count,float *best_id,float *second_id) {
    __shared__ Winner2 warps[8];
    Winner2 w{{-INFINITY,-1},{-INFINITY,-1}};
    for (int i=threadIdx.x;i<count;i+=blockDim.x) w=merge2(w,parts[i]);
    for(int d=16;d;d/=2) {
        Winner2 n{{__shfl_down_sync(0xffffffff,w.a.value,d),__shfl_down_sync(0xffffffff,w.a.id,d)},
                  {__shfl_down_sync(0xffffffff,w.b.value,d),__shfl_down_sync(0xffffffff,w.b.id,d)}};
        w=merge2(w,n);
    }
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=w;
    __syncthreads();
    if (threadIdx.x==0) {
        Winner2 m=warps[0];
        for (int i=1;i<blockDim.x/32;++i) m=merge2(m,warps[i]);
        *best_id=float(m.a.id); *second_id=float(m.b.id);
    }
}
// Draft tree: chain A (`rows` tokens, the greedy Markov chain as ds4_markov)
// plus chain B (`branch_rows` tokens) started from the runner-up at step
// `branch_at` and continued greedily with the same per-position logits.
// ids: [A0..A(rows-1), B0..B(branch_rows-1)]; B is empty when no runner-up exists.
extern "C" int ds4_markov_tree(int device,const void *emb,const void *head,const float *base,
        float *scratch,float *ids,int seed,int rows,int vocab,int branch_at,int branch_rows) {
    if (branch_at<0 || branch_at>=rows || branch_rows<0 || branch_at+branch_rows>rows) return int(cudaErrorInvalidValue);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(vocab+63)/64;
    auto *w2=(Winner2*)scratch;
    float *runner=ids+rows+branch_rows;   // scratch slot after the ids
    for(int i=0;i<rows;++i) {
        if (i==branch_at && branch_rows>0) {
            // Two winners for the branch step: A continues with the best, B starts with the runner-up.
            // The source token is the previous A token (or the seed).
            float *prev = i ? ids+i-1 : nullptr;
            float src_host = 0.f;
            if (prev) { e=cudaMemcpy(&src_host,prev,sizeof(float),cudaMemcpyDeviceToHost); if (e!=cudaSuccess) return e; }
            int source = prev ? int(src_host) : seed;
            markov_parts2<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
                base+size_t(i)*vocab,vocab,source,w2);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
            finish_parts2<<<1, 256, 0, ds_stream()>>>(w2,parts,ids+i,ids+rows);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        } else {
            markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
                base+size_t(i)*vocab,vocab,seed,i ? ids+i-1 : nullptr,(Winner*)scratch);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
            finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+i);
            e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        }
    }
    // Chain B: greedy continuation from the runner-up with the logits of positions branch_at+1 ...
    for(int j=1;j<branch_rows;++j) {
        int i=branch_at+j;
        markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
            base+size_t(i)*vocab,vocab,seed,ids+rows+j-1,(Winner*)scratch);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+rows+j);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    }
    (void)runner;
    return 0;
}

// WW_SPEC_PROBE (measurement only): the first draft position's Markov-biased
// logits for every vocabulary entry, i.e. exactly the values markov_parts
// compares (same table reads, same fmaf order, same warp reduction), so the
// host's argmax over `out` (ties to the smaller id) is the chain's first token.
// Nonfinite values are written as -INFINITY. One launch, nothing else changes.
__global__ void markov_row(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,
        const float *base,int vocab,int seed,float *out) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    float x[8];
    #pragma unroll
    for(int j=0;j<8;++j) x[j]=__bfloat162float(emb[size_t(seed)*256+lane+j*32]);
    for(int t=0;t<8;++t) {
        int id=blockIdx.x*64+t*8+warp;
        if (id>=vocab) continue;
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;++j)
            sum=fmaf(x[j],__bfloat162float(head[size_t(id)*256+lane+j*32]),sum);
        for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
        if (!lane) {
            float v=sum+base[id];
            out[id]=isfinite(v)?v:-INFINITY;
        }
    }
}
extern "C" int ds4_markov_row(int device,const void *emb,const void *head,const float *base,
        float *out,int seed,int vocab) {
    if (seed<0 || seed>=vocab) return int(cudaErrorInvalidValue);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    markov_row<<<(vocab+63)/64, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
        base,vocab,seed,out);
    return int(cudaGetLastError());
}

extern "C" int ds4_markov(int device,const void *emb,const void *head,const float *base,
        float *scratch,float *ids,int seed,int rows,int vocab) {
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(vocab+63)/64;
    for(int i=0;i<rows;++i) {
        markov_parts<<<parts, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
            base+size_t(i)*vocab,vocab,seed,i ? ids+i-1 : nullptr,(Winner*)scratch);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        finish_parts<<<1, 256, 0, ds_stream()>>>((Winner*)scratch,parts,ids+i);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    }
    return 0;
}

// Online (max, sum of exp) over a row: the softmax normaliser in one pass
// (`spec_verify_rows`, and the adaptive draft's max q in `score_draft_rows`).
struct MaxSum { float m, s; };
__device__ __forceinline__ MaxSum max_sum(MaxSum a, MaxSum b) {
    if (a.m==-INFINITY) return b;
    if (b.m==-INFINITY) return a;
    float m=fmaxf(a.m,b.m);
    return {m, a.s*expf(a.m-m)+b.s*expf(b.m-m)};
}
__device__ MaxSum block_max_sum(MaxSum v) {
    __shared__ MaxSum warps[8];
    __shared__ MaxSum total;
    for(int d=16;d;d/=2) {
        MaxSum n{__shfl_down_sync(0xffffffff,v.m,d),__shfl_down_sync(0xffffffff,v.s,d)};
        v=max_sum(v,n);
    }
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=v;
    __syncthreads();
    if (threadIdx.x==0) {
        MaxSum t=warps[0];
        for (int i=1;i<8;++i) t=max_sum(t,warps[i]);
        total=t;
    }
    __syncthreads();
    return total;
}
// ---------------------------------------------------------------------------
// WW_SPEC_SAMPLING (docs/notes/spec-sampling-2026-12-10.md): speculative
// sampling for temperature > 0 (Leviathan et al. 2023, Chen et al. 2023).
//
// Drafting: `ds4_markov_sample_batch` draws the chains of up to
// MARKOV_SAMPLE_MAX sessions from the drafter's own distribution
// q_i = softmax((base_i + Markov(x_{i-1})) / tq) instead of taking its
// argmax. Per position, ONE launch computes every active session's full
// Markov-biased row (the head is read once for all sessions; each session's
// source embedding sits in shared memory; same fmaf order as `markov_parts`)
// into that session's `q` row, ONE launch scores all those rows (Gumbel-max,
// Philox key (id, position, 0, 0) with the session's `rng`) and ONE launch
// reduces them into ids[slot * 16 + position]. The next position's Markov
// source is read on device: no host sync inside the chains.
//
// Nonfinite entries: a row value that is not finite is written as -inf
// (Q = 0 in the verification) and can never be drawn (it scores
// {-inf, INT_MAX}, so any finite entry wins); only NaN (an invalid Markov
// source poisons the row) yields id -1, which the host rejects.
//
// Adaptive draft (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`; the flag takes (0, 1],
// the host passes 1 (= the pure sampled draft) and unset as tau = 0, so the
// kernel sees tau in (0, 1) or 0 = off; tau >= 1 / NaN are rejected): the
// same scoring pass also reduces the row's argmax (raw value desc, id asc)
// and its softmax normaliser S = sum exp((v - m) / tq), tq = the DRAFT
// temperature (request T x WW_SPEC_SAMPLING_DRAFT_TEMP), so
// max q = 1 / S comes with no extra vocabulary pass. Where 1 / S >= tau
// (S <= 1 / tau) the reduction emits the argmax instead of the Gumbel draw
// and makes the stored q row one-hot in the verification's arithmetic by
// raising that ONE entry to m + c, c = max(128 tq, 1e-3 |m| + 1e-3): every
// other finite entry is then >= 128 below the max after the division by tq,
// so expf underflows to exactly 0 and Q = (1 at x, 0 elsewhere) exactly, the
// residual is norm(max(0, P - delta_x)) (the plain rule) and the position
// accepts with P(x). The choice reads only q (never the target), so the rule
// with q' = delta_argmax there stays exact; `ds4_spec_verify` is unchanged.
// Overflow guard: if m + c or (m + c) / tq is not finite (|m| near FLT_MAX,
// never for real logits) the position samples instead (still a function of
// q alone, so still exact).
// chosen[slot * 16 + position] = 1 where the argmax was taken (else 0).
#define MARKOV_SAMPLE_MAX 16
#define MARKOV_SAMPLE_STRIDE 16
struct MarkovSampleTable {
    int count;
    int slot[MARKOV_SAMPLE_MAX];          // ids[slot * 16 + position]
    int seed[MARKOV_SAMPLE_MAX];          // the anchor token (position 0's source)
    const float *base[MARKOV_SAMPLE_MAX]; // the session's drafter logits, row 0
    float *q[MARKOV_SAMPLE_MAX];          // the session's q rows, row 0
    float temperature[MARKOV_SAMPLE_MAX];
    unsigned long long rng[MARKOV_SAMPLE_MAX];
};
__global__ void markov_rows_batch(const __nv_bfloat16 *emb,const __nv_bfloat16 *head,int vocab,
        MarkovSampleTable t,int pos,const float *ids) {
    __shared__ float x[MARKOV_SAMPLE_MAX][256];
    __shared__ bool valid[MARKOV_SAMPLE_MAX];
    for (int k=0;k<t.count;++k) {
        int source=pos ? int(ids[t.slot[k]*MARKOV_SAMPLE_STRIDE+pos-1]) : t.seed[k];
        bool ok=source>=0 && source<vocab;
        if (threadIdx.x==0) valid[k]=ok;
        for (int j=threadIdx.x;j<256;j+=blockDim.x)
            x[k][j]=ok ? __bfloat162float(emb[size_t(source)*256+j]) : 0.f;
    }
    __syncthreads();
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int t8=0;t8<8;++t8) {
        int id=blockIdx.x*64+t8*8+warp;
        if (id>=vocab) continue;
        float h[8];
        #pragma unroll
        for(int j=0;j<8;++j) h[j]=__bfloat162float(head[size_t(id)*256+lane+j*32]);
        for (int k=0;k<t.count;++k) {
            float sum=0;
            #pragma unroll
            for(int j=0;j<8;++j) sum=fmaf(x[k][lane+j*32],h[j],sum);
            for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
            if (!lane) {
                float v=sum+t.base[k][size_t(pos)*vocab+id];
                t.q[k][size_t(pos)*vocab+id]=valid[k] ? (isfinite(v)?v:-INFINITY) : NAN;
            }
        }
    }
}
// Gumbel-max over one q row (as `score_block<true>`), except that -inf
// entries score {-inf, INT_MAX} (never drawn) and only NaN invalidates.
// With `adaptive`, also the block's argmax (at parts[count * P + ...]) and
// (max, sum) of row / tq (at parts[2 * count * P + ...], as MaxSum), P =
// gridDim.x, count = gridDim.y.
__global__ void score_draft_rows(MarkovSampleTable t,int pos,Winner *parts,int vocab,int adaptive) {
    const int k=blockIdx.y;
    const float *row=t.q[k]+size_t(pos)*vocab;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Winner v{-INFINITY,INT_MAX};
    Winner top{-INFINITY,INT_MAX};
    MaxSum norm{-INFINITY,0.f};
    if (i<vocab) {
        float s=row[i];
        if (adaptive) {
            if (isnan(s)) top={0.f,-1};
            else if (s!=-INFINITY) { top={s,i}; norm={s/t.temperature[k],1.f}; }
        }
        if (isnan(s)) v={0.f,-1};
        else if (s!=-INFINITY) {
            const unsigned long long seed=t.rng[k];
            uint4 bits=curand_Philox4x32_10(make_uint4(i,pos,0,0),make_uint2(unsigned(seed),unsigned(seed>>32)));
            float u=(float(bits.x>>9)+0.5f)*0x1p-23f;
            float noise=logf(-logf(u));
            const float temperature=t.temperature[k];
            float g=temperature>=1.f ? s/temperature-noise : s-temperature*noise;
            v=isnan(g) ? Winner{0.f,-1} : Winner{g,i};
        }
    }
    const size_t slot=size_t(k)*gridDim.x+blockIdx.x, plane=size_t(gridDim.y)*gridDim.x;
    block_best(v,&parts[slot],nullptr);
    if (adaptive) {
        __syncthreads(); // block_best's shared warps are reused
        block_best(top,&parts[plane+slot],nullptr);
        norm=block_max_sum(norm);
        if (threadIdx.x==0) reinterpret_cast<MaxSum*>(parts)[2*plane+slot]=norm;
    }
}
__global__ void finish_draft_rows(const Winner *parts,int count,MarkovSampleTable t,int pos,float *ids,
        int vocab,float tau,float *chosen) {
    Winner w{-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<count;i+=blockDim.x)
        w=best(w,parts[size_t(blockIdx.x)*count+i]);
    // An all -inf row (no drawable token) reports -1 like a NaN row.
    __shared__ Winner r, top;
    block_best(w,&r,nullptr);
    __syncthreads();
    const bool adaptive=tau>0.f;
    MaxSum norm{-INFINITY,0.f};
    if (adaptive) {
        const size_t plane=size_t(gridDim.x)*count;
        Winner a{-INFINITY,INT_MAX};
        for (int i=threadIdx.x;i<count;i+=blockDim.x) {
            a=best(a,parts[plane+size_t(blockIdx.x)*count+i]);
            norm=max_sum(norm,reinterpret_cast<const MaxSum*>(parts)[2*plane+size_t(blockIdx.x)*count+i]);
        }
        block_best(a,&top,nullptr);
        norm=block_max_sum(norm); // syncs: `top` is visible below
    }
    if (threadIdx.x==0) {
        int id=r.id==INT_MAX ? -1 : r.id;
        float argmax=0.f;
        // max q = 1 / S >= tau. A NaN row (id -1) stays failed.
        if (adaptive && id>=0 && top.id>=0 && top.id!=INT_MAX && norm.s>0.f && norm.s<=1.f/tau) {
            const float tq=t.temperature[blockIdx.x];
            const float m=top.value, c=fmaxf(128.f*tq,1e-3f*fabsf(m)+1e-3f), raised=m+c;
            if (isfinite(raised) && isfinite(raised/tq)) {
                id=top.id;
                t.q[blockIdx.x][size_t(pos)*vocab+id]=raised;
                argmax=1.f;
            }
        }
        ids[t.slot[blockIdx.x]*MARKOV_SAMPLE_STRIDE+pos]=float(id);
        if (chosen) chosen[t.slot[blockIdx.x]*MARKOV_SAMPLE_STRIDE+pos]=argmax;
    }
}
// `count` sessions: session k draws rows[k] tokens. `scratch` holds
// count x ceil(vocab / 256) winners (3 x that with tau > 0); `ids` count x 16
// floats (slot k at k * 16), `chosen` (nullable) likewise. `tau` in (0, 1)
// turns the adaptive draft on (<= 0 = off: pure sampled draft, `chosen`
// all 0). Every pointer of the table must be on `device`.
extern "C" int ds4_markov_sample_batch(int device,const void *emb,const void *head,int count,
        const float *const *base,float *const *q,const int *seed,const int *rows,
        const float *temperature,const unsigned long long *rng,float *scratch,float *ids,int vocab,
        float tau,float *chosen) {
    if (count<=0 || count>MARKOV_SAMPLE_MAX || !(tau<1.f)) return int(cudaErrorInvalidValue); // NaN fails too
    if (!(tau>0.f)) tau=0.f;
    int longest=0;
    for (int k=0;k<count;++k) {
        if (seed[k]<0 || seed[k]>=vocab || rows[k]<=0 || rows[k]>MARKOV_SAMPLE_STRIDE || !(temperature[k]>0.f))
            return int(cudaErrorInvalidValue);
        longest=rows[k]>longest ? rows[k] : longest;
    }
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    int parts=(vocab+255)/256;
    for (int pos=0;pos<longest;++pos) {
        // The sessions still drafting at this position, compacted.
        MarkovSampleTable t{};
        for (int k=0;k<count;++k) {
            if (rows[k]<=pos) continue;
            int n=t.count++;
            t.slot[n]=k; t.seed[n]=seed[k]; t.base[n]=base[k]; t.q[n]=q[k];
            t.temperature[n]=temperature[k]; t.rng[n]=rng[k];
        }
        markov_rows_batch<<<(vocab+63)/64, 256, 0, ds_stream()>>>((const __nv_bfloat16*)emb,(const __nv_bfloat16*)head,
            vocab,t,pos,ids);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        score_draft_rows<<<dim3(parts,t.count), 256, 0, ds_stream()>>>(t,pos,(Winner*)scratch,vocab,tau>0.f);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
        finish_draft_rows<<<t.count, 256, 0, ds_stream()>>>((const Winner*)scratch,parts,t,pos,ids,vocab,tau,chosen);
        e=cudaGetLastError(); if (e!=cudaSuccess) return e;
    }
    return 0;
}
// One session (the batch of one; ids holds `rows` floats).
extern "C" int ds4_markov_sample(int device,const void *emb,const void *head,const float *base,
        float *q_out,float *scratch,float *ids,int seed,int rows,int vocab,
        float temperature,unsigned long long rng) {
    return ds4_markov_sample_batch(device,emb,head,1,&base,&q_out,&seed,&rows,&temperature,&rng,scratch,ids,vocab,
                                   0.f,nullptr);
}

// Verification: one block per verify row. Row i < rows_q carries the draft
// token x_i = draft[i] drawn from q_i (`q`, row i: the drafter's
// Markov-biased logits) and the target logits p_i (`p`, row i). With
//   P = softmax(p_i / tp), Q = softmax(q_i / tq),
// the row accepts x_i iff u_i * Q(x_i) < P(x_i) (u_i uniform), i.e. with
// probability min(1, P(x_i) / Q(x_i)), and always draws the residual token
// from norm(max(0, P - Q)) by Gumbel-max over log(P - Q) (only used when the
// row rejects). The bonus row (i == rows_q) draws from P with exactly
// `score_block<true>`'s formula and key (so it equals `ds4_sample` of that
// row with the same seed). out[2i] = accepted (0/1), out[2i+1] = token
// (-1 = nonfinite target logits, as the other selections). Philox counters:
// (id, row, 0, 0) bonus noise (as `ds4_sample`), (id, row, 1, 0) residual
// noise, (row, 0, 2, 0) the acceptance uniform.
__device__ __forceinline__ float philox_uniform(uint4 counter, unsigned long long seed) {
    uint4 bits=curand_Philox4x32_10(counter,make_uint2(unsigned(seed),unsigned(seed>>32)));
    return (float(bits.x>>9)+0.5f)*0x1p-23f;
}
__global__ void spec_verify_rows(const float *p, const float *q, const float *draft, int rows_q, int vocab,
                                 float tp, float tq, unsigned long long seed, float *out) {
    const int row=blockIdx.x;
    const float *pr=p+size_t(row)*vocab;
    const float *qr=row<rows_q ? q+size_t(row)*vocab : nullptr;
    __shared__ Winner pick;
    MaxSum a{-INFINITY,0.f}, b{-INFINITY,0.f};
    for (int v=threadIdx.x; v<vocab; v+=blockDim.x) {
        float s=pr[v];
        if (isfinite(s)) a=max_sum(a,{s/tp,1.f});
        if (qr) { float t=qr[v]; if (isfinite(t)) b=max_sum(b,{t/tq,1.f}); }
    }
    a=block_max_sum(a);
    if (qr) b=block_max_sum(b);
    Winner w{-INFINITY,INT_MAX};
    for (int v=threadIdx.x; v<vocab; v+=blockDim.x) {
        float s=pr[v];
        if (isnan(s) || s==INFINITY) { w=best(w,{0.f,-1}); continue; }
        if (qr) {
            float P=s==-INFINITY ? 0.f : expf(s/tp-a.m)/a.s;
            float t=qr[v];
            float Q=isfinite(t) ? expf(t/tq-b.m)/b.s : 0.f;
            float r=P-Q;
            if (r>0.f) {
                float u=philox_uniform(make_uint4(v,row,1,0),seed);
                w=best(w,{logf(r)-logf(-logf(u)),v});
            }
        } else {
            float u=philox_uniform(make_uint4(v,row,0,0),seed);
            float noise=logf(-logf(u));
            float g=tp>=1.f ? s/tp-noise : s-tp*noise;
            w=best(w,{g,isfinite(g)?v:-1});
        }
    }
    block_best(w,&pick,nullptr);
    __syncthreads();
    if (threadIdx.x==0) {
        int token=pick.id;
        float accepted=0.f;
        if (qr) {
            int x=int(draft[row]);
            if (x<0 || x>=vocab || a.m==-INFINITY || b.m==-INFINITY) token=-1;
            else {
                float px=isfinite(pr[x]) ? expf(pr[x]/tp-a.m)/a.s : 0.f;
                float qx=isfinite(qr[x]) ? expf(qr[x]/tq-b.m)/b.s : 0.f;
                float u=philox_uniform(make_uint4(row,0,2,0),seed);
                accepted=u*qx<px ? 1.f : 0.f;
                // P <= Q everywhere (numerically): rejection has probability
                // ~0; keep the draft token rather than an empty residual.
                if (token==INT_MAX) token=x;
            }
        } else if (token==INT_MAX) token=-1;
        out[2*row]=accepted;
        out[2*row+1]=float(token);
    }
}
extern "C" int ds4_spec_verify(int device,const float *p,const float *q,const float *draft,int rows_q,
                               int rows,int vocab,float tp,float tq,unsigned long long seed,float *out) {
    if (rows<=0 || rows_q<0 || rows_q>=rows || !(tp>0.f) || (rows_q>0 && !(tq>0.f)) || vocab>=(1<<24))
        return int(cudaErrorInvalidValue);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    spec_verify_rows<<<rows,256,0,ds_stream()>>>(p,q,draft,rows_q,vocab,tp,tq,seed,out);
    return int(cudaGetLastError());
}

// `WW_SPEC_ACCEPT=typical` (src/spec_accept.rs): Medusa-style typical
// acceptance, an opt-in lossy rule. One block per verify row. Row i <
// rows_q tests draft token x_i = draft[i] against the target logits p_i:
// with P = softmax(p_i / tt) (tt = tp for a sampled session, 1 for a greedy
// one: tp == 0) and H = -sum P log P (nats, over the finite entries),
//   accepted = (x_i == y_i) || P(x_i) > min(eps, delta * exp(-H)),
// where y_i is the row's own token, computed with exactly `score_block`'s
// formula and key (`ds4_argmax` for tp == 0, `ds4_sample` with `seed` and
// row key i otherwise), so a draft the exact rule accepts is always
// accepted and the committed token on a rejection is the exact path's. The
// bonus row (i == rows_q) only returns y. out[2i] = accepted (0/1),
// out[2i+1] = y (-1 = nonfinite target logits, as the other selections).
// H = log S - E[z - m] with z = s / tt, m = max z, S = sum exp(z - m).
__device__ float block_sum_f(float v) {
    __shared__ float warps[8];
    __shared__ float total;
    for (int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffff,v,d);
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=v;
    __syncthreads();
    if (threadIdx.x==0) {
        float t=0.f;
        for (int i=0;i<8;++i) t+=warps[i];
        total=t;
    }
    __syncthreads();
    return total;
}
__global__ void spec_typical_rows(const float *p, const float *draft, int rows_q, int vocab, float tp,
                                  unsigned long long seed, float eps, float delta, float *out) {
    const int row=blockIdx.x;
    const float *pr=p+size_t(row)*vocab;
    const bool sampled=tp>0.f;
    const float tt=sampled ? tp : 1.f;
    __shared__ Winner pick;
    MaxSum a{-INFINITY,0.f};
    for (int v=threadIdx.x; v<vocab; v+=blockDim.x) {
        float s=pr[v];
        if (isfinite(s)) a=max_sum(a,{s/tt,1.f});
    }
    a=block_max_sum(a);
    Winner w{-INFINITY,INT_MAX};
    float ez=0.f;
    for (int v=threadIdx.x; v<vocab; v+=blockDim.x) {
        float s=pr[v];
        if (isfinite(s) && a.m!=-INFINITY) { float d=s/tt-a.m; ez+=expf(d)*d; }
        float g=s;
        if (sampled) {
            float u=philox_uniform(make_uint4(v,row,0,0),seed);
            float noise=logf(-logf(u));
            g=tp>=1.f ? s/tp-noise : s-tp*noise;
        }
        w=best(w,{g,isfinite(g)?v:-1});
    }
    block_best(w,&pick,nullptr);
    float e=block_sum_f(ez);
    if (threadIdx.x==0) {
        int token=pick.id;
        if (token==INT_MAX) token=-1;
        float accepted=0.f;
        if (row<rows_q && token>=0 && a.m!=-INFINITY) {
            int x=int(draft[row]);
            if (x>=0 && x<vocab) {
                float px=isfinite(pr[x]) ? expf(pr[x]/tt-a.m)/a.s : 0.f;
                float h=fmaxf(logf(a.s)-e/a.s,0.f);
                float tau=fminf(eps,delta*expf(-h));
                accepted=(x==token || px>tau) ? 1.f : 0.f;
            }
        }
        out[2*row]=accepted;
        out[2*row+1]=float(token);
    }
}
extern "C" int ds4_spec_typical(int device,const float *p,const float *draft,int rows_q,int rows,int vocab,
                                float tp,unsigned long long seed,float eps,float delta,float *out) {
    if (rows<=0 || rows_q<0 || rows_q>=rows || !(tp>=0.f) || !(eps>0.f) || !(delta>0.f) || vocab>=(1<<24))
        return int(cudaErrorInvalidValue);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    spec_typical_rows<<<rows,256,0,ds_stream()>>>(p,draft,rows_q,vocab,tp,seed,eps,delta,out);
    return int(cudaGetLastError());
}
