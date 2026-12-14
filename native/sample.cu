#include <cuda_runtime.h>
#include "stream.cuh"
#include <cuda_bf16.h>
#include <cmath>
#include <curand_kernel.h>
#include <climits>
#include <cstring>
#include <new>
#include <mutex>
#include <atomic>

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
// Review F2 (docs/notes/code-review-native-2026-12-13.md): a draft row whose
// normaliser is not finite (s / tp or t / tq overflowed: a temperature in
// (0, ~1e-37], or a huge logit) has no usable P or Q. It must reject the
// draft; the row's token is then a draw from P itself (the residual with Q
// unusable is P), with the residual key (v, row, 1, 0) and the bonus row's
// formula, so at a tiny tp it is the target's argmax. The caller runs it
// with every thread of the block when the condition holds (block-uniform).
__device__ __forceinline__ bool spec_norm_unusable(MaxSum a, MaxSum b) {
    return !(a.m<INFINITY && b.m<INFINITY && isfinite(a.s) && isfinite(b.s));
}
__device__ __noinline__ void spec_verify_fallback(const float *pr, int vocab, int row, float tp,
                                                  unsigned long long seed, Winner *pick) {
    Winner w{-INFINITY,INT_MAX};
    for (int v=threadIdx.x; v<vocab; v+=blockDim.x) {
        float s=pr[v];
        if (isnan(s) || s==INFINITY) { w=best(w,{0.f,-1}); continue; }
        if (s==-INFINITY) continue;
        float u=philox_uniform(make_uint4(v,row,1,0),seed);
        float noise=logf(-logf(u));
        float g=tp>=1.f ? s/tp-noise : s-tp*noise;
        w=best(w,{g,isfinite(g)?v:-1});
    }
    __syncthreads();
    block_best(w,pick,nullptr);
    __syncthreads();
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
    const bool unusable=qr && spec_norm_unusable(a,b);  // review F2; a, b are block-wide
    if (unusable) spec_verify_fallback(pr,vocab,row,tp,seed,&pick);
    if (threadIdx.x==0) {
        int token=pick.id;
        float accepted=0.f;
        if (qr) {
            int x=int(draft[row]);
            if (x<0 || x>=vocab || a.m==-INFINITY || b.m==-INFINITY) token=-1;
            else if (!unusable) {
                float px=isfinite(pr[x]) ? expf(pr[x]/tp-a.m)/a.s : 0.f;
                float qx=isfinite(qr[x]) ? expf(qr[x]/tq-b.m)/b.s : 0.f;
                float u=philox_uniform(make_uint4(row,0,2,0),seed);
                // Review F2: a non-finite P(x) or Q(x) rejects.
                accepted=isfinite(px) && isfinite(qx) && u*qx<px ? 1.f : 0.f;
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

// `WW_SPEC_VERIFY_SPLIT` (src/spec_verify_split.rs; docs/notes/planning-gap-
// ledger-2026-12-12.md section 10): `spec_verify_rows` with each row spread
// over many blocks, bit-identical outputs. The single-block kernel runs one
// 256-thread block per row over the whole vocabulary (0.617 ms per step at
// ~3.4 rows, session O). Its arithmetic, and how this split keeps it:
//   1. Normalisers a (p / tp) and b (q / tq): thread t folds max_sum over ids
//      t, t + 256, ... in order; each warp reduces its 32 states with the
//      shuffle-down tree; thread 0 then folds the 8 warp results in order
//      (`block_max_sum`). `spec_verify_norm` runs every (row, p or q, warp)
//      as its own 32-thread block with the same per-thread fold and the same
//      shuffle tree, and stores the warp's result; the 8-warp fold is
//      repeated, in the same order, where the values are needed
//      (`spec_norms`). Same operations in the same order: same bits.
//   2. Residual / bonus draw: per entry the same expressions (copied verbatim
//      from `spec_verify_rows`) given the same a, b, then a reduction with
//      `best`, a total order (value desc, id asc, invalid absorbing), so the
//      winner does not depend on the partition. `spec_verify_part` gives each
//      of `parts` blocks per row a contiguous id range; `spec_verify_finish`
//      reduces the parts and applies the acceptance exactly as the single
//      block's thread 0 (P(x), Q(x), the (row, 0, 2, 0) uniform).
// Three launches instead of one; scratch (`ds4_spec_verify_split_floats`):
// rows x 2 x 8 warp states and rows x parts winners.
#define SPEC_SPLIT_MAX_PARTS 256
__global__ void spec_verify_norm(const float *p, const float *q, int rows_q, int vocab, float tp, float tq,
                                 MaxSum *warps) {
    // blockIdx.x = warp (0..7), blockIdx.y = 2 x row + (0 (p) / 1 (q)): rows on
    // y, not z, whose grid limit (64) a large verify batch would exceed.
    const int row=blockIdx.y>>1, which=blockIdx.y&1, warp=blockIdx.x;
    MaxSum *out=&warps[(size_t(row)*2+which)*8+warp];
    // The single block folds a for every row but uses it only on draft rows,
    // and b only exists on draft rows: the bonus row needs neither.
    if (row>=rows_q) {
        if (threadIdx.x==0) *out=MaxSum{-INFINITY,0.f};
        return;
    }
    const float *src=(which==0 ? p : q)+size_t(row)*vocab;
    const float t=which==0 ? tp : tq;
    MaxSum a{-INFINITY,0.f};
    for (int v=warp*32+threadIdx.x; v<vocab; v+=256) {
        float s=src[v];
        if (isfinite(s)) a=max_sum(a,{s/t,1.f});
    }
    for(int d=16;d;d/=2) {
        MaxSum n{__shfl_down_sync(0xffffffff,a.m,d),__shfl_down_sync(0xffffffff,a.s,d)};
        a=max_sum(a,n);
    }
    if (threadIdx.x==0) *out=a;
}
// `WW_SPEC_VERIFY_PREFETCH` / `WW_SPEC_VERIFY_HOIST_Q` (src/spec_verify_split.rs;
// docs/notes/planning-gap-round2-2026-12-13.md section 3(e) and section 6):
// `spec_verify_norm` with two exact variations, chosen at launch. The plain
// kernel above stays the default path, untouched.
//   Which: -1 = both halves (grid y = 2 x rows, as `spec_verify_norm`);
//          0 = the p half only, 1 = the q half only (grid y = rows; the
//          bonus row still stores {-inf, 0} in its slot). The q half runs
//          right after the drafter's draw on a side stream (`hoist` below),
//          the p half at verification.
//   Prefetch: 0 = the plain loop; D > 0 = each lane first loads its next D
//          entries (ids v, v + 256, ..., v + 256 (D - 1)) into registers,
//          then folds them in that order; the last < D entries take the
//          plain loop. The same `max_sum` calls on the same values in the
//          same order: the same bits (CPU model: src/spec_verify_split/
//          tests.rs).
// The store address and the bonus-row rule are `spec_verify_norm`'s.
template <int Which, int Prefetch>
__global__ void spec_verify_norm_x(const float *p, const float *q, int rows_q, int vocab, float tp, float tq,
                                   MaxSum *warps) {
    const int row=Which<0 ? int(blockIdx.y>>1) : int(blockIdx.y);
    const int which=Which<0 ? int(blockIdx.y&1) : Which;
    const int warp=blockIdx.x;
    MaxSum *out=&warps[(size_t(row)*2+which)*8+warp];
    if (row>=rows_q) {
        if (threadIdx.x==0) *out=MaxSum{-INFINITY,0.f};
        return;
    }
    const float *src=(which==0 ? p : q)+size_t(row)*vocab;
    const float t=which==0 ? tp : tq;
    MaxSum a{-INFINITY,0.f};
    int v=warp*32+threadIdx.x;
    if constexpr (Prefetch>0) {
        for (; v+(Prefetch-1)*256<vocab; v+=Prefetch*256) {
            float s[Prefetch];
#pragma unroll
            for (int i=0;i<Prefetch;++i) s[i]=src[v+i*256];
#pragma unroll
            for (int i=0;i<Prefetch;++i)
                if (isfinite(s[i])) a=max_sum(a,{s[i]/t,1.f});
        }
    }
    for (; v<vocab; v+=256) {
        float s=src[v];
        if (isfinite(s)) a=max_sum(a,{s/t,1.f});
    }
    for(int d=16;d;d/=2) {
        MaxSum n{__shfl_down_sync(0xffffffff,a.m,d),__shfl_down_sync(0xffffffff,a.s,d)};
        a=max_sum(a,n);
    }
    if (threadIdx.x==0) *out=a;
}
// One normaliser launch: `Which` halves at prefetch depth 0, 8 or 16 (the
// caller validated it). Which = -1 at depth 0 is the plain kernel itself.
template <int Which>
static void spec_norm_launch(int prefetch, int rows, cudaStream_t stream, const float *p, const float *q, int rows_q,
                             int vocab, float tp, float tq, MaxSum *warps) {
    const dim3 grid(8, Which<0 ? 2*rows : rows);
    if (prefetch==16) spec_verify_norm_x<Which,16><<<grid,32,0,stream>>>(p,q,rows_q,vocab,tp,tq,warps);
    else if (prefetch==8) spec_verify_norm_x<Which,8><<<grid,32,0,stream>>>(p,q,rows_q,vocab,tp,tq,warps);
    else if constexpr (Which<0) spec_verify_norm<<<grid,32,0,stream>>>(p,q,rows_q,vocab,tp,tq,warps);
    else spec_verify_norm_x<Which,0><<<grid,32,0,stream>>>(p,q,rows_q,vocab,tp,tq,warps);
}
static bool spec_prefetch_valid(int prefetch) { return prefetch==0 || prefetch==8 || prefetch==16; }
// `block_max_sum`'s final fold of the 8 warp states, in its order.
__device__ __forceinline__ MaxSum spec_norm(const MaxSum *w) {
    MaxSum t=w[0];
    for (int i=1;i<8;++i) t=max_sum(t,w[i]);
    return t;
}
__global__ void spec_verify_part(const float *p, const float *q, int rows_q, int vocab, float tp, float tq,
                                 unsigned long long seed, const MaxSum *warps, Winner *parts) {
    const int row=blockIdx.y, part=blockIdx.x;
    const float *pr=p+size_t(row)*vocab;
    const float *qr=row<rows_q ? q+size_t(row)*vocab : nullptr;
    __shared__ MaxSum norms[2];
    if (threadIdx.x==0) {
        norms[0]=spec_norm(&warps[(size_t(row)*2+0)*8]);
        norms[1]=spec_norm(&warps[(size_t(row)*2+1)*8]);
    }
    __syncthreads();
    const MaxSum a=norms[0], b=norms[1];
    const int chunk=(vocab+gridDim.x-1)/gridDim.x;
    const int begin=part*chunk, end=min(vocab,begin+chunk);
    Winner w{-INFINITY,INT_MAX};
    for (int v=begin+threadIdx.x; v<end; v+=blockDim.x) {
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
    block_best(w,&parts[size_t(row)*gridDim.x+part],nullptr);
}
__global__ void spec_verify_finish(const float *p, const float *q, const float *draft, int rows_q, int vocab,
                                   float tp, float tq, unsigned long long seed, const MaxSum *warps,
                                   const Winner *parts, int count, float *out) {
    const int row=blockIdx.x;
    const float *pr=p+size_t(row)*vocab;
    const float *qr=row<rows_q ? q+size_t(row)*vocab : nullptr;
    __shared__ Winner pick;
    Winner w{-INFINITY,INT_MAX};
    for (int i=threadIdx.x;i<count;i+=blockDim.x)
        w=best(w,parts[size_t(row)*count+i]);
    block_best(w,&pick,nullptr);
    __syncthreads();
    // Every thread folds the norms (review F2: the fallback is block-uniform).
    const MaxSum a=spec_norm(&warps[(size_t(row)*2+0)*8]), b=spec_norm(&warps[(size_t(row)*2+1)*8]);
    const bool unusable=qr && spec_norm_unusable(a,b);
    if (unusable) spec_verify_fallback(pr,vocab,row,tp,seed,&pick);
    if (threadIdx.x==0) {
        int token=pick.id;
        float accepted=0.f;
        if (qr) {
            int x=int(draft[row]);
            if (x<0 || x>=vocab || a.m==-INFINITY || b.m==-INFINITY) token=-1;
            else if (!unusable) {
                float px=isfinite(pr[x]) ? expf(pr[x]/tp-a.m)/a.s : 0.f;
                float qx=isfinite(qr[x]) ? expf(qr[x]/tq-b.m)/b.s : 0.f;
                float u=philox_uniform(make_uint4(row,0,2,0),seed);
                accepted=isfinite(px) && isfinite(qx) && u*qx<px ? 1.f : 0.f;
                if (token==INT_MAX) token=x;
            }
        } else if (token==INT_MAX) token=-1;
        out[2*row]=accepted;
        out[2*row+1]=float(token);
    }
}
// Floats of scratch `ds4_spec_verify_split` needs for `rows` rows and
// `parts` blocks per row.
extern "C" size_t ds4_spec_verify_split_floats(int rows, int parts) {
    return size_t(rows)*2*8*2+size_t(rows)*parts*2;
}
// `ds4_spec_verify` with `parts` (1..=256) residual blocks per row; same
// arguments and outputs, bit-identical; `scratch` holds
// `ds4_spec_verify_split_floats(rows, parts)` floats on `device`.
extern "C" int ds4_spec_verify_split_ex(int device,const float *p,const float *q,const float *draft,int rows_q,
                                        int rows,int vocab,float tp,float tq,unsigned long long seed,float *out,
                                        float *scratch,int parts,float *hoisted,int slot,int prefetch);
extern "C" int ds4_spec_verify_split(int device,const float *p,const float *q,const float *draft,int rows_q,
                                     int rows,int vocab,float tp,float tq,unsigned long long seed,float *out,
                                     float *scratch,int parts) {
    return ds4_spec_verify_split_ex(device,p,q,draft,rows_q,rows,vocab,tp,tq,seed,out,scratch,parts,nullptr,-1,0);
}
// `WW_SPEC_VERIFY_HOIST_Q`: the q half of the normalisers, computed right
// after the drafter's draw (~13 ms before the verification) on a per-device
// non-blocking side stream, event-joined before `spec_verify_part`.
//   hoist:  ds_stream() records `drawn` (after the draw's kernels);
//           side waits `drawn`; q-half norm on side; side records done[s]
//   join:   ds_stream() waits done[s] (no host sync); s is free again
// A wait captures the event's record at the time of the call, so a slot may
// be re-recorded by a later hoist right after its join is enqueued. The side
// stream comes from ds_create_stream (a registered reader stream for the
// WW_FREE_ALL_DEVICES lifetime fence). Not taken (`*slot = -1`, the caller
// keeps the plain path) under a capture or prompt-lane stream, during a
// decode-graph recording, or with every slot held. The Rust owner of a slot
// (`runtime::HoistedNorm`) always joins it, also when the round is dropped
// unverified, so no pooled buffer the side kernel touches is reused on the
// current stream before the side kernel ran. Event waits are full
// dependencies, so the main stream's PDL kernel chains are untouched (the
// verify and draw kernels are plain launches).
extern "C" int ds_dg_capturing();
namespace {
constexpr int SPEC_HOIST_DEVICES=16;
constexpr int SPEC_HOIST_SLOTS=64;
struct SpecHoist {
    std::mutex mutex;
    bool ready=false;
    cudaStream_t side=nullptr;
    cudaEvent_t drawn=nullptr;
    cudaEvent_t done[SPEC_HOIST_SLOTS]={};
    bool held[SPEC_HOIST_SLOTS]={};
    int next=0;
};
SpecHoist spec_hoist[SPEC_HOIST_DEVICES];
// hoisted, joined, not taken
std::atomic<unsigned long long> spec_hoist_counters[3];
struct SpecRestore {
    int dev=-1;
    SpecRestore() { cudaGetDevice(&dev); }
    ~SpecRestore() { if (dev>=0) cudaSetDevice(dev); }
};
cudaError_t spec_hoist_init(SpecHoist &h) {
    if (h.ready) return cudaSuccess;
    cudaError_t e=ds_create_stream(&h.side, cudaStreamNonBlocking);
    if (e==cudaSuccess) e=cudaEventCreateWithFlags(&h.drawn, cudaEventDisableTiming);
    for (int s=0; e==cudaSuccess && s<SPEC_HOIST_SLOTS; ++s)
        e=cudaEventCreateWithFlags(&h.done[s], cudaEventDisableTiming);
    if (e!=cudaSuccess) {
        if (h.side) ds_destroy_stream(h.side);
        if (h.drawn) cudaEventDestroy(h.drawn);
        for (auto &d : h.done) { if (d) cudaEventDestroy(d); d=nullptr; }
        h.side=nullptr; h.drawn=nullptr;
        cudaGetLastError();
        return e;
    }
    h.ready=true;
    return cudaSuccess;
}
}  // namespace

// The q half of `rows` verify rows (rows_q drafted + the bonus row) into
// `warps` (the layout of `ds4_spec_verify_split`'s first rows x 32 floats;
// only the q slots are written) at `prefetch` (0, 8, 16). `*slot` = the
// join handle, or -1 when not taken (nothing was enqueued).
extern "C" int ds4_spec_verify_norm_hoist(int device, const float *q, int rows_q, int rows, int vocab, float tq,
                                          float *warps, int prefetch, int *slot) {
    *slot=-1;
    if (device<0 || device>=SPEC_HOIST_DEVICES || rows<=0 || rows>32767 || rows_q<=0 || rows_q>=rows ||
        !(tq>0.f) || vocab<=0 || vocab>=(1<<24) || !q || !warps || !spec_prefetch_valid(prefetch))
        return int(cudaErrorInvalidValue);
    if (ds_capture_streams[device] || ds_dg_capturing()) {
        spec_hoist_counters[2].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    auto &h=spec_hoist[device];
    std::lock_guard<std::mutex> guard(h.mutex);
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    e=spec_hoist_init(h); if (e!=cudaSuccess) return e;
    int s=-1;
    for (int i=0;i<SPEC_HOIST_SLOTS;++i) {
        const int c=(h.next+i)%SPEC_HOIST_SLOTS;
        if (!h.held[c]) { s=c; break; }
    }
    if (s<0) {
        spec_hoist_counters[2].fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    e=cudaEventRecord(h.drawn, ds_stream()); if (e!=cudaSuccess) return e;
    e=cudaStreamWaitEvent(h.side, h.drawn, 0); if (e!=cudaSuccess) return e;
    spec_norm_launch<1>(prefetch,rows,h.side,nullptr,q,rows_q,vocab,0.f,tq,reinterpret_cast<MaxSum*>(warps));
    e=cudaGetLastError();
    if (e==cudaSuccess) e=cudaEventRecord(h.done[s], h.side);
    if (e!=cudaSuccess) {
        // Something may be queued without its event: drain the side stream
        // so no reader of the buffers is left in flight, then report.
        cudaStreamSynchronize(h.side);
        return e;
    }
    h.held[s]=true;
    h.next=(s+1)%SPEC_HOIST_SLOTS;
    *slot=s;
    spec_hoist_counters[0].fetch_add(1, std::memory_order_relaxed);
    return 0;
}
// The current stream of `device` waits the hoisted half `slot` (a decode-
// graph recording, which may not wait an outside event, waits on the host;
// the Rust owner never joins inside one: `HoistedNorm::drop` parks the join
// until `release_capture_drops`). Restores the caller's device.
extern "C" int ds4_spec_verify_norm_join(int device, int slot) {
    if (device<0 || device>=SPEC_HOIST_DEVICES || slot<0 || slot>=SPEC_HOIST_SLOTS)
        return int(cudaErrorInvalidValue);
    auto &h=spec_hoist[device];
    std::lock_guard<std::mutex> guard(h.mutex);
    if (!h.ready || !h.held[slot]) return int(cudaErrorInvalidValue);
    SpecRestore restore;
    auto e=cudaSetDevice(device); if (e!=cudaSuccess) return e;
    if (ds_dg_capturing()) e=cudaEventSynchronize(h.done[slot]);
    else e=cudaStreamWaitEvent(ds_stream(), h.done[slot], 0);
    if (e!=cudaSuccess) {
        // Order the readers on the host instead; the slot is then free.
        e=cudaEventSynchronize(h.done[slot]);
        if (e!=cudaSuccess) return e;  // the slot stays held (retired)
    }
    h.held[slot]=false;
    spec_hoist_counters[1].fetch_add(1, std::memory_order_relaxed);
    return 0;
}
// hoisted, joined, not taken (server-wide).
extern "C" void ds4_spec_verify_hoist_counters(unsigned long long *out) {
    for (int i=0;i<3;++i) out[i]=spec_hoist_counters[i].load(std::memory_order_relaxed);
}

// `ds4_spec_verify_split` with the two normaliser variations: `prefetch`
// (0, 8, 16: `WW_SPEC_VERIFY_PREFETCH`) and, with `slot` >= 0, the q half
// already computed into `hoisted` (rows x 32 floats, by
// `ds4_spec_verify_norm_hoist` with the same rows, rows_q, vocab and tq;
// `WW_SPEC_VERIFY_HOIST_Q`): only the p half runs here, into `hoisted`, and
// the stream joins the hoisted half before `spec_verify_part`. The join is
// consumed on every return. With prefetch 0 and no slot this is exactly the
// plain split.
extern "C" int ds4_spec_verify_split_ex(int device,const float *p,const float *q,const float *draft,int rows_q,
                                        int rows,int vocab,float tp,float tq,unsigned long long seed,float *out,
                                        float *scratch,int parts,float *hoisted,int slot,int prefetch) {
    int e=0;
    if (rows<=0 || rows>32767 || rows_q<0 || rows_q>=rows || !(tp>0.f) || (rows_q>0 && !(tq>0.f)) || vocab>=(1<<24)
        || parts<1 || parts>SPEC_SPLIT_MAX_PARTS || !scratch || !spec_prefetch_valid(prefetch)
        || (slot>=0 && (!hoisted || rows_q==0)))
        e=int(cudaErrorInvalidValue);
    if (!e) e=int(cudaSetDevice(device));
    if (e) {
        if (slot>=0) ds4_spec_verify_norm_join(device,slot);
        return e;
    }
    MaxSum *warps=reinterpret_cast<MaxSum*>(slot>=0 ? hoisted : scratch);
    Winner *winners=reinterpret_cast<Winner*>(scratch+size_t(rows)*2*8*2);
    if (slot>=0) {
        spec_norm_launch<0>(prefetch,rows,ds_stream(),p,q,rows_q,vocab,tp,tq,warps);
        e=int(cudaGetLastError());
        const int j=ds4_spec_verify_norm_join(device,slot);
        if (e) return e;
        if (j) return j;
    } else {
        spec_norm_launch<-1>(prefetch,rows,ds_stream(),p,q,rows_q,vocab,tp,tq,warps);
        e=int(cudaGetLastError()); if (e) return e;
    }
    spec_verify_part<<<dim3(parts,rows),256,0,ds_stream()>>>(p,q,rows_q,vocab,tp,tq,seed,warps,winners);
    e=int(cudaGetLastError()); if (e) return e;
    spec_verify_finish<<<rows,256,0,ds_stream()>>>(p,q,draft,rows_q,vocab,tp,tq,seed,warps,winners,parts,out);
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

// ---------------------------------------------------------------------------
// `WW_SPEC_SAMPLING_DEVICE` (src/spec_feed.rs; docs/notes/planning-gap-ledger-
// 2026-12-12.md, "Built"): the sampled draft ids stay on the device.
// `ds4_markov_sample_batch` writes them to `ids` on the drafter's device as
// before. Instead of the blocking read-back (a cudaMemcpy that drains the
// drafter's legacy stream before the verify forward can be issued) the host
//   1. enqueues an async D2H of `ids` into a pinned ring slot and records an
//      event (`ds_spec_feed_read`), on the drafter's stream right after the
//      draw kernels, and does not wait;
//   2. at the verify forward's embedding scatters the drawn ids into the
//      forward's token-id vector on the layer-0 device (`ds_spec_feed_scatter`:
//      the destination stream waits for the drafter's stream, peer-copies the
//      ids into a landing buffer and converts the float ids to the u32 bit
//      patterns `ds_hc_gather_embed` reads);
//   3. waits for the slot's event only where the host itself first needs the
//      tokens (`ds_spec_feed_wait`): the layer-0 Engram gather, after that
//      layer's attention has been issued.
// The draws, the ids and every later kernel are those of the read-back path;
// only the moment the host sees the ids changes. Nothing here is issued
// while a decode graph records (the host resolves eagerly instead).
#define SPEC_FEED_SLOTS 16
#define SPEC_FEED_FLOATS 1024
namespace {
struct SpecFeedRing {
    float *host=nullptr;                    // SPEC_FEED_SLOTS x SPEC_FEED_FLOATS, pinned
    cudaEvent_t done[SPEC_FEED_SLOTS]={};   // each slot's D2H (recorded on the source device)
    int next=0;
};
SpecFeedRing spec_feed_rings[16];
struct SpecFeedFence {
    cudaEvent_t ready[16]={};               // [destination]: this source stream's tail
    cudaEvent_t copied[SPEC_FEED_SLOTS]={}; // per scatter on this destination
    int next=0;
};
SpecFeedFence spec_feed_fences[16];
}
// Async D2H of `n` floats at `src` (device `device`, its current stream)
// into the next pinned slot; *slot = that slot. Reusing a slot waits for its
// previous copy (long complete: a slot is read in the step that filled it).
extern "C" int ds_spec_feed_read(int device,const float *src,int n,int *slot) {
    if (device<0 || device>=16 || n<=0 || n>SPEC_FEED_FLOATS || !src || !slot) return int(cudaErrorInvalidValue);
    auto &r=spec_feed_rings[device];
    SPLIT_TRY(cudaSetDevice(device));
    if (!r.host) {
        SPLIT_TRY(cudaHostAlloc((void**)&r.host,size_t(SPEC_FEED_SLOTS)*SPEC_FEED_FLOATS*sizeof(float),
                                cudaHostAllocPortable));
        for (auto &e : r.done) SPLIT_TRY(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    }
    const int s=r.next;
    r.next=(s+1)%SPEC_FEED_SLOTS;
    SPLIT_TRY(cudaEventSynchronize(r.done[s]));
    SPLIT_TRY(cudaMemcpyAsync(r.host+size_t(s)*SPEC_FEED_FLOATS,src,size_t(n)*sizeof(float),
                              cudaMemcpyDeviceToHost,ds_stream()));
    SPLIT_TRY(cudaEventRecord(r.done[s],ds_stream()));
    *slot=s;
    return 0;
}
// 1 when the slot's copy has landed, 0 while it is pending (no wait), < 0 on
// an error.
extern "C" int ds_spec_feed_ready(int device,int slot) {
    if (device<0 || device>=16 || slot<0 || slot>=SPEC_FEED_SLOTS || !spec_feed_rings[device].host) return -1;
    int current=0;
    cudaGetDevice(&current);
    cudaSetDevice(device);
    cudaError_t e=cudaEventQuery(spec_feed_rings[device].done[slot]);
    cudaSetDevice(current);
    if (e==cudaSuccess) return 1;
    if (e==cudaErrorNotReady) { cudaGetLastError(); return 0; }
    return -int(e);
}
// Wait for the slot's copy and copy its first `n` floats to `out`. Keeps the
// caller's current device.
extern "C" int ds_spec_feed_wait(int device,int slot,float *out,int n) {
    if (device<0 || device>=16 || slot<0 || slot>=SPEC_FEED_SLOTS || n<=0 || n>SPEC_FEED_FLOATS || !out
        || !spec_feed_rings[device].host)
        return int(cudaErrorInvalidValue);
    auto &r=spec_feed_rings[device];
    int current=0;
    cudaGetDevice(&current);
    cudaError_t e=cudaSetDevice(device);
    if (e==cudaSuccess) e=cudaEventSynchronize(r.done[slot]);
    if (e==cudaSuccess) memcpy(out,r.host+size_t(slot)*SPEC_FEED_FLOATS,size_t(n)*sizeof(float));
    cudaSetDevice(current);
    return int(e);
}
// The scatter's pair table, a kernel parameter (4 + 2 x 256 x 4 bytes):
// ids_bits[dst[i]] = the id at src[from[i]], i < count.
#define SPEC_FEED_PAIRS 256
struct SpecFeedPairs {
    int count;
    int dst[SPEC_FEED_PAIRS];
    int from[SPEC_FEED_PAIRS];
};
// A drawn id is float(id) (`finish_draft_rows`). -1 (a failed chain) or any
// value that is not an id in [0, vocab) becomes token 0, so the embedding
// gather stays in bounds; the host rejects such a chain when it reads the ids
// (`spec_feed::ids_from_host`) and fails that session's round.
__global__ void spec_feed_scatter(unsigned *ids_bits,const float *src,SpecFeedPairs t,int vocab) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=t.count) return;
    float f=src[t.from[i]];
    ids_bits[t.dst[i]]=(f>=0.f && f<float(vocab) && f==floorf(f)) ? unsigned(f) : 0u;
}
// The destination's current stream waits for the source's current stream
// (the draw kernels), copies `src_n` floats of `src` (device `src_device`)
// into `landing` (on `dst_device`; skipped when both are one device) and
// scatters them into `ids_bits`. Ends on `dst_device`. *fence = an event slot
// recorded after the scatter (`ds_spec_feed_fence` waits for it): `src` is
// freed on its own device's stream, which does not order after this copy.
extern "C" int ds_spec_feed_scatter(int dst_device,unsigned *ids_bits,float *landing,int src_device,
                                    const float *src,int src_n,const int *dst,const int *from,int count,
                                    int vocab,int *fence) {
    if (dst_device<0 || dst_device>=16 || src_device<0 || src_device>=16 || !ids_bits || !src || src_n<=0
        || count<=0 || count>SPEC_FEED_PAIRS || !dst || !from || !fence || (src_device!=dst_device && !landing))
        return int(cudaErrorInvalidValue);
    SpecFeedPairs t{};
    t.count=count;
    for (int i=0;i<count;++i) {
        if (dst[i]<0 || from[i]<0 || from[i]>=src_n) return int(cudaErrorInvalidValue);
        t.dst[i]=dst[i]; t.from[i]=from[i];
    }
    auto enqueue=[&]() -> int {
        auto &f=spec_feed_fences[dst_device];
        const float *read=src;
        if (src_device!=dst_device) {
            auto &ready=spec_feed_fences[src_device].ready[dst_device];
            SPLIT_TRY(cudaSetDevice(src_device));
            if (!ready) SPLIT_TRY(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
            SPLIT_TRY(cudaEventRecord(ready,ds_stream()));
            SPLIT_TRY(cudaSetDevice(dst_device));
            SPLIT_TRY(cudaStreamWaitEvent(ds_stream(),ready,0));
            SPLIT_TRY(cudaMemcpyPeerAsync(landing,dst_device,src,src_device,size_t(src_n)*sizeof(float),
                                          ds_stream()));
            read=landing;
        } else {
            SPLIT_TRY(cudaSetDevice(dst_device));
        }
        spec_feed_scatter<<<(count+255)/256,256,0,ds_stream()>>>(ids_bits,read,t,vocab);
        SPLIT_TRY(cudaGetLastError());
        const int s=f.next;
        f.next=(s+1)%SPEC_FEED_SLOTS;
        if (!f.copied[s]) SPLIT_TRY(cudaEventCreateWithFlags(&f.copied[s],cudaEventDisableTiming));
        else SPLIT_TRY(cudaEventSynchronize(f.copied[s]));
        SPLIT_TRY(cudaEventRecord(f.copied[s],ds_stream()));
        *fence=s;
        return 0;
    };
    int result=enqueue();
    if (result!=0) {
        // As ds_split_gather: nothing queued may outlive an error return.
        cudaSetDevice(src_device); cudaDeviceSynchronize();
        cudaSetDevice(dst_device); cudaDeviceSynchronize();
    }
    return result;
}
// Wait for a scatter's copy (before its source ids may be freed). Keeps the
// caller's current device.
extern "C" int ds_spec_feed_fence(int dst_device,int fence) {
    if (dst_device<0 || dst_device>=16 || fence<0 || fence>=SPEC_FEED_SLOTS) return int(cudaErrorInvalidValue);
    cudaEvent_t e=spec_feed_fences[dst_device].copied[fence];
    if (!e) return 0;
    int current=0;
    cudaGetDevice(&current);
    cudaSetDevice(dst_device);
    cudaError_t r=cudaEventSynchronize(e);
    cudaSetDevice(current);
    return int(r);
}
