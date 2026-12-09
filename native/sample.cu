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
