#pragma once
#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "pdl.cuh"
#include "decode_fuse.cuh"

// `DS4_MXFP8_TILES_ONLY` (native/dense_grouped.cu): only the device bodies
// and templates; the non-template kernels below are defined once, in
// native/dense.cu's translation unit.
#ifndef DS4_MXFP8_TILES_ONLY
// Store the four FP8 pairs that feed the A operand of m16n8k16 together
// for each lane. Adjacent warps share one 64-output tile.
__global__ void mx_retile(const unsigned char *src, uint2 *dst, int rows,int cols) {
    const int warp=threadIdx.x/32, lane=threadIdx.x%32;
    const int n=blockIdx.x*64+warp*16+lane/4;
    const int k=blockIdx.y*16+2*(lane%4);
    unsigned short a[4];
    a[0]=*reinterpret_cast<const unsigned short*>(src+size_t(n)*cols+k);
    a[1]=*reinterpret_cast<const unsigned short*>(src+size_t(n+8)*cols+k);
    a[2]=*reinterpret_cast<const unsigned short*>(src+size_t(n)*cols+k+8);
    a[3]=*reinterpret_cast<const unsigned short*>(src+size_t(n+8)*cols+k+8);
    const size_t i=(size_t(blockIdx.x)*(cols/16)+blockIdx.y)*128+threadIdx.x;
    dst[i]=make_uint2((unsigned(a[1])<<16)|a[0],(unsigned(a[3])<<16)|a[2]);
}
#endif
__device__ __forceinline__ unsigned mx_bf_pair(unsigned short q, __nv_bfloat162 scale) {
    const auto raw=__nv_cvt_fp8x2_to_bf162raw(q,__NV_E4M3);
    __nv_bfloat162_raw pair=__hmul2(__nv_bfloat162(raw),scale);
    return (unsigned(pair.y)<<16)|pair.x;
}
// Fused variant (`Fused`): the B operand is read as FP32 and rounded to BF16
// on the fly (what `prepare` did in its own launch), and the last-arriving
// split CTA of each (row tile, token tile) sums the split partials in order
// 0..splits-1 and writes the result (what `mx_sum` did), so one launch
// replaces three with the same arithmetic. `counters` holds one int per
// (row tile, token tile), zero between launches (the last CTA resets it).
//
// The body reads its tile coordinates through `TileCoord` (`x` = 64-row tile,
// `y` = token tile, `z` = split, `gx` = row tiles of the launch; unsigned, as
// the built-in coordinates are), so the grouped launch below
// (`WW_DENSE_GROUPED=1`) runs exactly this code for each job's tiles. The
// plain kernel's `TileCoord<true>` reads the built-in registers where the
// kernel always read them (its SASS is unchanged).
template<bool Builtin> struct TileCoord {
    unsigned bx, by, bz, gdx;
    __device__ __forceinline__ unsigned x() const { if constexpr (Builtin) return blockIdx.x; else return bx; }
    __device__ __forceinline__ unsigned y() const { if constexpr (Builtin) return blockIdx.y; else return by; }
    __device__ __forceinline__ unsigned z() const { if constexpr (Builtin) return blockIdx.z; else return bz; }
    __device__ __forceinline__ unsigned gx() const { if constexpr (Builtin) return gridDim.x; else return gdx; }
};
// `RoundB` (`WW_DECODE_FUSE=prep`, `mx_project(FuseRound, ...)`): the
// `Fused` B path alone (FP32 input rounded to BF16 per element, what
// `prepare` stored) with the plain kernel's split partials (no last-CTA sum).
template<bool PerRowScale, int TokenTiles, bool Fused, bool Builtin, bool RoundB = false>
__device__ __forceinline__ void mx_project_tile(const uint2 *weights,const unsigned char *scales,
        const __nv_bfloat16 *input,float *partial,int rows,int cols,int batch,int groups,int splits,
        const float *x32, float *result, int *counters, int round, const TileCoord<Builtin> tc) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=tc.x()*64+warp*16;
    int group=row/(rows/groups);
    const int first_token = tc.y() * (8 * TokenTiles);
    int kt=cols/16;
    int kbeg=(tc.z()*kt/splits),kend=((tc.z()+1)*kt/splits);
    float c[TokenTiles][4] = {};
    for(int tile=kbeg;tile<kend;++tile) {
        uint2 w=weights[(size_t(tc.x())*kt+tile)*128+threadIdx.x];
        const int scale_row=PerRowScale ? row+lane/4 : row/32;
        unsigned exp=scales[scale_row*(cols/32)+tile/2];
        __nv_bfloat16 scale=__ushort_as_bfloat16(exp==0 ? 0x40u : exp<<7);
        __nv_bfloat162 s=__halves2bfloat162(scale,scale), s8=s;
        if constexpr(PerRowScale) {
            unsigned exp8=scales[(scale_row+8)*(cols/32)+tile/2];
            __nv_bfloat16 v8=__ushort_as_bfloat16(exp8==0 ? 0x40u : exp8<<7);
            s8=__halves2bfloat162(v8,v8);
        }
        unsigned a0=mx_bf_pair(w.x,s),a1=mx_bf_pair(w.x>>16,s8);
        unsigned a2=mx_bf_pair(w.y,s),a3=mx_bf_pair(w.y>>16,s8);
        // Separate accumulators share the expanded weights. Each token retains
        // the same MMA instruction sequence and split-K reduction order.
#pragma unroll
        for (int t = 0; t < TokenTiles; ++t) {
            int token = first_token + 8 * t + lane / 4;
            unsigned b0 = 0, b1 = 0;
            if (token < batch) {
                if constexpr (Fused || RoundB) {
                    const float *v = x32 + (size_t(token) * groups + group) * cols
                                     + tile * 16 + 2 * (lane % 4);
                    const float2 p0 = *reinterpret_cast<const float2 *>(v);
                    const float2 p1 = *reinterpret_cast<const float2 *>(v + 8);
                    __nv_bfloat162_raw r0 = __floats2bfloat162_rn(p0.x, p0.y);
                    __nv_bfloat162_raw r1 = __floats2bfloat162_rn(p1.x, p1.y);
                    b0 = (unsigned(r0.y) << 16) | r0.x;
                    b1 = (unsigned(r1.y) << 16) | r1.x;
                } else {
                    const auto *v = input + (size_t(token) * groups + group) * cols
                                    + tile * 16 + 2 * (lane % 4);
                    b0 = *reinterpret_cast<const unsigned *>(v);
                    b1 = *reinterpret_cast<const unsigned *>(v + 8);
                }
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                         : "+f"(c[t][0]), "+f"(c[t][1]), "+f"(c[t][2]), "+f"(c[t][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    row += lane / 4;
#pragma unroll
    for (int t = 0; t < TokenTiles; ++t) {
        const int token = first_token + 8 * t + 2 * (lane % 4);
        if (token < batch) {
            float *out = partial + (size_t(tc.z()) * batch + token) * rows + row;
            out[0] = c[t][0];
            out[8] = c[t][2];
            if (token + 1 < batch) {
                out[rows] = c[t][1];
                out[rows + 8] = c[t][3];
            }
        }
    }
    if constexpr (Fused) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const int slot = tc.y() * tc.gx() + tc.x();
            last = atomicAdd(counters + slot, 1) == splits - 1;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        const int row0 = tc.x() * 64;
        constexpr int tokens = 8 * TokenTiles;
        for (int i = threadIdx.x; i < 64 * tokens; i += blockDim.x) {
            const int r = i % 64, token = first_token + i / 64;
            if (token >= batch) continue;
            float v = 0;
            for (int k = 0; k < splits; ++k)
                v += __ldcg(partial + (size_t(k) * batch + token) * rows + row0 + r);
            result[size_t(token) * rows + row0 + r] =
                round ? __bfloat162float(__float2bfloat16_rn(v)) : v;
        }
        if (threadIdx.x == 0) counters[tc.y() * tc.gx() + tc.x()] = 0;
    }
}
template<bool PerRowScale, int TokenTiles = 1, bool Fused = false, bool Pdl>
__global__ void mx_project(const uint2 *weights,const unsigned char *scales,
        const __nv_bfloat16 *input,float *partial,int rows,int cols,int batch,int groups,int splits,
        const float *x32 = nullptr, float *result = nullptr, int *counters = nullptr, int round = 0) {
    ww_pdl_wait<Pdl>();  // PDL: before the input / partial / counter accesses of the tile body
    mx_project_tile<PerRowScale, TokenTiles, Fused, true>(weights, scales, input, partial, rows, cols, batch,
        groups, splits, x32, result, counters, round, TileCoord<true>{});
    ww_pdl_trigger<Pdl>();
}
// `WW_DECODE_FUSE=prep` (and `hop` with `Spin`): `prepare -> mx_project` as
// one launch. The B operand is the FP32 input rounded per element with
// `__floats2bfloat162_rn` (the `Fused` path), bit for bit what `prepare`
// stored (`__float2bfloat16_rn` of the BF16-exact `bf16(x)`); weights, MMA
// sequence and partial stores are the plain kernel's. `Spin`: the TP-input
// poller folded in (`fuse_spin_cta` before the tile body).
template<bool PerRowScale, int TokenTiles, bool Spin, bool Pdl>
__global__ void mx_project(FuseRound, const __grid_constant__ HopSpin spin, const uint2 *weights,
                           const unsigned char *scales, const float *x32, float *partial, int rows, int cols,
                           int batch, int groups, int splits) {
    ww_pdl_wait<Pdl, !Spin>();  // PDL: before the flag spin and the input / partial accesses of the tile body
    if constexpr (Spin) fuse_spin_cta(spin);
    mx_project_tile<PerRowScale, TokenTiles, false, true, true>(weights, scales, nullptr, partial, rows, cols,
        batch, groups, splits, x32, nullptr, nullptr, 0, TileCoord<true>{});
    ww_pdl_trigger<Pdl>();
}
#ifndef DS4_MXFP8_TILES_ONLY
template<bool Pdl>
__global__ void mx_sum(const float *parts,float *result,size_t count,int splits,bool round) {
    ww_pdl_wait<Pdl>();  // PDL: before the split partials (written by the projection) are read
    fuse_sum_elem(parts, result, count, splits, round);
    ww_pdl_trigger<Pdl>();
}
// `WW_DECODE_FUSE=hop`: `mx_sum` followed by the hop signal of its output
// (the direct TP return stored into the owner's landing): `mx_sum`'s body,
// then `hop_push_kernel`'s last-CTA publish (system fence per CTA, counter,
// system fence, `st.release.sys`) instead of a one-thread signal launch.
template<bool Pdl>
__global__ void mx_sum(FusePublish, const __grid_constant__ HopPublish pub, const float *parts, float *result,
                       size_t count, int splits, bool round) {
    ww_pdl_wait<Pdl>();  // PDL: before the split partials are read and the landing (and flag) written
    fuse_sum_elem(parts, result, count, splits, round);
    fuse_publish(pub);
    ww_pdl_trigger<Pdl>();
}
#endif

// Router, HC and compressor weights are small enough to use a deterministic
// split dot product. Splits and FP32 reduction order depend only on K.
// T tokens per block share each weight load. Every token's sum runs in the
// same order for any T, so the tile size changes only the weight re-reads.
template<typename W, bool Fused = false, int T = 4, bool Pdl>
__global__ void stable_dot(const W *weights,const float *x,float *parts,int rows,
                           int cols,int batch,int groups,int splits,
                           float *result = nullptr, int *counters = nullptr, int round = 0) {
    ww_pdl_wait<Pdl>();  // PDL: before x (the upstream activation), parts and counters are touched
    int row=blockIdx.x,first=blockIdx.y*T,tid=threadIdx.x;
    int group=row/(rows/groups);
    int start=blockIdx.z*1024,end=min(start+1024,cols);
    float acc[T]={};
    for(int j=start+tid;j<end;j+=blockDim.x) {
        float w=float(weights[size_t(row)*cols+j]);
        #pragma unroll
        for(int t=0;t<T;++t) if(first+t<batch) {
            float a=x[(size_t(first+t)*groups+group)*cols+j];
            if constexpr(sizeof(W)==2) a=__bfloat162float(__float2bfloat16_rn(a));
            acc[t]=fmaf(a,w,acc[t]);
        }
    }
    __shared__ float partial[T][4];
    #pragma unroll
    for(int t=0;t<T;++t) {
        for(int d=16;d;d/=2) acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
        if((tid&31)==0)partial[t][tid/32]=acc[t];
    }
    __syncthreads();
    if(tid<T && first+tid<batch){
        float v=(partial[tid][0]+partial[tid][1])+(partial[tid][2]+partial[tid][3]);
        parts[(size_t(blockIdx.z)*batch+first+tid)*rows+row]=v;
    }
    if constexpr (Fused) {
        // Same ordered split sum as `mx_sum`, done by the last split CTA of
        // this (row, token tile) once every partial is visible.
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int slot = blockIdx.y * gridDim.x + blockIdx.x;
            last = atomicAdd(counters + slot, 1) == splits - 1;
        }
        __syncthreads();
        if (!last) return;
        __threadfence();
        if (tid < T && first + tid < batch) {
            const size_t i = size_t(first + tid) * rows + row;
            float v = 0;
            for (int k = 0; k < splits; ++k)
                v += __ldcg(parts + size_t(k) * batch * rows + i);
            result[i] = round ? __bfloat162float(__float2bfloat16_rn(v)) : v;
        }
        if (tid == 0) counters[blockIdx.y * gridDim.x + blockIdx.x] = 0;
    }
    ww_pdl_trigger<Pdl>();
}

// `WW_STABLE_DOT_WS=1`: weight-stationary form of `stable_dot` (an overload
// selected by the `WeightStationary` tag, so nsys/ncu short names and the
// analysis families keep matching `stable_dot`; same
// `parts` layout, same `mx_sum` afterwards). A CTA owns R consecutive rows of
// one 1024-column split and TB tokens. Thread `tid` keeps the R x 8 weights
// it multiplies in registers (columns start + tid + 128 i, i = 0..7, the
// columns `stable_dot`'s thread `tid` visits) and streams each token's x
// chunk once, instead of every row's CTA re-reading x.
// The arithmetic of every (row, token, split) partial is `stable_dot`'s:
//   acc = 0; for i = 0..7 with j = start + tid + 128 i < end:
//            acc = fmaf(a_j, w_j, acc)   (a_j rounded to BF16 when W is BF16)
//   the same five-step `__shfl_down_sync` tree (d = 16, 8, 4, 2, 1) in each
//   of the four warps, then (p0 + p1) + (p2 + p3).
// Only which CTA loads which data changes. Requires blockDim.x == 128 and all
// R rows in one input group ((rows / groups) % R == 0, checked by the host).
struct WeightStationary {};
// Body of the weight-stationary kernel; `tc.x()` = R-row tile, `tc.y()` =
// split, `tc.z()` = TB-token tile (the plain kernel reads its built-in
// coordinates, the grouped launch passes each job's). `tid` is read by the
// calling kernel, where `__launch_bounds__(128)` bounds it (keeps the plain
// kernel's SASS byte-identical).
template<typename W, int R, int TB, bool Builtin>
__device__ __forceinline__ void stable_dot_ws_tile(const W *weights, const float *x, float *parts, int rows,
                                                   int cols, int batch, int groups, const TileCoord<Builtin> tc,
                                                   const int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    const int row0 = tc.x() * R;
    const int z = tc.y();
    const int first = tc.z() * TB;
    const int start = z * 1024, end = min(start + 1024, cols);
    const int group = row0 / (rows / groups);
    float w[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = start + tid + 128 * i;
            w[r][i] = j < end ? float(weights[size_t(row0 + r) * cols + j]) : 0.f;
        }
    __shared__ float partial[TB][R][4];
    const int count = min(TB, batch - first);
    for (int t = 0; t < count; ++t) {
        const float *xr = x + (size_t(first + t) * groups + group) * cols;
        float a[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = start + tid + 128 * i;
            a[i] = j < end ? xr[j] : 0.f;
            if constexpr (sizeof(W) == 2) a[i] = __bfloat162float(__float2bfloat16_rn(a[i]));
        }
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (start + tid + 128 * i < end) acc[r] = fmaf(a[i], w[r][i], acc[r]);
        }
#pragma unroll
        for (int d = 16; d; d /= 2)
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += __shfl_down_sync(0xffffffff, acc[r], d);
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < R; ++r) partial[t][r][warp] = acc[r];
    }
    __syncthreads();
    for (int o = tid; o < count * R; o += blockDim.x) {
        const int t = o / R, r = o % R;
        const float *p = partial[t][r];
        parts[(size_t(z) * batch + first + t) * rows + row0 + r] = (p[0] + p[1]) + (p[2] + p[3]);
    }
}
// `WW_STABLE_DOT_WS_R` / `WW_STABLE_DOT_WS_TB` select R and TB from
// {4, 8, 16} x {4, 8, 16} (native/dense.cu). Every pair is exact: a thread's
// columns (start + tid + 128 i), its `fmaf` chain, the warp tree and the
// combine depend on neither R nor TB; R only sets how many rows share a
// thread's x registers and TB how many tokens a CTA loops over.
template<typename W, int R, int TB, bool Pdl>
__global__ void __launch_bounds__(128) stable_dot(WeightStationary, const W *weights, const float *x, float *parts,
                                                     int rows, int cols, int batch, int groups) {
    ww_pdl_wait<Pdl>();  // PDL: before the tile body (weights first, then x); weight prefetch before it is stage 4
    stable_dot_ws_tile<W, R, TB, true>(weights, x, parts, rows, cols, batch, groups, TileCoord<true>{}, threadIdx.x);
    ww_pdl_trigger<Pdl>();
}
