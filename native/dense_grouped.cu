// `WW_DENSE_GROUPED=1` kernels (see native/dense_grouped.cuh and the
// launch description in native/dense.cu, `ds_project_grouped`).
#include "stream.cuh"
#define DS4_MXFP8_TILES_ONLY
#include "mxfp8.cuh"
#include "dense_grouped.cuh"

// The job owning this CTA (uniform across the CTA): the last job whose first
// CTA is at or before blockIdx.x (`first` ascends from 0).
template<typename Group>
__device__ __forceinline__ int dense_group_job(const Group &g) {
    int j = 0;
    for (int k = 1; k < g.count; ++k)
        if (int(blockIdx.x) >= g.job[k].first) j = k;
    return j;
}
template<bool PerRowScale, int TokenTiles, bool Pdl>
__global__ void mx_project(DenseGrouped, const __grid_constant__ MxGroup g) {
    ww_pdl_wait<Pdl>();  // PDL: before any job's input / partials are touched
    const MxGroupJob &J = g.job[dense_group_job(g)];
    const unsigned local = blockIdx.x - unsigned(J.first);
    const TileCoord<false> tc{local % unsigned(J.gx), (local / unsigned(J.gx)) % unsigned(J.gy),
                              local / (unsigned(J.gx) * unsigned(J.gy)), unsigned(J.gx)};
    mx_project_tile<PerRowScale, TokenTiles, false, false>(J.weights, J.scales, J.input, J.partial, J.rows, J.cols,
                                                          J.batch, 1, J.splits, nullptr, nullptr, nullptr, 0, tc);
    ww_pdl_trigger<Pdl>();
}
template<typename W, int R, int TB, bool Pdl>
__global__ void __launch_bounds__(128) stable_dot(WeightStationary, DenseGrouped, const __grid_constant__ DotGroup g) {
    ww_pdl_wait<Pdl>();  // PDL: before any job's x / parts are touched
    const DotGroupJob &J = g.job[dense_group_job(g)];
    const unsigned local = blockIdx.x - unsigned(J.first);
    const TileCoord<false> tc{local % unsigned(J.gx), (local / unsigned(J.gx)) % unsigned(J.gy),
                              local / (unsigned(J.gx) * unsigned(J.gy)), unsigned(J.gx)};
    stable_dot_ws_tile<W, R, TB, false>(static_cast<const W *>(J.weights), J.x, J.parts, J.rows, J.cols, J.batch, 1, tc,
                                        threadIdx.x);
    ww_pdl_trigger<Pdl>();
}
// `mx_sum` per job: element i of job k is `mx_sum`'s element i of that job's
// standalone launch (256 threads per CTA, same loop and rounding).
template<bool Pdl>
__global__ void mx_sum(DenseGrouped, const __grid_constant__ SumGroup g) {
    ww_pdl_wait<Pdl>();  // PDL: before the jobs' split partials are read
    const SumGroupJob &J = g.job[dense_group_job(g)];
    size_t i = size_t(blockIdx.x - unsigned(J.first)) * blockDim.x + threadIdx.x;
    if (i < J.count) {
        float v = 0;
        for (int k = 0; k < J.splits; ++k) v += J.parts[size_t(k) * J.count + i];
        J.result[i] = J.round ? __bfloat162float(__float2bfloat16_rn(v)) : v;
    }
    ww_pdl_trigger<Pdl>();
}

cudaError_t ds_grouped_mx_project(const MxGroup &g, int tiles, int ctas) {
    using Fn = void (*)(DenseGrouped, MxGroup);
    if (tiles == 4)
        ww_launch(WW_PDL_KERNEL(static_cast<Fn>(mx_project<false, 4, Pdl>)), ctas, 128, 0, ds_stream(), DenseGrouped{}, g);
    else if (tiles == 2)
        ww_launch(WW_PDL_KERNEL(static_cast<Fn>(mx_project<false, 2, Pdl>)), ctas, 128, 0, ds_stream(), DenseGrouped{}, g);
    else
        ww_launch(WW_PDL_KERNEL(static_cast<Fn>(mx_project<false, 1, Pdl>)), ctas, 128, 0, ds_stream(), DenseGrouped{}, g);
    return cudaGetLastError();
}
cudaError_t ds_grouped_stable_dot(const DotGroup &g, int mode, int rows_per_cta, int tokens_per_cta, int ctas) {
    ws_tiles_dispatch(rows_per_cta, tokens_per_cta, [&](auto rows_tag, auto tokens_tag) {
        constexpr int R = decltype(rows_tag)::value, TB = decltype(tokens_tag)::value;
        using Fn = void (*)(WeightStationary, DenseGrouped, DotGroup);
        if (mode == 5)
            ww_launch(WW_PDL_KERNEL(static_cast<Fn>(stable_dot<float, R, TB, Pdl>)), ctas, 128, 0, ds_stream(), WeightStationary{},
                      DenseGrouped{}, g);
        else
            ww_launch(WW_PDL_KERNEL(static_cast<Fn>(stable_dot<__nv_bfloat16, R, TB, Pdl>)), ctas, 128, 0, ds_stream(),
                      WeightStationary{}, DenseGrouped{}, g);
    });
    return cudaGetLastError();
}
cudaError_t ds_grouped_mx_sum(const SumGroup &g, int blocks) {
    using Fn = void (*)(DenseGrouped, SumGroup);
    ww_launch(WW_PDL_KERNEL(static_cast<Fn>(mx_sum<Pdl>)), blocks, 256, 0, ds_stream(), DenseGrouped{}, g);
    return cudaGetLastError();
}
