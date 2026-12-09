#pragma once
// `WW_DENSE_GROUPED=1`: several independent projections of one decode layer
// in one launch (docs/notes/dense-grouped-launches-2026-12-07.md). The grid is
// one-dimensional: job k owns CTAs [first_k, first_{k+1}), and a CTA's local
// index decomposes into the (x, y, z) tile its job's own launch would have
// given it (x fastest). Each CTA then runs the unchanged tile body
// (`mx_project_tile`, `stable_dot_ws_tile` in native/mxfp8.cuh) on its job's
// weights, input, rows, splits and token tiling, so every output element is
// computed by the same instruction sequence and lands in the same partial
// slot (each job has its own slice of the partial buffer, laid out as its
// standalone launch's). The split sums run in one grouped `mx_sum` with the
// same in-order loop. Job tables travel as `__grid_constant__` kernel
// parameters (no device memory; capture-safe). The kernels are overloads with
// the plain kernels' names, so nsys short names and the analysis families
// stay `mx_project`, `stable_dot` and `mx_sum`.
//
// The kernels live in native/dense_grouped.cu, their own translation unit:
// adding them to native/dense.cu's module changed NVVM's code for the
// unchanged plain `stable_dot` and fused `mx_project` kernels there (same
// arithmetic, different scheduling); separately, dense.cu's device code stays
// byte-identical. native/dense.cu fills the tables and calls the launchers
// declared below.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <type_traits>
struct DenseGrouped {};
constexpr int kDenseGroupJobs = 16;
struct MxGroupJob {
    const uint2 *weights;
    const unsigned char *scales;
    const __nv_bfloat16 *input;
    float *partial;
    int rows, cols, batch, splits, gx, gy, first;
};
struct MxGroup {
    MxGroupJob job[kDenseGroupJobs];
    int count;
};
struct DotGroupJob {
    const void *weights;
    const float *x;
    float *parts;
    int rows, cols, batch, gx, gy, first;
};
struct DotGroup {
    DotGroupJob job[kDenseGroupJobs];
    int count;
};
struct SumGroupJob {
    const float *parts;
    float *result;
    size_t count;
    int splits, round, first;
};
struct SumGroup {
    SumGroupJob job[kDenseGroupJobs];
    int count;
};

// Launchers (native/dense_grouped.cu), on `ds_stream()` of the current device.
// `tiles`: mx_project token tiles (1, 2, 4). `mode`: 5 (FP32 W) or 6 (BF16 W).
cudaError_t ds_grouped_mx_project(const MxGroup &g, int tiles, int ctas);
cudaError_t ds_grouped_stable_dot(const DotGroup &g, int mode, int rows_per_cta, int tokens_per_cta, int ctas);
cudaError_t ds_grouped_mx_sum(const SumGroup &g, int blocks);

// Calls `f(integral_constant<R>, integral_constant<TB>)` for a runtime pair
// from {4, 8, 16} x {4, 8, 16} (the weight-stationary instantiations).
template<class F> static void ws_tiles_dispatch(int r, int tb, F &&f) {
  auto with_tb = [&](auto r_tag) {
    if (tb == 4) f(r_tag, std::integral_constant<int, 4>{});
    else if (tb == 16) f(r_tag, std::integral_constant<int, 16>{});
    else f(r_tag, std::integral_constant<int, 8>{});
  };
  if (r == 4) with_tb(std::integral_constant<int, 4>{});
  else if (r == 16) with_tb(std::integral_constant<int, 16>{});
  else with_tb(std::integral_constant<int, 8>{});
}
