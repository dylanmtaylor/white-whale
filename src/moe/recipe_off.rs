//! Stand-ins for the cold-stream and device-descriptor group kernels of
//! `native/recipe_prefill.cu`, which `build.rs` compiles only with the
//! `recipe-prefill` feature. Their callers run only on a device with
//! `recipe_prefill` set, which `recipe_prefill_enabled`/`tp2_prefill_enabled`
//! refuse without the feature; the stand-ins keep the default build (and its
//! `cargo test`) linking and fail with `cudaErrorNotSupported` if reached.
#![allow(clippy::too_many_arguments)]
use super::{Job, RoutedRow};
use std::ffi::c_void;
/// cudaErrorNotSupported, as `ds_moe_run_dev` returns for S8B groups without the feature.
const NOT_SUPPORTED: i32 = 801;
pub(super) unsafe fn ds_cold_stream_create(_device: i32, _out: *mut *mut c_void) -> i32 {
    NOT_SUPPORTED
}
pub(super) unsafe fn ds_cold_stream_destroy(_stream: *mut c_void) {}
pub(super) unsafe fn ds_cold_ring_init(_stream: *mut c_void, _slots: i32) -> i32 {
    NOT_SUPPORTED
}
pub(super) unsafe fn ds_cold_stage(
    _stream: *mut c_void,
    _pinned: *const *const c_void,
    _n: i32,
    _slots_out: *mut *mut c_void,
) -> i32 {
    NOT_SUPPORTED
}
pub(super) unsafe fn ds_recipe_group_cold(
    _stream: *mut c_void,
    _jobs: *const Job,
    _n_jobs: i32,
    _routes: *const RoutedRow,
    _rows: i32,
    _x: *const c_void,
    _x_half: i32,
    _weighted: *mut f32,
    _max_ctas: i32,
    _staged: i32,
) -> i32 {
    NOT_SUPPORTED
}
pub(super) unsafe fn ds_recipe_group_dev(
    _scratch: *mut *mut c_void,
    _capacity: *mut usize,
    _jobs_dev: *const c_void,
    _nj: i32,
    _rows_dev: *const c_void,
    _rows: i32,
    _x: *const c_void,
    _x_half: i32,
    _weighted: *mut f32,
) -> i32 {
    NOT_SUPPORTED
}
