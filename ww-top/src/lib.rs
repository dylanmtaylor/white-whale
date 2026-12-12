//! ww-top: a terminal dashboard for the White Whale engine's `/metrics` (docs/dashboard.md).
//! CUDA-free: it only speaks HTTP to the engine and runs `nvidia-smi` for the GPU panel. The engine binary
//! links this crate for `white-whale top`; the `ww-top` binary is the same entry point standalone.
pub mod app;
pub mod cli;
pub mod client;
pub mod config;
pub mod gpu;
pub mod metrics;
pub mod overview;
pub mod pages;
pub mod theme;
pub mod tuner;
pub mod ui;
pub mod whale;

pub use cli::run;
