//! ww-top: a terminal dashboard for the White Whale engine's `/metrics` (docs/dashboard.md).
//! CUDA-free: it only speaks HTTP to the engine and runs `nvidia-smi` for the GPU panel.
pub mod app;
pub mod client;
pub mod config;
pub mod gpu;
pub mod metrics;
pub mod ui;
