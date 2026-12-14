//! The serving settings `serve` reads after the model load, checked by the boot check before it
//! (code review API pass 2, N2: a typo used to cost a full load, then `restart: always` repeated
//! it). Each check runs the reader's own parse, so the boot and the reader can not disagree;
//! `env_registry::PARSED` lists them.

use crate::env_registry::Lookup;

fn text(e: anyhow::Error) -> String {
    format!("{e:#}")
}

/// `WW_FAULT_EXIT_SECONDS` (`liveness::parse_fault_exit`).
pub(crate) fn fault_exit(var: Lookup) -> Result<(), String> {
    super::liveness::parse_fault_exit(var("WW_FAULT_EXIT_SECONDS").as_deref()).map(drop).map_err(text)
}

/// `WW_SHUTDOWN_DRAIN_S` (`shutdown::parse_drain`).
pub(crate) fn shutdown_drain(var: Lookup) -> Result<(), String> {
    super::shutdown::parse_drain(var("WW_SHUTDOWN_DRAIN_S").as_deref()).map(drop).map_err(text)
}

/// `WW_STEP_HANG_S` (`step_watch::parse_step_hang`; pass 3, Q2).
pub(crate) fn step_hang(var: Lookup) -> Result<(), String> {
    crate::step_watch::parse_step_hang(var("WW_STEP_HANG_S").as_deref()).map(drop).map_err(text)
}

/// `WW_MAX_SEQS`, `WW_MAX_LIVE_SEQS`, `WW_SWAP_QUANTUM_STEPS` together (`WW_MAX_LIVE_SEQS` is
/// bounded by `WW_MAX_SEQS`).
pub(crate) fn sequence_limits(var: Lookup) -> Result<(), String> {
    super::scheduler::Limits::from_lookup(var).map(drop).map_err(text)
}

/// `WW_PREFIX_WAIT_MS`.
pub(crate) fn prefix_wait(var: Lookup) -> Result<(), String> {
    super::scheduler::PrefixWait::parse(var("WW_PREFIX_WAIT_MS").as_deref()).map(drop).map_err(text)
}

/// The `WW_HTTP_*` connection limits (also parsed by `Startup::bind`, before the load).
pub(crate) fn http_limits(var: Lookup) -> Result<(), String> {
    super::http_server::HttpLimits::from_lookup(var).map(drop).map_err(text)
}

/// `WW_SWAP_RAM_MIB`, `WW_SWAP_DISK_MIB` (the live KV swap budgets, read after warm-up).
pub(crate) fn swap_budgets(var: Lookup) -> Result<(), String> {
    use crate::swap::{parse_budget, DISK_MIB_DEFAULT, RAM_MIB_DEFAULT};
    parse_budget("WW_SWAP_RAM_MIB", var("WW_SWAP_RAM_MIB").as_deref(), RAM_MIB_DEFAULT).map_err(text)?;
    parse_budget("WW_SWAP_DISK_MIB", var("WW_SWAP_DISK_MIB").as_deref(), DISK_MIB_DEFAULT).map_err(text)?;
    Ok(())
}
