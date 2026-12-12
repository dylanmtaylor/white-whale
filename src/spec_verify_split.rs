//! `WW_SPEC_VERIFY_SPLIT` (runtime-switchable, default off): the
//! `WW_SPEC_SAMPLING` verification (`ds4_spec_verify`) with every row spread
//! over many blocks, bit-identical outputs
//! (docs/notes/planning-gap-ledger-2026-12-12.md, section 10).
//!
//! The single-block kernel `spec_verify_rows` runs one 256-thread block per
//! verify row over the whole 129,280-entry vocabulary: two passes with
//! `expf`, Philox and `logf` per entry, 0.617 ms per planning step at ~3.4
//! rows (session O), ~70 % of the temperature-1 surcharge. The split
//! (`ds4_spec_verify_split`, `native/sample.cu`) keeps every operation and
//! its order:
//!
//! - **Normalisers** (softmax max and sum of p / T and q / tq): the single
//!   block folds them per thread over ids t, t + 256, ..., reduces each warp
//!   with a shuffle tree and then folds the 8 warp results in order. The split
//!   runs each (row, p or q, warp) as its own 32-thread block with the same
//!   fold and tree, and repeats the 8-warp fold in the same order where the
//!   values are used. Float sums depend on order; this order is the same, so
//!   the bits are (two per-half partial sums would not be: `tests`).
//! - **Residual and bonus draws:** per entry the same expressions given the
//!   same normalisers, reduced with `best`, a total order (value desc, id
//!   asc, invalid absorbing): the winner does not depend on how the
//!   vocabulary is cut. `parts` blocks per row each take a contiguous range.
//! - **Acceptance:** one thread per row, the single block's thread-0 code.
//!
//! The value is the residual blocks per row: unset / empty / `0` = the
//! single-block kernel (today), 1..=256 = the split with that many blocks.
//! Read once per verification (a runtime change applies from the next
//! step); every value verifies to the same accept decisions and tokens, so a
//! flip can never change outputs.
use std::sync::OnceLock;

/// The most residual blocks per row (`SPEC_SPLIT_MAX_PARTS`).
pub(crate) const MAX_PARTS: u32 = 256;

pub(crate) fn parse(v: Option<&str>) -> Result<Option<u32>, String> {
    match v {
        None | Some("") | Some("0") => Ok(None),
        Some(s) => s
            .parse::<u32>()
            .ok()
            .filter(|n| (1..=MAX_PARTS).contains(n) && s.bytes().all(|b| b.is_ascii_digit()))
            .map(Some)
            .ok_or_else(|| format!("WW_SPEC_VERIFY_SPLIT must be empty, 0 or 1..={MAX_PARTS}, got {s:?}")),
    }
}

/// The runtime-flag encoding (`runtime_flags::FLAGS`): 0 = off.
pub(crate) fn encode(v: Option<&str>) -> u64 {
    parse(v).ok().flatten().map_or(0, u64::from)
}

fn boot() -> Option<u32> {
    static BOOT: OnceLock<Option<u32>> = OnceLock::new();
    // `validate_env` failed the boot on a bad value; the tests read here.
    *BOOT.get_or_init(|| parse(crate::env::var("WW_SPEC_VERIFY_SPLIT").ok().as_deref()).unwrap_or(None))
}

/// Fail the boot on a malformed value (`Model::open`).
pub(crate) fn validate_env() -> anyhow::Result<()> {
    parse(crate::env::var("WW_SPEC_VERIFY_SPLIT").ok().as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with the split on at boot.
pub(crate) fn boot_line() -> Option<String> {
    boot().map(|n| format!("spec sampling verification: split, {n} residual blocks per row (bit-identical)"))
}

/// The residual blocks per row in effect (`None` = the single-block kernel):
/// a runtime override wins over the boot environment.
pub(crate) fn parts() -> Option<u32> {
    crate::runtime_flags::SPEC_VERIFY_SPLIT
        .get()
        .map_or(boot(), |code| (code != 0).then_some(code as u32))
}

#[cfg(test)]
#[path = "spec_verify_split/tests.rs"]
mod tests;
