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
//!
//! Two normaliser levers on top of the split (planning-gap round 2, lever e;
//! docs/notes/planning-gap-round2-2026-12-13.md sections 3(e) and 6), both
//! runtime-switchable, default off, effective only while the split is on,
//! and bit-identical by construction:
//!
//! - **`WW_SPEC_VERIFY_HOIST_Q=0|1`** (e1): the q half of the normalisers
//!   depends only on the drafter's rows, which exist right after the draw.
//!   With the flag on, the draw (`Runtime::markov_sample_batch`) launches that
//!   half on a side stream of the drafting device, and the verification runs
//!   only the p half and joins the side launch (an event wait, no host sync)
//!   before `spec_verify_part`. Same kernel arithmetic, same order. Read once
//!   per draw; a round keeps what its draw launched.
//! - **`WW_SPEC_VERIFY_PREFETCH=0|8|16`** (e2): each normaliser lane loads
//!   its next 8 or 16 entries into registers before folding them, in the
//!   same order (the plain loop issues one dependent load per entry). Read
//!   once per verification (a hoisted q half uses the depth in force at its
//!   draw).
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
    parse_hoist(crate::env::var("WW_SPEC_VERIFY_HOIST_Q").ok().as_deref()).map_err(anyhow::Error::msg)?;
    parse_prefetch(crate::env::var("WW_SPEC_VERIFY_PREFETCH").ok().as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with the split on at boot.
pub(crate) fn boot_line() -> Option<String> {
    boot().map(|n| {
        let mut line = format!("spec sampling verification: split, {n} residual blocks per row (bit-identical)");
        if boot_hoist() {
            line.push_str(", q normaliser hoisted to the draw");
        }
        if boot_prefetch() > 0 {
            line.push_str(&format!(", normaliser prefetch {}", boot_prefetch()));
        }
        line
    })
}

/// The residual blocks per row in effect (`None` = the single-block kernel):
/// a runtime override wins over the boot environment.
pub(crate) fn parts() -> Option<u32> {
    crate::runtime_flags::SPEC_VERIFY_SPLIT
        .get()
        .map_or(boot(), |code| (code != 0).then_some(code as u32))
}

/// `WW_SPEC_VERIFY_HOIST_Q`: unset, empty or `0` = off, `1` = on.
pub(crate) fn parse_hoist(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("WW_SPEC_VERIFY_HOIST_Q must be empty, 0 or 1, got {other:?}")),
    }
}
pub(crate) fn encode_hoist(v: Option<&str>) -> u64 {
    u64::from(parse_hoist(v).unwrap_or(false))
}

/// The prefetch depths the kernel is instantiated for (`spec_norm_launch`).
pub(crate) const PREFETCH_DEPTHS: [u32; 3] = [0, 8, 16];

/// `WW_SPEC_VERIFY_PREFETCH`: unset, empty or `0` = off, `8` or `16`.
pub(crate) fn parse_prefetch(v: Option<&str>) -> Result<u32, String> {
    match v {
        None | Some("") => Ok(0),
        Some(s) => s
            .parse::<u32>()
            .ok()
            .filter(|n| PREFETCH_DEPTHS.contains(n) && s.bytes().all(|b| b.is_ascii_digit()))
            .ok_or_else(|| format!("WW_SPEC_VERIFY_PREFETCH must be empty, 0, 8 or 16, got {s:?}")),
    }
}
pub(crate) fn encode_prefetch(v: Option<&str>) -> u64 {
    u64::from(parse_prefetch(v).unwrap_or(0))
}

fn boot_hoist() -> bool {
    static BOOT: OnceLock<bool> = OnceLock::new();
    *BOOT.get_or_init(|| parse_hoist(crate::env::var("WW_SPEC_VERIFY_HOIST_Q").ok().as_deref()).unwrap_or(false))
}
fn boot_prefetch() -> u32 {
    static BOOT: OnceLock<u32> = OnceLock::new();
    *BOOT.get_or_init(|| parse_prefetch(crate::env::var("WW_SPEC_VERIFY_PREFETCH").ok().as_deref()).unwrap_or(0))
}

/// The prefetch depth in effect (0 = the plain loop): a runtime override
/// wins over the boot environment. Read once per verification.
pub(crate) fn prefetch() -> u32 {
    crate::runtime_flags::SPEC_VERIFY_PREFETCH.get().map_or_else(boot_prefetch, |code| code as u32)
}

/// `WW_SPEC_VERIFY_HOIST_Q` in effect at a draw: `Some(prefetch depth)` when
/// the flag and the split are both on, else `None`. Read once per draw.
pub(crate) fn hoist_q() -> Option<u32> {
    let on = crate::runtime_flags::SPEC_VERIFY_HOIST_Q.flag().unwrap_or_else(boot_hoist);
    (on && parts().is_some()).then(prefetch)
}

#[cfg(test)]
#[path = "spec_verify_split/tests.rs"]
mod tests;
