//! `WW_THINKING_TEMPERATURE` (runtime-switchable, default off) and the
//! per-request `thinking_temperature` / `thinking.temperature` (API.md,
//! "Thinking temperature"): the sampling temperature of the thinking segment.
//!
//! Off (unset or empty, and no request field), every step samples at the
//! request's `temperature`, exactly as before. Set, the scheduler gives the
//! session a per-step *effective* temperature: the thinking temperature
//! while the request's output parser is still inside the reasoning segment
//! (`chat::Parser::reasoning`, i.e. before the committed text contained
//! `</think>`), the request temperature afterwards. Everything that samples
//! inside the step reads the effective value: the target draws
//! (`sample_logits`), the split-argmax path choice, and `WW_SPEC_SAMPLING`
//! (its p and its gate: a thinking step at 0 is greedy and draws a greedy
//! chain; the drafter's q is the effective temperature times
//! `WW_SPEC_SAMPLING_DRAFT_TEMP`).
//!
//! Granularity: one value per engine step. The step that commits `</think>`
//! samples all its tokens (the accepted drafts after `</think>` and the
//! bonus token included) at the thinking temperature; the next step samples
//! at the request temperature. Without speculation that is exactly the
//! first visible token; with an accepted chain crossing the boundary, up to
//! the chain's tail of visible tokens are sampled cooler (or warmer).
use std::sync::OnceLock;

/// The upper bound, as for the request `temperature`.
pub(crate) const MAX: f32 = 2.;

/// `None` / empty = off; else a number in [0, MAX] (digits and a dot only,
/// as `WW_SPEC_SAMPLING_DRAFT_TEMP`).
pub(crate) fn parse(v: Option<&str>) -> Result<Option<f32>, String> {
    match v {
        None | Some("") => Ok(None),
        Some(s) => Some(s)
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|x| x.is_finite() && (0. ..=MAX).contains(x))
            .map(Some)
            .ok_or_else(|| format!("WW_THINKING_TEMPERATURE must be empty or a number in [0, 2], got {s:?}")),
    }
}

/// The runtime cell's code for "off" (a set value is its f32 bits).
const OFF: u64 = 1 << 32;
/// The runtime-flag encoding (`runtime_flags::FLAGS`).
pub(crate) fn encode(v: Option<&str>) -> u64 {
    parse(v).ok().flatten().map_or(OFF, |t| u64::from(t.to_bits()))
}
fn decode(code: u64) -> Option<f32> {
    (code != OFF).then(|| f32::from_bits(code as u32))
}

fn boot() -> Option<f32> {
    static BOOT: OnceLock<Option<f32>> = OnceLock::new();
    // `validate_env` failed the boot on a bad value; the tests read here.
    *BOOT.get_or_init(|| parse(crate::env::var("WW_THINKING_TEMPERATURE").ok().as_deref()).unwrap_or(None))
}

/// Fail the boot on a malformed value (`ApiConfig::from_env`).
pub(crate) fn validate_env() -> anyhow::Result<()> {
    parse(crate::env::var("WW_THINKING_TEMPERATURE").ok().as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with the flag set at boot.
pub(crate) fn boot_line() -> Option<String> {
    boot().map(|t| format!("thinking temperature: {t} inside the thinking segment (request field wins)"))
}

/// The server-wide value in effect: a runtime override wins over the boot
/// environment. Read by the scheduler once per step, between steps.
pub(crate) fn configured() -> Option<f32> {
    crate::runtime_flags::THINKING_TEMPERATURE.get().map_or_else(boot, decode)
}

/// One request's sampling temperatures (scheduler side).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sampling {
    /// The request's `temperature` (the visible segment).
    pub temperature: f32,
    /// The request's own thinking temperature, if it set one (wins over the flag).
    pub requested: Option<f32>,
    /// The request thinks at all (`Prepared::thinking`).
    pub thinking: bool,
    /// The thinking temperature that applied at the last step (`None` = off,
    /// or a request without thinking): `/metrics` `requests[].thinking_temperature`.
    pub resolved: Option<f32>,
}

impl Sampling {
    pub(crate) fn new(temperature: f32, requested: Option<f32>, thinking: bool, flag: Option<f32>) -> Self {
        let mut s = Self { temperature, requested, thinking, resolved: None };
        s.resolve(flag);
        s
    }
    fn resolve(&mut self, flag: Option<f32>) {
        self.resolved = if self.thinking { self.requested.or(flag) } else { None };
    }
    /// The effective temperature of the next step: `reasoning` is the
    /// parser's state after the previous step's tokens, `flag` the
    /// `configured()` value for this step.
    pub(crate) fn step(&mut self, reasoning: bool, flag: Option<f32>) -> f32 {
        self.resolve(flag);
        match self.resolved {
            Some(t) if reasoning => t,
            _ => self.temperature,
        }
    }
}

#[cfg(test)]
mod tests;
