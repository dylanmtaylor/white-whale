//! `WW_SPEC_ACCEPT=exact|typical` (runtime-switchable, default `exact`):
//! lenient ("typical") acceptance of draft tokens, an opt-in quality trade
//! (API.md "Lenient acceptance (opt-in)").
//!
//! `exact` is today's verification, untouched: a draft token survives only
//! if it equals the target's own token for that position (its argmax for a
//! greedy session, its sample for a sampled one; `verify_proposals`), or,
//! for a stored `WW_SPEC_SAMPLING` chain, the min(1, p/q) rule.
//!
//! `typical` follows Medusa's typical acceptance (Cai et al. 2024, section
//! 2.3.1). Row i of a verified chain round carries the target's logits for
//! the position of draft token x_i. With P = softmax(logits / T) (T = the
//! session's temperature, 1 for a greedy session) and H(P) its entropy in
//! nats, the row accepts x_i iff
//!
//! ```text
//! x_i == y_i  or  P(x_i) > min(eps, delta * exp(-H(P)))
//! ```
//!
//! where y_i is the target's own token for the row, computed exactly as the
//! exact path computes it from the same seed (`ds4_argmax` / `ds4_sample`
//! arithmetic and Philox keys), so typical acceptance accepts everything the
//! exact rule accepts and more. The walk stops at the first rejected row and
//! commits y_i there; when every draft is accepted the bonus row's y is the
//! next token. An EOS draft is never accepted leniently (only when y_i is
//! EOS, as today): a lenient EOS would end the answer on a token the target
//! did not pick.
//!
//! Thinking temperature (src/thinking_temperature.rs): T is the step's
//! effective temperature (`Session::temperature`), so a thinking step at 0
//! is a greedy step and uses P at T = 1, as every greedy step does. The
//! `</think>` boundary cut (`model::cut_at_boundary`) runs after this rule
//! and also truncates a leniently accepted `</think>`; the counts are taken
//! after it (`counts`).
//!
//! First position. The engine has no separate "root" to verify: the last
//! committed token is already in the KV and row 0 scores the first draft
//! token, so typical acceptance applies from the first draft position on,
//! as in Medusa (whose root is the previous step's committed token, too).
//! Only the bonus row (after the last draft) is always the target's own
//! token.
//!
//! What runs (typical, a chain round with at least one draft: learned and
//! lookup rounds): the kernel `ds4_spec_typical` (`native/sample.cu`, one
//! block per row) on the full rows (split halves are gathered first), one
//! seed draw per round as the exact path, one 2 x rows read-back; the host
//! `scan` commits. Rounds that stay exact while `typical` is on are counted
//! as `exact_fallbacks`: target logits preselected as ids (cannot happen by
//! construction: such sessions sit out the batched split selection), a
//! stored `WW_SPEC_SAMPLING` chain (proposed before a flip; sampled drafting
//! is suppressed while `typical` is on, Medusa verifies greedy candidates),
//! and `WW_TREE_LOWCONF` tree rounds.
//!
//! Runtime switch: every round is verifiable by either rule (both only need
//! the target rows and the draft tokens), so the flag is read per step and
//! a flip between steps cannot leave a round unverifiable; a round proposed
//! with a sampled chain keeps the rule its chain was drawn for.
use serde::Serialize;
use std::sync::{Mutex, OnceLock};

/// `WW_SPEC_ACCEPT_EPS` default (Medusa's typical-acceptance floor).
pub(crate) const DEFAULT_EPS: f32 = 0.09;
/// `WW_SPEC_ACCEPT_DELTA` default (entropy-scaled threshold factor).
pub(crate) const DEFAULT_DELTA: f32 = 0.3;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Mode {
    Exact,
    /// (eps, delta)
    Typical(f32, f32),
}

pub(crate) fn parse_mode(v: Option<&str>) -> Result<bool, String> {
    match v {
        // "" = unset (a compose pass-through left empty).
        None | Some("" | "exact") => Ok(false),
        Some("typical") => Ok(true),
        Some(other) => Err(format!("WW_SPEC_ACCEPT must be exact or typical, got {other:?}")),
    }
}

/// `WW_SPEC_ACCEPT_EPS` / `_DELTA`: a plain decimal in (0, 1].
pub(crate) fn parse_unit(name: &str, v: Option<&str>, default: f32) -> Result<f32, String> {
    match v {
        None | Some("") => Ok(default),
        Some(s) => Some(s)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x > 0. && *x <= 1.)
            .ok_or_else(|| format!("{name} must be a number in (0, 1], got {s:?}")),
    }
}
pub(crate) fn parse_eps(v: Option<&str>) -> Result<f32, String> {
    parse_unit("WW_SPEC_ACCEPT_EPS", v, DEFAULT_EPS)
}
pub(crate) fn parse_delta(v: Option<&str>) -> Result<f32, String> {
    parse_unit("WW_SPEC_ACCEPT_DELTA", v, DEFAULT_DELTA)
}

struct Boot {
    typical: bool,
    eps: f32,
    delta: f32,
}
fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name: &str| crate::env::var(name).ok();
        // `validate_env` failed the boot on a bad value; the tests read here.
        Boot {
            typical: parse_mode(var("WW_SPEC_ACCEPT").as_deref()).unwrap_or(false),
            eps: parse_eps(var("WW_SPEC_ACCEPT_EPS").as_deref()).unwrap_or(DEFAULT_EPS),
            delta: parse_delta(var("WW_SPEC_ACCEPT_DELTA").as_deref()).unwrap_or(DEFAULT_DELTA),
        }
    })
}

/// Fail the boot on a malformed value (`Model::open`).
pub(crate) fn validate_env() -> anyhow::Result<()> {
    let var = |name: &str| crate::env::var(name).ok();
    parse_mode(var("WW_SPEC_ACCEPT").as_deref()).map_err(anyhow::Error::msg)?;
    parse_eps(var("WW_SPEC_ACCEPT_EPS").as_deref()).map_err(anyhow::Error::msg)?;
    parse_delta(var("WW_SPEC_ACCEPT_DELTA").as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with `typical` at boot.
pub(crate) fn boot_line() -> Option<String> {
    boot().typical.then(|| {
        format!(
            "spec accept: typical (lenient, NOT the model's own distribution): eps={} delta={}",
            boot().eps,
            boot().delta
        )
    })
}

/// The mode in effect: a runtime override wins over the boot environment.
pub(crate) fn mode() -> Mode {
    use crate::runtime_flags::{SPEC_ACCEPT, SPEC_ACCEPT_DELTA, SPEC_ACCEPT_EPS};
    if !SPEC_ACCEPT.flag().unwrap_or(boot().typical) {
        return Mode::Exact;
    }
    let f = |cell: &crate::runtime_flags::Override, boot: f32| cell.get().map_or(boot, |bits| f32::from_bits(bits as u32));
    Mode::Typical(f(&SPEC_ACCEPT_EPS, boot().eps), f(&SPEC_ACCEPT_DELTA, boot().delta))
}

/// Whether `typical` is on (the proposal's sampled-chain suppression, the
/// split preselection opt-out).
pub(crate) fn typical_on() -> bool {
    matches!(mode(), Mode::Typical(..))
}

/// How a chain round (no stored sampled chain, no tree) is verified.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Route {
    /// Today's path (`verify_proposals` on the target's own tokens).
    Exact,
    /// `typical` is on but the round verifies exactly (counted).
    Fallback,
    /// `Runtime::spec_typical` with (eps, delta).
    Typical(f32, f32),
}
/// `drafts` = the round's draft tokens; `selected` = the target logits
/// arrived as preselected ids. `exact` mode is always `Route::Exact`
/// whatever the inputs: the exact path never reaches the new kernel.
pub(crate) fn route(mode: Mode, drafts: usize, selected: bool) -> Route {
    match mode {
        Mode::Exact => Route::Exact,
        // A target-only round has nothing to accept: the exact path, uncounted.
        Mode::Typical(..) if drafts == 0 => Route::Exact,
        Mode::Typical(..) if selected => Route::Fallback,
        Mode::Typical(eps, delta) => Route::Typical(eps, delta),
    }
}

/// The host scan of one typical round: `rows[i]` = (accepted, own token y_i)
/// of row i, `rows[drafts.len()]` the bonus row. Returns (accepted drafts,
/// next token, per accepted draft whether only the lenient rule accepted it
/// (x != y)). As `verify_proposals`, an accepted EOS ends the round with EOS
/// as the next token; an EOS draft is accepted only when y_i is EOS.
pub(crate) fn scan(drafts: &[u32], rows: &[(bool, u32)]) -> anyhow::Result<(usize, u32, Vec<bool>)> {
    anyhow::ensure!(rows.len() == drafts.len() + 1, "typical acceptance rows do not match the draft");
    let mut lenient = Vec::with_capacity(drafts.len());
    for (i, (&x, &(accepted, own))) in drafts.iter().zip(rows).enumerate() {
        if !accepted || (x == 1 && own != 1) {
            return Ok((i, own, lenient));
        }
        if x == 1 {
            return Ok((i, 1, lenient));
        }
        lenient.push(x != own);
    }
    Ok((drafts.len(), rows[drafts.len()].1, lenient))
}

/// The round's counts once its commit is final (after the thinking-boundary
/// cut, `model::cut_at_boundary`): `accepted` drafts are committed, plus the
/// cut's boundary draft as the next token when `cut`. `lenient` = `scan`'s
/// per-draft flags (empty for the exact routes).
pub(crate) fn counts(route: Route, proposed: usize, accepted: usize, cut: bool, lenient: &[bool]) -> Counts {
    match route {
        Route::Exact => Counts::default(),
        Route::Fallback => Counts::fallback(),
        Route::Typical(..) => {
            let committed = (accepted + usize::from(cut)).min(lenient.len());
            Counts::round(proposed, accepted, lenient[..committed].iter().filter(|&&l| l).count())
        }
    }
}

/// `/metrics` `spec_accept` and the per-request suffix.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct Counts {
    /// Chain rounds verified with the typical rule.
    pub typical_steps: u64,
    /// Draft tokens in those rounds.
    pub proposed: u64,
    /// Draft tokens accepted in those rounds (exact matches included).
    pub accepted: u64,
    /// Committed drafts the exact rule would have rejected (x != y): those of
    /// `accepted`, plus a `</think>` draft the thinking-boundary cut commits
    /// as the round's next token (so it can exceed `accepted` by one per cut).
    pub typical_accepted: u64,
    /// Rounds verified exactly while `typical` was on (preselected ids, a
    /// stored `WW_SPEC_SAMPLING` chain, a tree round).
    pub exact_fallbacks: u64,
}
impl Counts {
    pub(crate) fn round(proposed: usize, accepted: usize, lenient: usize) -> Self {
        Self {
            typical_steps: 1,
            proposed: proposed as u64,
            accepted: accepted as u64,
            typical_accepted: lenient as u64,
            exact_fallbacks: 0,
        }
    }
    pub(crate) fn fallback() -> Self {
        Self { exact_fallbacks: 1, ..Self::default() }
    }
    pub(crate) fn merge(&mut self, o: &Self) {
        self.typical_steps += o.typical_steps;
        self.proposed += o.proposed;
        self.accepted += o.accepted;
        self.typical_accepted += o.typical_accepted;
        self.exact_fallbacks += o.exact_fallbacks;
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.typical_steps == 0 && self.exact_fallbacks == 0
    }
    /// Appended to the request's first `speculative source=` line.
    pub(crate) fn suffix(&self) -> String {
        format!(
            " spec_accept typical_steps={} proposed={} accepted={} typical_accepted={} exact_fallbacks={}",
            self.typical_steps, self.proposed, self.accepted, self.typical_accepted, self.exact_fallbacks
        )
    }
}

static TOTAL: Mutex<Option<Counts>> = Mutex::new(None);

pub(crate) fn record(delta: &Counts) {
    if delta.is_empty() {
        return;
    }
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.get_or_insert_with(Counts::default).merge(delta);
}
/// Drop the boot warm-up's rounds.
pub(crate) fn reset() {
    *TOTAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
/// Present while `typical` is on or once anything was counted.
pub(crate) fn stats() -> Option<Counts> {
    let total = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    total.or_else(|| typical_on().then(Counts::default))
}

/// CPU reference of the device arithmetic (`native/sample.cu`
/// `spec_typical_rows`), used by the CPU tests and the GPU comparison.
#[cfg(test)]
pub(crate) mod reference {
    use crate::model::spec_sampling::reference::{probabilities, sample};
    /// Entropy (nats) of softmax(row / t) over the finite entries.
    pub(crate) fn entropy(row: &[f32], t: f32) -> f32 {
        probabilities(row, t).iter().filter(|&&p| p > 0.).map(|&p| -p * p.ln()).sum()
    }
    /// min(eps, delta * exp(-H)).
    pub(crate) fn threshold(h: f32, eps: f32, delta: f32) -> f32 {
        eps.min(delta * (-h).exp())
    }
    /// `ds4_argmax`: (value desc, id asc); `None` on any nonfinite entry.
    pub(crate) fn argmax(row: &[f32]) -> Option<u32> {
        let mut best: Option<(f32, u32)> = None;
        for (id, &s) in row.iter().enumerate() {
            if !s.is_finite() {
                return None;
            }
            if best.is_none_or(|(v, _)| s > v) {
                best = Some((s, id as u32));
            }
        }
        best.map(|(_, id)| id)
    }
    /// One row: (accepted, own token). `draft` = Some(x) for a draft row,
    /// None for the bonus row. `t` = 0 for a greedy session.
    pub(crate) fn typical_row(row: &[f32], t: f32, draft: Option<u32>, seed: u64, key_row: u32, eps: f32, delta: f32) -> Option<(bool, u32)> {
        let own = if t > 0. { sample(row, t, seed, key_row)? } else { argmax(row)? };
        let Some(x) = draft else { return Some((false, own)) };
        let tt = if t > 0. { t } else { 1. };
        let p = probabilities(row, tt);
        let px = p.get(x as usize).copied().unwrap_or(0.);
        let tau = threshold(entropy(row, tt), eps, delta);
        Some((x == own || px > tau, own))
    }
}

#[cfg(test)]
#[path = "spec_accept/tests.rs"]
mod tests;
