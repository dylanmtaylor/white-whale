//! `WW_SPEC_SAMPLING` (runtime-switchable, default off): speculative sampling
//! for sessions with temperature > 0 (docs/notes/spec-sampling-2026-12-10.md).
//!
//! Today (flag off) a sampled session verifies a draft token x by drawing the
//! target's own token y ~ p and accepting x iff y == x. That is exact for any
//! draft, and with the greedy drafter (x = argmax of the drafter, a point
//! mass) it *is* the speculative-sampling rule (q = delta_x): x is accepted
//! with probability p(x), and no lossless rule can accept a fixed x more
//! often, because the committed token must equal x with probability p(x).
//! The gain therefore needs a *sampled* draft: with x ~ q and the rule
//!
//! ```text
//! accept x with probability min(1, p(x) / q(x));
//! on rejection commit a draw from norm(max(0, p - q)) and stop,
//! ```
//!
//! (Leviathan et al. 2023, Chen et al. 2023) every committed token is
//! distributed exactly as p and a position accepts with probability
//! sum_v min(p(v), q(v)) = 1 - TV(p, q), which is >= sum_v p(v) q(v) (the
//! plain rule's rate for a sampled draft) and, for a calibrated drafter on
//! high-entropy text, well above p(argmax q) (the greedy draft's rate). It
//! can be *below* p(argmax q) where the target is peaked and the drafter is
//! not (code); `WW_SPEC_SAMPLING_DRAFT_TEMP` < 1 sharpens q towards the
//! greedy draft (q -> delta_argmax as it goes to 0, which is today's path).
//!
//! What runs (flag on, temperature > 0, learned rounds only):
//! - The drafter proposes as before (greedy chain, confidence gate, budgets,
//!   levers, tree): that fixes the round's length L without looking at the
//!   sampled tokens. `draft::sample_chains` then draws L tokens from
//!   q_i = softmax((base_i + Markov(x_{i-1})) / tq) (the full Markov-biased
//!   row at *every* position, recomputed with the drawn previous token) and
//!   keeps the L rows: the exact rule applies at every position; no
//!   position needs the lossy "resample from p" fallback.
//! - The verification (`Runtime::spec_verify`, one kernel, one block per
//!   row) computes P(x), Q(x), the acceptance and a residual draw per row,
//!   and the bonus row's draw from p; the host scan (`scan`) commits the
//!   accepted prefix plus the first rejection's residual token (or the bonus
//!   token).
//! - Lookup and target-only rounds are unchanged (deterministic drafts: the
//!   plain rule is already exact and optimal for them). Greedy sessions
//!   (temperature 0) never sample: byte-identical with the flag on.
//! - Fallback: a sampled chain whose logits arrive as preselected ids (never
//!   by construction: such sessions sit out the batched split selection) or
//!   whose tokens no longer match the proposal is verified with the plain
//!   rule, which is exact for any draft (counted as `fallback_resamples`).
//!
//! Adaptive draft (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`, runtime-switchable,
//! unset/empty = off): at each draft position whose max q >= tau the drafter
//! (q = softmax(row / tq) at the DRAFT temperature tq = T x
//! `WW_SPEC_SAMPLING_DRAFT_TEMP`, the q the verification uses)
//! takes the argmax and the stored q row is made one-hot (one entry raised far
//! above the rest, so the verification's softmax is exactly delta_argmax);
//! elsewhere it samples from q as above. The choice reads only q, so the
//! exact rule with q' = delta_argmax at those positions keeps every committed
//! token distributed as p (the plain rule's acceptance p(argmax) there); the
//! verification kernel is unchanged. tau = 1 is the pure sampled draft
//! (`adaptive_tau` returns `None`: the float normaliser of a near-one-hot row
//! rounds to 1, so the kernel never sees tau >= 1). Counted globally as
//! `adaptive_argmax_positions` / `adaptive_sampled_positions` (`record_adaptive`).
//!
//! A flag change applies at the next proposal: the verification follows the
//! sampled chain stored with the round (`DraftState::spec_sampling`), never
//! the flag, so a flip between steps cannot mix the two rules in one round.
use serde::Serialize;
use std::sync::{Mutex, OnceLock};

pub(crate) fn parse_on(v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!("WW_SPEC_SAMPLING must be 0 or 1, got {other:?}")),
    }
}

/// `WW_SPEC_SAMPLING_DRAFT_TEMP`: the drafter's temperature as a multiple of
/// the request's (q = softmax(logits / (T * this))); (0, 4], default 1.
pub(crate) fn parse_draft_temp(v: Option<&str>) -> Result<f32, String> {
    match v {
        None => Ok(1.),
        Some(s) => Some(s)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x > 0. && *x <= 4.)
            .ok_or_else(|| format!("WW_SPEC_SAMPLING_DRAFT_TEMP must be a number in (0, 4], got {s:?}")),
    }
}

/// `WW_SPEC_SAMPLING_ADAPTIVE_TAU`: `None` / empty = off; else a number in
/// (0, 1] (digits and a dot only, as `WW_SPEC_SAMPLING_DRAFT_TEMP`).
pub(crate) fn parse_adaptive_tau(v: Option<&str>) -> Result<Option<f32>, String> {
    match v {
        None | Some("") => Ok(None),
        Some(s) => Some(s)
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x > 0. && *x <= 1.)
            .map(Some)
            .ok_or_else(|| format!("WW_SPEC_SAMPLING_ADAPTIVE_TAU must be empty or a number in (0, 1], got {s:?}")),
    }
}
/// The runtime cell's code for "off" (a set value is its f32 bits).
const TAU_OFF: u64 = 1 << 32;
/// The runtime-flag encoding (`runtime_flags::FLAGS`).
pub(crate) fn encode_adaptive_tau(v: Option<&str>) -> u64 {
    parse_adaptive_tau(v).ok().flatten().map_or(TAU_OFF, |t| u64::from(t.to_bits()))
}

struct Boot {
    on: bool,
    draft_temp: f32,
    adaptive_tau: Option<f32>,
}
fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name: &str| crate::env::var(name).ok();
        // `validate_env` failed the boot on a bad value; the tests read here.
        Boot {
            on: parse_on(var("WW_SPEC_SAMPLING").as_deref()).unwrap_or(false),
            draft_temp: parse_draft_temp(var("WW_SPEC_SAMPLING_DRAFT_TEMP").as_deref()).unwrap_or(1.),
            adaptive_tau: parse_adaptive_tau(var("WW_SPEC_SAMPLING_ADAPTIVE_TAU").as_deref()).unwrap_or(None),
        }
    })
}

/// Fail the boot on a malformed value (`Model::open`).
pub(crate) fn validate_env() -> anyhow::Result<()> {
    let var = |name: &str| crate::env::var(name).ok();
    parse_on(var("WW_SPEC_SAMPLING").as_deref()).map_err(anyhow::Error::msg)?;
    parse_draft_temp(var("WW_SPEC_SAMPLING_DRAFT_TEMP").as_deref()).map_err(anyhow::Error::msg)?;
    parse_adaptive_tau(var("WW_SPEC_SAMPLING_ADAPTIVE_TAU").as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with the flag on at boot.
pub(crate) fn boot_line() -> Option<String> {
    boot().on.then(|| {
        let adaptive = boot().adaptive_tau.map_or(String::new(), |t| format!(", argmax where max q >= {t}"));
        format!(
            "spec sampling: on for temperature > 0 (exact rule on learned drafts, draft temperature x{}{adaptive})",
            boot().draft_temp
        )
    })
}

/// The values in effect: a runtime override wins over the boot environment.
pub(crate) fn enabled() -> bool {
    crate::runtime_flags::SPEC_SAMPLING.flag().unwrap_or(boot().on)
}
pub(crate) fn draft_temp() -> f32 {
    crate::runtime_flags::SPEC_SAMPLING_DRAFT_TEMP
        .get()
        .map_or(boot().draft_temp, |bits| f32::from_bits(bits as u32))
}

/// The adaptive draft's threshold in effect, `None` = off (also for tau = 1,
/// the pure sampled draft). Read once per step by `draft::sample_chains`; a
/// runtime override wins over the boot environment.
pub(crate) fn adaptive_tau() -> Option<f32> {
    let tau = crate::runtime_flags::SPEC_SAMPLING_ADAPTIVE_TAU
        .get()
        .map_or(boot().adaptive_tau, |code| (code != TAU_OFF).then(|| f32::from_bits(code as u32)));
    tau.filter(|t| *t > 0. && *t < 1.)
}

/// Review F2 (docs/notes/code-review-native-2026-12-13.md): request
/// temperatures (the `temperature` field and the thinking temperature, every
/// wire) below this are greedy. A tiny positive value used to reach the
/// verifier, where `logit / temperature` overflowed and every round
/// committed the drafter's token; at such a temperature the sampled
/// distribution is the argmax anyway.
pub(crate) const GREEDY_BELOW: f32 = 1e-6;

/// The request boundary's temperature normalisation (`api::prepare`):
/// values below `GREEDY_BELOW` become 0 (greedy), all others are unchanged.
pub(crate) fn request_temperature(t: f32) -> f32 {
    if t < GREEDY_BELOW {
        0.
    } else {
        t
    }
}

/// What a session asks of the drafter for one round.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Request {
    /// The drafter's temperature (tq).
    pub temperature: f32,
    /// The draw's Philox key.
    pub rng: u64,
}

/// The round's sampling request: `None` for greedy sessions or with the
/// flag off, in which case `next_seed` is not called (the session's random
/// stream, hence every sampled token, is exactly today's).
pub(crate) fn request(on: bool, draft_temp: f32, temperature: f32, next_seed: impl FnOnce() -> u64) -> Option<Request> {
    (on && temperature > 0.).then(|| Request { temperature: temperature * draft_temp, rng: next_seed() })
}

/// A sampled chain waiting for its verification, with the drafter's rows
/// it was drawn from (`rows` x vocabulary on the session's home).
pub(crate) struct Draft {
    /// `WW_SPEC_VERIFY_HOIST_Q`: the q half of the verification normalisers,
    /// launched at the draw. Declared before `q`: a dropped round joins the
    /// side launch before its q rows return to the pool.
    pub q_norm: Option<crate::runtime::HoistedNorm>,
    pub q: crate::runtime::Dev,
    pub q_temperature: f32,
    pub tokens: Vec<u32>,
    /// `WW_SPEC_SAMPLING_DEVICE`: the drawn ids on the device. While
    /// `pending`, `tokens` (and the proposal in the session's history) are
    /// placeholders of the chain's length until `Model::resolve_feed` patches
    /// both; the verification then reads the draft ids from the device.
    pub feed: Option<crate::model::spec_feed::Slot>,
    pub pending: bool,
    /// The adaptive draft was on for this draw (its argmax positions are
    /// counted when a fed chain resolves).
    pub adaptive: bool,
}

/// How a learned round with a stored sampled chain is verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// The exact rule (`Runtime::spec_verify`).
    Exact,
    /// The plain rule (target draw == draft): exact for any draft, lower
    /// acceptance. Used when the stored chain cannot be verified exactly.
    Plain,
}
/// `stored` = the chain kept with the round; `proposed` = the tokens being
/// verified; `selected` = the target logits arrived as preselected ids;
/// `same_device` = the rows live on the verifying device. The flag is not
/// an input: the round follows what was stored when it was proposed.
pub(crate) fn mode(stored: &[u32], proposed: &[u32], selected: bool, same_device: bool) -> Mode {
    if !proposed.is_empty() && stored == proposed && !selected && same_device {
        Mode::Exact
    } else {
        Mode::Plain
    }
}

/// The host scan of one verified round: `rows[i]` = (accepted, token) of
/// row i (`Runtime::spec_verify`), `rows[draft.len()]` the bonus row.
/// Returns (accepted drafts, the next token, ended on a residual draw). As
/// `verify_proposals`, an accepted EOS ends the round with EOS as the next
/// token.
pub(crate) fn scan(draft: &[u32], rows: &[(bool, u32)]) -> anyhow::Result<(usize, u32, bool)> {
    anyhow::ensure!(rows.len() == draft.len() + 1, "speculative sampling rows do not match the draft");
    for (i, (&x, &(accepted, token))) in draft.iter().zip(rows).enumerate() {
        if !accepted {
            return Ok((i, token, true));
        }
        if x == 1 {
            return Ok((i, 1, false));
        }
    }
    Ok((draft.len(), rows[draft.len()].1, false))
}

/// `/metrics` `spec_sampling` and the per-request suffix.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct Counts {
    /// Learned rounds verified with a sampled chain.
    pub steps: u64,
    /// Draft tokens in those rounds.
    pub proposed: u64,
    /// Draft tokens accepted in those rounds.
    pub accepted: u64,
    /// Rounds ending on a rejection resolved by a residual draw (exact rule).
    pub residual_resamples: u64,
    /// Rounds ending on a rejection under the plain rule (`Mode::Plain`).
    pub fallback_resamples: u64,
    /// `WW_SPEC_SAMPLING_ADAPTIVE_TAU`: drafted positions that took the
    /// argmax (max q >= tau, q at the draft temperature) / that sampled from
    /// q, while the threshold was on. Counted at proposal time
    /// (`draft::sample_chains`), so positions of rounds later verified with
    /// the plain rule or dropped (a chain no longer matching the proposal)
    /// still count; they bound the threshold's reach, not its acceptance.
    /// Server-wide only (`record_adaptive`); the per-request suffix leaves
    /// them out.
    pub adaptive_argmax_positions: u64,
    pub adaptive_sampled_positions: u64,
    /// `WW_SPEC_SAMPLING_DEVICE` (src/spec_feed.rs), server-wide only:
    /// blocking draft-id read-backs between the draw and the verify forward
    /// (the flag-off path: one per draw call, i.e. one per step with sampled
    /// chains of up to 16 sessions; 0 per step with the flag on).
    pub host_roundtrips: u64,
    /// Draw calls whose ids stayed on the device.
    pub device_feed_steps: u64,
    /// Device-fed draws whose read-back had not landed when the host first
    /// needed the tokens (the host waited there).
    pub device_feed_stalls: u64,
    /// Device-fed sessions resolved before their forward (a step the device
    /// path does not cover: two homes, decode lanes, host embedding, capture).
    pub device_feed_eager: u64,
    /// `WW_SPEC_VERIFY_SPLIT` (src/spec_verify_split.rs), server-wide only:
    /// verifications run by the split kernel.
    pub verify_split_rounds: u64,
    /// `WW_SPEC_VERIFY_HOIST_Q`: split verifications whose q half ran at the
    /// draw, and draws where the native side declined the hoist (a capture or
    /// prompt-lane stream, every join slot held).
    pub verify_hoisted_rounds: u64,
    pub verify_hoist_declined: u64,
    /// `WW_SPEC_VERIFY_PREFETCH`: split verifications with a prefetch depth.
    pub verify_prefetch_rounds: u64,
}
impl Counts {
    pub(crate) fn round(mode: Mode, proposed: usize, accepted: usize, residual: bool) -> Self {
        let rejected = accepted < proposed;
        Self {
            steps: 1,
            proposed: proposed as u64,
            accepted: accepted as u64,
            residual_resamples: u64::from(mode == Mode::Exact && residual),
            fallback_resamples: u64::from(mode == Mode::Plain && rejected),
            ..Self::default()
        }
    }
    pub(crate) fn merge(&mut self, o: &Self) {
        self.steps += o.steps;
        self.proposed += o.proposed;
        self.accepted += o.accepted;
        self.residual_resamples += o.residual_resamples;
        self.fallback_resamples += o.fallback_resamples;
        self.adaptive_argmax_positions += o.adaptive_argmax_positions;
        self.adaptive_sampled_positions += o.adaptive_sampled_positions;
        self.host_roundtrips += o.host_roundtrips;
        self.device_feed_steps += o.device_feed_steps;
        self.device_feed_stalls += o.device_feed_stalls;
        self.device_feed_eager += o.device_feed_eager;
        self.verify_split_rounds += o.verify_split_rounds;
        self.verify_hoisted_rounds += o.verify_hoisted_rounds;
        self.verify_hoist_declined += o.verify_hoist_declined;
        self.verify_prefetch_rounds += o.verify_prefetch_rounds;
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.steps == 0
    }
    /// Appended to the request's `speculative source=learned` line.
    pub(crate) fn suffix(&self) -> String {
        format!(
            " spec_sampling steps={} proposed={} accepted={} residual_resamples={} fallback_resamples={}",
            self.steps, self.proposed, self.accepted, self.residual_resamples, self.fallback_resamples
        )
    }
}

static TOTAL: Mutex<Option<Counts>> = Mutex::new(None);

pub(crate) fn record(delta: &Counts) {
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.get_or_insert_with(Counts::default).merge(delta);
}
/// The adaptive draft's positions of one step (`draft::sample_chains`).
pub(crate) fn record_adaptive(argmax: u64, sampled: u64) {
    if argmax + sampled > 0 {
        record(&Counts { adaptive_argmax_positions: argmax, adaptive_sampled_positions: sampled, ..Counts::default() });
    }
}
/// Drop the boot warm-up's rounds.
pub(crate) fn reset() {
    *TOTAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
/// Present while the flag is on or once anything was counted.
pub(crate) fn stats() -> Option<Counts> {
    let total = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).clone();
    total.or_else(|| enabled().then(Counts::default))
}

/// CPU reference of the device arithmetic (`native/sample.cu`: the Philox
/// keys, the uniform's bins, the Gumbel formulas, the tie rule), used by the
/// distribution tests and the GPU comparison (`tests`).
#[cfg(test)]
pub(crate) mod reference {
    fn mulhilo(a: u32, b: u32) -> (u32, u32) {
        let p = u64::from(a) * u64::from(b);
        ((p >> 32) as u32, p as u32)
    }
    /// `curand_Philox4x32_10`.
    pub(crate) fn philox(mut c: [u32; 4], seed: u64) -> [u32; 4] {
        let mut k = [seed as u32, (seed >> 32) as u32];
        for round in 0..10 {
            let (hi0, lo0) = mulhilo(0xD251_1F53, c[0]);
            let (hi1, lo1) = mulhilo(0xCD9E_8D57, c[2]);
            c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
            if round < 9 {
                k[0] = k[0].wrapping_add(0x9E37_79B9);
                k[1] = k[1].wrapping_add(0xBB67_AE85);
            }
        }
        c
    }
    /// The midpoint of one of 2^23 bins, strictly inside (0, 1).
    pub(crate) fn uniform(c: [u32; 4], seed: u64) -> f32 {
        ((philox(c, seed)[0] >> 9) as f32 + 0.5) * (1.0 / 8_388_608.0)
    }
    /// (value desc, id asc).
    fn better(value: f32, id: u32, best: Option<(f32, u32)>) -> bool {
        best.is_none_or(|(v, i)| value > v || (value == v && id < i))
    }
    /// `score_block<true>` + the reductions: a draw from softmax(row / t)
    /// keyed by (id, row, 0, 0). `None` on a nonfinite score.
    pub(crate) fn sample(row: &[f32], t: f32, seed: u64, key_row: u32) -> Option<u32> {
        let mut best = None;
        for (id, &s) in row.iter().enumerate() {
            let u = uniform([id as u32, key_row, 0, 0], seed);
            let noise = (-u.ln()).ln();
            let g = if t >= 1. { s / t - noise } else { s - t * noise };
            if !g.is_finite() {
                return None;
            }
            if better(g, id as u32, best) {
                best = Some((g, id as u32));
            }
        }
        best.map(|(_, id)| id)
    }
    /// The drafter's draw (`score_draft_rows`): as `sample`, except that a
    /// -inf entry (a nonfinite Markov-biased value) is never drawn; only NaN
    /// fails (`None`), as does a row with no finite entry.
    pub(crate) fn sample_draft(row: &[f32], t: f32, seed: u64, key_row: u32) -> Option<u32> {
        let mut best = None;
        for (id, &s) in row.iter().enumerate() {
            if s.is_nan() {
                return None;
            }
            if s == f32::NEG_INFINITY {
                continue;
            }
            let u = uniform([id as u32, key_row, 0, 0], seed);
            let noise = (-u.ln()).ln();
            let g = if t >= 1. { s / t - noise } else { s - t * noise };
            if g.is_nan() {
                return None;
            }
            if better(g, id as u32, best) {
                best = Some((g, id as u32));
            }
        }
        best.map(|(_, id)| id)
    }
    /// The adaptive draft (`score_draft_rows` + `finish_draft_rows` with
    /// tau > 0): (token, took the argmax) and the row as stored for the
    /// verification. max q = 1 / S, S = sum exp((v - m) / t) over the finite
    /// entries (f32, as the kernel's reduction up to summation order); where
    /// S <= 1 / tau the argmax (value desc, id asc) is taken and its entry
    /// raised to m + max(128 t, 1e-3 |m| + 1e-3) (one-hot in `softmax`);
    /// else the draw is `sample_draft`'s. A failed row stays failed.
    pub(crate) fn sample_draft_adaptive(row: &[f32], t: f32, tau: f32, seed: u64, key_row: u32) -> Option<(u32, bool, Vec<f32>)> {
        let drawn = sample_draft(row, t, seed, key_row)?;
        let mut top: Option<(f32, u32)> = None;
        for (id, &s) in row.iter().enumerate() {
            if s.is_finite() && better(s, id as u32, top) {
                top = Some((s, id as u32));
            }
        }
        let (m, x) = top?;
        let sum: f32 = row.iter().filter(|s| s.is_finite()).map(|s| (s / t - m / t).exp()).sum();
        let mut stored = row.to_vec();
        let raised = m + (128. * t).max(1e-3 * m.abs() + 1e-3);
        // The kernel's overflow guard: a nonfinite raised value samples.
        if sum > 0. && sum <= 1. / tau && raised.is_finite() && (raised / t).is_finite() {
            stored[x as usize] = raised;
            Some((x, true, stored))
        } else {
            Some((drawn, false, stored))
        }
    }
    fn softmax(row: &[f32], t: f32) -> Vec<f32> {
        let m = row.iter().filter(|s| s.is_finite()).map(|s| s / t).fold(f32::NEG_INFINITY, f32::max);
        let e: Vec<f32> = row.iter().map(|s| if s.is_finite() { (s / t - m).exp() } else { 0. }).collect();
        let z: f32 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect()
    }
    /// One verify row (`spec_verify_rows`): (accepted, token). `draft` =
    /// (q row, tq, x) for a draft row, `None` for the bonus row.
    pub(crate) fn verify_row(p: &[f32], tp: f32, draft: Option<(&[f32], f32, u32)>, seed: u64, row: u32) -> Option<(bool, u32)> {
        let Some((q, tq, x)) = draft else {
            return sample(p, tp, seed, row).map(|t| (false, t));
        };
        // Review F2 (`spec_norm_unusable` / `spec_verify_fallback`): with an
        // overflowed normaliser the draft is rejected and the token is drawn
        // from P with the residual key (the target's argmax at a tiny tp).
        if !(normaliser_usable(p, tp) && normaliser_usable(q, tq)) {
            return draw_residual_key(p, tp, seed, row).map(|t| (false, t));
        }
        let (pp, qq) = (softmax(p, tp), softmax(q, tq));
        let mut best = None;
        for v in 0..p.len() {
            let r = pp[v] - qq[v];
            if r > 0. {
                let u = uniform([v as u32, row, 1, 0], seed);
                let g = r.ln() - (-u.ln()).ln();
                if better(g, v as u32, best) {
                    best = Some((g, v as u32));
                }
            }
        }
        let u = uniform([row, 0, 2, 0], seed);
        let (px, qx) = (pp[x as usize], qq[x as usize]);
        let accepted = px.is_finite() && qx.is_finite() && u * qx < px;
        Some((accepted, best.map_or(x, |(_, id)| id)))
    }
    /// The softmax normaliser of `row / t` is finite (max below +inf, sum
    /// finite): `spec_norm_unusable`'s condition, negated.
    fn normaliser_usable(row: &[f32], t: f32) -> bool {
        let m = row.iter().filter(|s| s.is_finite()).map(|s| s / t).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().filter(|s| s.is_finite()).map(|s| (s / t - m).exp()).sum();
        m < f32::INFINITY && z.is_finite()
    }
    /// `spec_verify_fallback`: `sample`'s formula keyed (id, row, 1, 0), -inf
    /// entries never drawn, `None` on NaN / +inf.
    fn draw_residual_key(row: &[f32], t: f32, seed: u64, key_row: u32) -> Option<u32> {
        let mut best = None;
        for (id, &s) in row.iter().enumerate() {
            if s.is_nan() || s == f32::INFINITY {
                return None;
            }
            if s == f32::NEG_INFINITY {
                continue;
            }
            let u = uniform([id as u32, key_row, 1, 0], seed);
            let noise = (-u.ln()).ln();
            let g = if t >= 1. { s / t - noise } else { s - t * noise };
            if !g.is_finite() {
                return None;
            }
            if better(g, id as u32, best) {
                best = Some((g, id as u32));
            }
        }
        best.map(|(_, id)| id)
    }
    /// The lossy variant some engines use where only q(x) is known: accept
    /// with min(1, p(x)/q(x)), on rejection draw from p itself (tests only:
    /// it over-weights the draft's likely tokens).
    pub(crate) fn fallback_row(p: &[f32], tp: f32, q: &[f32], tq: f32, x: u32, seed: u64, row: u32) -> (bool, u32) {
        let (pp, qq) = (softmax(p, tp), softmax(q, tq));
        let u = uniform([row, 0, 2, 0], seed);
        let accepted = u * qq[x as usize] < pp[x as usize];
        (accepted, sample(p, tp, seed, row).unwrap_or(x))
    }
    pub(crate) fn probabilities(row: &[f32], t: f32) -> Vec<f32> {
        softmax(row, t)
    }
}

#[cfg(test)]
#[path = "spec_sampling/tests.rs"]
mod tests;
