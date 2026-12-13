use crate::{
    model::DIM,
    runtime::{Dev, Runtime},
};
use anyhow::{ensure, Context, Result};
use std::{
    collections::{HashMap, VecDeque},
    ffi::c_void,
};

#[path = "confidence_policy.rs"]
pub(crate) mod policy;

unsafe extern "C" {
    fn ds4_confidence(
        device: i32,
        h: *const f32,
        mix: *const f32,
        w: *const f32,
        embed: *const c_void,
        ids: *const f32,
        seed: i32,
        vocab: i32,
        out: *mut f32,
        rows: i32,
    ) -> i32;
}

pub(super) struct Gate {
    threshold: f32,
    /// `WW_CONFIDENCE_POLICY[_SOLO]`: the policy side for this step's
    /// session count. `None` = the `threshold` rule (default, unchanged).
    side: Option<&'static policy::Side>,
    fallback_threshold: f32,
    trace: bool,
    batch_budget_per_request: Option<usize>,
    adaptive_budget: bool,
    /// `WW_GATE_MIN_CHAIN` for this step: nonzero only on a solo step with
    /// one draft request (src/gate_levers.rs, lever A).
    min_chain: usize,
    /// `WW_TREE_LOWCONF`: the low-confidence tree may verify this round (solo,
    /// tree on, the session ready, the anchor position and decode path
    /// eligible, the tree fits the width; `spec_tree::Eligible`), with its
    /// first-score bound. Set per request by `draft::propose_many`
    /// (`with_tree`); the tree fires on an emptied round whose first score
    /// passes the bound, and then the min chain does not.
    tree: Option<crate::model::spec_tree::Eligible>,
}
impl Gate {
    pub(super) fn configured(
        concurrent_sessions: usize,
        draft_batch_size: usize,
    ) -> Result<Option<Self>> {
        Self::configured_with(
            concurrent_sessions,
            draft_batch_size,
            &crate::runtime_flags::CONFIDENCE_THRESHOLD,
            &crate::runtime_flags::CONFIDENCE_BATCH_DELTA,
            policy::configured()?,
        )
    }

    /// `configured` over explicit override cells and policy (tests pass
    /// their own). With a policy side for this step's session count, the
    /// threshold and batch delta (environment or runtime override) do not
    /// affect what is kept: the side replaces that rule. They still apply on
    /// steps the policy leaves to the legacy rule (only
    /// `WW_CONFIDENCE_POLICY_SOLO` set, multi-session steps).
    fn configured_with(
        concurrent_sessions: usize,
        draft_batch_size: usize,
        threshold_cell: &crate::runtime_flags::Override,
        delta_cell: &crate::runtime_flags::Override,
        policy: Option<&'static policy::Configured>,
    ) -> Result<Option<Self>> {
        // A runtime override (`POST /admin/flags`) wins over the environment.
        let env = env_part();
        let unit = |boot: &std::result::Result<f32, String>, cell: &crate::runtime_flags::Override| -> Result<f32> {
            match cell.get() {
                Some(bits) => Ok(f32::from_bits(bits as u32)),
                None => boot.clone().map_err(anyhow::Error::msg),
            }
        };
        let mut threshold = unit(&env.threshold, threshold_cell)?;
        let batch_delta = unit(&env.batch_delta, delta_cell)?;
        // A runtime override (`POST /admin/flags`, idle engines only) wins.
        let trace = crate::runtime_flags::CONFIDENCE_TRACE.flag().unwrap_or(env.trace);
        // `WW_SPEC_PROBE=1` keeps the curve of solo rounds (its first score
        // feeds the probe's histogram); what is kept is unchanged.
        let trace = trace || (concurrent_sessions == 1 && crate::model::spec_probe::enabled());
        // `WW_TREE_LOWCONF`: likewise (`WW_TREE_LOWCONF_MAX_CONF` reads the
        // first score); what is kept is unchanged.
        let trace = trace || (concurrent_sessions == 1 && crate::model::spec_tree::config().is_some());
        let batch_budget_per_request = env.budget_per_request.clone().map_err(anyhow::Error::msg)?;
        let adaptive_budget = env.adaptive_budget.clone().map_err(anyhow::Error::msg)? && draft_batch_size > 1;
        let fixed_budget_active = batch_budget_active(batch_budget_per_request, draft_batch_size);
        ensure!(
            !(adaptive_budget && fixed_budget_active),
            "WW_ADAPTIVE_DRAFT_BUDGET and WW_BATCH_DRAFT_BUDGET_PER_REQUEST cannot both be enabled"
        );
        let fallback_threshold = threshold_for_batch(threshold, batch_delta, concurrent_sessions);
        if fixed_budget_active || adaptive_budget {
            // The batch allocator needs each full confidence curve to price
            // candidates across requests; per-request thresholding happens after.
            threshold = 0.;
        }
        let threshold = threshold_for_batch(threshold, batch_delta, concurrent_sessions);
        // Unset (the default): `side` stays `None` and nothing below changes.
        // Set: the policy side replaces the threshold + batch-delta rule on
        // its steps (`policy::load` refuses the budget allocators).
        let side = policy.and_then(|p| p.side(concurrent_sessions));
        let gated = match side {
            Some(side) => !side.is_none(),
            None => threshold > 0.,
        };
        Ok(
            (gated || trace || fixed_budget_active || adaptive_budget).then_some(Self {
                threshold,
                side,
                fallback_threshold,
                trace: trace || fixed_budget_active || adaptive_budget,
                batch_budget_per_request: if fixed_budget_active {
                    batch_budget_per_request
                } else {
                    None
                },
                adaptive_budget,
                min_chain: step_min_chain(concurrent_sessions, draft_batch_size, crate::model::gate_levers::min_chain),
                tree: None,
            }),
        )
    }
    pub(super) fn evaluate(
        &self,
        rt: &mut Runtime,
        h: &Dev,
        mix: &Dev,
        seed: u32,
        ids: &Dev,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        let width = ids.len();
        ensure!(
            (1..=super::MAX_DRAFT_WIDTH).contains(&width) && h.len() == width * 4 * DIM && mix.len() == width * 24,
            "invalid DSpark confidence dimensions"
        );
        let embedding = rt.raw_bf16("mtp.2.markov_head.embed.weight", 129280, 256)?;
        let w = rt.vector_ptr("mtp.2.confidence_head.proj.weight", DIM + 256)?;
        let mut output = rt.buffer(width)?;
        let rc = unsafe {
            ds4_confidence(
                rt.device,
                h.as_ptr(),
                mix.as_ptr(),
                w,
                embedding,
                ids.as_ptr(),
                seed.try_into()?,
                129280,
                output.as_mut_ptr(),
                width.try_into()?,
            )
        };
        ensure!(rc == 0, "CUDA confidence head failed ({rc})");
        let scores = rt.to_host(&output)?;
        let mut proposed = rt.token_ids(ids)?;
        let (keep, confidence) = self.select(&scores)?;
        if !self.adaptive_budget {
            proposed.truncate(keep);
        }
        Ok((proposed, self.trace.then_some(confidence)))
    }

    /// Host half of `evaluate` for already-read ids and confidence logits:
    /// the same token checks, gate and trace as `evaluate` applies after its
    /// two read-backs (`WW_DRAFT_BATCH_SELECT` reads every request's values
    /// in one copy, then calls this per request).
    pub(super) fn finish_host(
        &self,
        ids: &[f32],
        scores: &[f32],
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        ensure!(
            (1..=super::MAX_DRAFT_WIDTH).contains(&ids.len()) && scores.len() == ids.len(),
            "invalid DSpark confidence dimensions"
        );
        let mut proposed = ids_from_host(ids)?;
        let (keep, confidence) = self.select(scores)?;
        if !self.adaptive_budget {
            proposed.truncate(keep);
        }
        Ok((proposed, self.trace.then_some(confidence)))
    }

    /// Kept length and the sigmoid curve from the confidence logits read
    /// back for this request (every drafted position, so a policy needs no
    /// further read-back).
    fn select(&self, logits: &[f32]) -> Result<(usize, Vec<f32>)> {
        let (keep, scores) = select(logits, self.threshold)?;
        let keep = match self.side {
            None => keep,
            Some(side) => policy_keep(side, &scores),
        };
        Ok((self.lever_keep(keep, &scores), scores))
    }

    /// This round's tree eligibility (`draft::propose_many`, one request).
    pub(super) fn with_tree(mut self, tree: Option<crate::model::spec_tree::Eligible>) -> Self {
        self.tree = tree;
        self
    }

    /// Whether the low-confidence tree owns a round the gate emptied: it is
    /// eligible and the first score passes its bound (the same predicate
    /// `draft::tree_lowconf` applies after the gate).
    fn tree_fires(&self, scores: &[f32]) -> bool {
        self.tree.is_some_and(|t| t.fires(scores.first().copied().unwrap_or(f32::NAN)))
    }

    /// Lever A hook (src/gate_levers.rs `gated_action`): a solo round the
    /// gate emptied verifies the chain's first `WW_GATE_MIN_CHAIN` tokens
    /// unless the tree lever owns it. Every other round keeps `keep`.
    fn lever_keep(&self, keep: usize, scores: &[f32]) -> usize {
        use crate::model::gate_levers::{gated_action, mark_forced, GatedAction};
        // `min_chain` is nonzero only on single-request steps (`step_min_chain`),
        // where neither budget allocator is active (both need a batch > 1).
        if self.min_chain == 0 {
            return keep;
        }
        match gated_action(keep, scores.len(), true, self.tree_fires(scores), self.min_chain) {
            GatedAction::MinChain(n) => {
                mark_forced(n);
                n
            }
            GatedAction::Keep(k) => k,
            GatedAction::Tree => keep,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(threshold: f32, adaptive_budget: bool, trace: bool) -> Self {
        Self {
            threshold,
            side: None,
            fallback_threshold: threshold,
            trace,
            batch_budget_per_request: None,
            adaptive_budget,
            min_chain: 0,
            tree: None,
        }
    }

    #[cfg(test)]
    pub(super) fn with_min_chain(mut self, n: usize) -> Self {
        self.min_chain = n;
        self
    }

    pub(super) fn batch_budget_per_request(&self) -> Option<usize> {
        self.batch_budget_per_request
    }

    pub(super) fn adaptive_budget(&self) -> bool {
        self.adaptive_budget
    }

    pub(super) fn fallback_threshold(&self) -> f32 {
        self.fallback_threshold
    }
}

/// Enqueue the confidence head for one request without reading it back.
/// `h`, `mix`, `ids` and `out` address that request's rows inside larger
/// device buffers (`width` rows each); the arguments match `evaluate`'s.
pub(super) fn launch(
    rt: &mut Runtime,
    h: *const f32,
    mix: *const f32,
    ids: *const f32,
    seed: u32,
    out: *mut f32,
    width: usize,
) -> Result<()> {
    ensure!((1..=super::MAX_DRAFT_WIDTH).contains(&width), "invalid DSpark confidence dimensions");
    let embedding = rt.raw_bf16("mtp.2.markov_head.embed.weight", 129280, 256)?;
    let w = rt.vector_ptr("mtp.2.confidence_head.proj.weight", DIM + 256)?;
    let rc = unsafe {
        ds4_confidence(
            rt.device,
            h,
            mix,
            w,
            embedding,
            ids,
            seed.try_into()?,
            129280,
            out,
            width.try_into()?,
        )
    };
    ensure!(rc == 0, "CUDA confidence head failed ({rc})");
    Ok(())
}

/// `Runtime::token_ids` on values already on the host: the same range check
/// and message, so an invalid id fails the proposal exactly as before.
pub(crate) fn ids_from_host(values: &[f32]) -> Result<Vec<u32>> {
    values
        .iter()
        .map(|&x| {
            ensure!(
                (0.0..129280.0).contains(&x),
                "invalid or nonfinite logits during token selection"
            );
            Ok(x as u32)
        })
        .collect()
}

fn switch(name: &str, default: bool) -> Result<bool> {
    match crate::env::var(name) {
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => Ok(true),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Ok(_) => anyhow::bail!("{name} must be 0 or 1"),
        Err(e) => Err(e.into()),
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CostCurve {
    pub draft_ns: f64,
    pub verify_points: Vec<(usize, f64)>,
    pub base_rows: usize,
    pub sampling_requests: usize,
}

impl CostCurve {
    pub fn verify_ns(&self, rows: usize) -> f64 {
        let points = &self.verify_points;
        let upper = points.partition_point(|(measured_rows, _)| *measured_rows < rows);
        let (left, right) = if upper == 0 {
            (points[0], points[1])
        } else if upper == points.len() {
            (points[points.len() - 2], points[points.len() - 1])
        } else {
            (points[upper - 1], points[upper])
        };
        let span = (right.0 - left.0).max(1) as f64;
        let slope = ((right.1 - left.1) / span).max(0.);
        (left.1 + slope * (rows as f64 - left.0 as f64)).max(1.)
    }
}

#[derive(Default)]
pub(crate) struct CostProfile {
    draft_ns: HashMap<(usize, usize, usize), Ema>,
    verify_ns: HashMap<(usize, usize, usize), Ema>,
}

#[derive(Default)]
struct Ema {
    mean: f64,
    count: u32,
    recent: VecDeque<f64>,
}

impl Ema {
    fn observe(&mut self, value: f64) {
        self.recent.push_back(value);
        if self.recent.len() > 31 {
            self.recent.pop_front();
        }
        let mut sorted: Vec<_> = self.recent.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        self.mean = if sorted.len() % 2 == 0 {
            let upper = sorted.len() / 2;
            (sorted[upper - 1] + sorted[upper]) * 0.5
        } else {
            sorted[sorted.len() / 2]
        };
        self.count = self.count.saturating_add(1);
    }
}

impl CostProfile {
    pub fn observe_draft(
        &mut self,
        context_bucket: usize,
        requests: usize,
        draft_tokens: usize,
        elapsed_ns: f64,
    ) {
        self.draft_ns
            .entry((context_bucket, requests, draft_tokens))
            .or_default()
            .observe(elapsed_ns);
    }

    pub fn observe_verify(
        &mut self,
        context_bucket: usize,
        requests: usize,
        rows: usize,
        elapsed_ns: f64,
    ) {
        self.verify_ns
            .entry((context_bucket, requests, rows))
            .or_default()
            .observe(elapsed_ns);
    }

    pub fn curve(
        &self,
        context_bucket: usize,
        draft_requests: usize,
        target_requests: usize,
        draft_tokens: usize,
        base_rows: usize,
        sampling_requests: usize,
    ) -> Option<CostCurve> {
        let draft = self
            .draft_ns
            .get(&(context_bucket, draft_requests, draft_tokens))?;
        if draft.count < 8 {
            return None;
        }
        let mut points: Vec<_> = self
            .verify_ns
            .iter()
            .filter_map(|(&(ctx, batch, rows), value)| {
                (ctx == context_bucket && batch == target_requests && value.count >= 4)
                    .then_some((rows, value.mean))
            })
            .collect();
        points.sort_by_key(|point| point.0);
        if points.len() < 2 {
            return None;
        }
        // GPU step costs should be nondecreasing with scheduled query rows.
        // Remove measurement noise without discarding local kernel-shape steps.
        for index in 1..points.len() {
            points[index].1 = points[index].1.max(points[index - 1].1);
        }
        Some(CostCurve {
            draft_ns: draft.mean,
            verify_points: points,
            base_rows,
            sampling_requests,
        })
    }
}

/// The environment's part of [`Gate::configured_with`], read once: every value is boot-only or the
/// boot side of a runtime flag (whose override cell is consulted per step), and the process
/// environment does not change after boot. It used to be read on every draft step, five
/// `crate::env` lookups (code-review-ops-2026-12-13 M14). Errors keep the per-step `Err`.
struct EnvPart {
    threshold: std::result::Result<f32, String>,
    batch_delta: std::result::Result<f32, String>,
    trace: bool,
    budget_per_request: std::result::Result<Option<usize>, String>,
    adaptive_budget: std::result::Result<bool, String>,
}

fn text<T>(r: Result<T>) -> std::result::Result<T, String> {
    r.map_err(|e| format!("{e:#}"))
}

fn env_part() -> &'static EnvPart {
    static PART: std::sync::OnceLock<EnvPart> = std::sync::OnceLock::new();
    PART.get_or_init(|| {
        let unit = |name: &str, default: f32| {
            text(match crate::env::var(name) {
                Ok(v) => parse_unit(name, Some(&v), default),
                Err(std::env::VarError::NotPresent) => parse_unit(name, None, default),
                Err(e) => Err(e.into()),
            })
        };
        let budget = || -> Result<Option<usize>> {
            Ok(match crate::env::var("WW_BATCH_DRAFT_BUDGET_PER_REQUEST") {
                Ok(v) if v.is_empty() => None,
                Ok(v) => {
                    let value = v.parse::<usize>().context("invalid WW_BATCH_DRAFT_BUDGET_PER_REQUEST")?;
                    ensure!(value > 0, "WW_BATCH_DRAFT_BUDGET_PER_REQUEST must be positive");
                    Some(value)
                }
                Err(std::env::VarError::NotPresent) => None,
                Err(e) => return Err(e.into()),
            })
        };
        EnvPart {
            threshold: unit("WW_CONFIDENCE_THRESHOLD", 0.),
            batch_delta: unit("WW_CONFIDENCE_BATCH_DELTA", 0.1),
            trace: crate::env::var_os("WW_CONFIDENCE_TRACE").is_some_and(|v| v == "1"),
            budget_per_request: text(budget()),
            adaptive_budget: text(switch("WW_ADAPTIVE_DRAFT_BUDGET", false)),
        }
    })
}

/// `WW_CONFIDENCE_THRESHOLD` / `WW_CONFIDENCE_BATCH_DELTA`: unset = `default`,
/// else an `f32` in [0, 1].
pub(crate) fn parse_unit(name: &str, value: Option<&str>, default: f32) -> Result<f32> {
    let Some(v) = value else { return Ok(default) };
    let x = v.parse::<f32>().with_context(|| format!("invalid {name}"))?;
    ensure!((0. ..=1.).contains(&x), "{name} must be in [0,1]");
    Ok(x)
}

fn threshold_for_batch(threshold: f32, delta: f32, concurrent_sessions: usize) -> f32 {
    if threshold > 0. && concurrent_sessions > 1 {
        (threshold + delta).min(1.)
    } else {
        threshold
    }
}

/// `WW_GATE_MIN_CHAIN` for a step: only a solo step with one draft request
/// (`n` is read only then). The batch allocators (`WW_ADAPTIVE_DRAFT_BUDGET`,
/// `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`) need `draft_batch_size > 1`, so a
/// forced chain never meets them.
fn step_min_chain(concurrent_sessions: usize, draft_batch_size: usize, n: impl FnOnce() -> usize) -> usize {
    if concurrent_sessions <= 1 && draft_batch_size == 1 {
        n()
    } else {
        0
    }
}

fn batch_budget_active(per_request: Option<usize>, draft_batch_size: usize) -> bool {
    per_request.is_some() && draft_batch_size > 1
}

/// A policy side over the gate's sigmoid curve, on the values the trace
/// prints (`policy::as_traced`), so `confidence_replay.py` reproduces it.
fn policy_keep(side: &policy::Side, scores: &[f32]) -> usize {
    let traced: Vec<f64> = scores.iter().map(|&s| policy::as_traced(s)).collect();
    side.keep(&traced)
}

/// The legacy rule's thresholds, as `Gate::configured` computes them
/// without a budget allocator (`policy::load` names the multi side with it).
pub(crate) struct LegacyThresholds {
    pub multi: f32,
}

pub(crate) fn legacy_thresholds() -> Result<LegacyThresholds> {
    let threshold = match crate::env::var("WW_CONFIDENCE_THRESHOLD") {
        Ok(v) => v.parse::<f32>().context("invalid WW_CONFIDENCE_THRESHOLD")?,
        Err(std::env::VarError::NotPresent) => 0.,
        Err(e) => return Err(e.into()),
    };
    let delta = match crate::env::var("WW_CONFIDENCE_BATCH_DELTA") {
        Ok(v) => v.parse::<f32>().context("invalid WW_CONFIDENCE_BATCH_DELTA")?,
        Err(std::env::VarError::NotPresent) => 0.1,
        Err(e) => return Err(e.into()),
    };
    Ok(LegacyThresholds {
        multi: threshold_for_batch(threshold, delta, 2),
    })
}

fn select(logits: &[f32], threshold: f32) -> Result<(usize, Vec<f32>)> {
    ensure!(
        logits.iter().all(|v| v.is_finite()),
        "nonfinite DSpark confidence logit"
    );
    let scores: Vec<_> = logits.iter().map(|v| 1. / (1. + (-v).exp())).collect();
    let keep = scores
        .iter()
        .position(|&v| v < threshold)
        .unwrap_or(scores.len());
    Ok((keep, scores))
}

pub(super) fn allocate_batch_budget(conditional: &[Vec<f32>], budget: usize) -> Result<Vec<usize>> {
    let mut candidates = Vec::new();
    for (request, probabilities) in conditional.iter().enumerate() {
        let mut survival = 1.0f32;
        for (depth, &probability) in probabilities.iter().enumerate() {
            ensure!(
                probability.is_finite() && (0.0..=1.0).contains(&probability),
                "invalid draft confidence probability"
            );
            survival *= probability;
            candidates.push((survival, request, depth));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut kept = vec![0; conditional.len()];
    for &(_, request, depth) in candidates.iter().take(budget.min(candidates.len())) {
        kept[request] = kept[request].max(depth + 1);
    }
    Ok(kept)
}

pub(super) fn allocate_cost_aware(
    conditional: &[Vec<f32>],
    curve: &CostCurve,
) -> Result<Vec<usize>> {
    ensure!(!conditional.is_empty(), "empty confidence cohort");
    let mut candidates = Vec::new();
    for (request, probabilities) in conditional.iter().enumerate() {
        let mut survival = 1.0f64;
        for (depth, &probability) in probabilities.iter().enumerate() {
            ensure!(
                probability.is_finite() && (0.0..=1.0).contains(&probability),
                "invalid draft confidence probability"
            );
            survival *= f64::from(probability);
            candidates.push((survival, request, depth));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut cumulative = 0.;
    let mut best_budget = 0;
    let mut best_score = f64::NEG_INFINITY;
    for budget in 0..=candidates.len() {
        if budget > 0 {
            cumulative += candidates[budget - 1].0;
        }
        let elapsed = curve.draft_ns + curve.verify_ns(curve.base_rows + budget);
        let score = (curve.sampling_requests as f64 + cumulative) / elapsed;
        if score > best_score {
            best_score = score;
            best_budget = budget;
        }
    }
    let mut kept = vec![0; conditional.len()];
    for &(_, request, depth) in candidates.iter().take(best_budget) {
        kept[request] = kept[request].max(depth + 1);
    }
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lever A (`WW_GATE_MIN_CHAIN`): a round the gate empties keeps the
    /// chain's first N ids (and marks the round forced); a round the gate
    /// kept anything from is untouched, as is every round without the lever.
    /// Composition with `WW_TREE_LOWCONF`: the min chain yields an emptied
    /// round to the tree exactly when the tree takes it (eligible here and the
    /// first score passes its bound); an ineligible round (an even position,
    /// a busy state: `with_tree(None)`) or a score above the bound keeps the
    /// min chain.
    #[test]
    fn min_chain_yields_only_to_a_tree_that_fires() -> Result<()> {
        use crate::model::gate_levers::take_forced;
        use crate::model::spec_tree::{Config, Eligible};
        let ids = [7., 8., 9., 10.];
        let low = [-4., -4., 3., 3.]; // first score 0.018: the gate keeps 0
        let eligible = |max_conf| Some(Eligible { config: Config { width: 2, depth: 1, max_conf } });
        let gate = |tree| Gate::for_test(0.5, false, false).with_min_chain(1).with_tree(tree);
        take_forced();
        // Tree fires: no min chain, nothing forced.
        assert_eq!(gate(eligible(None)).finish_host(&ids, &low)?.0, Vec::<u32>::new());
        assert_eq!(take_forced(), 0);
        assert_eq!(gate(eligible(Some(0.1))).finish_host(&ids, &low)?.0, Vec::<u32>::new());
        assert_eq!(take_forced(), 0);
        // Parity-skipped (not eligible): the min chain.
        assert_eq!(gate(None).finish_host(&ids, &low)?.0, vec![7]);
        assert_eq!(take_forced(), 1);
        // Eligible but the score is above the bound: the min chain.
        assert_eq!(gate(eligible(Some(0.01))).finish_host(&ids, &low)?.0, vec![7]);
        assert_eq!(take_forced(), 1);
        // A round the gate kept something from is untouched either way.
        let high = [3., -4., 3., 3.];
        assert_eq!(gate(eligible(None)).finish_host(&ids, &high)?.0, vec![7]);
        assert_eq!(take_forced(), 0);
        Ok(())
    }

    #[test]
    fn min_chain_floors_only_gate_emptied_rounds() -> Result<()> {
        use crate::model::gate_levers::take_forced;
        let ids = [7., 8., 9., 10.];
        let low = [-4., -4., 3., 3.]; // first score 0.018 < 0.5: the gate keeps 0
        let high = [3., -4., 3., 3.]; // keeps 1
        let plain = Gate::for_test(0.5, false, false);
        assert_eq!(plain.finish_host(&ids, &low)?.0, Vec::<u32>::new());
        assert_eq!(take_forced(), 0);
        for n in 1..=2 {
            let gate = Gate::for_test(0.5, false, false).with_min_chain(n);
            assert_eq!(gate.finish_host(&ids, &low)?.0, [7, 8][..n].to_vec());
            assert_eq!(take_forced(), n);
            assert_eq!(gate.finish_host(&ids, &high)?.0, vec![7]);
            assert_eq!(take_forced(), 0);
            // Width 1 caps the chain.
            assert_eq!(gate.finish_host(&ids[..1], &low[..1])?.0, vec![7]);
            assert_eq!(take_forced(), 1);
        }
        Ok(())
    }

    /// The min chain and the batch allocators are disjoint: the chain only on
    /// single-request solo steps, the allocators only on batches > 1.
    #[test]
    fn min_chain_never_meets_a_batch_allocator() {
        for sessions in 0..8 {
            for batch in 1..8 {
                let n = step_min_chain(sessions, batch, || 2);
                assert_eq!(n, if sessions <= 1 && batch == 1 { 2 } else { 0 }, "{sessions} {batch}");
                if n > 0 {
                    assert!(!batch_budget_active(Some(4), batch));
                    assert_eq!(batch, 1, "the adaptive budget needs draft_batch_size > 1");
                }
            }
        }
    }

    #[test]
    fn learned_gate_keeps_contiguous_verified_candidates() -> Result<()> {
        let logits = [0., 2., -4., 3.];
        assert_eq!(select(&logits, 0.)?.0, 4);
        assert_eq!(select(&logits, 0.5)?.0, 2);
        assert_eq!(select(&logits, 0.9)?.0, 0);
        assert!(select(&[f32::NAN], 0.).is_err());
        Ok(())
    }

    /// xorshift64*: deterministic random inputs without a crate.
    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed.max(1);
        move || {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
    }

    /// Random confidence logits, some landing exactly on `threshold`'s logit.
    fn random_logits(next: &mut impl FnMut() -> u64, threshold: f32) -> Vec<f32> {
        let width = 1 + (next() % 16) as usize;
        let tie = (threshold / (1. - threshold)).ln();
        (0..width)
            .map(|_| match next() % 8 {
                0 if threshold > 0. && threshold < 1. => tie,
                1 => (next() % 2001) as f32 / 1000. - 1.,
                _ => (next() % 200_001) as f32 / 10_000. - 10.,
            })
            .collect()
    }

    #[test]
    fn default_gate_keeps_the_old_rule() -> Result<()> {
        // `side: None` (no policy) must keep exactly what the pre-policy
        // `select` + `position(v < threshold)` kept, for both read-back paths.
        let mut next = rng(0x5eed);
        for case in 0..20_000 {
            let threshold = [0., 0.4, 0.5, 0.55, (next() % 1000) as f32 / 1000.][case % 5];
            let logits = random_logits(&mut next, threshold);
            let scores: Vec<f32> = logits.iter().map(|v| 1. / (1. + (-v).exp())).collect();
            let old = scores.iter().position(|&v| v < threshold).unwrap_or(scores.len());
            let gate = Gate::for_test(threshold, false, true);
            assert_eq!(gate.select(&logits)?.0, old, "{logits:?} at {threshold}");
            let ids: Vec<f32> = (0..logits.len()).map(|i| i as f32).collect();
            let (proposed, curve) = gate.finish_host(&ids, &logits)?;
            assert_eq!(proposed.len(), old);
            assert_eq!(curve.unwrap(), scores);
        }
        Ok(())
    }

    #[test]
    fn fixed_policy_on_traced_scores_equals_the_f32_threshold() -> Result<()> {
        // The name `fixed:{t:?}` given to the legacy multi side replays exactly:
        // `s < t` in f32 equals `as_traced(s) < f64(text of t)`, ties included.
        let mut next = rng(0xc0ffee);
        for case in 0..20_000 {
            let threshold = [0.4f32, 0.5, 0.55, 0.45, (1 + next() % 999) as f32 / 1000.][case % 5];
            let side = policy::Side::parse(&format!("fixed:{threshold:?}"))?;
            let logits = random_logits(&mut next, threshold);
            let (old, scores) = select(&logits, threshold)?;
            assert_eq!(policy_keep(&side, &scores), old, "{scores:?} at {threshold}");
        }
        // Exact f32 neighbours of the threshold.
        for t in [0.4f32, 0.5, 0.55, 0.3] {
            let side = policy::Side::parse(&format!("fixed:{t:?}"))?;
            let below = f32::from_bits(t.to_bits() - 1);
            let above = f32::from_bits(t.to_bits() + 1);
            for curve in [[t, below, t], [above, t, below], [t, t, t]] {
                let old = curve.iter().position(|&v| v < t).unwrap_or(3);
                assert_eq!(policy_keep(&side, &curve), old, "{curve:?} at {t}");
            }
        }
        Ok(())
    }

    #[test]
    fn a_policy_side_replaces_the_threshold() -> Result<()> {
        let side: &'static policy::Side =
            Box::leak(Box::new(policy::Side::parse("survival:0.25")?));
        let gate = Gate {
            side: Some(side),
            ..Gate::for_test(0.9, false, true)
        };
        // sigmoid(2) = 0.881, products 0.881, 0.776, 0.684, 0.603, 0.531, 0.468, 0.412, 0.363, 0.320, 0.282, 0.248
        let logits = [2.0f32; 12];
        let ids: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let (proposed, curve) = gate.finish_host(&ids, &logits)?;
        assert_eq!(proposed.len(), 10);
        assert_eq!(curve.unwrap().len(), 12, "the trace keeps the whole curve");
        // The threshold alone (0.9) would have kept nothing.
        assert_eq!(Gate::for_test(0.9, false, false).finish_host(&ids, &logits)?.0.len(), 0);
        Ok(())
    }

    /// `WW_CONFIDENCE_THRESHOLD` / `_BATCH_DELTA` runtime overrides under a
    /// policy: on steps a policy side serves, any override keeps exactly what
    /// no override keeps; on multi-session steps of a solo-only policy (the
    /// legacy rule) the override still applies.
    #[test]
    fn a_policy_side_ignores_the_threshold_override() -> Result<()> {
        use crate::runtime_flags::Override;
        static THRESHOLD: Override = Override::new();
        static DELTA: Override = Override::new();
        let set = |t: Option<f32>, d: Option<f32>| {
            THRESHOLD.set(t.map(|v| u64::from(v.to_bits())));
            DELTA.set(d.map(|v| u64::from(v.to_bits())));
        };
        let leak = |c: Option<policy::Configured>| -> Result<&'static policy::Configured> {
            Ok(Box::leak(Box::new(c.context("policy")?)))
        };
        let both = leak(policy::Configured::from_env_values(
            Some("fixed:0.4+survival:0.2/fixed:0.5+survival:0.2"),
            None,
            0.,
        )?)?;
        let solo_only = leak(policy::Configured::from_env_values(None, Some("fixed:0.4+survival:0.2"), 0.)?)?;
        let mut next = rng(0x7e57);
        let curves: Vec<Vec<f32>> = (0..4000).map(|_| random_logits(&mut next, 0.5)).collect();
        let keeps = |sessions: usize, p: &'static policy::Configured| -> Result<Vec<usize>> {
            let gate = Gate::configured_with(sessions, 1, &THRESHOLD, &DELTA, Some(p))?.context("gate")?;
            curves.iter().map(|l| Ok(gate.select(l)?.0)).collect()
        };
        let overrides = [(0., 0.), (0.4, 0.1), (0.99, 0.), (1., 1.)];
        for (sessions, p) in [(1, both), (6, both), (1, solo_only)] {
            set(None, None);
            let base = keeps(sessions, p)?;
            for (t, d) in overrides {
                set(Some(t), Some(d));
                assert_eq!(keeps(sessions, p)?, base, "override {t}/{d} at {sessions} sessions");
            }
        }
        // Control: the legacy multi side of a solo-only policy follows the override.
        set(Some(0.3), Some(0.));
        let low = keeps(6, solo_only)?;
        set(Some(0.99), Some(0.));
        let high = keeps(6, solo_only)?;
        set(None, None);
        assert!(low.iter().sum::<usize>() > high.iter().sum::<usize>(), "the override applies on legacy steps");
        Ok(())
    }

    #[test]
    fn confidence_threshold_rises_only_for_batched_decode() {
        assert_eq!(threshold_for_batch(0.4, 0.1, 1), 0.4);
        assert_eq!(threshold_for_batch(0.4, 0.1, 6), 0.5);
        assert_eq!(threshold_for_batch(0.4, 0.0, 6), 0.4);
        assert_eq!(threshold_for_batch(0.8, 0.5, 6), 1.0);
        assert_eq!(threshold_for_batch(0.0, 0.1, 6), 0.0);
    }

    #[test]
    fn shared_budget_requires_a_real_grouped_draft_batch() {
        assert!(!batch_budget_active(Some(4), 1));
        assert!(batch_budget_active(Some(4), 2));
        assert!(!batch_budget_active(None, 6));
    }

    #[test]
    fn batch_budget_allocates_by_cumulative_survival_and_keeps_prefixes() -> Result<()> {
        let kept = allocate_batch_budget(&[vec![0.9, 0.9, 0.2], vec![0.7, 0.7, 0.7]], 3)?;
        assert_eq!(kept, [2, 1]);
        assert!(allocate_batch_budget(&[vec![f32::NAN]], 1).is_err());
        Ok(())
    }

    #[test]
    fn cost_aware_budget_prices_draft_yield_against_measured_step_cost() -> Result<()> {
        let curve = CostCurve {
            draft_ns: 10.,
            verify_points: vec![(2, 104.), (5, 106.), (10, 116.)],
            base_rows: 2,
            sampling_requests: 2,
        };
        let kept = allocate_cost_aware(&[vec![0.9, 0.9], vec![0.2, 0.2]], &curve)?;
        assert_eq!(kept, [2, 1]);
        assert_eq!(kept.iter().sum::<usize>(), 3);
        assert!(allocate_cost_aware(&[vec![f32::NAN]], &curve).is_err());
        Ok(())
    }

    #[test]
    fn cost_profile_waits_for_repeated_draft_and_multiple_verify_shapes() {
        let mut profile = CostProfile::default();
        for _ in 0..8 {
            profile.observe_draft(3, 3, 21, 50_000.);
        }
        for _ in 0..4 {
            profile.observe_verify(3, 4, 10, 100_000.);
            profile.observe_verify(3, 4, 20, 120_000.);
        }
        let curve = profile.curve(3, 3, 4, 21, 4, 4).unwrap();
        assert_eq!(curve.draft_ns, 50_000.);
        assert!((curve.verify_ns(15) - 110_000.).abs() < 0.1);
        assert!(profile.curve(3, 3, 3, 21, 4, 4).is_none());
        assert!(profile.curve(4, 3, 4, 21, 4, 4).is_none());
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn confidence_uses_raw_collapse_and_previous_markov_embedding() -> Result<()> {
        use std::path::PathBuf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let width = 3;
        let values: Vec<_> = (0..width * 4 * DIM)
            .map(|i| crate::model::bf((i * 29 % 151) as f32 / 31. - 2.))
            .collect();
        let mut mix = vec![0.; width * 24];
        for (t, p) in mix.as_chunks_mut::<24>().0.iter_mut().enumerate() {
            p[..4].copy_from_slice(&[0.3125, 0.427, -0.14, 0.15 * t as f32]);
        }
        let q = rt.weights.vector("mtp.2.confidence_head.proj.weight")?;
        let embeddings = rt.weights.tensor("mtp.2.markov_head.embed.weight")?;
        let mut expected = Vec::new();
        for (t, id) in [21usize, 1234, 981].into_iter().enumerate() {
            let mut sum = 0f64;
            for d in 0..DIM {
                let v = crate::model::bf(
                    (0..4)
                        .map(|c| values[(t * 4 + c) * DIM + d] * mix[t * 24 + c])
                        .sum(),
                );
                sum += f64::from(v) * f64::from(q[d]);
            }
            let bytes = &embeddings.data[id * 512..(id + 1) * 512];
            for (e, &v) in bytes.as_chunks::<2>().0.iter().zip(&q[DIM..]) {
                sum += f64::from(half::bf16::from_le_bytes(*e).to_f32()) * f64::from(v);
            }
            expected.push(1. / (1. + (-sum).exp()));
        }
        let h = rt.to_device(&values)?;
        let mix = rt.to_device(&mix)?;
        let ids = rt.to_device(&[1234., 981., 17.])?;
        let (tokens, actual) = Gate {
            threshold: 0.,
            side: None,
            fallback_threshold: 0.,
            trace: true,
            batch_budget_per_request: None,
            adaptive_budget: false,
            min_chain: 0,
            tree: None,
        }
        .evaluate(&mut rt, &h, &mix, 21, &ids)?;
        assert_eq!(tokens, [1234, 981, 17]);
        for (a, b) in actual.unwrap().into_iter().zip(expected) {
            assert!((f64::from(a) - b).abs() < 2e-5, "{a} vs {b}");
        }
        Ok(())
    }
}
