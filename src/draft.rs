//! DSpark's noise block is refined by three MTP layers, then a rank-256
//! Markov head conditions each proposed token on the one proposed before it.
use crate::{
    draft_attention::DraftAttention,
    model::residual,
    moe,
    runtime::{Dev, Runtime},
};
use anyhow::{ensure, Context, Result};

#[path = "confidence.rs"]
pub(crate) mod confidence;

/// The widest learned proposal (`WW_SPEC_K`, `WW_SPEC_K_SOLO`, the
/// proposal batch and the confidence head all accept 1..=this).
pub(crate) const MAX_DRAFT_WIDTH: usize = 16;

pub struct DraftState {
    attention: DraftAttention,
    trace: Option<Vec<f32>>,
    /// `WW_TREE_PROBE=1`: the drafter's runner-up at the first position.
    pub(crate) runner_up: Option<u32>,
    /// `WW_SPEC_PROBE=1`: the first position's candidates of a solo round
    /// the confidence gate emptied (taken when the round is verified).
    pub(crate) spec_probe: Option<crate::model::spec_probe::Candidates>,
    /// `WW_TREE_LOWCONF=1`: the tree of a solo round the gate emptied, or why
    /// there is none (taken by the step that plans the verification).
    pub(crate) tree: Option<crate::model::spec_tree::Draft>,
    /// `WW_SPEC_SAMPLING`: the sampled chain of the round being verified
    /// and the drafter's rows it was drawn from (set by `propose_many`,
    /// taken by the verification; cleared at every proposal).
    pub(crate) spec_sampling: Option<crate::model::spec_sampling::Draft>,
}
impl DraftState {
    pub fn new() -> Self {
        Self {
            attention: DraftAttention::default(),
            trace: None,
            runner_up: None,
            spec_probe: None,
            tree: None,
            spec_sampling: None,
        }
    }
    pub fn ready(&self, pos: usize) -> bool {
        self.attention.ready(pos)
    }
    pub fn snapshot(&self, rt: &mut Runtime, pos: usize) -> Result<Vec<u8>> {
        self.attention.snapshot(rt, pos)
    }
    pub fn restore(rt: &mut Runtime, pos: usize, bytes: &[u8]) -> Result<Self> {
        Ok(Self {
            attention: DraftAttention::restore(rt, pos, bytes)?,
            trace: None,
            runner_up: None,
            spec_probe: None,
            tree: None,
            spec_sampling: None,
        })
    }
    pub(crate) fn rotation_snapshot(&self, rt: &mut Runtime, pos: usize) -> Result<Vec<u8>> {
        self.attention
            .encode_rotation(rt, pos, self.trace.as_deref())
    }
    pub(crate) fn restore_rotation(rt: &mut Runtime, pos: usize, bytes: &[u8]) -> Result<Self> {
        let (attention, trace) = DraftAttention::decode_rotation(rt, pos, bytes)?;
        Ok(Self { attention, trace, runner_up: None, spec_probe: None, tree: None, spec_sampling: None })
    }
    pub(crate) fn release_device(self) {
        self.attention.release_device();
    }
    pub fn observe(
        &mut self,
        rt: &mut Runtime,
        features: &Dev,
        pos: usize,
        committed_rows: usize,
    ) -> Result<()> {
        self.attention.observe(rt, features, pos, committed_rows)
    }
    /// The confidence curve of the round just verified (the gate's own
    /// read-back; `Some` only while `WW_CONFIDENCE_TRACE=1` or a batch
    /// allocator keeps curves). Taken once per learned round; the caller
    /// prints the `draft-confidence` line (`model::round_trace`).
    pub fn take_confidence(&mut self) -> Option<Vec<f32>> {
        self.trace.take()
    }
    pub fn propose(
        &mut self,
        rt: &mut Runtime,
        pos: usize,
        seed: u32,
        width: usize,
        concurrent_sessions: usize,
        sampling: Option<crate::model::spec_sampling::Request>,
    ) -> Result<Vec<u32>> {
        propose_many(
            rt,
            &mut [DraftInput {
                home: None,
                state: self,
                pos,
                seed,
                width,
                tree_ready: false,
                sampling,
            }],
            concurrent_sessions,
            None,
        )?
        .pop()
        .context("missing draft result")
    }
}

pub(crate) struct DraftInput<'a> {
    pub state: &'a mut DraftState,
    /// The session's home device (see `Runtime::set_home`).
    pub home: Option<i32>,
    pub pos: usize,
    pub seed: u32,
    pub width: usize,
    /// `WW_TREE_LOWCONF`: the session's attention state can verify a tree
    /// this step (`AttentionState::tree_ready`).
    pub tree_ready: bool,
    /// `WW_SPEC_SAMPLING`: draw this request's chain from the drafter's
    /// distribution (`sample_chains`); `None` = the greedy chain.
    pub sampling: Option<crate::model::spec_sampling::Request>,
}

// Sharing the feed-forward and head weights saves a traversal per additional
// request. Noise seeds, attention rings, Markov chains, and confidence decisions
// belong to the originating sequence. Proposing never commits any KV.
pub(crate) fn propose_many(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    concurrent_sessions: usize,
    adaptive_cost: Option<confidence::CostCurve>,
) -> Result<Vec<Vec<u32>>> {
    // A sampled chain lives only from its proposal to its verification.
    for r in requests.iter_mut() {
        r.state.spec_sampling = None;
    }
    let (mut proposals, logits) = propose_greedy(rt, requests, concurrent_sessions, adaptive_cost)?;
    sample_chains(rt, requests, &logits, &mut proposals)?;
    Ok(proposals)
}

/// `WW_SPEC_SAMPLING`: replace each sampling request's greedy chain by a
/// chain of the same length drawn from the drafter's distribution
/// (`Runtime::markov_sample`), and keep the drafter's rows for the
/// verification. The length is the one the confidence gate, the budgets and
/// the levers chose on the greedy chain, so it does not depend on the drawn
/// tokens: each drawn position is distributed exactly as q (the rule's
/// requirement). Requests without sampling, and empty proposals (including
/// the tree rounds' emptied ones), are untouched.
fn sample_chains(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    logits: &Dev,
    proposals: &mut [Vec<u32>],
) -> Result<()> {
    // One batched draw for every sampled session of the step (one launch
    // triple per position, one read-back), not one per session.
    let mut offset = 0;
    let mut members = Vec::new();
    let mut batch = Vec::new();
    for (index, (r, proposal)) in requests.iter().zip(proposals.iter()).enumerate() {
        let first_row = offset;
        offset += r.width;
        let Some(request) = r.sampling else { continue };
        if proposal.is_empty() {
            continue;
        }
        ensure!(proposal.len() <= r.width, "DSpark proposal longer than its width");
        members.push(index);
        batch.push(crate::runtime::MarkovSample {
            first_row,
            seed: r.seed,
            rows: proposal.len(),
            temperature: request.temperature,
            rng: request.rng,
        });
    }
    if batch.is_empty() {
        return Ok(());
    }
    // `WW_SPEC_SAMPLING_ADAPTIVE_TAU`: read once per step (runtime flag);
    // decided per position on device from q alone (see `spec_sampling`).
    let tau = crate::model::spec_sampling::adaptive_tau();
    // `WW_SPEC_SAMPLING_DEVICE`: read once per step (runtime flag). On, the
    // drawn ids stay on the device and the proposals are placeholders of the
    // drawn length until `Model::resolve_feed` (src/spec_feed.rs); the draws
    // themselves (kernels, keys, rng) are the same.
    let feed = crate::model::spec_feed::enabled();
    let drawn = rt.markov_sample_batch(logits, &batch, tau, feed)?;
    if tau.is_some() && !feed {
        let positions: usize = batch.iter().map(|b| b.rows).sum();
        let argmax: usize = drawn.iter().map(|d| d.argmax).sum();
        crate::model::spec_sampling::record_adaptive(argmax as u64, (positions - argmax) as u64);
    }
    for ((index, d), b) in members.into_iter().zip(drawn).zip(&batch) {
        proposals[index] = d.tokens.clone();
        let pending = d.feed.is_some();
        requests[index].state.spec_sampling = Some(crate::model::spec_sampling::Draft {
            q_norm: d.q_norm,
            q: d.q,
            q_temperature: b.temperature,
            tokens: d.tokens,
            feed: d.feed,
            pending,
            adaptive: tau.is_some(),
        });
    }
    Ok(())
}

/// The greedy proposals (gate, budgets, tree and probes as before) and the
/// drafter's logits they were selected from (`sample_chains` draws from them).
fn propose_greedy(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    concurrent_sessions: usize,
    adaptive_cost: Option<confidence::CostCurve>,
) -> Result<(Vec<Vec<u32>>, Dev)> {
    ensure!(!requests.is_empty(), "empty draft batch");
    ensure!(
        concurrent_sessions >= requests.len(),
        "draft batch exceeds active sessions"
    );
    let mut noise = Vec::new();
    for r in requests.iter() {
        ensure!(
            (1..=MAX_DRAFT_WIDTH).contains(&r.width),
            "DSpark proposal length out of range"
        );
        noise.push(r.seed);
        noise.resize(noise.len() + r.width - 1, 128799);
    }
    let rows = noise.len();
    let (logits, h, mix) = forward_logits(rt, requests, &noise)?;
    // `WW_TREE_LOWCONF`: decided before the gate so the gate's min chain
    // (`WW_GATE_MIN_CHAIN`) yields to the tree exactly on rounds it takes.
    let tree_plan = match &*requests {
        [r] => tree_plan(rt, r, concurrent_sessions),
        _ => None,
    };
    let gate = confidence::Gate::configured(concurrent_sessions, requests.len())?
        .map(|g| g.with_tree(tree_plan.and_then(Result::ok)));
    let batch_budget = gate
        .as_ref()
        .filter(|_| requests.len() > 1)
        .and_then(confidence::Gate::batch_budget_per_request)
        .map(|n| n.saturating_mul(requests.len()));
    let probe = tree_probe();
    if !probe && batch_select() {
        let mut proposals = select_batched(rt, requests, gate.as_ref(), &logits, &h, &mix, rows)?;
        if let ([r], [proposal]) = (&mut *requests, proposals.as_mut_slice()) {
            spec_probe(rt, r, &logits, proposal, concurrent_sessions);
            tree_lowconf(rt, r, &logits, proposal, tree_plan);
        }
        if requests.len() == 1 {
            return Ok((proposals, logits));
        }
        return Ok((allocate_budgets(requests, proposals, gate.as_ref(), batch_budget, adaptive_cost)?, logits));
    }
    if let [r] = requests {
        let ids = if probe {
            let (ids, runner) = rt.markov_probe(&logits, r.seed, r.width)?;
            r.state.runner_up = Some(runner);
            ids
        } else {
            rt.markov(&logits, r.seed, r.width)?
        };
        let mut proposal = finish_proposal(rt, r, gate.as_ref(), &h, &mix, &ids)?;
        spec_probe(rt, r, &logits, &proposal, concurrent_sessions);
        tree_lowconf(rt, r, &logits, &mut proposal, tree_plan);
        return Ok((vec![proposal], logits));
    }
    let mut proposals = Vec::with_capacity(requests.len());
    let mut offset = 0;
    for r in requests.iter_mut() {
        let logits = rt.slice(&logits, offset * 129280, r.width * 129280)?;
        let ids = if probe {
            let (ids, runner) = rt.markov_probe(&logits, r.seed, r.width)?;
            r.state.runner_up = Some(runner);
            ids
        } else {
            rt.markov(&logits, r.seed, r.width)?
        };
        let result = if gate.is_some() {
            let hc = h.len() / rows;
            let mc = mix.len() / rows;
            let hidden = rt.slice(&h, offset * hc, r.width * hc)?;
            let mixture = rt.slice(&mix, offset * mc, r.width * mc)?;
            finish_proposal(rt, r, gate.as_ref(), &hidden, &mixture, &ids)?
        } else {
            rt.token_ids(&ids)?
        };
        proposals.push(result);
        offset += r.width;
    }
    let proposals = allocate_budgets(requests, proposals, gate.as_ref(), batch_budget, adaptive_cost)?;
    Ok((proposals, logits))
}

/// `WW_SPEC_PROBE=1`: on a solo round the confidence gate emptied, keep the
/// drafter's first-position candidates (top-4 with probabilities, the gate's
/// first score) for the verification to classify. Reads `logits` only; the
/// proposal is already final. A probe failure is reported and skipped.
fn spec_probe(
    rt: &mut Runtime,
    r: &mut DraftInput<'_>,
    logits: &Dev,
    proposal: &[u32],
    concurrent_sessions: usize,
) {
    use crate::model::spec_probe;
    r.state.spec_probe = None;
    if !spec_probe::enabled() || concurrent_sessions != 1 || !proposal.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    match rt.markov_row(logits, r.seed) {
        Ok(row) => {
            let score = r
                .state
                .trace
                .as_ref()
                .and_then(|t| t.first().copied())
                .unwrap_or(f32::NAN);
            // The cost covers the kernel, the read-back and the host scan
            // (top-4 + log-sum-exp over 129,280 entries) in `from_row`.
            let mut c = spec_probe::Candidates::from_row(row, score, 0);
            if let Some(c) = c.as_mut() {
                c.cost_ns = started.elapsed().as_nanos() as u64;
            }
            r.state.spec_probe = c;
        }
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| eprintln!("spec-probe: first-position row failed: {e:#}"));
        }
    }
}

/// `WW_TREE_LOWCONF`: the round's tree eligibility before the gate runs
/// (`spec_tree::plan`): `None` when the tree is off or the step is not solo.
fn tree_plan(
    rt: &Runtime,
    r: &DraftInput<'_>,
    concurrent_sessions: usize,
) -> Option<std::result::Result<crate::model::spec_tree::Eligible, crate::model::spec_tree::Skip>> {
    use crate::model::spec_tree;
    spec_tree::plan(spec_tree::config(), concurrent_sessions == 1, r.tree_ready, r.width, |c| {
        crate::attention::tree_decode_eligible(rt, r.pos, c.width, c.depth)
    })
}

/// `WW_TREE_LOWCONF`: on a solo round the confidence gate emptied and the
/// tree may take (`plan`, the same predicate the gate gave its min chain),
/// the tree's branches from the same drafter logits (`spec_tree`): width 2 =
/// `ds4_markov_tree` (the chain's first token and the runner-up, each
/// continued greedily), wider = the first position's top-`width`
/// (`markov_row`, the Markov selection's own arithmetic and tie rule) plus
/// each candidate's greedy child at depth 2 (`markov_children`). An emptied
/// round the tree cannot take is counted as skipped (the gate may have given
/// it the min chain). If drafting the tree fails, the round falls back to the
/// min chain when `WW_GATE_MIN_CHAIN` is on (else it stays gated); a failure is
/// reported once.
fn tree_lowconf(
    rt: &mut Runtime,
    r: &mut DraftInput<'_>,
    logits: &Dev,
    proposal: &mut Vec<u32>,
    plan: Option<std::result::Result<crate::model::spec_tree::Eligible, crate::model::spec_tree::Skip>>,
) {
    use crate::model::{
        gate_levers,
        spec_tree::{Draft, Layout, Skip},
    };
    r.state.tree = None;
    let Some(plan) = plan else {
        return;
    };
    // Gate-emptied: no draft kept, or the min chain the gate forced.
    let forced = gate_levers::forced();
    if !proposal.is_empty() && forced == 0 {
        return;
    }
    let score = r.state.trace.as_ref().and_then(|t| t.first().copied()).unwrap_or(f32::NAN);
    let eligible = match plan {
        Ok(e) if e.fires(score) && proposal.is_empty() => e,
        Ok(_) => {
            r.state.tree = Some(Draft::Skip(Skip::Other));
            return;
        }
        Err(why) => {
            r.state.tree = Some(Draft::Skip(why));
            return;
        }
    };
    let config = eligible.config;
    let started = std::time::Instant::now();
    let branches = (|| -> Result<Option<Vec<Vec<u32>>>> {
        if config.width == 2 {
            return Ok(rt.markov_branches(logits, r.seed, config.depth)?.map(Vec::from));
        }
        let row = rt.markov_row(logits, r.seed)?;
        let Some(top) = crate::model::spec_probe::Candidates::from_row(row, f32::NAN, 0) else {
            return Ok(None);
        };
        let firsts: Vec<u32> = top.top.iter().take(config.width).map(|&(id, _)| id).collect();
        if firsts.len() < config.width {
            return Ok(None);
        }
        if config.depth == 1 {
            return Ok(Some(firsts.into_iter().map(|t| vec![t]).collect()));
        }
        let children = rt.markov_children(logits, &firsts)?;
        Ok(Some(firsts.into_iter().zip(children).map(|(a, b)| vec![a, b]).collect()))
    })();
    let layout = match branches {
        Ok(Some(b)) => Layout::new(config.depth, b).ok(),
        Ok(None) => None,
        Err(e) => {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| eprintln!("tree-lowconf: drafting the tree failed: {e:#}"));
            None
        }
    };
    match layout {
        Some(layout) => {
            r.state.tree = Some(Draft::Fire { layout, cost_ns: started.elapsed().as_nanos() as u64 })
        }
        None => {
            r.state.tree = Some(Draft::Skip(Skip::Other));
            // The gate yielded this round to the tree: give it the min chain.
            let n = gate_levers::min_chain().min(r.width);
            if n > 0 {
                let chain = rt
                    .slice(logits, 0, n * VOCAB)
                    .and_then(|head| rt.markov(&head, r.seed, n))
                    .and_then(|ids| rt.token_ids(&ids));
                if let Ok(chain) = chain {
                    *proposal = chain;
                    gate_levers::mark_forced(n);
                }
            }
        }
    }
}

/// The drafter's forward for one proposal batch: noise embedding, the three
/// MTP stages (per-request attention, the shared MoE), the readout and the
/// vocabulary head. Returns (logits, h, mix) for the selection.
fn forward_logits(rt: &mut Runtime, requests: &mut [DraftInput<'_>], noise: &[u32]) -> Result<(Dev, Dev, Dev)> {
    let rows = noise.len();
    let mut h = residual::embed(rt, noise)?;
    let mut mix = residual::initial_mix(rt, rows)?;
    for stage in 0..3 {
        let stem = format!("mtp.{stage}");
        let x = residual::prepare(rt, &stem, "attn", &h, &mut mix, rows)?;
        let y = if let [r] = requests {
            r.state.attention.forward(rt, stage, &x, r.pos, r.width)?
        } else {
            let mut all = rt.buffer(x.len())?;
            let mut offset = 0;
            for r in requests.iter_mut() {
                let part = rt.slice(&x, offset, r.width * crate::model::DIM)?;
                let y = r
                    .state
                    .attention
                    .forward(rt, stage, &part, r.pos, r.width)?;
                rt.copy_into(&mut all, offset, &y)?;
                offset += y.len();
            }
            all
        };
        residual::expand(rt, &mut h, &y, &mix, rows)?;
        drop((x, y));
        let x = residual::prepare(rt, &stem, "ffn", &h, &mut mix, rows)?;
        let x = moe::draft_forward(rt, stage, &x, rows)?;
        residual::expand(rt, &mut h, &x, &mix, rows)?;
    }
    let x = residual::readout(rt, &h, &mut mix, "mtp.2.norm.weight", 0, rows)?;
    let logits = rt.linear_dev("head.weight", &x, rows, 1)?;
    Ok((logits, h, mix))
}

/// Shared-budget and adaptive truncation of grouped proposals (unchanged
/// from the per-request selection path; only moved so both paths use it).
fn allocate_budgets(
    requests: &mut [DraftInput<'_>],
    mut proposals: Vec<Vec<u32>>,
    gate: Option<&confidence::Gate>,
    batch_budget: Option<usize>,
    adaptive_cost: Option<confidence::CostCurve>,
) -> Result<Vec<Vec<u32>>> {
    if let Some(budget) = batch_budget {
        let curves = requests
            .iter_mut()
            .map(|r| {
                r.state
                    .trace
                    .take()
                    .context("missing DSpark confidence curve for batch allocation")
            })
            .collect::<Result<Vec<_>>>()?;
        let kept = confidence::allocate_batch_budget(&curves, budget)?;
        for (proposal, keep) in proposals.iter_mut().zip(kept) {
            proposal.truncate(keep);
        }
    } else if gate.is_some_and(confidence::Gate::adaptive_budget) {
        let curves = requests
            .iter_mut()
            .map(|r| {
                r.state
                    .trace
                    .take()
                    .context("missing DSpark confidence curve for adaptive allocation")
            })
            .collect::<Result<Vec<_>>>()?;
        if let Some(cost) = adaptive_cost {
            let kept = confidence::allocate_cost_aware(&curves, &cost)?;
            let fallback_threshold = gate
                .expect("adaptive gate exists")
                .fallback_threshold();
            let fallback_budget = curves
                .iter()
                .map(|curve| {
                    curve
                        .iter()
                        .position(|&p| p < fallback_threshold)
                        .unwrap_or(curve.len())
                })
                .sum();
            trace_budget(
                "adaptive",
                kept.iter().sum(),
                curves.iter().map(Vec::len).sum(),
                Some(fallback_budget),
                Some(&cost),
            );
            for (proposal, keep) in proposals.iter_mut().zip(kept) {
                proposal.truncate(keep);
            }
        } else {
            let threshold = gate
                .expect("adaptive gate exists")
                .fallback_threshold();
            for (proposal, curve) in proposals.iter_mut().zip(curves) {
                let keep = curve
                    .iter()
                    .position(|&p| p < threshold)
                    .unwrap_or(curve.len());
                proposal.truncate(keep);
            }
            trace_budget(
                "confidence-fallback",
                proposals.iter().map(Vec::len).sum(),
                0,
                None,
                None,
            );
        }
    }
    Ok(proposals)
}

fn trace_budget(
    kind: &str,
    selected: usize,
    available: usize,
    fallback: Option<usize>,
    cost: Option<&confidence::CostCurve>,
) {
    static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*TRACE.get_or_init(|| crate::env::var("WW_ADAPTIVE_DRAFT_BUDGET_TRACE").as_deref() == Ok("1")) {
        return;
    }
    static STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let step = STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if step % 32 == 0 {
        if let Some(cost) = cost {
            eprintln!("adaptive-draft-budget mode={kind} selected={selected}/{available} confidence_budget={} base_rows={} sampling_requests={} cost_shapes={} draft_us={:.1} verify_points={:?}",
                      fallback.unwrap_or_default(), cost.base_rows, cost.sampling_requests, cost.verify_points.len(), cost.draft_ns / 1000.,
                      cost.verify_points.iter().map(|(rows, ns)| (*rows, (*ns / 1000.).round())).collect::<Vec<_>>());
        } else {
            eprintln!("adaptive-draft-budget mode={kind} selected={selected}");
        }
    }
}

fn finish_proposal(
    rt: &mut Runtime,
    r: &mut DraftInput<'_>,
    gate: Option<&confidence::Gate>,
    h: &Dev,
    mix: &Dev,
    ids: &Dev,
) -> Result<Vec<u32>> {
    if let Some(gate) = gate {
        let (proposals, trace) = gate.evaluate(rt, h, mix, r.seed, ids)?;
        r.state.trace = trace;
        Ok(proposals)
    } else {
        rt.token_ids(ids)
    }
}

const VOCAB: usize = 129280;

/// `WW_DRAFT_BATCH_SELECT=1`: enqueue every request's Markov chain and
/// confidence head, then read all ids and confidence logits back in one
/// synchronous copy. The per-request path slices the head logits, hidden
/// and mixing rows into new buffers (device copies) and waits on two
/// read-backs per request, so the GPU idles while the host issues the next
/// request. Same kernels, same inputs and the same per-request host checks:
/// proposals and confidence curves are identical.
///
/// Runtime-switchable (`/admin/flags`, `runtime_flags::DRAFT_BATCH_SELECT`):
/// read once per draft call, where the select starts (the one call site in
/// `learned_proposals`), so a round runs one path whole; both paths give the
/// same bits, so a flip between rounds changes no output.
pub(crate) fn batch_select() -> bool {
    crate::runtime_flags::DRAFT_BATCH_SELECT.flag().unwrap_or_else(batch_select_boot)
}

/// `WW_TREE_PROBE=1` (boot-only diagnostic): the Markov probe replaces the draft selection; read once
/// (it was read on every draft call: code-review-ops-2026-12-13 M14).
fn tree_probe() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_TREE_PROBE").as_deref() == Ok("1"))
}

/// The boot reader: `WW_DRAFT_BATCH_SELECT`, only "1" enables.
pub(crate) fn batch_select_boot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::runtime_flags::one(crate::env::var("WW_DRAFT_BATCH_SELECT").ok().as_deref()))
}

/// Row offset of each request in the grouped draft block, and the total.
fn selection_offsets(widths: impl IntoIterator<Item = usize>) -> (Vec<usize>, usize) {
    let mut offsets = Vec::new();
    let mut total = 0;
    for width in widths {
        offsets.push(total);
        total += width;
    }
    (offsets, total)
}

/// Per-request results from the combined read-back: ids in `host[..total]`,
/// confidence logits (with a gate) in `host[total..2 * total]`. Requests are
/// checked in order, ids before confidence, as the per-request path does.
fn split_selection(
    host: &[f32],
    widths: &[usize],
    gate: Option<&confidence::Gate>,
) -> Result<Vec<(Vec<u32>, Option<Vec<f32>>)>> {
    let (offsets, total) = selection_offsets(widths.iter().copied());
    ensure!(
        host.len() == if gate.is_some() { 2 * total } else { total },
        "invalid DSpark selection read-back"
    );
    widths
        .iter()
        .zip(offsets)
        .map(|(&width, offset)| {
            let ids = &host[offset..offset + width];
            match gate {
                Some(gate) => gate.finish_host(ids, &host[total + offset..total + offset + width]),
                None => Ok((confidence::ids_from_host(ids)?, None)),
            }
        })
        .collect()
}

fn select_batched(
    rt: &mut Runtime,
    requests: &mut [DraftInput<'_>],
    gate: Option<&confidence::Gate>,
    logits: &Dev,
    h: &Dev,
    mix: &Dev,
    rows: usize,
) -> Result<Vec<Vec<u32>>> {
    let widths: Vec<usize> = requests.iter().map(|r| r.width).collect();
    let (offsets, total) = selection_offsets(widths.iter().copied());
    let hc = h.len() / rows.max(1);
    let mc = mix.len() / rows.max(1);
    ensure!(
        total == rows
            && logits.len() == rows * VOCAB
            && logits.device() == rt.device
            && (gate.is_none()
                || (h.len() == rows * 4 * crate::model::DIM && mix.len() == rows * 24)),
        "invalid DSpark selection input"
    );
    // Each Markov position fully rewrites the scratch before reading it, and
    // the launches are ordered on one stream, so one scratch serves all.
    let mut tmp = rt.buffer(Runtime::MARKOV_SCRATCH)?;
    let mut out = rt.buffer(if gate.is_some() { 2 * total } else { total })?;
    for (r, &offset) in requests.iter().zip(&offsets) {
        let ids = unsafe { out.as_mut_ptr().add(offset) };
        // In bounds: offset + width <= rows for the logits and `out`.
        unsafe {
            rt.markov_into(
                logits.as_ptr().add(offset * VOCAB),
                tmp.as_mut_ptr(),
                ids,
                r.seed,
                r.width,
            )?
        };
        if gate.is_some() {
            let scores = unsafe { out.as_mut_ptr().add(total + offset) };
            confidence::launch(
                rt,
                unsafe { h.as_ptr().add(offset * hc) },
                unsafe { mix.as_ptr().add(offset * mc) },
                ids,
                r.seed,
                scores,
                r.width,
            )?;
        }
    }
    let host = rt.to_host(&out)?;
    drop((tmp, out));
    let selected = split_selection(&host, &widths, gate)?;
    Ok(requests
        .iter_mut()
        .zip(selected)
        .map(|(r, (proposal, trace))| {
            if gate.is_some() {
                r.state.trace = trace;
            }
            proposal
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-request path's host steps, copied from `Runtime::token_ids`
    /// and `Gate::evaluate` + `confidence::select` before the batched
    /// selection existed: ids first, then the confidence gate.
    fn legacy(
        ids: &[f32],
        scores: Option<&[f32]>,
        threshold: f32,
        adaptive: bool,
        trace: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        let mut proposed = ids
            .iter()
            .map(|&x| {
                ensure!(
                    (0.0..129280.0).contains(&x),
                    "invalid or nonfinite logits during token selection"
                );
                Ok(x as u32)
            })
            .collect::<Result<Vec<u32>>>()?;
        let Some(logits) = scores else {
            return Ok((proposed, None));
        };
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "nonfinite DSpark confidence logit"
        );
        let scores: Vec<f32> = logits.iter().map(|v| 1. / (1. + (-v).exp())).collect();
        let keep = scores
            .iter()
            .position(|&v| v < threshold)
            .unwrap_or(scores.len());
        if !adaptive {
            proposed.truncate(keep);
        }
        Ok((proposed, trace.then_some(scores)))
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn id(&mut self) -> f32 {
            (self.next() % 129280) as f32
        }
        fn logit(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 1000. - 10.
        }
    }

    type Selected = Result<Vec<(Vec<u32>, Option<Vec<f32>>)>>;

    fn same(a: &Selected, b: &Selected) -> bool {
        match (a, b) {
            (Ok(a), Ok(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b).all(|((ia, ta), (ib, tb))| {
                        ia == ib
                            && match (ta, tb) {
                                (None, None) => true,
                                (Some(x), Some(y)) => {
                                    x.len() == y.len()
                                        && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits())
                                }
                                _ => false,
                            }
                    })
            }
            (Err(a), Err(b)) => a.to_string() == b.to_string(),
            _ => false,
        }
    }

    /// Batched layout: every request's ids, then every request's logits.
    fn run_both(
        widths: &[usize],
        ids: &[Vec<f32>],
        logits: &[Vec<f32>],
        gate: Option<(f32, bool, bool)>,
    ) -> (Selected, Selected) {
        let mut host: Vec<f32> = ids.concat();
        if gate.is_some() {
            host.extend(logits.concat());
        }
        let g = gate.map(|(t, a, tr)| confidence::Gate::for_test(t, a, tr));
        let batched = split_selection(&host, widths, g.as_ref());
        let reference = ids
            .iter()
            .zip(logits)
            .map(|(i, l)| match gate {
                Some((t, a, tr)) => legacy(i, Some(l), t, a, tr),
                None => legacy(i, None, 0., false, false),
            })
            .collect();
        (batched, reference)
    }

    #[test]
    fn batched_selection_matches_per_request_selection() {
        let mut rng = Lcg(0x5eed);
        let shapes: [&[usize]; 6] = [
            &[7, 7, 7, 7, 7, 7],
            &[7],
            &[1],
            &[3, 16, 2],
            &[7, 1, 7, 5, 7],
            &[16; 6],
        ];
        let gates = [
            None,
            Some((0., false, false)),
            Some((0.4, false, false)),
            Some((0.5, false, true)),
            Some((0.9, false, false)),
            Some((1.0, false, true)),
            Some((0., true, true)),
            Some((0.5, true, true)),
        ];
        let mut cases = 0;
        for round in 0..200 {
            for widths in shapes {
                for gate in gates {
                    let ids: Vec<Vec<f32>> =
                        widths.iter().map(|&w| (0..w).map(|_| rng.id()).collect()).collect();
                    let mut logits: Vec<Vec<f32>> =
                        widths.iter().map(|&w| (0..w).map(|_| rng.logit()).collect()).collect();
                    if round % 50 == 7 {
                        logits[widths.len() - 1][0] = f32::NAN;
                    }
                    let (a, b) = run_both(widths, &ids, &logits, gate);
                    assert!(same(&a, &b), "widths {widths:?} gate {gate:?} round {round}");
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 200 * 6 * 8);
    }

    #[test]
    fn batched_selection_fails_on_the_same_invalid_values() {
        let widths = [3, 4, 2];
        let ids = vec![vec![5., 6., 7.], vec![1., 2., 3., 4.], vec![9., 10.]];
        let logits = vec![vec![1.; 3], vec![1.; 4], vec![1.; 2]];
        for bad in [129280., -1., f32::NAN, f32::INFINITY] {
            for request in 0..3 {
                let mut ids = ids.clone();
                ids[request][0] = bad;
                for gate in [None, Some((0.4, false, true))] {
                    let (a, b) = run_both(&widths, &ids, &logits, gate);
                    assert!(a.is_err() && same(&a, &b), "bad id {bad} in {request}");
                }
            }
        }
        // An invalid id is reported before a nonfinite logit of the same request.
        let mut bad_ids = ids.clone();
        bad_ids[1][2] = -3.;
        let mut bad_logits = logits.clone();
        bad_logits[1][0] = f32::NAN;
        let (a, b) = run_both(&widths, &bad_ids, &bad_logits, Some((0.4, false, false)));
        assert!(a.is_err() && same(&a, &b));
        let (a, b) = run_both(&widths, &ids, &bad_logits, Some((0.4, false, false)));
        assert!(a.is_err() && same(&a, &b));
    }

    /// Run once plain and once with `WW_BUFFER_FILL=nan`, so a result that
    /// reads stale pool contents (e.g. the shared Markov scratch) fails.
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn cuda_batched_selection_matches_per_request_kernels() -> Result<()> {
        use std::path::PathBuf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let mut rng = Lcg(17);
        // Six mixed widths, the maximum width 16, and single requests (the
        // `propose_many` single-request path returns these directly).
        let shapes: [&[usize]; 4] = [&[7, 3, 7, 1, 7, 5], &[16, 7, 16, 1], &[16], &[7]];
        for widths in shapes {
            let rows: usize = widths.iter().sum();
            let logits: Vec<f32> = (0..rows * VOCAB).map(|_| rng.logit()).collect();
            let h: Vec<f32> = (0..rows * 4 * crate::model::DIM).map(|_| rng.logit() / 10.).collect();
            let mix: Vec<f32> = (0..rows * 24).map(|_| rng.logit() / 10.).collect();
            let (logits, h, mix) = (rt.to_device(&logits)?, rt.to_device(&h)?, rt.to_device(&mix)?);
            let seeds: Vec<u32> = widths.iter().map(|_| rng.id() as u32).collect();
            for gate in [None, Some(confidence::Gate::for_test(0.4, false, true))] {
                let mut states: Vec<DraftState> = widths.iter().map(|_| DraftState::new()).collect();
                let mut inputs: Vec<DraftInput<'_>> = states
                    .iter_mut()
                    .zip(widths.iter().zip(&seeds))
                    .map(|(state, (&width, &seed))| DraftInput { state, home: None, pos: 0, seed, width, tree_ready: false, sampling: None })
                    .collect();
                let batched =
                    select_batched(&mut rt, &mut inputs, gate.as_ref(), &logits, &h, &mix, rows)?;
                let traces: Vec<_> = inputs.iter_mut().map(|r| r.state.trace.take()).collect();
                let mut offset = 0;
                for (i, r) in inputs.iter_mut().enumerate() {
                    let part = rt.slice(&logits, offset * VOCAB, r.width * VOCAB)?;
                    let ids = rt.markov(&part, r.seed, r.width)?;
                    let dim4 = 4 * crate::model::DIM;
                    let hidden = rt.slice(&h, offset * dim4, r.width * dim4)?;
                    let mixture = rt.slice(&mix, offset * 24, r.width * 24)?;
                    let expected =
                        finish_proposal(&mut rt, r, gate.as_ref(), &hidden, &mixture, &ids)?;
                    assert_eq!(batched[i], expected, "widths {widths:?} request {i}");
                    let trace = r.state.trace.take();
                    let bits = |t: &Option<Vec<f32>>| {
                        t.as_ref().map(|t| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                    };
                    assert_eq!(bits(&traces[i]), bits(&trace), "widths {widths:?} curve {i}");
                    offset += r.width;
                }
            }
        }
        Ok(())
    }

    /// `WW_DRAFT_EXPERT_GROUP=1` end to end on the checkpoint's drafter:
    /// the same requests (random committed features observed at position 0,
    /// fixed seeds, widths 9 / 7,9,3,9,1,9 / 16,16,16,7) through
    /// `forward_logits` and `propose_many` with the flag forced off and on.
    /// The vocabulary logits (every word) and the proposals must be
    /// identical. Run (GPU agent):
    /// WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 WW_DRAFTER=released \
    ///   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_draft_expert_group_matches -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn cuda_draft_expert_group_matches() -> Result<()> {
        use std::path::PathBuf;
        unsafe extern "C" {
            fn ds_draft_expert_group_force(v: i32);
        }
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let mut rng = Lcg(23);
        let committed = 24;
        let feature_cols = 3 * crate::model::DIM;
        let shapes: [&[usize]; 3] = [&[9], &[7, 9, 3, 9, 1, 9], &[16, 16, 16, 7]];
        let result = (|| -> Result<()> {
            for widths in shapes {
                let features: Vec<Vec<f32>> = widths
                    .iter()
                    .map(|_| (0..committed * feature_cols).map(|_| rng.logit() / 10.).collect())
                    .collect();
                let seeds: Vec<u32> = widths.iter().map(|_| rng.id() as u32).collect();
                let mut runs = Vec::new();
                for force in [0, 1] {
                    unsafe { ds_draft_expert_group_force(force) };
                    let mut states: Vec<DraftState> = widths.iter().map(|_| DraftState::new()).collect();
                    for (state, f) in states.iter_mut().zip(&features) {
                        let dev = rt.to_device(f)?;
                        state.observe(&mut rt, &dev, 0, committed)?;
                    }
                    let mut inputs: Vec<DraftInput<'_>> = states
                        .iter_mut()
                        .zip(widths.iter().zip(&seeds))
                        .map(|(state, (&width, &seed))| DraftInput { state, home: None, pos: committed, seed, width, tree_ready: false, sampling: None })
                        .collect();
                    let mut noise = Vec::new();
                    for r in inputs.iter() {
                        noise.push(r.seed);
                        noise.resize(noise.len() + r.width - 1, 128799);
                    }
                    let (logits, _, _) = forward_logits(&mut rt, &mut inputs, &noise)?;
                    let bits: Vec<u32> = rt.to_host(&logits)?.iter().map(|v| v.to_bits()).collect();
                    let proposals = propose_many(&mut rt, &mut inputs, widths.len(), None)?;
                    runs.push((bits, proposals));
                }
                let same_logits = runs[0].0 == runs[1].0;
                eprintln!(
                    "draft expert group: widths {widths:?}: logits {} proposals {}",
                    if same_logits { "bit-identical" } else { "DIFFERENT" },
                    if runs[0].1 == runs[1].1 { "identical" } else { "DIFFERENT" }
                );
                ensure!(same_logits, "widths {widths:?}: drafter logits differ with WW_DRAFT_EXPERT_GROUP");
                ensure!(runs[0].1 == runs[1].1, "widths {widths:?}: proposals differ with WW_DRAFT_EXPERT_GROUP");
            }
            Ok(())
        })();
        unsafe { ds_draft_expert_group_force(-1) };
        result
    }

    /// `WW_SPEC_PROBE`: the probe's first-position row ranks the chain's
    /// first token first (same arithmetic as the Markov selection), so
    /// `top1_hit` means "the drafter's first draft was right". Run (GPU agent):
    /// WW_TEST_PACK=/mnt/models/dsv41-flash-1214-exl3 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 \
    ///   cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    ///   cuda_markov_row_top1_is_the_chain_head -- --ignored --nocapture
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn cuda_markov_row_top1_is_the_chain_head() -> Result<()> {
        use std::path::PathBuf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let mut rng = Lcg(29);
        for width in [1, 7, 16] {
            for _ in 0..8 {
                let logits: Vec<f32> = (0..width * VOCAB).map(|_| rng.logit()).collect();
                let logits = rt.to_device(&logits)?;
                let seed = rng.id() as u32;
                let ids = rt.markov(&logits, seed, width)?;
                let chain = rt.token_ids(&ids)?;
                let row = rt.markov_row(&logits, seed)?;
                let c = crate::model::spec_probe::Candidates::from_row(row, f32::NAN, 0)
                    .context("no finite entry")?;
                ensure!(c.top[0].0 == chain[0], "width {width}: row top-1 {} vs chain {}", c.top[0].0, chain[0]);
            }
        }
        Ok(())
    }

    /// `WW_TREE_LOWCONF` candidates: width 2 (`markov_branches`) gives the
    /// chain itself as branch 0 and the probe's runner-up as branch 1's first
    /// token; the wider path's top-k (`markov_row`) starts with the same two;
    /// a branch's depth-2 child (`markov_children`) is what the Markov chain
    /// drafts after its first token (branch 0's child = the chain's second).
    /// Run (GPU agent): env -u SHELLOPTS bash tools/test_gpu.sh cuda_tree_lowconf_candidates
    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to two inference GPUs"]
    fn cuda_tree_lowconf_candidates_follow_the_markov_chain() -> Result<()> {
        use std::path::PathBuf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "select both inference GPUs"
        );
        let mut rt = Runtime::open(&PathBuf::from(crate::env::var("WW_TEST_PACK")?), [0, 1])?;
        rt.layer(39)?;
        let mut rng = Lcg(31);
        for width in [2, 7, 16] {
            for _ in 0..8 {
                let logits: Vec<f32> = (0..width * VOCAB).map(|_| rng.logit()).collect();
                let logits = rt.to_device(&logits)?;
                let seed = rng.id() as u32;
                let ids = rt.markov(&logits, seed, width)?;
                let chain = rt.token_ids(&ids)?;
                let (_, runner) = rt.markov_probe(&logits, seed, width)?;
                for depth in [1, 2] {
                    let [a, b] = rt.markov_branches(&logits, seed, depth)?.context("no runner-up")?;
                    ensure!(a == chain[..depth], "width {width} depth {depth}: branch 0 {a:?} vs chain {:?}", &chain[..depth]);
                    ensure!(b[0] == runner && b[0] != a[0], "width {width}: branch 1 starts {} vs runner-up {runner}", b[0]);
                    if depth == 2 {
                        let children = rt.markov_children(&logits, &[a[0], b[0]])?;
                        ensure!(children == [a[1], b[1]], "width {width}: children {children:?} vs {a:?} {b:?}");
                    }
                }
                let row = rt.markov_row(&logits, seed)?;
                let top = crate::model::spec_probe::Candidates::from_row(row, f32::NAN, 0).context("no finite entry")?;
                ensure!(top.top[0].0 == chain[0] && top.top[1].0 == runner, "width {width}: top-2 {:?}", &top.top[..2]);
            }
        }
        Ok(())
    }

    #[test]
    fn selection_layout_and_read_back_size() {
        assert_eq!(selection_offsets([7, 3, 16]), (vec![0, 7, 10], 26));
        assert_eq!(selection_offsets(std::iter::empty()), (vec![], 0));
        let gate = confidence::Gate::for_test(0.4, false, false);
        assert!(split_selection(&[1.; 5], &[3, 2], Some(&gate)).is_err());
        assert!(split_selection(&[1.; 10], &[3, 2], Some(&gate)).is_ok());
        assert!(split_selection(&[1.; 5], &[3, 2], None).is_ok());
    }
}
