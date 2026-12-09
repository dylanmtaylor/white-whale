//! Two speculation levers for the thinking-heavy regime, where the confidence
//! gate empties most solo steps (design and bracket:
//! benchmarks/harness/plans/gate-levers-bracket.md). Both
//! are default-off and runtime-switchable (`POST /admin/flags`); neither
//! changes a greedy output: they only add verified rows (A) or drop drafts
//! (B), and greedy verification commits the target's argmax either way.
//!
//! - A, `WW_GATE_MIN_CHAIN=N` (N in 1..=2): on a solo step (one verifying
//!   session, one draft request) whose gate kept 0 drafts, still verify the
//!   first N tokens of the drafter's chain instead of committing only the
//!   target token. The hook is [`gated_action`], evaluated by the gate
//!   (`confidence::Gate::select`) on the kept length it computed.
//! - B, `WW_DRAFT_SKIP=1` (+ `WW_DRAFT_SKIP_AFTER=k`, default 4, and
//!   `WW_DRAFT_SKIP_PROBE_EVERY=m`, default 8): after k consecutive solo
//!   learned rounds that accepted nothing, the session's solo steps run
//!   without the learned drafter (a target-only step, as when no drafter is
//!   ready); every m-th such step runs the drafter again as a probe. A probe
//!   (or any learned round) that accepts a draft, or a lookup round that does,
//!   ends the skip. A skipped step still observes the verified rows
//!   (`DraftState::observe` in `finish_decode` runs for every source), so the
//!   drafter's attention ring stays exactly what it is without the lever.
//!
//! Per step at most one of {tree, min chain, nothing} applies to a gated
//! round, and a skipped step has no draft at all, so no step combines levers.
use serde::Serialize;
use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    Mutex, OnceLock,
};

/// Longest forced chain (`WW_GATE_MIN_CHAIN`).
pub(crate) const MAX_MIN_CHAIN: usize = 2;
pub(crate) const DEFAULT_SKIP_AFTER: u32 = 4;
pub(crate) const DEFAULT_PROBE_EVERY: u32 = 8;
/// Upper bound of `WW_DRAFT_SKIP_AFTER` / `WW_DRAFT_SKIP_PROBE_EVERY`.
pub(crate) const MAX_SKIP_COUNT: u32 = 64;

// ---- Parsers (shared by the boot readers and the runtime flag encoders) ----

/// `WW_GATE_MIN_CHAIN`: unset, `0`, `1` or `2`.
pub(crate) fn valid_min_chain(v: &str) -> bool {
    matches!(v, "0" | "1" | "2")
}
/// `WW_DRAFT_SKIP_AFTER` / `WW_DRAFT_SKIP_PROBE_EVERY`: decimal 1..=64.
pub(crate) fn valid_count(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 2
        && v.bytes().all(|b| b.is_ascii_digit())
        && v.parse::<u32>().is_ok_and(|n| (1..=MAX_SKIP_COUNT).contains(&n))
}
pub(crate) fn parse_min_chain(v: Option<&str>) -> Result<usize, String> {
    match v {
        None | Some("") => Ok(0),
        Some(s) if valid_min_chain(s) => Ok(s.parse().unwrap()),
        Some(s) => Err(format!("WW_GATE_MIN_CHAIN must be 0, 1 or 2, got {s:?}")),
    }
}
pub(crate) fn parse_count(name: &str, v: Option<&str>, default: u32) -> Result<u32, String> {
    match v {
        None | Some("") => Ok(default),
        Some(s) if valid_count(s) => Ok(s.parse().unwrap()),
        Some(s) => Err(format!("{name} must be an integer in 1..={MAX_SKIP_COUNT}, got {s:?}")),
    }
}
pub(crate) fn parse_switch(name: &str, v: Option<&str>) -> Result<bool, String> {
    match v {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(s) => Err(format!("{name} must be 0 or 1, got {s:?}")),
    }
}

fn env(name: &str) -> Option<String> {
    crate::env::var(name).ok()
}

/// Every lever value from the environment; an invalid value fails the boot
/// (`Model::open` calls this before serving).
pub(crate) fn validate_env() -> anyhow::Result<()> {
    parse_min_chain(env("WW_GATE_MIN_CHAIN").as_deref()).map_err(anyhow::Error::msg)?;
    parse_switch("WW_DRAFT_SKIP", env("WW_DRAFT_SKIP").as_deref()).map_err(anyhow::Error::msg)?;
    parse_count("WW_DRAFT_SKIP_AFTER", env("WW_DRAFT_SKIP_AFTER").as_deref(), DEFAULT_SKIP_AFTER)
        .map_err(anyhow::Error::msg)?;
    parse_count("WW_DRAFT_SKIP_PROBE_EVERY", env("WW_DRAFT_SKIP_PROBE_EVERY").as_deref(), DEFAULT_PROBE_EVERY)
        .map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, when either lever is on at boot.
pub(crate) fn boot_line() -> Option<String> {
    let n = min_chain();
    let skip = skip_config();
    (n > 0 || skip.is_some()).then(|| {
        let skip = match skip {
            Some(c) => format!("on (after {} empty solo rounds, probe every {} skipped steps)", c.after, c.probe_every),
            None => "off".into(),
        };
        format!("gate levers: min chain {n} on gated solo steps; drafter skip {skip}")
    })
}

// ---- Readers: runtime override, else the boot environment ----------------

/// `WW_GATE_MIN_CHAIN` in effect (0 = off).
pub(crate) fn min_chain() -> usize {
    if let Some(v) = crate::runtime_flags::GATE_MIN_CHAIN.get() {
        return v as usize;
    }
    static BOOT: OnceLock<usize> = OnceLock::new();
    *BOOT.get_or_init(|| parse_min_chain(env("WW_GATE_MIN_CHAIN").as_deref()).unwrap_or(0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SkipConfig {
    /// Consecutive empty solo learned rounds before skipping.
    pub after: u32,
    /// Every this many skip-eligible steps, run the drafter (probe).
    pub probe_every: u32,
}

/// `WW_DRAFT_SKIP` and its parameters in effect (`None` = off).
pub(crate) fn skip_config() -> Option<SkipConfig> {
    use crate::runtime_flags::{DRAFT_SKIP, DRAFT_SKIP_AFTER, DRAFT_SKIP_PROBE_EVERY};
    static BOOT: OnceLock<(bool, u32, u32)> = OnceLock::new();
    let boot = BOOT.get_or_init(|| {
        (
            parse_switch("WW_DRAFT_SKIP", env("WW_DRAFT_SKIP").as_deref()).unwrap_or(false),
            parse_count("WW_DRAFT_SKIP_AFTER", env("WW_DRAFT_SKIP_AFTER").as_deref(), DEFAULT_SKIP_AFTER)
                .unwrap_or(DEFAULT_SKIP_AFTER),
            parse_count("WW_DRAFT_SKIP_PROBE_EVERY", env("WW_DRAFT_SKIP_PROBE_EVERY").as_deref(), DEFAULT_PROBE_EVERY)
                .unwrap_or(DEFAULT_PROBE_EVERY),
        )
    });
    let on = DRAFT_SKIP.flag().unwrap_or(boot.0);
    on.then(|| SkipConfig {
        after: DRAFT_SKIP_AFTER.get().map_or(boot.1, |v| v as u32),
        probe_every: DRAFT_SKIP_PROBE_EVERY.get().map_or(boot.2, |v| v as u32),
    })
}

// ---- Lever A: the gated-round hook ---------------------------------------

/// What a round the confidence gate scored becomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GatedAction {
    /// The gate's own kept length (unchanged; every non-empty or multi round).
    Keep(usize),
    /// `WW_GATE_MIN_CHAIN`: verify the chain's first n tokens.
    MinChain(usize),
    /// Reserved for the low-confidence tree (perf/tree-lowconf): the tree
    /// path owns the round; the min chain does not apply.
    Tree,
}

/// The single decision point for a gated-empty solo round. `keep` = the
/// gate's kept length, `width` = drafted positions, `solo` = one verifying
/// session and one draft request, `tree_fires` = the tree lever's own
/// predicate for this round, `min_chain` = `WW_GATE_MIN_CHAIN`.
///
/// Tree hook: the gate passes the low-confidence tree's predicate for this
/// round (`confidence::Gate::tree_fires`: eligible at this position and on
/// this path, session ready, first score below its bound); the tree wins, so
/// the min chain and the tree never both fire on one round, and a round the
/// tree cannot take (an even position, a score above the bound) keeps the
/// min chain.
pub(crate) fn gated_action(keep: usize, width: usize, solo: bool, tree_fires: bool, min_chain: usize) -> GatedAction {
    if keep > 0 || !solo || width == 0 {
        GatedAction::Keep(keep)
    } else if tree_fires {
        GatedAction::Tree
    } else if min_chain > 0 {
        GatedAction::MinChain(min_chain.min(width))
    } else {
        GatedAction::Keep(0)
    }
}


/// Forced length of the current step's solo learned round (0 = none). Set by
/// the gate, taken by `finish_decode`, cleared before each step's drafting:
/// a min chain only fires on a step with exactly one draft request, all on
/// the inference thread, so one cell serves.
static FORCED: AtomicUsize = AtomicUsize::new(0);
pub(crate) fn mark_forced(n: usize) {
    FORCED.store(n, Relaxed);
}
pub(crate) fn take_forced() -> usize {
    FORCED.swap(0, Relaxed)
}
/// The current step's forced length without taking it (the tree's drafter
/// hook: a forced round was gate-emptied).
pub(crate) fn forced() -> usize {
    FORCED.load(Relaxed)
}

// ---- Lever B: the per-session skip state ---------------------------------

/// What the step does with the learned drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Decision {
    /// Draft as without the lever.
    #[default]
    Draft,
    /// No learned drafter this step (target-only).
    Skip,
    /// Skipping, but this step runs the drafter to detect recovery.
    Probe,
}

/// A verified round, as the skip state sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    /// A learned round (`solo`: one verifying session).
    Learned { accepted: usize, solo: bool },
    /// A prompt-lookup round.
    Lookup { accepted: usize },
    /// No draft verified (target-only, a skipped step).
    Target,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SkipState {
    /// Consecutive solo learned rounds that accepted nothing (gate-emptied
    /// or all drafts rejected). Lookup misses, target-only and multi-session
    /// rounds neither count nor reset it; an accepted round resets it.
    empty_run: u32,
    skipping: bool,
    /// Skip-eligible steps since the last probe.
    since_probe: u32,
}

impl SkipState {
    pub(crate) fn skipping(&self) -> bool {
        self.skipping
    }

    /// For a step whose session would draft with the learned drafter (no
    /// lookup proposal, drafter ready). Multi-session steps always draft.
    pub(crate) fn decide(&mut self, config: Option<SkipConfig>, solo: bool) -> Decision {
        let Some(config) = config else {
            // Off (or switched off): forget the run, draft as usual.
            *self = Self::default();
            return Decision::Draft;
        };
        if !solo || !self.skipping {
            return Decision::Draft;
        }
        self.since_probe += 1;
        if self.since_probe >= config.probe_every {
            self.since_probe = 0;
            Decision::Probe
        } else {
            Decision::Skip
        }
    }

    /// After verification. Returns true when this round ended a skip.
    pub(crate) fn observe(&mut self, config: Option<SkipConfig>, outcome: Outcome) -> bool {
        let Some(config) = config else {
            *self = Self::default();
            return false;
        };
        let recover = |s: &mut Self| {
            let was = s.skipping;
            *s = Self::default();
            was
        };
        match outcome {
            Outcome::Learned { accepted, .. } | Outcome::Lookup { accepted } if accepted > 0 => recover(self),
            Outcome::Learned { solo: true, .. } => {
                if !self.skipping {
                    self.empty_run += 1;
                    if self.empty_run >= config.after {
                        self.skipping = true;
                        self.since_probe = 0;
                    }
                }
                false
            }
            _ => false,
        }
    }
}

// ---- Counters -------------------------------------------------------------

/// `/metrics` `gate_min_chain`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct MinChainCounts {
    /// Gated solo rounds verified with a forced chain.
    pub steps: u64,
    /// Forced drafts verified.
    pub verified: u64,
    /// Forced drafts accepted.
    pub accepted: u64,
}

/// `/metrics` `draft_skip`.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub(crate) struct SkipCounts {
    pub steps_skipped: u64,
    pub probe_steps: u64,
    pub recoveries: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Counts {
    pub min_chain: MinChainCounts,
    pub skip: SkipCounts,
}

impl Counts {
    pub(crate) fn min_chain(&mut self, verified: usize, accepted: usize) {
        self.min_chain.steps += 1;
        self.min_chain.verified += verified as u64;
        self.min_chain.accepted += accepted as u64;
    }
    pub(crate) fn decision(&mut self, d: Decision) {
        match d {
            Decision::Skip => self.skip.steps_skipped += 1,
            Decision::Probe => self.skip.probe_steps += 1,
            Decision::Draft => {}
        }
    }
    pub(crate) fn recovery(&mut self) {
        self.skip.recoveries += 1;
    }
    /// Suffix of the per-request `speculative source=learned` line: empty
    /// while both levers never acted, so the line is unchanged without them.
    pub(crate) fn suffix(&self) -> String {
        let mut s = String::new();
        let m = &self.min_chain;
        if *m != MinChainCounts::default() {
            s.push_str(&format!(
                " min_chain_steps={} min_chain_verified={} min_chain_accepted={}",
                m.steps, m.verified, m.accepted
            ));
        }
        let k = &self.skip;
        if *k != SkipCounts::default() {
            s.push_str(&format!(
                " draft_skip_skipped={} draft_skip_probes={} draft_skip_recoveries={}",
                k.steps_skipped, k.probe_steps, k.recoveries
            ));
        }
        s
    }
}

/// A session's lever state (inside `DraftStats`, so it lives and dies with
/// the request's per-request counters).
#[derive(Debug, Default)]
pub(crate) struct SessionLevers {
    pub skip: SkipState,
    /// This step's skip decision and whether it was a solo step (set by
    /// `step_batch`, read by `finish_decode`).
    pub decision: Decision,
    pub solo: bool,
    pub counts: Counts,
}

static TOTAL: Mutex<Option<Counts>> = Mutex::new(None);

fn total(f: impl FnOnce(&mut Counts)) {
    let mut t = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    f(t.get_or_insert_with(Counts::default));
}

impl SessionLevers {
    pub(crate) fn decided(&mut self, d: Decision, solo: bool) {
        self.decision = d;
        self.solo = solo;
        if d != Decision::Draft {
            self.counts.decision(d);
            total(|t| t.decision(d));
        }
    }
    /// After verification: `forced` = the min-chain length of a learned round.
    pub(crate) fn verified(&mut self, outcome: Outcome, forced: usize, proposed: usize) {
        self.verified_with(skip_config(), outcome, forced, proposed)
    }
    /// `verified` under an explicit skip configuration (tests).
    pub(crate) fn verified_with(&mut self, config: Option<SkipConfig>, outcome: Outcome, forced: usize, proposed: usize) {
        if forced > 0 {
            if let Outcome::Learned { accepted, .. } = outcome {
                self.counts.min_chain(proposed, accepted);
                total(|t| t.min_chain(proposed, accepted));
            }
        }
        if self.skip.observe(config, outcome) {
            self.counts.recovery();
            total(Counts::recovery);
        }
        self.decision = Decision::Draft;
    }
}

/// Drop the boot warm-up's counts.
pub(crate) fn reset() {
    *TOTAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `/metrics`: each block is present while its lever is on or has counted.
pub(crate) fn stats() -> (Option<MinChainCounts>, Option<SkipCounts>) {
    let t = TOTAL.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
    let m = (min_chain() > 0 || t.min_chain != MinChainCounts::default()).then_some(t.min_chain);
    let s = (skip_config().is_some() || t.skip != SkipCounts::default()).then_some(t.skip);
    (m, s)
}

/// Trace suffix of a round (`WW_CONFIDENCE_TRACE`): ` min_chain=N` on a
/// forced round, ` draft_skip=skip|probe` on a skip-decided step.
pub(crate) fn trace_suffix(forced: usize, decision: Decision) -> String {
    let mut s = String::new();
    if forced > 0 {
        s.push_str(&format!(" min_chain={forced}"));
    }
    match decision {
        Decision::Skip => s.push_str(" draft_skip=skip"),
        Decision::Probe => s.push_str(" draft_skip=probe"),
        Decision::Draft => {}
    }
    s
}

/// Trace field ` probe_rank=R` (`WW_CONFIDENCE_TRACE=1` + `WW_SPEC_PROBE=1`):
/// on a gated solo round, the committed token's rank among the drafter's
/// first-position top-4 (0 = the chain head, -1 = not among them). Lets
/// `gate_lever_replay.py` price the min chain's first draft on a trace taken
/// with the production gate (whose gated rounds show no draft).
pub(crate) fn probe_rank(step: &super::spec_probe::Step) -> Option<i64> {
    (step.class == super::spec_probe::Class::Gated).then(|| step.rank.map_or(-1, |r| r as i64))
}

#[cfg(test)]
#[path = "gate_levers_tests.rs"]
mod tests;
