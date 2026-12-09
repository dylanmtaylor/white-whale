//! `WW_SPEC_PROBE=1` (boot-only, measurement sessions only): what the
//! drafter's first-position ranking would have landed on the decode steps
//! the confidence gate empties, so the low-confidence tree plan
//! (docs/notes/tree-speculation-lowconf-2026-12-09.md) can be decided from
//! data. Read-only: the committed tokens are the same with the flag on or off.
//!
//! On a solo step (one verifying session) whose learned round the gate cut to
//! zero drafts, the drafter computes its first position's Markov-biased
//! logits once more (`Runtime::markov_row`: one kernel over the Markov head,
//! a 517 KB read-back, a host top-4 and log-sum-exp; ~0.1-0.3 ms per gated
//! step, counted in `probe_ms` and inside `gated_time_ms`). After
//! verification the target's token is known and the step is classified:
//!
//! - `gated`: learned round, gate kept 0 drafts, so the step committed exactly
//!   the target token. Records top-1 / runner-up / top-4 hits, the gate's
//!   first-position score (10 buckets) and the drafter's probability of the
//!   committed token.
//! - `drafted`: at least one draft (learned or lookup) was verified.
//! - `other`: no draft attempted (drafter not ready, width 0).
//!
//! Each class accumulates the step's decode wall time (draft through
//! verification and commit). Multi-session steps are not counted.
use std::sync::{Mutex, OnceLock};

/// Candidates kept per gated step.
pub(crate) const TOP: usize = 4;
/// Confidence histogram buckets over [0, 1].
pub(crate) const BUCKETS: usize = 10;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_SPEC_PROBE").as_deref() == Ok("1"))
}

/// The drafter's first-position distribution on one gated step.
#[derive(Clone, Debug)]
pub(crate) struct Candidates {
    /// Up to `TOP` (id, probability), best first; equal logits prefer the
    /// smaller id (the Markov selection's rule), so `top[0]` is the chain's
    /// first token.
    pub top: Vec<(u32, f32)>,
    /// The confidence gate's first-position score (sigmoid); NaN if unknown.
    pub score: f32,
    row: Vec<f32>,
    lse: f64,
    /// Host time the probe spent on this step (kernel, copy, scan).
    pub cost_ns: u64,
}

impl Candidates {
    /// From the first position's biased logits (`-inf` = excluded). `None`
    /// when no entry is finite. Non-finite entries (e.g. a NaN logit, which
    /// the device Markov selection maps to block id -1, `markov_parts`) are
    /// skipped here, so the probe ranks only the finite candidates; such a
    /// step reads as a miss for a committed token whose entry was skipped.
    pub(crate) fn from_row(row: Vec<f32>, score: f32, cost_ns: u64) -> Option<Self> {
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(TOP + 1);
        for (id, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            if best.len() == TOP && v <= best[TOP - 1].1 {
                continue;
            }
            // Strictly greater only: a later (larger) id with an equal value
            // ranks after the earlier one.
            let at = best.iter().position(|&(_, b)| v > b).unwrap_or(best.len());
            best.insert(at, (id as u32, v));
            best.truncate(TOP);
        }
        let max = best.first()?.1 as f64;
        let sum: f64 = row
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| (v as f64 - max).exp())
            .sum();
        let lse = max + sum.ln();
        let top = best
            .into_iter()
            .map(|(id, v)| (id, (v as f64 - lse).exp() as f32))
            .collect();
        Some(Self { top, score, row, lse, cost_ns })
    }

    /// The drafter's probability of `token` at the first position.
    pub(crate) fn prob(&self, token: u32) -> f64 {
        match self.row.get(token as usize) {
            Some(&v) if v.is_finite() => (v as f64 - self.lse).exp(),
            _ => 0.,
        }
    }

    /// Rank of `token` among the candidates (0 = top-1), if present.
    pub(crate) fn rank(&self, token: u32) -> Option<usize> {
        self.top.iter().position(|&(id, _)| id == token)
    }
}

/// Bucket of a confidence score: [0, 0.1) -> 0 ... [0.9, 1] -> 9; nonfinite -> 0.
pub(crate) fn bucket(score: f32) -> usize {
    if !score.is_finite() {
        return 0;
    }
    ((score * BUCKETS as f32).floor() as isize).clamp(0, BUCKETS as isize - 1) as usize
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Class {
    Gated,
    Drafted,
    Other,
}

/// One classified solo step, waiting for its wall time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Step {
    pub class: Class,
    pub proposed: usize,
    pub accepted: usize,
    /// Gated steps: rank of the committed token among the candidates.
    pub rank: Option<usize>,
    pub bucket: usize,
    pub committed_prob: f64,
    pub cost_ns: u64,
}

/// Classify a verified round. `learned`: the round's source was the learned
/// drafter; `target`: the token the target committed at the first position.
pub(crate) fn classify(
    learned: bool,
    proposed: usize,
    accepted: usize,
    target: u32,
    candidates: Option<&Candidates>,
) -> Step {
    let mut step = Step {
        class: Class::Other,
        proposed,
        accepted,
        rank: None,
        bucket: 0,
        committed_prob: 0.,
        cost_ns: 0,
    };
    if proposed > 0 {
        step.class = Class::Drafted;
    } else if let (true, Some(c)) = (learned, candidates) {
        step.class = Class::Gated;
        step.rank = c.rank(target);
        step.bucket = bucket(c.score);
        step.committed_prob = c.prob(target);
        step.cost_ns = c.cost_ns;
    }
    step
}

/// Cumulative probe counters (`/metrics` `spec_probe`, per request in the
/// `speculative` line and the `spec-probe` summary line).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Counts {
    pub steps_gated: u64,
    pub steps_drafted: u64,
    pub steps_other: u64,
    pub drafted_proposed: u64,
    pub drafted_accepted: u64,
    /// The drafter's top-1 was the committed token.
    pub gated_top1_hit: u64,
    /// The runner-up (rank 2 exactly) was the committed token.
    pub gated_top2_hit: u64,
    /// The committed token was among the top 4 (includes the two above).
    pub gated_top4_hit: u64,
    pub gated_time_ms: f64,
    pub drafted_time_ms: f64,
    pub other_time_ms: f64,
    /// The probe's own host time (inside `gated_time_ms`).
    pub probe_ms: f64,
    /// Gated steps by the gate's first-position score, 10 buckets of 0.1.
    pub confidence_hist: [u64; BUCKETS],
    /// Top-1 hits per score bucket.
    pub confidence_top1_hit: [u64; BUCKETS],
    /// Sum over gated steps of the drafter's probability of the committed token.
    pub committed_prob_sum: f64,
}

impl Counts {
    pub(crate) fn add(&mut self, step: &Step, ns: u64) {
        let ms = ns as f64 / 1e6;
        match step.class {
            Class::Gated => {
                self.steps_gated += 1;
                self.gated_time_ms += ms;
                self.probe_ms += step.cost_ns as f64 / 1e6;
                self.confidence_hist[step.bucket] += 1;
                self.committed_prob_sum += step.committed_prob;
                match step.rank {
                    Some(0) => {
                        self.gated_top1_hit += 1;
                        self.confidence_top1_hit[step.bucket] += 1;
                    }
                    Some(1) => self.gated_top2_hit += 1,
                    _ => {}
                }
                if step.rank.is_some() {
                    self.gated_top4_hit += 1;
                }
            }
            Class::Drafted => {
                self.steps_drafted += 1;
                self.drafted_time_ms += ms;
                self.drafted_proposed += step.proposed as u64;
                self.drafted_accepted += step.accepted as u64;
            }
            Class::Other => {
                self.steps_other += 1;
                self.other_time_ms += ms;
            }
        }
    }

    /// p = top-1 hits / gated steps.
    pub(crate) fn p(&self) -> Option<f64> {
        (self.steps_gated > 0).then(|| self.gated_top1_hit as f64 / self.steps_gated as f64)
    }

    /// q = runner-up hits / gated steps whose top-1 missed.
    pub(crate) fn q(&self) -> Option<f64> {
        let misses = self.steps_gated - self.gated_top1_hit;
        (misses > 0).then(|| self.gated_top2_hit as f64 / misses as f64)
    }

    pub(crate) fn steps(&self) -> u64 {
        self.steps_gated + self.steps_drafted + self.steps_other
    }

    /// Suffix of the per-request `speculative source=learned` line.
    pub(crate) fn suffix(&self) -> String {
        format!(
            " probe gated={} top1={} top2={} top4={}",
            self.steps_gated, self.gated_top1_hit, self.gated_top2_hit, self.gated_top4_hit
        )
    }

    /// The per-request `spec-probe` summary line.
    pub(crate) fn summary(&self) -> String {
        let f = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.3}"));
        let time = self.gated_time_ms + self.drafted_time_ms + self.other_time_ms;
        let steps = self.steps();
        format!(
            "spec-probe steps={steps} gated={} drafted={} other={} top1={} top2={} top4={} p={} q={} \
             gated_step_share={} gated_time_share={} gated_ms={:.1} drafted_ms={:.1} other_ms={:.1} \
             probe_ms={:.1} committed_prob_mean={} drafted_accepted={}/{} confidence_hist={:?}",
            self.steps_gated,
            self.steps_drafted,
            self.steps_other,
            self.gated_top1_hit,
            self.gated_top2_hit,
            self.gated_top4_hit,
            f(self.p()),
            f(self.q()),
            f((steps > 0).then(|| self.steps_gated as f64 / steps as f64)),
            f((time > 0.).then(|| self.gated_time_ms / time)),
            self.gated_time_ms,
            self.drafted_time_ms,
            self.other_time_ms,
            self.probe_ms,
            f((self.steps_gated > 0).then(|| self.committed_prob_sum / self.steps_gated as f64)),
            self.drafted_accepted,
            self.drafted_proposed,
            self.confidence_hist,
        )
    }
}

static TOTAL: Mutex<Option<Counts>> = Mutex::new(None);

/// Add one solo step to the process totals.
pub(crate) fn record(step: &Step, ns: u64) {
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.get_or_insert_with(Counts::default).add(step, ns);
}

/// Drop the boot warm-up's steps.
pub(crate) fn reset() {
    *TOTAL.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// `/metrics` `spec_probe`: present while the probe is on.
pub(crate) fn stats() -> Option<Counts> {
    enabled().then(|| {
        TOTAL
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(values: &[(usize, f32)]) -> Vec<f32> {
        let mut r = vec![f32::NEG_INFINITY; 32];
        for &(i, v) in values {
            r[i] = v;
        }
        r
    }

    #[test]
    fn top_k_orders_by_value_then_smaller_id() {
        let c = Candidates::from_row(
            row(&[(3, 1.0), (7, 2.0), (1, 2.0), (9, 0.5), (12, 1.5), (20, -1.0)]),
            0.2,
            0,
        )
        .unwrap();
        let ids: Vec<u32> = c.top.iter().map(|t| t.0).collect();
        assert_eq!(ids, vec![1, 7, 12, 3]);
        assert_eq!(c.rank(1), Some(0));
        assert_eq!(c.rank(7), Some(1));
        assert_eq!(c.rank(9), None);
        // Probabilities are a softmax over every finite entry.
        let total: f64 = [3usize, 7, 1, 9, 12, 20].iter().map(|&i| c.prob(i as u32)).sum();
        assert!((total - 1.).abs() < 1e-9, "{total}");
        assert_eq!(c.prob(0), 0.);
        assert!((c.top[0].1 as f64 - c.prob(1)).abs() < 1e-6);
        assert_eq!(c.top[0].1, c.top[1].1);
        assert!(Candidates::from_row(vec![f32::NEG_INFINITY; 4], 0.1, 0).is_none());
        // Fewer finite entries than TOP.
        let c = Candidates::from_row(row(&[(5, 0.)]), 0.1, 0).unwrap();
        assert_eq!(c.top, vec![(5, 1.0)]);
    }

    #[test]
    fn top_k_matches_a_full_sort() {
        let mut x = 0x9e3779b97f4a7c15u64;
        for _ in 0..200 {
            let r: Vec<f32> = (0..300)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((x >> 33) % 40) as f32 / 4.
                })
                .collect();
            let c = Candidates::from_row(r.clone(), 0.3, 0).unwrap();
            let mut sorted: Vec<(u32, f32)> = r.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
            let want: Vec<u32> = sorted[..TOP].iter().map(|t| t.0).collect();
            assert_eq!(c.top.iter().map(|t| t.0).collect::<Vec<_>>(), want);
        }
    }

    #[test]
    fn confidence_buckets() {
        assert_eq!(bucket(0.), 0);
        assert_eq!(bucket(0.0999), 0);
        assert_eq!(bucket(0.1), 1);
        assert_eq!(bucket(0.35), 3);
        assert_eq!(bucket(0.95), 9);
        assert_eq!(bucket(1.0), 9);
        assert_eq!(bucket(-0.2), 0);
        assert_eq!(bucket(f32::NAN), 0);
        assert_eq!(bucket(f32::INFINITY), 0);
    }

    #[test]
    fn classification_and_counter_arithmetic() {
        let c = Candidates::from_row(row(&[(4, 3.), (6, 2.), (8, 1.), (10, 0.), (12, -1.)]), 0.25, 2_000_000)
            .unwrap();
        // Drafted: any proposal, whatever the candidates.
        let d = classify(true, 3, 2, 4, Some(&c));
        assert_eq!((d.class, d.rank), (Class::Drafted, None));
        assert_eq!(classify(false, 2, 0, 4, None).class, Class::Drafted);
        // Gated needs a learned round with candidates; otherwise other.
        assert_eq!(classify(true, 0, 0, 4, None).class, Class::Other);
        assert_eq!(classify(false, 0, 0, 4, Some(&c)).class, Class::Other);
        let hit1 = classify(true, 0, 0, 4, Some(&c));
        let hit2 = classify(true, 0, 0, 6, Some(&c));
        let hit4 = classify(true, 0, 0, 10, Some(&c));
        let miss = classify(true, 0, 0, 12, Some(&c));
        assert_eq!((hit1.rank, hit2.rank, hit4.rank, miss.rank), (Some(0), Some(1), Some(3), None));
        assert_eq!(hit1.bucket, 2);

        let mut n = Counts::default();
        for (s, ms) in [(&hit1, 10), (&hit2, 11), (&hit4, 12), (&miss, 13), (&d, 20)] {
            n.add(s, ms * 1_000_000);
        }
        n.add(&classify(false, 0, 0, 1, None), 5_000_000);
        assert_eq!((n.steps_gated, n.steps_drafted, n.steps_other), (4, 1, 1));
        assert_eq!((n.gated_top1_hit, n.gated_top2_hit, n.gated_top4_hit), (1, 1, 3));
        assert_eq!((n.drafted_proposed, n.drafted_accepted), (3, 2));
        assert!((n.gated_time_ms - 46.).abs() < 1e-9);
        assert!((n.drafted_time_ms - 20.).abs() < 1e-9);
        assert!((n.other_time_ms - 5.).abs() < 1e-9);
        assert!((n.probe_ms - 8.).abs() < 1e-9);
        assert_eq!(n.confidence_hist, [0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(n.confidence_top1_hit[2], 1);
        let want = c.prob(4) + c.prob(6) + c.prob(10) + c.prob(12);
        assert!((n.committed_prob_sum - want).abs() < 1e-12);
        assert_eq!(n.p(), Some(0.25));
        assert_eq!(n.q(), Some(1. / 3.));
        assert_eq!(n.suffix(), " probe gated=4 top1=1 top2=1 top4=3");
        let line = n.summary();
        assert!(line.starts_with("spec-probe steps=6 gated=4 drafted=1 other=1 top1=1 top2=1 top4=3 p=0.250 q=0.333 "), "{line}");
        assert!(line.contains(" gated_step_share=0.667 gated_time_share=0.648 "), "{line}");

        let empty = Counts::default();
        assert_eq!((empty.p(), empty.q()), (None, None));
        assert!(empty.summary().contains(" p=- q=- "));
        // All top-1 hits: q has no denominator.
        let mut all = Counts::default();
        all.add(&hit1, 1);
        assert_eq!((all.p(), all.q()), (Some(1.), None));
    }

    #[test]
    fn totals_reset() {
        // The process totals (no other test records into them).
        let c = Candidates::from_row(row(&[(1, 1.)]), 0.5, 0).unwrap();
        let step = classify(true, 0, 0, 1, Some(&c));
        reset();
        record(&step, 1_000_000);
        record(&step, 1_000_000);
        let n = TOTAL.lock().unwrap().clone().unwrap();
        assert_eq!((n.steps_gated, n.gated_top1_hit, n.confidence_hist[5]), (2, 2, 2));
        reset();
        assert!(TOTAL.lock().unwrap().is_none());
        // Off (the test environment): /metrics omits the block.
        assert!(!enabled() || stats().is_some());
    }
}
