//! `WW_SPEC_SAMPLING` (CPU): the rule's distribution and acceptance on the
//! reference arithmetic, the host scan, greedy identity, seeds, runtime switch.
use super::reference::{fallback_row, philox, probabilities, sample, sample_draft, sample_draft_adaptive, verify_row};
use super::*;
use rand::{rngs::StdRng, RngCore, SeedableRng};

const TRIALS: usize = 200_000;

/// Pearson chi-square of `counts` against probabilities `p`.
fn chi_square(counts: &[u64], p: &[f64]) -> f64 {
    let n: u64 = counts.iter().sum();
    counts
        .iter()
        .zip(p)
        .filter(|(_, &e)| e > 0.)
        .map(|(&c, &e)| {
            let expected = e * n as f64;
            (c as f64 - expected).powi(2) / expected
        })
        .sum()
}
fn tv(counts: &[u64], p: &[f64]) -> f64 {
    let n: u64 = counts.iter().sum();
    counts.iter().zip(p).map(|(&c, &e)| (c as f64 / n as f64 - e).abs()).sum::<f64>() / 2.
}
/// chi-square upper critical values at alpha = 1e-4 (df 7, 24).
const CRIT_DF7: f64 = 29.88;
const CRIT_DF24: f64 = 66.62;

// Target and drafter over 8 tokens: q over-weights tokens 0/1, misses 5-7.
const P: [f32; 8] = [1.2, 0.3, 0.9, -0.4, 0.1, 0.8, -1.0, 0.5];
const Q: [f32; 8] = [2.0, 1.4, 0.2, -0.1, -1.5, -2.0, -3.0, 0.0];

fn seeds(i: usize) -> (u64, u64) {
    let mut r = StdRng::seed_from_u64(i as u64 ^ 0x5eed);
    (r.next_u64(), r.next_u64())
}

struct Run {
    counts: Vec<u64>,
    accepted: u64,
}
/// One draft position per trial: x ~ q (the drafter's kernel arithmetic),
/// then the verification row (`exact`) or the lossy variant.
fn run(tp: f32, tq: f32, exact: bool) -> Run {
    let mut counts = vec![0u64; P.len()];
    let mut accepted = 0;
    for i in 0..TRIALS {
        let (draw, verify) = seeds(i);
        let x = sample_draft(&Q, tq, draw, 0).unwrap();
        let (ok, residual) = if exact {
            verify_row(&P, tp, Some((&Q, tq, x)), verify, 0).unwrap()
        } else {
            fallback_row(&P, tp, &Q, tq, x, verify, 0)
        };
        accepted += u64::from(ok);
        counts[if ok { x } else { residual } as usize] += 1;
    }
    Run { counts, accepted }
}
fn target(tp: f32) -> Vec<f64> {
    probabilities(&P, tp).into_iter().map(f64::from).collect()
}

#[test]
fn philox_matches_the_random123_known_answers() {
    assert_eq!(philox([0; 4], 0), [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]);
    assert_eq!(
        philox([0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344], 0x299f_31d0_a409_3822),
        [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1]
    );
}

#[test]
fn draft_draws_follow_q() {
    // The Gumbel-max draw of the drafter kernel is a draw from softmax(q / tq).
    for tq in [1.0f32, 0.6] {
        let mut counts = vec![0u64; Q.len()];
        for i in 0..TRIALS {
            counts[sample(&Q, tq, seeds(i).0, 3).unwrap() as usize] += 1;
        }
        let q: Vec<f64> = probabilities(&Q, tq).into_iter().map(f64::from).collect();
        let chi = chi_square(&counts, &q);
        eprintln!("draft draws tq={tq}: chi2={chi:.2} (df 7, critical {CRIT_DF7})");
        assert!(chi < CRIT_DF7, "draft draws deviate from q: chi2 {chi}");
    }
}

#[test]
fn exact_rule_commits_tokens_distributed_as_p() {
    for (tp, tq) in [(1.0f32, 1.0f32), (0.7, 0.7), (1.0, 0.5), (1.3, 1.0)] {
        let r = run(tp, tq, true);
        let p = target(tp);
        let chi = chi_square(&r.counts, &p);
        eprintln!(
            "exact rule tp={tp} tq={tq}: chi2={chi:.2} tv={:.5} acceptance={:.4} (df 7, critical {CRIT_DF7})",
            tv(&r.counts, &p),
            r.accepted as f64 / TRIALS as f64
        );
        assert!(chi < CRIT_DF7, "exact rule deviates from p: chi2 {chi}");
    }
}

#[test]
fn fallback_variant_is_biased_towards_the_draft() {
    // Resampling from p itself on rejection double-counts the draft's likely
    // tokens: reported, and the reason the engine never uses it (the full q
    // row is available at every position).
    let r = run(1.0, 1.0, false);
    let p = target(1.0);
    let chi = chi_square(&r.counts, &p);
    let n = TRIALS as f64;
    let deviation: Vec<String> = r.counts.iter().zip(&p).map(|(&c, e)| format!("{:+.4}", c as f64 / n - e)).collect();
    eprintln!("fallback variant: chi2={chi:.1} tv={:.4} per-token deviation [{}]", tv(&r.counts, &p), deviation.join(" "));
    assert!(chi > 10. * CRIT_DF7, "the lossy variant should be measurably biased (chi2 {chi})");
}

#[test]
fn acceptance_matches_the_distribution_overlap() {
    for (tp, tq) in [(1.0f32, 1.0f32), (0.7, 0.7)] {
        let r = run(tp, tq, true);
        let (p, q) = (probabilities(&P, tp), probabilities(&Q, tq));
        let overlap: f64 = p.iter().zip(&q).map(|(a, b)| f64::from(a.min(*b))).sum();
        let plain: f64 = p.iter().zip(&q).map(|(a, b)| f64::from(a * b)).sum();
        let greedy = f64::from(p[0]); // argmax q = token 0
        let rate = r.accepted as f64 / TRIALS as f64;
        let sigma = (overlap * (1. - overlap) / TRIALS as f64).sqrt();
        eprintln!(
            "acceptance tp={tp}: measured {rate:.4}, sum min(p,q) {overlap:.4} (4 sigma {:.4}); \
             plain rule with a sampled draft {plain:.4}; greedy draft p(argmax q) {greedy:.4}",
            4. * sigma
        );
        assert!((rate - overlap).abs() < 4. * sigma, "acceptance {rate} vs overlap {overlap}");
        assert!(overlap >= plain);
    }
}

/// A fake engine with two dependent positions: the target's p2 and the
/// drafter's q2 depend on the first token. Each round drafts two tokens
/// (x1 ~ q1, x2 ~ q2(.|x1)), verifies rows 0, 1 and the bonus row with the
/// device arithmetic, commits through `scan`, and continues from what it
/// committed until two tokens exist. The first two committed tokens must be
/// distributed as p1(a) p2(b | a).
#[test]
fn chained_rounds_commit_the_target_joint_distribution() {
    const V: usize = 5;
    let p1: [f32; V] = [0.5, -0.2, 1.0, 0.3, -1.0];
    let q1: [f32; V] = [1.5, 0.4, -0.5, 0.3, -2.0];
    let p2 = |a: u32| -> Vec<f32> { (0..V).map(|v| ((v as f32 + 1.) * (a as f32 + 0.5)).sin()).collect() };
    let q2 = |a: u32| -> Vec<f32> { (0..V).map(|v| ((v as f32 * 1.7 + a as f32) * 0.9).cos() * 1.5).collect() };
    let p3 = vec![0.; V];
    let mut counts = vec![0u64; V * V];
    let mut accepted = 0u64;
    let mut rounds = 0u64;
    for i in 0..TRIALS {
        let mut rng = StdRng::seed_from_u64(0xc4a1_0000 + i as u64);
        let mut out: Vec<u32> = Vec::new();
        while out.len() < 2 {
            rounds += 1;
            let (draw, verify) = (rng.next_u64(), rng.next_u64());
            // The round drafts the positions still missing; each drafter row
            // is conditioned on the drafted previous token (as the Markov
            // chain), each target row on the drafted prefix.
            let mut draft: Vec<u32> = Vec::new();
            let mut q_rows: Vec<Vec<f32>> = Vec::new();
            for k in out.len()..2 {
                let q = if k == 0 { q1.to_vec() } else { q2(*out.first().or(draft.first()).unwrap()) };
                draft.push(sample(&q, 1., draw, (k - out.len()) as u32).unwrap());
                q_rows.push(q);
            }
            let mut p_rows: Vec<Vec<f32>> = Vec::new();
            for k in out.len()..2 {
                p_rows.push(if k == 0 { p1.to_vec() } else { p2(*out.first().or(draft.first()).unwrap()) });
            }
            p_rows.push(p3.clone());
            let rows: Vec<(bool, u32)> = (0..=draft.len())
                .map(|k| {
                    let d = (k < draft.len()).then(|| (q_rows[k].as_slice(), 1f32, draft[k]));
                    verify_row(&p_rows[k], 1., d, verify, k as u32).unwrap()
                })
                .collect();
            let (n, next, _) = scan(&draft, &rows).unwrap();
            accepted += n as u64;
            out.extend_from_slice(&draft[..n]);
            out.push(next);
        }
        counts[out[0] as usize * V + out[1] as usize] += 1;
    }
    let a = probabilities(&p1, 1.);
    let joint: Vec<f64> = (0..V * V)
        .map(|c| f64::from(a[c / V]) * f64::from(probabilities(&p2(c as u32 / V as u32), 1.)[c % V]))
        .collect();
    let chi = chi_square(&counts, &joint);
    eprintln!(
        "two-position fake engine: chi2={chi:.2} tv={:.5} (df 24, critical {CRIT_DF24}); accepted/round {:.3}",
        tv(&counts, &joint),
        accepted as f64 / rounds as f64
    );
    assert!(chi < CRIT_DF24, "chained rounds deviate from the target joint: chi2 {chi}");
}

#[test]
fn scan_commits_the_accepted_prefix_and_the_first_rejection() {
    assert_eq!(scan(&[5, 6, 7], &[(true, 9), (false, 4), (true, 2), (false, 3)]).unwrap(), (1, 4, true));
    assert_eq!(scan(&[5, 6], &[(true, 9), (true, 8), (false, 3)]).unwrap(), (2, 3, false));
    assert_eq!(scan(&[5, 1, 7], &[(true, 9), (true, 8), (true, 2), (false, 3)]).unwrap(), (1, 1, false));
    assert_eq!(scan(&[], &[(false, 3)]).unwrap(), (0, 3, false));
    assert!(scan(&[5], &[(true, 1)]).is_err());
}

#[test]
fn greedy_sessions_never_sample_and_keep_their_random_stream() {
    let mut called = false;
    assert_eq!(request(true, 1., 0., || { called = true; 7 }), None);
    assert!(!called, "a greedy session must not draw");
    assert_eq!(request(false, 1., 1., || { called = true; 7 }), None);
    assert!(!called, "the flag off must not draw");
    assert_eq!(request(true, 0.5, 1.2, || 7), Some(Request { temperature: 0.6, rng: 7 }));
    // Nothing stored (greedy, lookup, target-only rounds): the plain rule.
    assert_eq!(mode(&[], &[3, 4], false, true), Mode::Plain);
    assert_eq!(mode(&[], &[], false, true), Mode::Plain);
}

#[test]
fn the_same_seed_reproduces_the_round() {
    let round = |seed: u64| {
        let mut rng = StdRng::seed_from_u64(seed);
        (0..64)
            .map(|k| {
                let (draw, verify) = (rng.next_u64(), rng.next_u64());
                let x = sample(&Q, 1., draw, k).unwrap();
                verify_row(&P, 1., Some((&Q, 1., x)), verify, k).unwrap()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(round(42), round(42));
    assert_ne!(round(42), round(43));
}

#[test]
fn a_flag_flip_between_steps_follows_the_stored_round() {
    use crate::runtime_flags::{SPEC_SAMPLING, SPEC_SAMPLING_DRAFT_TEMP};
    let _guard = crate::runtime_flags::test_lock();
    SPEC_SAMPLING.set(Some(1));
    assert!(enabled());
    let stored = vec![3, 4];
    SPEC_SAMPLING.set(Some(0));
    assert!(!enabled());
    // The round proposed under the flag still verifies with the exact rule;
    // the next proposal (flag off) stores nothing and takes the plain rule.
    assert_eq!(mode(&stored, &[3, 4], false, true), Mode::Exact);
    assert_eq!(mode(&[], &[3, 4], false, true), Mode::Plain);
    // A chain that no longer matches the proposal, preselected ids or a
    // foreign device: the plain rule (exact for any draft).
    assert_eq!(mode(&stored, &[3], false, true), Mode::Plain);
    assert_eq!(mode(&stored, &[3, 4], true, true), Mode::Plain);
    assert_eq!(mode(&stored, &[3, 4], false, false), Mode::Plain);
    SPEC_SAMPLING_DRAFT_TEMP.set(Some(u64::from(0.5f32.to_bits())));
    assert_eq!(draft_temp(), 0.5);
    SPEC_SAMPLING.set(None);
    SPEC_SAMPLING_DRAFT_TEMP.set(None);
}

#[test]
fn counts_and_parse() {
    let mut c = Counts::round(Mode::Exact, 4, 1, true);
    c.merge(&Counts::round(Mode::Plain, 3, 0, false));
    c.merge(&Counts::round(Mode::Exact, 2, 2, false));
    assert_eq!(
        c,
        Counts { steps: 3, proposed: 9, accepted: 3, residual_resamples: 1, fallback_resamples: 1, ..Counts::default() }
    );
    let mut a = Counts { adaptive_argmax_positions: 4, adaptive_sampled_positions: 2, ..Counts::default() };
    a.merge(&c);
    assert_eq!((a.steps, a.adaptive_argmax_positions, a.adaptive_sampled_positions), (3, 4, 2));
    assert_eq!(
        c.suffix(),
        " spec_sampling steps=3 proposed=9 accepted=3 residual_resamples=1 fallback_resamples=1"
    );
    assert_eq!(parse_on(None), Ok(false));
    assert_eq!(parse_on(Some("1")), Ok(true));
    assert!(parse_on(Some("yes")).is_err());
    assert_eq!(parse_draft_temp(None), Ok(1.));
    assert_eq!(parse_draft_temp(Some("0.5")), Ok(0.5));
    assert!(parse_draft_temp(Some("0")).is_err());
    assert!(parse_draft_temp(Some("5")).is_err());
}

/// A nonfinite drafter value (written as -inf by the row kernel) is never
/// drawn and does not fail the chain; the draws still follow q with that
/// entry at probability 0, and the exact rule (Q = 0 there) still commits p.
#[test]
fn a_nonfinite_drafter_entry_is_never_drawn() {
    let mut q = Q;
    q[1] = f32::NEG_INFINITY;
    let mut counts = vec![0u64; q.len()];
    let mut committed = vec![0u64; q.len()];
    for i in 0..TRIALS {
        let (draw, verify) = seeds(i);
        let x = sample_draft(&q, 1., draw, 0).expect("a -inf entry must not fail the draw");
        counts[x as usize] += 1;
        let (ok, residual) = verify_row(&P, 1., Some((&q, 1., x)), verify, 0).unwrap();
        committed[if ok { x } else { residual } as usize] += 1;
    }
    assert_eq!(counts[1], 0);
    let qp: Vec<f64> = probabilities(&q, 1.).into_iter().map(f64::from).collect();
    assert_eq!(qp[1], 0.);
    let chi_q = chi_square(&counts, &qp);
    let chi_p = chi_square(&committed, &target(1.));
    eprintln!("nonfinite entry: draws vs q chi2={chi_q:.2} (df 6), committed vs p chi2={chi_p:.2} (df 7)");
    assert!(chi_q < 27.86 && chi_p < CRIT_DF7, "df 6 critical 27.86");
    // Finite rows: the drafter's draw equals the target sampler's.
    for i in 0..1000 {
        assert_eq!(sample_draft(&Q, 0.8, seeds(i).0, 2), sample(&Q, 0.8, seeds(i).0, 2));
    }
    // NaN (an invalid Markov source) and an all -inf row fail the chain.
    let mut nan = Q;
    nan[3] = f32::NAN;
    assert_eq!(sample_draft(&nan, 1., 1, 0), None);
    assert_eq!(sample_draft(&[f32::NEG_INFINITY; 4], 1., 1, 0), None);
}

// ---------------------------------------------------------------------------
// Adaptive draft (`WW_SPEC_SAMPLING_ADAPTIVE_TAU`).

/// A drafter row confident enough for the argmax at tau 0.7 (max q 0.76)
/// against a target that is more peaked still (p(0) 0.94): the case where
/// the greedy draft beats the sampled one (sum min(p, q) 0.82).
const P_PEAK: [f32; 8] = [5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const Q_PEAK: [f32; 8] = [3.5, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
/// The drafter rows as `'static` slices (picked per trial).
static QS: &[f32] = &Q;
static QS_PEAK: &[f32] = &Q_PEAK;

struct AdaptiveRun {
    counts: Vec<u64>,
    accepted: u64,
    argmax: u64,
    outcomes: Vec<(u32, bool, u32)>,
}
/// One draft position per trial with the q row picked by `pick(i)` (never
/// from the target, as the drafter's state): the adaptive draw (`tau`
/// `None` = the pure sampled draft), then the verification on the row as
/// stored.
fn run_adaptive(p: &[f32], pick: impl Fn(usize) -> &'static [f32], tq: f32, tau: Option<f32>) -> AdaptiveRun {
    let mut r = AdaptiveRun { counts: vec![0; p.len()], accepted: 0, argmax: 0, outcomes: Vec::new() };
    for i in 0..TRIALS {
        let (draw, verify) = seeds(i);
        let q = pick(i);
        let (x, took, stored) = match tau {
            Some(t) => sample_draft_adaptive(q, tq, t, draw, 0).unwrap(),
            None => (sample_draft(q, tq, draw, 0).unwrap(), false, q.to_vec()),
        };
        let (ok, residual) = verify_row(p, 1., Some((&stored, tq, x)), verify, 0).unwrap();
        r.accepted += u64::from(ok);
        r.argmax += u64::from(took);
        let committed = if ok { x } else { residual };
        r.counts[committed as usize] += 1;
        if i < 4096 {
            r.outcomes.push((x, ok, committed));
        }
    }
    r
}
fn probs(row: &[f32], t: f32) -> Vec<f64> {
    probabilities(row, t).into_iter().map(f64::from).collect()
}

#[test]
fn adaptive_one_hot_row_is_exactly_one_hot_in_the_verification() {
    // The raised entry makes softmax(row / tq) exactly delta_x in f32 for
    // every temperature and logit scale (the verify kernel's arithmetic),
    // with -inf entries and large or tiny maxima.
    let mut rows: Vec<Vec<f32>> = vec![Q_PEAK.to_vec(), Q.to_vec(), Q.iter().map(|v| v * 100.).collect()];
    rows.push(Q.iter().map(|v| v * 1e-4 + 3e4).collect());
    let mut with_inf = Q_PEAK.to_vec();
    with_inf[3] = f32::NEG_INFINITY;
    rows.push(with_inf);
    for row in &rows {
        for tq in [0.01f32, 0.3, 1.0, 4.0] {
            let (x, took, stored) = sample_draft_adaptive(row, tq, 1e-6, 1, 0).unwrap();
            assert!(took, "tau 1e-6 always takes the argmax");
            let argmax = (0..row.len()).filter(|&v| row[v].is_finite()).fold(0, |b, v| if row[v] > row[b] { v } else { b });
            assert_eq!(x as usize, argmax);
            let q = probabilities(&stored, tq);
            for (v, &qv) in q.iter().enumerate() {
                assert_eq!(qv, if v == argmax { 1. } else { 0. }, "row {row:?} tq {tq} id {v}");
            }
            // Only that entry changed.
            assert!(stored.iter().zip(row).enumerate().all(|(v, (a, b))| v == argmax || a == b || (a.is_nan() && b.is_nan())));
        }
    }
}

#[test]
fn adaptive_rule_commits_tokens_distributed_as_p() {
    // Always argmax (peaked q, tau 0.7), always sampled (flat q), and a 50/50
    // mix chosen by the drafter's state: the committed tokens follow p.
    let cases: [(&str, &[f32], fn(usize) -> &'static [f32], f32); 4] = [
        ("peaked, tau 0.7", &P_PEAK, |_| QS_PEAK, 0.7),
        ("flat, tau 0.7", &P, |_| QS, 0.7),
        ("mixed, tau 0.7", &P, |i| if i % 2 == 0 { QS_PEAK } else { QS }, 0.7),
        ("mixed, tau 0.5", &P_PEAK, |i| if i % 3 == 0 { QS_PEAK } else { QS }, 0.5),
    ];
    for (label, p, pick, tau) in cases {
        let r = run_adaptive(p, pick, 1., Some(tau));
        let target = probs(p, 1.);
        let chi = chi_square(&r.counts, &target);
        eprintln!(
            "adaptive {label}: chi2={chi:.2} tv={:.5} acceptance={:.4} argmax positions {:.3} (df 7, critical {CRIT_DF7})",
            tv(&r.counts, &target),
            r.accepted as f64 / TRIALS as f64,
            r.argmax as f64 / TRIALS as f64
        );
        assert!(chi < CRIT_DF7, "adaptive rule deviates from p ({label}): chi2 {chi}");
    }
}

#[test]
fn adaptive_acceptance_beats_sampling_on_a_peaked_q_and_equals_it_on_a_flat_one() {
    let sigma = |x: f64| (x * (1. - x) / TRIALS as f64).sqrt();
    // Peaked: the argmax rule accepts with p(argmax) = 0.944, the sampled
    // draft with sum min(p, q) = 0.815.
    let adaptive = run_adaptive(&P_PEAK, |_| QS_PEAK, 1., Some(0.7));
    let sampled = run_adaptive(&P_PEAK, |_| QS_PEAK, 1., None);
    let (a, s) = (adaptive.accepted as f64 / TRIALS as f64, sampled.accepted as f64 / TRIALS as f64);
    let (p, q) = (probabilities(&P_PEAK, 1.), probabilities(&Q_PEAK, 1.));
    let overlap: f64 = p.iter().zip(&q).map(|(a, b)| f64::from(a.min(*b))).sum();
    eprintln!("peaked q: adaptive {a:.4} (p(argmax) {:.4}), sampled {s:.4} (sum min {overlap:.4})", p[0]);
    assert_eq!(adaptive.argmax, TRIALS as u64);
    assert!((a - f64::from(p[0])).abs() < 4. * sigma(f64::from(p[0])));
    assert!((s - overlap).abs() < 4. * sigma(overlap));
    assert!(a > s);
    // Flat (max q 0.49 < tau): no position takes the argmax, and with the
    // same seeds every draw, decision and committed token is the sampled
    // draft's.
    let adaptive = run_adaptive(&P, |_| QS, 1., Some(0.7));
    let sampled = run_adaptive(&P, |_| QS, 1., None);
    assert_eq!(adaptive.argmax, 0);
    assert_eq!(adaptive.accepted, sampled.accepted);
    assert_eq!(adaptive.counts, sampled.counts);
    assert_eq!(adaptive.outcomes, sampled.outcomes);
}

#[test]
fn adaptive_tau_one_is_the_pure_sampled_draft() {
    use crate::runtime_flags::SPEC_SAMPLING_ADAPTIVE_TAU;
    let _guard = crate::runtime_flags::test_lock();
    // The flag at 1 is off: nothing reaches the kernel.
    SPEC_SAMPLING_ADAPTIVE_TAU.set(Some(encode_adaptive_tau(Some("1"))));
    assert_eq!(adaptive_tau(), None);
    SPEC_SAMPLING_ADAPTIVE_TAU.set(None);
    // And the reference at tau 1 draws as the sampled draft on every
    // non-degenerate row.
    for i in 0..2000 {
        for (row, tq) in [(&Q, 1.0f32), (&Q_PEAK, 0.7), (&P, 1.3)] {
            let (x, took, stored) = sample_draft_adaptive(row, tq, 1., seeds(i).0, 1).unwrap();
            assert!(!took);
            assert_eq!(Some(x), sample_draft(row, tq, seeds(i).0, 1));
            assert_eq!(stored, row.to_vec());
        }
    }
}

#[test]
fn adaptive_greedy_sessions_and_failed_rows_are_untouched() {
    use crate::runtime_flags::SPEC_SAMPLING_ADAPTIVE_TAU;
    let _guard = crate::runtime_flags::test_lock();
    SPEC_SAMPLING_ADAPTIVE_TAU.set(Some(encode_adaptive_tau(Some("0.5"))));
    // A greedy session (or the flag off) gets no sampling request, so it
    // never reaches `sample_chains` and the threshold cannot touch it.
    let mut called = false;
    assert_eq!(request(true, 1., 0., || { called = true; 7 }), None);
    assert_eq!(request(false, 1., 1., || { called = true; 7 }), None);
    assert!(!called);
    SPEC_SAMPLING_ADAPTIVE_TAU.set(None);
    // A NaN or all -inf row still fails the chain under the threshold.
    let mut nan = Q_PEAK;
    nan[3] = f32::NAN;
    assert!(sample_draft_adaptive(&nan, 1., 0.5, 1, 0).is_none());
    assert!(sample_draft_adaptive(&[f32::NEG_INFINITY; 4], 1., 0.5, 1, 0).is_none());
}

#[test]
fn adaptive_threshold_switches_at_runtime() {
    use crate::runtime_flags::SPEC_SAMPLING_ADAPTIVE_TAU;
    let _guard = crate::runtime_flags::test_lock();
    assert_eq!(adaptive_tau(), None, "unset at boot in the tests");
    SPEC_SAMPLING_ADAPTIVE_TAU.set(Some(encode_adaptive_tau(Some("0.7"))));
    assert_eq!(adaptive_tau(), Some(0.7));
    // Empty = off even over a boot value; clearing returns to the boot value.
    SPEC_SAMPLING_ADAPTIVE_TAU.set(Some(encode_adaptive_tau(Some(""))));
    assert_eq!(adaptive_tau(), None);
    SPEC_SAMPLING_ADAPTIVE_TAU.set(Some(encode_adaptive_tau(Some("0.9"))));
    assert_eq!(adaptive_tau(), Some(0.9));
    SPEC_SAMPLING_ADAPTIVE_TAU.set(None);
    assert_eq!(adaptive_tau(), None);
    // The threshold is read at proposal time only: a stored round (its q rows
    // already one-hot where the argmax was taken) verifies with the exact
    // rule whatever the flag says at verification.
    assert_eq!(mode(&[3, 4], &[3, 4], false, true), Mode::Exact);
    assert_eq!(parse_adaptive_tau(None), Ok(None));
    assert_eq!(parse_adaptive_tau(Some("")), Ok(None));
    assert_eq!(parse_adaptive_tau(Some("0.7")), Ok(Some(0.7)));
    assert_eq!(parse_adaptive_tau(Some("1")), Ok(Some(1.)));
    for bad in ["0", "1.5", "-0.5", "x", "nan", "1e-1"] {
        assert!(parse_adaptive_tau(Some(bad)).is_err(), "{bad}");
    }
}

/// The two-position fake engine with the adaptive draft (tau 0.55): q1 takes
/// the argmax (max q 0.556), q2(.|a) takes it for a in {2, 3, 4} and samples
/// for a in {0, 1}, so the per-position choice depends on the drawn prefix.
/// The first two committed tokens must still be distributed as p1(a) p2(b | a).
#[test]
fn adaptive_chained_rounds_commit_the_target_joint_distribution() {
    const V: usize = 5;
    const TAU: f32 = 0.55;
    let p1: [f32; V] = [0.5, -0.2, 1.0, 0.3, -1.0];
    let q1: [f32; V] = [1.5, 0.4, -0.5, 0.3, -2.0];
    let p2 = |a: u32| -> Vec<f32> { (0..V).map(|v| ((v as f32 + 1.) * (a as f32 + 0.5)).sin()).collect() };
    let q2 = |a: u32| -> Vec<f32> {
        let amp = 1.5 + 2.5 * (a % 2) as f32;
        (0..V).map(|v| ((v as f32 * 1.7 + a as f32) * 0.9).cos() * amp).collect()
    };
    let p3 = vec![0.; V];
    let mut counts = vec![0u64; V * V];
    let (mut argmax, mut sampled) = (0u64, 0u64);
    for i in 0..TRIALS {
        let mut rng = StdRng::seed_from_u64(0xada9_0000 + i as u64);
        let mut out: Vec<u32> = Vec::new();
        while out.len() < 2 {
            let (draw, verify) = (rng.next_u64(), rng.next_u64());
            let mut draft: Vec<u32> = Vec::new();
            let mut q_rows: Vec<Vec<f32>> = Vec::new();
            for k in out.len()..2 {
                let q = if k == 0 { q1.to_vec() } else { q2(*out.first().or(draft.first()).unwrap()) };
                let (x, took, stored) = sample_draft_adaptive(&q, 1., TAU, draw, (k - out.len()) as u32).unwrap();
                argmax += u64::from(took);
                sampled += u64::from(!took);
                draft.push(x);
                q_rows.push(stored);
            }
            let mut p_rows: Vec<Vec<f32>> = Vec::new();
            for k in out.len()..2 {
                p_rows.push(if k == 0 { p1.to_vec() } else { p2(*out.first().or(draft.first()).unwrap()) });
            }
            p_rows.push(p3.clone());
            let rows: Vec<(bool, u32)> = (0..=draft.len())
                .map(|k| {
                    let d = (k < draft.len()).then(|| (q_rows[k].as_slice(), 1f32, draft[k]));
                    verify_row(&p_rows[k], 1., d, verify, k as u32).unwrap()
                })
                .collect();
            let (n, next, _) = scan(&draft, &rows).unwrap();
            out.extend_from_slice(&draft[..n]);
            out.push(next);
        }
        counts[out[0] as usize * V + out[1] as usize] += 1;
    }
    let a = probabilities(&p1, 1.);
    let joint: Vec<f64> = (0..V * V)
        .map(|c| f64::from(a[c / V]) * f64::from(probabilities(&p2(c as u32 / V as u32), 1.)[c % V]))
        .collect();
    let chi = chi_square(&counts, &joint);
    eprintln!(
        "adaptive two-position engine: chi2={chi:.2} tv={:.5} (df 24, critical {CRIT_DF24}); argmax {argmax} sampled {sampled}",
        tv(&counts, &joint)
    );
    assert!(argmax > 10_000 && sampled > 10_000, "both draft kinds must occur");
    assert!(chi < CRIT_DF24, "adaptive chained rounds deviate from the target joint: chi2 {chi}");
}

/// Review F2: the request boundary's temperature floor. Below 1e-6 a
/// temperature is greedy (0), so it never reaches the verifier as a tiny
/// positive value; from 1e-6 on it is unchanged; a greedy session asks the
/// drafter for nothing.
#[test]
fn a_tiny_request_temperature_is_greedy() {
    for t in [0f32, 1e-40, f32::from_bits(1), 1e-30, 9.99e-7] {
        assert_eq!(request_temperature(t), 0., "{t:e}");
        assert_eq!(request(true, 1., request_temperature(t), || unreachable!()), None);
    }
    for t in [1e-6f32, 1e-5, 0.3, 1., 2.] {
        assert_eq!(request_temperature(t), t, "{t:e}");
    }
    assert!(request(true, 1., request_temperature(1e-5), || 7).is_some());
}
