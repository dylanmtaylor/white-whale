//! `WW_SPEC_SAMPLING` (CPU): the rule's distribution and acceptance on the
//! reference arithmetic, the host scan, greedy identity, seeds, runtime switch.
use super::reference::{fallback_row, philox, probabilities, sample, sample_draft, verify_row};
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
    assert_eq!(c, Counts { steps: 3, proposed: 9, accepted: 3, residual_resamples: 1, fallback_resamples: 1 });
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
