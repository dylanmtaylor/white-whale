//! `WW_SPEC_ACCEPT` (CPU): the threshold arithmetic, acceptance on synthetic
//! rows, the host scan, exact-mode routes, the
//! runtime switch, the counters and `/metrics` shape. The fake-engine
//! identity test of the dispatch is
//! `model::tests::spec_accept_verify_chain_dispatch_exact_matches_before`
//! (host dispatch only; the GPU exact bracket is the real gate).
use super::reference::{argmax, entropy, threshold, typical_row};
use super::*;

const EPS: f32 = DEFAULT_EPS;
const DELTA: f32 = DEFAULT_DELTA;

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-5 * (1. + b.abs())
}

#[test]
fn entropy_and_threshold_arithmetic() {
    // Uniform over n: H = ln n; peaked: H -> 0.
    for n in [2usize, 8, 1000] {
        assert!(close(entropy(&vec![0.5; n], 1.), (n as f32).ln()), "n={n}");
    }
    let peaked = [30.0f32, 0., 0., 0.];
    assert!(entropy(&peaked, 1.) < 1e-9);
    // Temperature flattens: H(T=2) > H(T=1) > H(T=0.5).
    let row = [2.0f32, 1.0, 0.5, -1.0];
    assert!(entropy(&row, 2.) > entropy(&row, 1.) && entropy(&row, 1.) > entropy(&row, 0.5));
    // A -inf entry has probability 0 and adds nothing.
    assert!(close(entropy(&[0., 0., f32::NEG_INFINITY], 1.), 2f32.ln()));
    // threshold = min(eps, delta * exp(-H)).
    assert!(close(threshold(0., EPS, DELTA), EPS)); // peaked: eps caps (delta = 0.3 > 0.09)
    assert!(close(threshold(10f32.ln(), EPS, DELTA), 0.03)); // H = ln 10: 0.3 / 10
    assert!(close(threshold(10f32.ln(), 0.05, 0.2), 0.02));
    assert!(close(threshold(1.2, 0.05, 0.2), 0.05f32.min(0.2 * (-1.2f32).exp())));
    // The cross-over: delta * exp(-H) = eps at H = ln(delta / eps).
    let h = (DELTA / EPS).ln();
    assert!(close(threshold(h, EPS, DELTA), EPS));
    assert!(threshold(h + 0.1, EPS, DELTA) < EPS);
    // eps = delta = 1: the threshold is exp(-H) <= max p, a strict subset of tokens passes.
    assert!(close(threshold(0.7, 1., 1.), (-0.7f32).exp()));
}

#[test]
fn high_entropy_row_accepts_a_plausible_draft() {
    // Ten near-equal candidates (H ~ ln 10 -> tau ~ 0.03); the draft is not
    // the argmax but has p ~ 0.1: typical accepts, exact (greedy) would not.
    let mut row = vec![-20.0f32; 64];
    for (i, v) in row.iter_mut().take(10).enumerate() {
        *v = 1.0 - 0.01 * i as f32;
    }
    let draft = 4u32;
    assert_eq!(argmax(&row), Some(0));
    let (accepted, own) = typical_row(&row, 0., Some(draft), 0, 0, EPS, DELTA).unwrap();
    assert!(accepted && own == 0);
    // A tail token of that row (p ~ 1e-9) is still rejected.
    let (accepted, _) = typical_row(&row, 0., Some(40), 0, 0, EPS, DELTA).unwrap();
    assert!(!accepted);
    // Sampled session (T = 1): same verdict for the plausible draft whatever the seed.
    for seed in 0..50u64 {
        let (accepted, own) = typical_row(&row, 1., Some(draft), seed, 0, EPS, DELTA).unwrap();
        assert!(accepted, "seed {seed}");
        assert!(own < 10, "own token from the plausible set");
    }
}

#[test]
fn peaked_row_rejects_a_wrong_draft() {
    // p(argmax) ~ 0.97, the runner-up ~ 0.02 < eps = 0.09: rejected; the own
    // token (the argmax) is committed.
    let mut row = vec![-10.0f32; 32];
    row[7] = 5.0;
    row[3] = 1.2;
    let (accepted, own) = typical_row(&row, 0., Some(3), 0, 0, EPS, DELTA).unwrap();
    assert!(!accepted);
    assert_eq!(own, 7);
    // The argmax itself is always accepted (x == y).
    assert_eq!(typical_row(&row, 0., Some(7), 0, 0, EPS, DELTA), Some((true, 7)));
    // Bonus row: own token only.
    assert_eq!(typical_row(&row, 0., None, 0, 0, EPS, DELTA), Some((false, 7)));
    // A nonfinite target row fails as the exact path does.
    row[1] = f32::NAN;
    assert_eq!(typical_row(&row, 0., Some(7), 0, 0, EPS, DELTA), None);
}

#[test]
fn typical_accepts_a_superset_of_exact() {
    // On random rows and drafts, every draft the exact rule accepts (x == own
    // token from the same seed) is accepted by typical, and the committed own
    // token is the exact path's token.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f32 / (1u64 << 53) as f32
    };
    let (mut lenient, mut total) = (0, 0);
    for trial in 0..400u64 {
        let row: Vec<f32> = (0..256).map(|_| uniform() * 8. - 4.).collect();
        let t = [0.0f32, 1.0, 0.7][trial as usize % 3];
        let own_exact = if t > 0. {
            crate::model::spec_sampling::reference::sample(&row, t, trial, 2).unwrap()
        } else {
            argmax(&row).unwrap()
        };
        let x = if trial % 4 == 0 { own_exact } else { (uniform() * 256.) as u32 % 256 };
        let (accepted, own) = typical_row(&row, t, Some(x), trial, 2, EPS, DELTA).unwrap();
        assert_eq!(own, own_exact);
        if x == own_exact {
            assert!(accepted);
        }
        lenient += usize::from(accepted && x != own);
        total += 1;
    }
    // Flat random rows are high-entropy: some lenient acceptances happen.
    assert!(lenient > 0 && lenient < total, "{lenient}/{total}");
}

#[test]
fn scan_commits_the_accepted_prefix_and_the_own_token() {
    // rows = (accepted, own token)
    assert_eq!(scan(&[5, 6, 7], &[(true, 5), (true, 9), (false, 8), (false, 4)]).unwrap(), (2, 8, vec![false, true]));
    assert_eq!(scan(&[5, 6], &[(true, 5), (true, 6), (false, 11)]).unwrap(), (2, 11, vec![false, false]));
    assert_eq!(scan(&[5], &[(false, 3), (false, 4)]).unwrap(), (0, 3, vec![]));
    assert_eq!(scan(&[], &[(false, 3)]).unwrap(), (0, 3, vec![]));
    // EOS: accepted only when the target's own token is EOS; it ends the round.
    assert_eq!(scan(&[5, 1, 7], &[(true, 5), (true, 1), (true, 7), (false, 2)]).unwrap(), (1, 1, vec![false]));
    assert_eq!(scan(&[5, 1, 7], &[(true, 5), (true, 9), (true, 7), (false, 2)]).unwrap(), (1, 9, vec![false]));
    // Counts after the commit is final: a cut at draft 1 (lenient) commits it as the next token.
    let t = Route::Typical(EPS, DELTA);
    let lenient = [false, true, true];
    assert_eq!(counts(t, 4, 3, false, &lenient), Counts::round(4, 3, 2));
    assert_eq!(counts(t, 4, 1, true, &lenient), Counts::round(4, 1, 1));
    assert_eq!(counts(t, 4, 0, true, &lenient), Counts::round(4, 0, 0));
    assert_eq!(counts(Route::Exact, 4, 3, true, &[]), Counts::default());
    assert_eq!(counts(Route::Fallback, 4, 3, false, &[]), Counts::fallback());
    assert!(scan(&[5, 6], &[(true, 5)]).is_err());
}

#[test]
fn exact_mode_never_reaches_the_kernel() {
    // Exact routes whatever the inputs; typical only for rounds with drafts
    // and row logits.
    for drafts in [0usize, 1, 6] {
        for selected in [false, true] {
            assert_eq!(route(Mode::Exact, drafts, selected), Route::Exact);
        }
    }
    let t = Mode::Typical(EPS, DELTA);
    assert_eq!(route(t, 0, false), Route::Exact);
    assert_eq!(route(t, 0, true), Route::Exact);
    assert_eq!(route(t, 3, true), Route::Fallback);
    assert_eq!(route(t, 3, false), Route::Typical(EPS, DELTA));
}

#[test]
fn runtime_switch_reads_the_cells_and_falls_back_to_boot() {
    use crate::runtime_flags::{SPEC_ACCEPT, SPEC_ACCEPT_DELTA, SPEC_ACCEPT_EPS};
    let _guard = crate::runtime_flags::test_lock();
    let boot_mode = mode();
    SPEC_ACCEPT.set(Some(1));
    SPEC_ACCEPT_EPS.set(Some(u64::from(0.05f32.to_bits())));
    SPEC_ACCEPT_DELTA.set(Some(u64::from(0.2f32.to_bits())));
    assert_eq!(mode(), Mode::Typical(0.05, 0.2));
    assert!(typical_on());
    assert!(stats().is_some(), "counters present while typical is on");
    SPEC_ACCEPT.set(Some(0));
    assert_eq!(mode(), Mode::Exact);
    // A flip between steps: any round is verifiable by either rule.
    for m in [Mode::Exact, Mode::Typical(0.05, 0.2)] {
        assert!(matches!(route(m, 2, false), Route::Exact | Route::Typical(..)));
    }
    SPEC_ACCEPT.set(None);
    SPEC_ACCEPT_EPS.set(None);
    SPEC_ACCEPT_DELTA.set(None);
    assert_eq!(mode(), boot_mode);
}

#[test]
fn counts_parse_and_metrics_shape() {
    let mut c = Counts::round(4, 3, 1);
    c.merge(&Counts::fallback());
    c.merge(&Counts::round(2, 0, 0));
    assert_eq!(c, Counts { typical_steps: 2, proposed: 6, accepted: 3, typical_accepted: 1, exact_fallbacks: 1 });
    assert_eq!(c.suffix(), " spec_accept typical_steps=2 proposed=6 accepted=3 typical_accepted=1 exact_fallbacks=1");
    assert!(Counts::default().is_empty() && !Counts::fallback().is_empty());
    let v = serde_json::to_value(&c).unwrap();
    for key in ["typical_steps", "typical_accepted", "exact_fallbacks", "proposed", "accepted"] {
        assert!(v.get(key).is_some(), "{key}");
    }
    assert_eq!(parse_mode(None), Ok(false));
    assert_eq!(parse_mode(Some("exact")), Ok(false));
    assert_eq!(parse_mode(Some("typical")), Ok(true));
    assert!(parse_mode(Some("1")).is_err());
    assert_eq!(parse_eps(None), Ok(0.09));
    assert_eq!(parse_delta(None), Ok(0.3));
    assert_eq!(parse_eps(Some("0.05")), Ok(0.05));
    assert_eq!(parse_delta(Some("1")), Ok(1.));
    assert_eq!((parse_mode(Some("")), parse_eps(Some("")), parse_delta(Some(""))), (Ok(false), Ok(0.09), Ok(0.3)));
    for bad in ["0", "1.5", "-0.1", "1e-2", " 0.1", "nan"] {
        assert!(parse_eps(Some(bad)).is_err(), "{bad:?}");
    }
}
