//! `WW_SPEC_VERIFY_SPLIT` (CPU): models of `spec_verify_rows` (one 256-thread
//! block per row) and of the split (`spec_verify_norm` / `spec_verify_part` /
//! `spec_verify_finish`), each written in its kernel's own index arithmetic
//! and reduction order (Rust `exp` / `ln`, the kernels' Philox keys), must
//! agree bit for bit on the normalisers, the residual / bonus winner, the
//! acceptance and the token, for every block count; and the reasons the
//! order matters (a per-half partial-sum design would not be exact).
use super::*;
use crate::model::spec_sampling::reference::uniform;
use rand::{rngs::StdRng, Rng, SeedableRng};

type MaxSum = (f32, f32);
const NEG: MaxSum = (f32::NEG_INFINITY, 0.);
/// `max_sum`.
fn max_sum(a: MaxSum, b: MaxSum) -> MaxSum {
    if a.0 == f32::NEG_INFINITY {
        return b;
    }
    if b.0 == f32::NEG_INFINITY {
        return a;
    }
    let m = a.0.max(b.0);
    (m, a.1 * (a.0 - m).exp() + b.1 * (b.0 - m).exp())
}
/// (value, id); `best`: invalid (id < 0) absorbs, else value desc, id asc.
type Winner = (f32, i32);
const NONE: Winner = (f32::NEG_INFINITY, i32::MAX);
fn best(a: Winner, b: Winner) -> Winner {
    if a.1 < 0 || b.1 < 0 {
        return (0., -1);
    }
    if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
        b
    } else {
        a
    }
}
/// A warp's shuffle-down tree (`d` = 16, 8, 4, 2, 1; a lane past the warp
/// reads its own value): lane 0's result.
fn warp_tree<T: Copy>(mut v: Vec<T>, f: impl Fn(T, T) -> T) -> T {
    assert_eq!(v.len(), 32);
    for d in [16, 8, 4, 2, 1] {
        let old = v.clone();
        for lane in 0..32 {
            v[lane] = f(old[lane], if lane + d < 32 { old[lane + d] } else { old[lane] });
        }
    }
    v[0]
}
/// `block_max_sum` over 256 thread states.
fn block_max_sum(states: &[MaxSum]) -> MaxSum {
    let warps: Vec<MaxSum> = states.chunks(32).map(|w| warp_tree(w.to_vec(), max_sum)).collect();
    warps[1..].iter().fold(warps[0], |t, &w| max_sum(t, w))
}
/// `block_best` over 256 thread winners (warp trees, then the 8 warp winners
/// padded to a warp with the sentinel).
fn block_best(states: &[Winner]) -> Winner {
    let mut warps: Vec<Winner> = states.chunks(32).map(|w| warp_tree(w.to_vec(), best)).collect();
    warps.resize(32, NONE);
    warp_tree(warps, best)
}

/// The per-entry draw both kernels share (verbatim): residual entry of a draft
/// row (`q` = Some) or bonus entry.
fn entry(w: Winner, s: f32, q: Option<f32>, v: usize, row: u32, tp: f32, tq: f32, a: MaxSum, b: MaxSum, seed: u64) -> Winner {
    if s.is_nan() || s == f32::INFINITY {
        return best(w, (0., -1));
    }
    match q {
        Some(t) => {
            let p_ = if s == f32::NEG_INFINITY { 0. } else { (s / tp - a.0).exp() / a.1 };
            let q_ = if t.is_finite() { (t / tq - b.0).exp() / b.1 } else { 0. };
            let r = p_ - q_;
            if r > 0. {
                let u = uniform([v as u32, row, 1, 0], seed);
                best(w, (r.ln() - (-u.ln()).ln(), v as i32))
            } else {
                w
            }
        }
        None => {
            let u = uniform([v as u32, row, 0, 0], seed);
            let noise = (-u.ln()).ln();
            let g = if tp >= 1. { s / tp - noise } else { s - tp * noise };
            best(w, (g, if g.is_finite() { v as i32 } else { -1 }))
        }
    }
}
/// The acceptance and token (the single block's thread 0, `spec_verify_finish`).
fn finish(pick: Winner, p: &[f32], q: Option<&[f32]>, x: f32, row: u32, tp: f32, tq: f32, a: MaxSum, b: MaxSum, seed: u64) -> (bool, i32) {
    let mut token = pick.1;
    let mut accepted = false;
    match q {
        Some(q) => {
            let x = x as i32;
            if x < 0 || x as usize >= p.len() || a.0 == f32::NEG_INFINITY || b.0 == f32::NEG_INFINITY {
                token = -1;
            } else {
                let xs = x as usize;
                let px = if p[xs].is_finite() { (p[xs] / tp - a.0).exp() / a.1 } else { 0. };
                let qx = if q[xs].is_finite() { (q[xs] / tq - b.0).exp() / b.1 } else { 0. };
                let u = uniform([row, 0, 2, 0], seed);
                accepted = u * qx < px;
                if token == i32::MAX {
                    token = x;
                }
            }
        }
        None if token == i32::MAX => token = -1,
        None => {}
    }
    (accepted, token)
}

struct Row<'a> {
    p: &'a [f32],
    q: Option<&'a [f32]>,
    x: f32,
    row: u32,
    tp: f32,
    tq: f32,
    seed: u64,
}
/// `spec_verify_rows`: thread t = 0..256 walks v = t, t + 256, ... for the
/// normalisers (a, and b on draft rows), `block_max_sum`; again for the
/// winner, `block_best`; thread 0 finishes.
fn single_block(r: &Row<'_>) -> ((bool, i32), MaxSum, MaxSum, Winner) {
    let vocab = r.p.len();
    let (mut sa, mut sb) = (vec![NEG; 256], vec![NEG; 256]);
    for t in 0..256 {
        for v in (t..vocab).step_by(256) {
            if r.p[v].is_finite() {
                sa[t] = max_sum(sa[t], (r.p[v] / r.tp, 1.));
            }
            if let Some(q) = r.q {
                if q[v].is_finite() {
                    sb[t] = max_sum(sb[t], (q[v] / r.tq, 1.));
                }
            }
        }
    }
    let a = block_max_sum(&sa);
    let b = if r.q.is_some() { block_max_sum(&sb) } else { NEG };
    let mut w = vec![NONE; 256];
    for (t, wt) in w.iter_mut().enumerate() {
        for v in (t..vocab).step_by(256) {
            *wt = entry(*wt, r.p[v], r.q.map(|q| q[v]), v, r.row, r.tp, r.tq, a, b, r.seed);
        }
    }
    let pick = block_best(&w);
    (finish(pick, r.p, r.q, r.x, r.row, r.tp, r.tq, a, b, r.seed), a, b, pick)
}
/// The split: `spec_verify_norm` (8 one-warp blocks per row and p / q:
/// lane l of warp w walks v = 32 w + l, + 256, ...; its shuffle tree), the
/// in-order fold of the 8 warp results (`spec_norm`), `parts` blocks over
/// contiguous id ranges for the winner (each `block_best`), the parts'
/// reduction and the finish.
fn split(r: &Row<'_>, parts: usize) -> ((bool, i32), MaxSum, MaxSum, Winner) {
    let vocab = r.p.len();
    let norm = |src: &[f32], t: f32| -> MaxSum {
        let warps: Vec<MaxSum> = (0..8)
            .map(|warp| {
                let lanes: Vec<MaxSum> = (0..32)
                    .map(|lane| {
                        let mut a = NEG;
                        let mut v = warp * 32 + lane;
                        while v < vocab {
                            if src[v].is_finite() {
                                a = max_sum(a, (src[v] / t, 1.));
                            }
                            v += 256;
                        }
                        a
                    })
                    .collect();
                warp_tree(lanes, max_sum)
            })
            .collect();
        let mut t = warps[0];
        for &w in &warps[1..] {
            t = max_sum(t, w);
        }
        t
    };
    let (a, b) = match r.q {
        Some(q) => (norm(r.p, r.tp), norm(q, r.tq)),
        None => (NEG, NEG),
    };
    let chunk = vocab.div_ceil(parts);
    let winners: Vec<Winner> = (0..parts)
        .map(|part| {
            let (begin, end) = (part * chunk, ((part + 1) * chunk).min(vocab));
            let mut w = vec![NONE; 256];
            for (t, wt) in w.iter_mut().enumerate() {
                let mut v = begin + t;
                while v < end {
                    *wt = entry(*wt, r.p[v], r.q.map(|q| q[v]), v, r.row, r.tp, r.tq, a, b, r.seed);
                    v += 256;
                }
            }
            block_best(&w)
        })
        .collect();
    let mut w = vec![NONE; 256];
    for (i, &part) in winners.iter().enumerate() {
        w[i % 256] = best(w[i % 256], part);
    }
    let pick = block_best(&w);
    (finish(pick, r.p, r.q, r.x, r.row, r.tp, r.tq, a, b, r.seed), a, b, pick)
}

fn bits(m: MaxSum) -> (u32, u32) {
    (m.0.to_bits(), m.1.to_bits())
}

/// Random rows (and the edge cases the kernels handle: -inf entries in p
/// and q, P <= Q everywhere, a NaN in p, an id outside the vocabulary, a
/// bonus row at T < 1): the split equals the single block bit for bit at
/// every block count. On the bonus row the single block's a is folded but
/// never used; only the result is compared there.
#[test]
fn split_matches_the_single_block_bit_for_bit() {
    let mut rng = StdRng::seed_from_u64(20_261_212);
    let mut checked = 0;
    let (mut accepts, mut residuals) = (0, 0);
    for case in 0..48usize {
        let vocab = if case % 12 == 0 { 129_280 } else { 4096 + 37 * (case % 5) };
        let mut p: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..6.)).collect();
        let mut q: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..6.)).collect();
        match case % 8 {
            1 => {
                for v in (0..vocab).step_by(7) {
                    p[v] = f32::NEG_INFINITY;
                    q[(v + 3) % vocab] = f32::NEG_INFINITY;
                }
            }
            2 => q.clone_from(&p), // P == Q: the residual is empty, the draft is kept
            3 => p[vocab / 3] = f32::NAN,
            4 => {
                // a peaked target
                p[11] = 30.;
            }
            _ => {}
        }
        let x = match case % 8 {
            5 => vocab as f32 + 3., // invalid draft id
            _ => rng.gen_range(0..vocab) as f32,
        };
        let (tp, tq) = ([1.0f32, 0.7, 1.3][case % 3], [1.0f32, 0.5, 0.9][case % 3]);
        let seed = rng.gen::<u64>();
        for bonus in [false, true] {
            let r = Row { p: &p, q: (!bonus).then_some(&q[..]), x, row: (case % 5) as u32, tp, tq, seed };
            let (want, wa, wb, wpick) = single_block(&r);
            for parts in [1usize, 2, 3, 7, 32, 64, 256] {
                let (got, ga, gb, gpick) = split(&r, parts);
                assert_eq!(got, want, "case {case} bonus {bonus} parts {parts}");
                assert_eq!((gpick.0.to_bits(), gpick.1), (wpick.0.to_bits(), wpick.1), "winner, case {case}");
                if !bonus {
                    assert_eq!((bits(ga), bits(gb)), (bits(wa), bits(wb)), "normalisers, case {case}");
                }
                checked += 1;
            }
            if !bonus && want.1 >= 0 {
                accepts += usize::from(want.0);
                residuals += usize::from(!want.0 && want.1 != x as i32);
            }
        }
    }
    eprintln!("split vs single block: {checked} (row, parts) cases equal; draft rows accepted {accepts}, residual draws {residuals}");
    assert!(accepts > 0 && residuals > 0, "the cases exercise both outcomes");
}

/// Why the normaliser keeps the per-thread order: continuing the owner's 256
/// thread states over the second half reproduces the single block's (max,
/// sum) bit for bit; combining two per-half block results (the "exchange
/// two partial sums" design of the ledger's lever table) does not on some
/// rows. (The residual over a peer half would also need the drafter's q
/// there, which only the drafter's device holds: the same bytes as today's
/// gather.)
#[test]
fn the_normaliser_needs_the_thread_order_not_two_partial_sums() {
    const VOCAB: usize = 129_280;
    let half = VOCAB / 2;
    let mut rng = StdRng::seed_from_u64(42);
    let fold = |row: &[f32], range: std::ops::Range<usize>, mut st: Vec<MaxSum>| {
        for v in range {
            if row[v].is_finite() {
                st[v % 256] = max_sum(st[v % 256], (row[v], 1.));
            }
        }
        st
    };
    let (mut continued, mut two) = (0, 0);
    let rows = 24;
    for _ in 0..rows {
        let row: Vec<f32> = (0..VOCAB).map(|_| rng.gen_range(-12f32..18.)).collect();
        let full = block_max_sum(&fold(&row, 0..VOCAB, vec![NEG; 256]));
        let home = fold(&row, 0..half, vec![NEG; 256]);
        let resumed = block_max_sum(&fold(&row, half..VOCAB, home.clone()));
        let partial = max_sum(block_max_sum(&home), block_max_sum(&fold(&row, half..VOCAB, vec![NEG; 256])));
        continued += usize::from(bits(resumed) != bits(full));
        two += usize::from(bits(partial) != bits(full));
    }
    eprintln!("normaliser over {rows} rows: thread-state continuation differs in {continued}, two partial sums in {two}");
    assert_eq!(continued, 0);
    assert!(two > 0, "two partial sums should round differently from the kernel's order on some rows");
}

#[test]
fn parse_encode_and_runtime_switch() {
    assert_eq!(parse(None), Ok(None));
    assert_eq!(parse(Some("")), Ok(None));
    assert_eq!(parse(Some("0")), Ok(None));
    assert_eq!(parse(Some("1")), Ok(Some(1)));
    assert_eq!(parse(Some("32")), Ok(Some(32)));
    assert_eq!(parse(Some("256")), Ok(Some(256)));
    for bad in ["257", "-1", "+1", " 1", "1.5", "on", "x"] {
        assert!(parse(Some(bad)).is_err(), "{bad}");
    }
    assert_eq!((encode(None), encode(Some("0")), encode(Some("64"))), (0, 0, 64));
    let _guard = crate::runtime_flags::test_lock();
    let boot = parts();
    crate::runtime_flags::SPEC_VERIFY_SPLIT.set(Some(encode(Some("48"))));
    assert_eq!(parts(), Some(48));
    crate::runtime_flags::SPEC_VERIFY_SPLIT.set(Some(encode(Some("0"))));
    assert_eq!(parts(), None);
    crate::runtime_flags::SPEC_VERIFY_SPLIT.set(None);
    assert_eq!(parts(), boot);
}
