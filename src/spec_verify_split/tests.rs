//! `WW_SPEC_VERIFY_SPLIT` (CPU): models of `spec_verify_rows` (one 256-thread
//! block per row) and of the split (`spec_verify_norm` / `spec_verify_part` /
//! `spec_verify_finish`), each written in its kernel's own index arithmetic
//! and reduction order (Rust `exp` / `ln`, the kernels' Philox keys), must
//! agree bit for bit on the normalisers, the residual / bonus winner, the
//! acceptance and the token, for every block count; and the reasons the
//! order matters (a per-half partial-sum design would not be exact). The
//! normaliser levers (`WW_SPEC_VERIFY_PREFETCH`, `WW_SPEC_VERIFY_HOIST_Q`):
//! the same fold order, the same warp-state buffer, the same results.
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
/// Review F2: `spec_norm_unusable`.
fn unusable(a: MaxSum, b: MaxSum) -> bool {
    !(a.0 < f32::INFINITY && b.0 < f32::INFINITY && a.1.is_finite() && b.1.is_finite())
}
/// Review F2: `spec_verify_fallback`, the draw from P with the residual key
/// (thread t walks v = t, t + 256, ...; `block_best`).
fn fallback(p: &[f32], row: u32, tp: f32, seed: u64) -> Winner {
    let mut w = vec![NONE; 256];
    for (t, wt) in w.iter_mut().enumerate() {
        for v in (t..p.len()).step_by(256) {
            let s = p[v];
            if s.is_nan() || s == f32::INFINITY {
                *wt = best(*wt, (0., -1));
                continue;
            }
            if s == f32::NEG_INFINITY {
                continue;
            }
            let u = uniform([v as u32, row, 1, 0], seed);
            let noise = (-u.ln()).ln();
            let g = if tp >= 1. { s / tp - noise } else { s - tp * noise };
            *wt = best(*wt, (g, if g.is_finite() { v as i32 } else { -1 }));
        }
    }
    block_best(&w)
}
/// Both kernels after their winner reduction: the fallback pick replaces the
/// residual winner on a draft row with an unusable normaliser.
fn checked_pick(pick: Winner, r: &Row<'_>, a: MaxSum, b: MaxSum) -> Winner {
    if r.q.is_some() && unusable(a, b) {
        fallback(r.p, r.row, r.tp, r.seed)
    } else {
        pick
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
            } else if !unusable(a, b) {
                let xs = x as usize;
                let px = if p[xs].is_finite() { (p[xs] / tp - a.0).exp() / a.1 } else { 0. };
                let qx = if q[xs].is_finite() { (q[xs] / tq - b.0).exp() / b.1 } else { 0. };
                let u = uniform([row, 0, 2, 0], seed);
                accepted = px.is_finite() && qx.is_finite() && u * qx < px;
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
    let pick = checked_pick(block_best(&w), r, a, b);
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
    let (result, pick) = split_from(r, parts, a, b);
    (result, a, b, pick)
}
/// The split after the normalisers: the residual / bonus winner over `parts`
/// contiguous ranges, the parts' reduction and the finish, given (a, b).
fn split_from(r: &Row<'_>, parts: usize, a: MaxSum, b: MaxSum) -> ((bool, i32), Winner) {
    let vocab = r.p.len();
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
    let pick = checked_pick(block_best(&w), r, a, b);
    (finish(pick, r.p, r.q, r.x, r.row, r.tp, r.tq, a, b, r.seed), pick)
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

/// Review F2: at tp = 1e-40 (and tq = tp x 0.9) s / tp overflows, both
/// normalisers are unusable. The draft row rejects and commits the target's
/// argmax, never the draft token; the split agrees bit for bit at every
/// block count; tp = 1e-30 (finite) still accepts or rejects normally; the
/// reference (`spec_sampling::reference::verify_row`) gives the same result.
#[test]
fn a_tiny_temperature_rejects_the_draft_and_commits_the_target_token() {
    let mut rng = StdRng::seed_from_u64(1e-40f32.to_bits().into());
    for case in 0..12usize {
        let vocab = 4096 + 37 * case;
        let p: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..20.)).collect();
        let q: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..20.)).collect();
        let argmax = (0..vocab).fold(0, |m, v| if p[v] > p[m] { v } else { m });
        let x = ((argmax + 1 + case) % vocab) as f32; // a draft that is not the argmax
        let seed = rng.gen::<u64>();
        let (tp, tq) = (1e-40f32, 1e-40f32 * 0.9);
        let r = Row { p: &p, q: Some(&q), x, row: case as u32, tp, tq, seed };
        let (want, a, b, _) = single_block(&r);
        assert!(unusable(a, b), "case {case}: {a:?} {b:?}");
        assert_eq!(want, (false, argmax as i32), "case {case}: draft {x}");
        for parts in [1usize, 7, 32, 256] {
            assert_eq!(split(&r, parts).0, want, "case {case} parts {parts}");
        }
        let reference = crate::model::spec_sampling::reference::verify_row(&p, tp, Some((&q, tq, x as u32)), seed, case as u32);
        assert_eq!(reference, Some((false, argmax as u32)), "reference, case {case}");
    }
    // A finite tp / tq: the normalisers stay usable.
    let p: Vec<f32> = (0..4096).map(|v| (v % 97) as f32 * 0.1).collect();
    let r = Row { p: &p, q: Some(&p), x: 96., row: 0, tp: 1e-30, tq: 1e-30, seed: 7 };
    let (_, a, b, _) = single_block(&r);
    assert!(!unusable(a, b));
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

// ---- `WW_SPEC_VERIFY_HOIST_Q` / `WW_SPEC_VERIFY_PREFETCH` (e1 / e2) ----

/// One lane of `spec_verify_norm_x<Which, Prefetch>` (and, at depth 0, of
/// `spec_verify_norm`): ids v = 32 warp + lane, + 256, ...; with a depth D
/// the main loop runs while v + 256 (D - 1) < vocab, loads D entries, then
/// folds them in order; the rest takes the plain loop. `visit` sees every
/// folded id in fold order.
fn lane_fold(src: &[f32], t: f32, warp: usize, lane: usize, depth: usize, visit: &mut dyn FnMut(usize)) -> MaxSum {
    let vocab = src.len();
    let mut a = NEG;
    let mut v = warp * 32 + lane;
    if depth > 0 {
        while v + (depth - 1) * 256 < vocab {
            let loaded: Vec<f32> = (0..depth).map(|i| src[v + i * 256]).collect();
            for (i, s) in loaded.into_iter().enumerate() {
                visit(v + i * 256);
                if s.is_finite() {
                    a = max_sum(a, (s / t, 1.));
                }
            }
            v += depth * 256;
        }
    }
    while v < vocab {
        visit(v);
        if src[v].is_finite() {
            a = max_sum(a, (src[v] / t, 1.));
        }
        v += 256;
    }
    a
}

/// A normaliser launch into `warps` (rows x 2 x 8 states, the split's
/// layout): `which` = None is the both-halves grid (y = 2 x rows: row =
/// y >> 1, half = y & 1), Some(0) the p half, Some(1) the q half (y = rows).
/// Rows at or past `rows_q` (the bonus row) store {-inf, 0}. `p` and `q`
/// hold `vocab` entries per row.
#[allow(clippy::too_many_arguments)]
fn norm_launch(
    which: Option<usize>,
    depth: usize,
    rows: usize,
    rows_q: usize,
    p: &[f32],
    q: &[f32],
    vocab: usize,
    (tp, tq): (f32, f32),
    warps: &mut [MaxSum],
) {
    let grid_y = if which.is_none() { 2 * rows } else { rows };
    for y in 0..grid_y {
        let (row, half) = match which {
            None => (y >> 1, y & 1),
            Some(h) => (y, h),
        };
        for warp in 0..8 {
            let out = (row * 2 + half) * 8 + warp;
            if row >= rows_q {
                warps[out] = NEG;
                continue;
            }
            let (src, t) = if half == 0 { (&p[row * vocab..][..vocab], tp) } else { (&q[row * vocab..][..vocab], tq) };
            let lanes: Vec<MaxSum> = (0..32).map(|lane| lane_fold(src, t, warp, lane, depth, &mut |_| {})).collect();
            warps[out] = warp_tree(lanes, max_sum);
        }
    }
}

/// `spec_norm`: the in-order fold of a row's 8 warp states.
fn spec_norm(w: &[MaxSum]) -> MaxSum {
    w[1..8].iter().fold(w[0], |t, &x| max_sum(t, x))
}

/// The prefetching lane folds exactly the plain lane's ids in the plain
/// order, for both depths and for vocabularies around the main loop's
/// bounds (shorter than one stride, exact multiples of 256 D, one past).
#[test]
fn prefetch_lane_visits_the_plain_ids_in_order() {
    let mut vocabs = vec![1usize, 31, 255, 256, 257, 4096, 4133, 129_280];
    for d in [8usize, 16] {
        for k in [1usize, 2, 3] {
            vocabs.extend([256 * d * k - 1, 256 * d * k, 256 * d * k + 1, 256 * d * k + 200]);
        }
    }
    let mut checked = 0;
    for &vocab in &vocabs {
        let src = vec![0f32; vocab];
        for warp in 0..8 {
            for lane in [0usize, 1, 17, 31] {
                let mut plain = Vec::new();
                lane_fold(&src, 1., warp, lane, 0, &mut |v| plain.push(v));
                let want: Vec<usize> = (warp * 32 + lane..vocab).step_by(256).collect();
                assert_eq!(plain, want, "plain walk, vocab {vocab}");
                for depth in [8usize, 16] {
                    let mut got = Vec::new();
                    lane_fold(&src, 1., warp, lane, depth, &mut |v| got.push(v));
                    assert_eq!(got, want, "vocab {vocab} warp {warp} lane {lane} depth {depth}");
                    checked += 1;
                }
            }
        }
    }
    eprintln!("prefetch lane walk: {checked} (vocab, warp, lane, depth) walks equal to the plain walk");
}

/// The warp-state buffer the split's later kernels read is bit-identical
/// whether the normalisers run as one both-halves launch at depth 0 (today's
/// `spec_verify_norm`), at depth 8 or 16, or hoisted (the q half launched
/// first, the p half at verification, each at any depth, into a buffer that
/// starts as NaN so every slot must be written). Row counts 1..=9, 17, 64,
/// 70 (past the old grid z limit); random rows with -inf, +inf and NaN
/// entries; three (T, tq) pairs.
#[test]
fn hoisted_and_prefetched_normalisers_match_the_plain_launch_bit_for_bit() {
    let mut rng = StdRng::seed_from_u64(20_261_213);
    let mut buffers = 0;
    let row_counts = [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 17, 64, 70];
    for (case, &rows) in row_counts.iter().enumerate() {
        let vocab = if rows <= 5 && case % 2 == 0 { 129_280 } else { [4133usize, 256 * 16 * 2, 300][case % 3] };
        let rows_q = rows - 1;
        let mut p: Vec<f32> = (0..rows * vocab).map(|_| rng.gen_range(-8f32..8.)).collect();
        let mut q: Vec<f32> = (0..rows_q.max(1) * vocab).map(|_| rng.gen_range(-8f32..8.)).collect();
        for v in (0..p.len()).step_by(11) {
            p[v] = f32::NEG_INFINITY;
        }
        for v in (5..q.len()).step_by(13) {
            q[v] = f32::NEG_INFINITY;
        }
        p[vocab / 2] = f32::NAN;
        q[7] = f32::INFINITY;
        let key = |w: &[MaxSum]| w.iter().map(|&m| bits(m)).collect::<Vec<_>>();
        for temps in [(1.0f32, 1.0f32), (0.7, 0.5), (1.3, 0.9)] {
            let mut want = vec![(f32::NAN, f32::NAN); rows * 16];
            norm_launch(None, 0, rows, rows_q, &p, &q, vocab, temps, &mut want);
            for depth in [8usize, 16] {
                let mut got = vec![(f32::NAN, f32::NAN); rows * 16];
                norm_launch(None, depth, rows, rows_q, &p, &q, vocab, temps, &mut got);
                assert_eq!(key(&got), key(&want), "both halves, rows {rows} vocab {vocab} depth {depth}");
                buffers += 1;
            }
            if rows_q == 0 {
                continue; // nothing is hoisted without a drafted row
            }
            for q_depth in [0usize, 8, 16] {
                for p_depth in [0usize, 8, 16] {
                    let mut got = vec![(f32::NAN, f32::NAN); rows * 16];
                    norm_launch(Some(1), q_depth, rows, rows_q, &p, &q, vocab, temps, &mut got);
                    norm_launch(Some(0), p_depth, rows, rows_q, &p, &q, vocab, temps, &mut got);
                    assert_eq!(key(&got), key(&want), "hoisted, rows {rows} vocab {vocab} q {q_depth} p {p_depth}");
                    buffers += 1;
                }
            }
        }
    }
    eprintln!("normaliser buffers: {buffers} prefetched / hoisted arms equal to the plain launch");
}

/// End to end: the split fed with prefetched or hoisted normalisers (a
/// `norm_launch` buffer folded by `spec_norm`) gives the single block's
/// normalisers, winner, acceptance and token bit for bit, at 1, 64 and 256
/// blocks per row, on drafted and bonus rows.
#[test]
fn split_with_normaliser_levers_matches_the_single_block() {
    let mut rng = StdRng::seed_from_u64(20_261_214);
    let mut checked = 0;
    for case in 0..12usize {
        let vocab = if case % 4 == 0 { 129_280 } else { 4096 + 37 * case };
        let p: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..6.)).collect();
        let mut q: Vec<f32> = (0..vocab).map(|_| rng.gen_range(-6f32..6.)).collect();
        if case % 6 == 1 {
            q.clone_from(&p);
        }
        let x = rng.gen_range(0..vocab) as f32;
        let (tp, tq) = ([1.0f32, 0.7, 1.3][case % 3], [1.0f32, 0.5, 0.9][case % 3]);
        let seed = rng.gen::<u64>();
        // Row 0 drafted, row 1 the bonus row (its p is the same row here).
        let p2: Vec<f32> = p.iter().chain(p.iter()).copied().collect();
        for (hoist, depth) in [(false, 0usize), (false, 8), (false, 16), (true, 0), (true, 8), (true, 16)] {
            let mut warps = vec![(f32::NAN, f32::NAN); 2 * 16];
            if hoist {
                norm_launch(Some(1), depth, 2, 1, &p2, &q, vocab, (tp, tq), &mut warps);
                norm_launch(Some(0), depth, 2, 1, &p2, &q, vocab, (tp, tq), &mut warps);
            } else {
                norm_launch(None, depth, 2, 1, &p2, &q, vocab, (tp, tq), &mut warps);
            }
            for bonus in [false, true] {
                let row = usize::from(bonus);
                let r = Row { p: &p, q: (!bonus).then_some(&q[..]), x, row: row as u32, tp, tq, seed };
                let (want, wa, wb, wpick) = single_block(&r);
                let (a, b) = (spec_norm(&warps[row * 16..][..8]), spec_norm(&warps[row * 16 + 8..][..8]));
                if !bonus {
                    assert_eq!((bits(a), bits(b)), (bits(wa), bits(wb)), "case {case} hoist {hoist} depth {depth}");
                }
                for parts in [1usize, 64, 256] {
                    let (got, gpick) = split_from(&r, parts, a, b);
                    assert_eq!(got, want, "case {case} bonus {bonus} hoist {hoist} depth {depth} parts {parts}");
                    assert_eq!((gpick.0.to_bits(), gpick.1), (wpick.0.to_bits(), wpick.1));
                    checked += 1;
                }
            }
        }
    }
    eprintln!("split with normaliser levers: {checked} (case, row, arm, parts) results equal to the single block");
}

#[test]
fn normaliser_flags_parse_and_encode() {
    assert_eq!(parse_hoist(None), Ok(false));
    assert_eq!(parse_hoist(Some("")), Ok(false));
    assert_eq!(parse_hoist(Some("0")), Ok(false));
    assert_eq!(parse_hoist(Some("1")), Ok(true));
    for bad in ["2", "true", " 1", "-1"] {
        assert!(parse_hoist(Some(bad)).is_err(), "{bad}");
    }
    assert_eq!((encode_hoist(None), encode_hoist(Some("1"))), (0, 1));
    assert_eq!(parse_prefetch(None), Ok(0));
    assert_eq!(parse_prefetch(Some("")), Ok(0));
    for (s, n) in [("0", 0), ("8", 8), ("16", 16)] {
        assert_eq!(parse_prefetch(Some(s)), Ok(n));
        assert_eq!(encode_prefetch(Some(s)), u64::from(n));
    }
    for bad in ["4", "32", "+8", " 8", "8.0", "-8", "x"] {
        assert!(parse_prefetch(Some(bad)).is_err(), "{bad}");
    }
}
