//! `WW_SPLIT_ARGMAX` (docs/notes/split-argmax-2026-12-07.md): keep the
//! tensor-parallel vocabulary head's two output halves on the GPUs that
//! computed them and select the target token from per-half candidates.
//!
//! Today `ds_tp_project` copies the peer's logits half (rows x 64,640 fp32,
//! 2.3 MB at C1, ~11 MB at C6) to the owner, interleaves it and runs
//! `score_parts` + `finish_parts` (`native/sample.cu`) over the full rows.
//! The winner rule `best` is a total order on (value desc, id asc) over
//! finite scores with an absorbing invalid id for any non-finite score, so
//! the selected id is a function of the row's multiset of (score, id) pairs
//! and not of how the reduction is partitioned. With the flag each GPU
//! reduces its half with global ids (and, for sampled rows, the same Gumbel
//! key: the global id and the row), only the peer's 253 winners per row
//! (8 bytes each) cross the link, and `finish_split` merges both lists.
//!
//! Values: unset, empty or `0` (off, today's path), `1` (greedy and sampled
//! rows select split), `greedy` (sampled rows gather the full logits first
//! and select as today; counted in `split_argmax_fallback_sampled`).
use anyhow::{bail, Result};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    /// Greedy and sampled (Gumbel-max) rows select split.
    All,
    /// Only greedy rows select split; sampled rows gather (fallback).
    Greedy,
}

impl Mode {
    pub(crate) fn on(self) -> bool {
        self != Mode::Off
    }
    /// The runtime-flag cell encoding (`runtime_flags::SPLIT_ARGMAX`).
    pub(crate) fn code(self) -> u64 {
        match self {
            Mode::Off => 0,
            Mode::All => 1,
            Mode::Greedy => 2,
        }
    }
    pub(crate) fn from_code(code: u64) -> Self {
        match code {
            1 => Mode::All,
            2 => Mode::Greedy,
            _ => Mode::Off,
        }
    }
}

pub(crate) fn parse(value: Option<&str>) -> Result<Mode> {
    Ok(match value {
        None | Some("" | "0") => Mode::Off,
        Some("1") => Mode::All,
        Some("greedy") => Mode::Greedy,
        Some(other) => bail!("WW_SPLIT_ARGMAX must be 0, 1 or greedy (got {other:?})"),
    })
}

static MODE: OnceLock<Mode> = OnceLock::new();

/// Validate `WW_SPLIT_ARGMAX` at boot (an invalid value is a startup
/// error) and return the boot line when it is on.
pub(crate) fn configured() -> Result<Option<String>> {
    let mode = parse(crate::env::var("WW_SPLIT_ARGMAX").ok().as_deref())?;
    let mode = *MODE.get_or_init(|| mode);
    Ok(boot_line(mode))
}

fn boot_line(mode: Mode) -> Option<String> {
    match mode {
        Mode::Off => None,
        Mode::All => Some("split argmax: on (greedy and sampled rows select from per-half candidates)".into()),
        Mode::Greedy => Some(
            "split argmax: greedy (greedy rows select from per-half candidates, sampled rows gather the logits)".into(),
        ),
    }
}

pub(crate) fn mode() -> Mode {
    if let Some(code) = crate::runtime_flags::SPLIT_ARGMAX.get() {
        return Mode::from_code(code);
    }
    *MODE.get_or_init(|| parse(crate::env::var("WW_SPLIT_ARGMAX").ok().as_deref()).unwrap_or(Mode::Off))
}

/// How one session's selection over split logits runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
    /// Per-half candidates, merged on the owner.
    Split,
    /// Gather the full logits on the owner, then today's selection.
    Gather,
}

/// Per session and step: greedy rows always split; sampled rows split only
/// in mode `1` (`ds4_sample` is a Gumbel-max per column, no softmax or
/// top-p over the row, so it is partition-invariant too).
pub(crate) fn path(mode: Mode, temperature: f32) -> Path {
    if temperature != 0. && mode == Mode::Greedy {
        Path::Gather
    } else {
        Path::Split
    }
}

/// One step's batched selections: which sessions (indices into the step's
/// targets) share one `ds4_split_select_batch` call. `members[i]` is
/// `Some((head, rows))` for a session whose logits are split by head pass
/// `head` (any key identifying the shared halves) and whose path is
/// `Path::Split`, `None` for any other session (full logits, the `greedy`
/// gather, an error). Sessions keep their order; a head pass whose sessions
/// exceed `max_sessions` or `max_rows` continues in a further call.
pub(crate) fn batch_groups(members: &[Option<(usize, usize)>], max_sessions: usize, max_rows: usize) -> Vec<Vec<usize>> {
    let mut heads: Vec<usize> = Vec::new();
    for &(head, _) in members.iter().flatten() {
        if !heads.contains(&head) {
            heads.push(head);
        }
    }
    let mut groups = Vec::new();
    for head in heads {
        let mut group: Vec<usize> = Vec::new();
        let mut rows = 0;
        for (i, m) in members.iter().enumerate() {
            let Some((h, n)) = *m else { continue };
            if h != head {
                continue;
            }
            if !group.is_empty() && (group.len() == max_sessions || rows + n > max_rows) {
                groups.push(std::mem::take(&mut group));
                rows = 0;
            }
            group.push(i);
            rows += n;
        }
        if !group.is_empty() {
            groups.push(group);
        }
    }
    groups
}

static HEADS: AtomicU64 = AtomicU64::new(0);
static FULL_HEADS: AtomicU64 = AtomicU64::new(0);
static SELECTS: AtomicU64 = AtomicU64::new(0);
static FALLBACK_SAMPLED: AtomicU64 = AtomicU64::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn count_head(split: bool) {
    if split { &HEADS } else { &FULL_HEADS }.fetch_add(1, Relaxed);
}
/// One batched selection call covering `sessions` per-session selections.
pub(crate) fn count_batch(sessions: usize) {
    BATCHES.fetch_add(1, Relaxed);
    SELECTS.fetch_add(sessions as u64, Relaxed);
}
pub(crate) fn count_select(path: Path) {
    match path {
        Path::Split => &SELECTS,
        Path::Gather => &FALLBACK_SAMPLED,
    }
    .fetch_add(1, Relaxed);
}

/// `/metrics` fields (flattened); present only with the flag on.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// Target head passes whose logits stayed split (no logits return wire).
    pub(crate) split_argmax_steps: u64,
    /// Target head passes that ran today's gathered projection with the flag
    /// on (first call / weight upload, prompt chunks, full-weight decode).
    pub(crate) split_argmax_full_heads: u64,
    /// Per-session selections merged from per-half candidates.
    pub(crate) split_argmax_selects: u64,
    /// Selection calls (one peer launch, one copy, one merge each); with the
    /// step's sessions batched, one per head pass.
    pub(crate) split_argmax_batches: u64,
    /// Per-session sampled selections that gathered the logits (`greedy`).
    pub(crate) split_argmax_fallback_sampled: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    mode().on().then(|| Stats {
        split_argmax_steps: HEADS.load(Relaxed),
        split_argmax_full_heads: FULL_HEADS.load(Relaxed),
        split_argmax_selects: SELECTS.load(Relaxed),
        split_argmax_batches: BATCHES.load(Relaxed),
        split_argmax_fallback_sampled: FALLBACK_SAMPLED.load(Relaxed),
    })
}

/// Host model of `native/sample.cu`'s reductions, for the merge-rule tests.
#[cfg(test)]
pub(crate) mod model {
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Winner {
        pub(crate) value: f32,
        pub(crate) id: i32,
    }
    pub(crate) const IDENTITY: Winner = Winner { value: f32::NEG_INFINITY, id: i32::MAX };

    /// `best` (`native/sample.cu:9`).
    pub(crate) fn best(a: Winner, b: Winner) -> Winner {
        if a.id < 0 || b.id < 0 {
            return Winner { value: 0., id: -1 };
        }
        if b.value > a.value || (b.value == a.value && b.id < a.id) { b } else { a }
    }

    /// The negative control: larger id on equal values.
    pub(crate) fn wrong_tie(a: Winner, b: Winner) -> Winner {
        if a.id < 0 || b.id < 0 {
            return Winner { value: 0., id: -1 };
        }
        if b.value >= a.value { b } else { a }
    }

    /// `warp_best`: `__shfl_down_sync` tree; lanes past 31 read their own value.
    fn warp(lanes: &mut [Winner; 32]) {
        let mut d = 16;
        while d > 0 {
            let before = *lanes;
            for (l, lane) in lanes.iter_mut().enumerate() {
                let n = if l + d < 32 { before[l + d] } else { before[l] };
                *lane = best(*lane, n);
            }
            d /= 2;
        }
    }

    /// `block_best` over 256 thread values (8 warps, then warp 0 over the 8).
    pub(crate) fn block(values: &[Winner; 256]) -> Winner {
        let mut warps = [IDENTITY; 32];
        for (w, chunk) in values.chunks_exact(32).enumerate() {
            let mut lanes: [Winner; 32] = chunk.try_into().unwrap();
            warp(&mut lanes);
            warps[w] = lanes[0];
        }
        warp(&mut warps);
        warps[0]
    }

    /// `score_parts<false>` over `cols` columns starting at global id `offset`.
    pub(crate) fn score_parts(scores: &[f32], offset: i32) -> Vec<Winner> {
        scores
            .chunks(256)
            .enumerate()
            .map(|(b, chunk)| {
                let mut v = [IDENTITY; 256];
                for (t, &s) in chunk.iter().enumerate() {
                    let id = offset + (b * 256 + t) as i32;
                    v[t] = Winner { value: s, id: if s.is_finite() { id } else { -1 } };
                }
                block(&v)
            })
            .collect()
    }

    /// A `finish_parts`-style block over a list (thread t takes i = t, t+256, ...).
    fn finish(parts: &[Winner]) -> Winner {
        let mut v = [IDENTITY; 256];
        for (i, &p) in parts.iter().enumerate() {
            v[i % 256] = best(v[i % 256], p);
        }
        block(&v)
    }

    /// `ds4_argmax` of one row: the id as the kernel writes it (-1 if any
    /// score is non-finite).
    pub(crate) fn full(row: &[f32]) -> i32 {
        finish(&score_parts(row, 0)).id
    }

    /// `ds4_split_select` of one row split at `half`, merged with `merge`.
    pub(crate) fn split_with(row: &[f32], half: usize, merge: fn(Winner, Winner) -> Winner) -> i32 {
        let home = finish(&score_parts(&row[..half], 0));
        let peer = finish(&score_parts(&row[half..], half as i32));
        merge(home, peer).id
    }

    pub(crate) fn split(row: &[f32], half: usize) -> i32 {
        split_with(row, half, best)
    }

    /// `score_rows`' session lookup for compact row `r` (`first` = the
    /// sessions' first compact rows, ascending, `first[0]` = 0): the
    /// session index and the row within it (the Gumbel key's row).
    pub(crate) fn session_of(first: &[i32], r: i32) -> (usize, i32) {
        let mut k = 0;
        while k + 1 < first.len() && first[k + 1] <= r {
            k += 1;
        }
        (k, r - first[k])
    }

    /// `ds4_split_select_batch` (greedy rows) over halves `home` / `peer`
    /// ([n, half] each, row-major) for sessions `(src_row, rows)`: the ids
    /// in compact order (session 0's rows, then session 1's, ...).
    pub(crate) fn split_batch(home: &[f32], peer: &[f32], half: usize, sessions: &[(usize, usize)]) -> Vec<i32> {
        let mut first = Vec::new();
        let mut total = 0;
        for &(_, rows) in sessions {
            first.push(total as i32);
            total += rows;
        }
        (0..total as i32)
            .map(|r| {
                let (k, local) = session_of(&first, r);
                let src = sessions[k].0 + local as usize;
                let h = finish(&score_parts(&home[src * half..(src + 1) * half], 0));
                let p = finish(&score_parts(&peer[src * half..(src + 1) * half], half as i32));
                best(h, p).id
            })
            .collect()
    }

    /// The specification: the first index of the maximum, -1 if any score
    /// is non-finite (+0 and -0 compare equal).
    pub(crate) fn reference(row: &[f32]) -> i32 {
        if row.iter().any(|v| !v.is_finite()) {
            return -1;
        }
        let mut at = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[at] {
                at = i;
            }
        }
        at as i32
    }
}

#[cfg(test)]
mod tests {
    use super::model::*;
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn bf(x: f32) -> f32 {
        half::bf16::from_f32(x).to_f32()
    }

    #[test]
    fn parse_accepts_off_on_and_greedy_only() {
        for off in [None, Some(""), Some("0")] {
            assert_eq!(parse(off).unwrap(), Mode::Off);
        }
        assert_eq!(parse(Some("1")).unwrap(), Mode::All);
        assert_eq!(parse(Some("greedy")).unwrap(), Mode::Greedy);
        for bad in ["2", "yes", "on", "GREEDY", " 1"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
        assert!(boot_line(Mode::Off).is_none());
        assert!(boot_line(Mode::All).unwrap().starts_with("split argmax: on"));
        assert!(boot_line(Mode::Greedy).unwrap().starts_with("split argmax: greedy"));
    }

    #[test]
    fn path_is_decided_per_session_by_temperature() {
        assert_eq!(path(Mode::All, 0.), Path::Split);
        assert_eq!(path(Mode::All, 0.7), Path::Split);
        assert_eq!(path(Mode::Greedy, 0.), Path::Split);
        assert_eq!(path(Mode::Greedy, 0.7), Path::Gather);
        assert_eq!(path(Mode::Greedy, 1.), Path::Gather);
    }

    #[test]
    fn best_is_an_order_on_finite_scores_with_an_absorbing_invalid_id() {
        let w = |value, id| Winner { value, id };
        // Equal values prefer the smaller id, in both argument orders.
        assert_eq!(best(w(1., 7), w(1., 3)), w(1., 3));
        assert_eq!(best(w(1., 3), w(1., 7)), w(1., 3));
        // +0 and -0 are equal values: the smaller id wins and keeps its sign.
        assert_eq!(best(w(0., 9), w(-0., 2)).id, 2);
        assert_eq!(best(w(-0., 2), w(0., 9)).id, 2);
        // The identity loses to every finite candidate (a finite value > -inf).
        assert_eq!(best(IDENTITY, w(-3e38, 5)), w(-3e38, 5));
        assert_eq!(best(w(-3e38, 5), IDENTITY), w(-3e38, 5));
        assert_eq!(best(IDENTITY, IDENTITY), IDENTITY);
        // An invalid id absorbs.
        assert_eq!(best(w(0., -1), w(5., 1)).id, -1);
        assert_eq!(best(w(5., 1), w(0., -1)).id, -1);
        // Associative and commutative on random triples with many ties.
        let mut r = Rng(0x9e3779b97f4a7c15);
        for _ in 0..20000 {
            let mut pick = || {
                let id = if r.below(50) == 0 { -1 } else { r.below(64) as i32 };
                w([-1., 0., -0., 1., 2.][r.below(5) as usize], id)
            };
            let (a, b, c) = (pick(), pick(), pick());
            if a.id >= 0 && a.id == b.id {
                continue; // one id has one score
            }
            assert_eq!(best(best(a, b), c).id, best(a, best(b, c)).id);
            assert_eq!(best(a, b).id, best(b, a).id);
        }
    }

    /// Random rows at the production half width with many ties (values from
    /// a small set, bf16-rounded like the MXFP8/BF16 head outputs), maxima
    /// placed in both halves, signed zeros, and sporadic NaN / +-inf.
    #[test]
    fn split_merge_equals_the_full_argmax_on_random_rows() {
        const HALF: usize = 64_640;
        let mut r = Rng(0x2545f4914f6cdd1d);
        let mut checked = 0;
        for case in 0..48 {
            let half = if case % 4 == 3 { 257 + r.below(700) as usize } else { HALF };
            let levels = 1 + r.below(6) as usize;
            let mut row: Vec<f32> = (0..2 * half)
                .map(|_| bf(r.below(levels as u64) as f32 * 0.37 - 1.))
                .collect();
            match case % 8 {
                // A tie of the maximum straddling the halves.
                0 | 1 => {
                    let top = bf(9.5);
                    for _ in 0..1 + r.below(4) {
                        let i = r.below(half as u64) as usize;
                        row[i] = top;
                        let j = half + r.below(half as u64) as usize;
                        row[j] = top;
                    }
                }
                // Signed zeros at the maximum.
                2 => {
                    for v in row.iter_mut() {
                        *v = -v.abs() - 1.;
                    }
                    let i = r.below(2 * half as u64) as usize;
                    let j = r.below(2 * half as u64) as usize;
                    row[i] = -0.;
                    row[j] = 0.;
                }
                // A non-finite score somewhere.
                3 => {
                    let i = r.below(2 * half as u64) as usize;
                    row[i] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][r.below(3) as usize];
                }
                // Values that only tie after bf16 rounding.
                4 => {
                    let i = r.below(half as u64) as usize;
                    let j = half + r.below(half as u64) as usize;
                    row[i] = bf(7.0 + 1e-3);
                    row[j] = bf(7.0 - 1e-3);
                    assert_eq!(row[i], row[j]);
                }
                _ => {}
            }
            let want = reference(&row);
            assert_eq!(full(&row), want, "case {case}: full kernel model");
            assert_eq!(split(&row, half), want, "case {case}: split merge");
            checked += 1;
        }
        assert_eq!(checked, 48);
    }

    /// Exhaustive small rows: every partition point gives the full winner.
    #[test]
    fn split_merge_is_partition_invariant_on_small_rows() {
        let mut r = Rng(7);
        for _ in 0..400 {
            let n = 2 + r.below(600) as usize;
            let row: Vec<f32> = (0..n)
                .map(|_| match r.below(40) {
                    0 => f32::NAN,
                    _ => [0., -0., 1., 2.][r.below(4) as usize],
                })
                .collect();
            let want = reference(&row);
            for half in [1, n / 2, n - 1, 1 + r.below(n as u64 - 1) as usize] {
                assert_eq!(split(&row, half), want, "n {n} half {half}");
            }
        }
    }

    /// The batched selection: several sessions' row ranges of one head
    /// pass (any order, gaps, one row or many) give, row for row, the
    /// per-session split selection and the full-row specification, and the
    /// kernel's session lookup maps every compact row to its own session
    /// and row within it (the Gumbel key the per-session call used).
    #[test]
    fn batched_selection_equals_per_session_on_multi_session_row_ranges() {
        let mut r = Rng(0xa076_1d64_78bd_642f);
        for case in 0..60 {
            let half = 1 + r.below(900) as usize;
            let n = 1 + r.below(40) as usize;
            let full: Vec<f32> = (0..n * 2 * half)
                .map(|_| match r.below(4000) {
                    0 => f32::NAN,
                    _ => bf([0., -0., 1., 2., 2.5][r.below(5) as usize]),
                })
                .collect();
            let (mut home, mut peer) = (Vec::new(), Vec::new());
            for row in full.chunks(2 * half) {
                home.extend_from_slice(&row[..half]);
                peer.extend_from_slice(&row[half..]);
            }
            // 1-6 sessions over disjoint ranges in a shuffled order.
            let mut cuts: Vec<usize> = (0..1 + r.below(6)).map(|_| r.below(n as u64 + 1) as usize).collect();
            cuts.extend([0, n]);
            cuts.sort_unstable();
            cuts.dedup();
            let mut sessions: Vec<(usize, usize)> = cuts.windows(2).map(|w| (w[0], w[1] - w[0])).collect();
            if case % 3 == 1 && sessions.len() > 1 {
                sessions.remove(r.below(sessions.len() as u64) as usize); // a gap
            }
            for i in (1..sessions.len()).rev() {
                sessions.swap(i, r.below(i as u64 + 1) as usize);
            }
            let got = split_batch(&home, &peer, half, &sessions);
            let mut at = 0;
            let mut first = Vec::new();
            for &(src, rows) in &sessions {
                first.push(at as i32);
                for local in 0..rows {
                    let row = &full[(src + local) * 2 * half..(src + local + 1) * 2 * half];
                    assert_eq!(got[at + local], split(row, half), "case {case}: batch vs per-session split");
                    assert_eq!(got[at + local], reference(row), "case {case}: batch vs specification");
                }
                at += rows;
            }
            assert_eq!(got.len(), at);
            for (k, &(_, rows)) in sessions.iter().enumerate() {
                for local in 0..rows as i32 {
                    assert_eq!(session_of(&first, first[k] + local), (k, local), "case {case}: session lookup");
                }
            }
        }
    }

    #[test]
    fn batch_groups_keep_order_and_split_only_at_the_bounds() {
        // Sessions 1 and 4 are not batched (full logits, `greedy` gather).
        let m = [Some((7, 8)), None, Some((7, 8)), Some((7, 8)), None, Some((7, 4)), Some((7, 8)), Some((7, 8))];
        assert_eq!(batch_groups(&m, 64, 512), vec![vec![0, 2, 3, 5, 6, 7]]);
        assert_eq!(batch_groups(&m, 4, 512), vec![vec![0, 2, 3, 5], vec![6, 7]]);
        assert_eq!(batch_groups(&m, 64, 20), vec![vec![0, 2], vec![3, 5, 6], vec![7]]);
        // Two head passes (two homes) never share a call.
        let two = [Some((1, 1)), Some((2, 1)), Some((1, 1)), Some((2, 1))];
        assert_eq!(batch_groups(&two, 64, 512), vec![vec![0, 2], vec![1, 3]]);
        assert!(batch_groups(&[None, None], 64, 512).is_empty());
        // Six C6 sessions of up to 10 rows: one call.
        let c6: Vec<_> = (0..6).map(|_| Some((3, 10))).collect();
        assert_eq!(batch_groups(&c6, 64, 512).len(), 1);
    }

    /// Negative control: a merge preferring the larger id on ties differs
    /// whenever the maximum is tied across the halves.
    #[test]
    fn wrong_tie_break_merge_differs_on_cross_half_ties() {
        const HALF: usize = 64_640;
        let mut row = vec![bf(-1.); 2 * HALF];
        row[1234] = bf(3.);
        row[HALF + 99] = bf(3.);
        assert_eq!(split(&row, HALF), 1234);
        assert_eq!(full(&row), 1234);
        assert_eq!(split_with(&row, HALF, wrong_tie), (HALF + 99) as i32);
    }
}
