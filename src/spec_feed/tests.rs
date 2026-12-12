//! `WW_SPEC_SAMPLING_DEVICE` (CPU): the scatter map, the Engram window, the
//! id conversion, and the session rng's consumption with and without the feed
//! (docs/notes/planning-gap-ledger-2026-12-12.md, section 10).
use super::*;
use crate::model::spec_sampling::{reference, request, scan};
use rand::{rngs::StdRng, Rng, RngCore, SeedableRng};

#[test]
fn pairs_map_each_drawn_row_to_its_step_row() {
    // Three items: a fed session (slot 0, L = 3) at rows 0..4, a greedy one
    // (rows 4..6), a fed session of the same draw (slot 2, L = 2) at rows
    // 6..9, and one of a second draw buffer (slot 0, L = 1) at rows 9..11.
    let items = [(0, Some((7, 0, 3))), (4, None), (6, Some((7, 2, 2))), (9, Some((9, 0, 1)))];
    let got = pair_rows(&items);
    assert_eq!(
        got,
        vec![(7, vec![1, 2, 3, 7, 8], vec![0, 1, 2, 32, 33]), (9, vec![10], vec![0])],
        "anchors (rows 0, 6, 9) stay host tokens; source = slot * 16 + position"
    );
    assert!(pair_rows(&[(0, None), (1, None)]).is_empty());
}

/// The window the fed Engram gather reads hashes exactly the tokens the
/// gather reads on the patched history: for every row i and look-back
/// `back` <= 3, the same token or the same "before the sequence".
#[test]
fn engram_window_equals_the_patched_history() {
    let mut rng = StdRng::seed_from_u64(11);
    for pos in [0usize, 1, 2, 3, 4, 17] {
        for l in 1..=5usize {
            let rows = l + 1;
            let mut history: Vec<u32> = (0..pos + 1).map(|_| rng.gen_range(0..129_280)).collect();
            history.extend(std::iter::repeat_n(0, l)); // placeholders
            let tokens: Vec<u32> = (0..l).map(|_| rng.gen_range(0..129_280)).collect();
            let mut patched = history.clone();
            patch_tokens(&mut patched, pos, &tokens).unwrap();
            let (window, at) = engram_window(&history, pos, rows, &tokens).unwrap();
            for i in 0..rows {
                for back in 0..=3usize {
                    let full = (pos + i).checked_sub(back).map(|j| patched[j]);
                    let fed = (at + i).checked_sub(back).map(|j| window[j]);
                    assert_eq!(fed, full, "pos {pos} L {l} row {i} back {back}");
                }
            }
        }
    }
    // The placeholders must be the history's last L rows, and L must match.
    let history = vec![5u32, 6, 0, 0];
    assert!(engram_window(&history, 1, 4, &[1, 2]).is_err());
    assert!(patch_tokens(&mut history.clone(), 0, &[1, 2]).is_err());
}

/// The scatter's id equals the read-back path's for every valid draw; a
/// failed chain (-1, NaN) embeds token 0 and fails at the read-back check.
#[test]
fn feed_ids_match_the_read_back_conversion() {
    for id in (0..129_280u32).step_by(97).chain([0, 1, 129_279]) {
        let f = id as f32;
        assert_eq!(f as u32, id, "ids are exact in f32 (< 2^24)");
        assert_eq!(feed_id(f), id);
        assert_eq!(crate::draft::confidence::ids_from_host(&[f]).unwrap(), vec![id]);
    }
    for bad in [-1f32, f32::NAN, 129_280., f32::INFINITY] {
        assert_eq!(feed_id(bad), 0);
        assert!(crate::draft::confidence::ids_from_host(&[bad]).is_err());
    }
}

/// The session rng is consumed identically with and without the feed: one
/// draw key per round (`spec_sampling::request`, before the draw) and one
/// verification seed (`Session::next_seed`), in that order. The feed only
/// moves when the host learns the drawn tokens (placeholders until `patch`),
/// so every draw, acceptance and residual is the same (reference arithmetic
/// of `ds4_markov_sample_batch` / `ds4_spec_verify`, 3,000 rounds).
#[test]
fn rng_consumption_and_rounds_do_not_depend_on_the_feed() {
    const P: [f32; 8] = [1.2, 0.3, 0.9, -0.4, 0.1, 0.8, -1.0, 0.5];
    const Q: [f32; 8] = [2.0, 1.4, 0.2, -0.1, -1.5, -2.0, -3.0, 0.0];
    let rounds = |feed: bool| {
        let mut rng = StdRng::seed_from_u64(20_261_212);
        let mut out = Vec::new();
        for round in 0..3000usize {
            let req = request(true, 1., 1., || rng.next_u64()).expect("sampled session");
            let l = 1 + round % 4;
            let drawn: Vec<u32> =
                (0..l).map(|i| reference::sample_draft(&Q, req.temperature, req.rng, i as u32).unwrap()).collect();
            // History: anchor, then the proposal as the host holds it.
            let mut history = vec![3u32];
            if feed {
                history.extend(std::iter::repeat_n(0, l));
                patch_tokens(&mut history, 0, &drawn).unwrap();
            } else {
                history.extend(&drawn);
            }
            let proposed = &history[1..];
            let seed = rng.next_u64();
            let rows: Vec<(bool, u32)> = (0..=l)
                .map(|i| {
                    let draft = (i < l).then(|| (&Q[..], req.temperature, proposed[i]));
                    reference::verify_row(&P, 1., draft, seed, i as u32).unwrap()
                })
                .collect();
            out.push((req.rng, seed, scan(proposed, &rows).unwrap()));
        }
        (out, rng.next_u64())
    };
    let (plain, tail) = rounds(false);
    let (fed, fed_tail) = rounds(true);
    assert_eq!(plain, fed);
    assert_eq!(tail, fed_tail, "the rng stream ends in the same state");
    assert!(plain.iter().any(|(_, _, (a, _, residual))| *a > 0 && *residual), "rounds exercise accept and residual");
}
