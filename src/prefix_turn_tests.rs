//! `WW_PREFIX_TURN_STEPS` CPU tests against the engine's own step planner
//! (`plan_step`, `next_stop`, `checkpoints`, `restore_points`,
//! `idle_grid_checkpoints`, `pin_targets`): a restore at a turn clip runs the
//! cold step plans, full tuples (rows, decoder skip, DSpark observe, replay);
//! the producer of a clip's snapshot ran the consumer's cold plans up to it;
//! the idle replay runs the next prompt's cold steps; flag off is today's
//! plan. No GPU.
use super::super::{
    checkpoints, idle_grid_checkpoints, next_stop, pin_targets, plan_step, restore_points, turn_candidates,
    ChunkPlan, StepRule,
};
use super::clips;
use crate::draft_attention::observe_window;
use crate::prefix::PREFIX_BLOCK_TOKENS;
use std::collections::BTreeMap;

const A: u32 = 7;

fn floor64(x: usize) -> usize {
    x / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS
}

fn tokens(seed: u32, len: usize) -> Vec<u32> {
    let mut x = seed.max(1);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            1000 + x % 100_000
        })
        .collect()
}

/// The production rule (bounded replay, no pipeline, no prune), cold.
fn rule(chunk: usize, draft: bool) -> StepRule {
    StepRule { chunk, replay: chunk > 128, pipeline: false, prune: false, draft, interruptible: false }
}

/// The plans a session runs from `from` (restored there, or 0 = cold) to the
/// end of a `prompt`-row prompt, as `start_request` + `prefill_prepare` do:
/// store points `points` (a store at the current position advances past it),
/// turn clips `clips`. `until`: stop once the position reaches it (the idle
/// replay stops at `last`).
fn schedule(prompt: usize, from: usize, points: &[usize], clips: &[usize], rule: StepRule, until: usize) -> Vec<ChunkPlan> {
    let mut next = points.partition_point(|&p| p <= from);
    let (mut pos, mut out) = (from, Vec::new());
    while pos < prompt.min(until) {
        if points.get(next) == Some(&pos) {
            next += 1;
        }
        let stop = next_stop(points.get(next).copied(), clips, pos);
        let mut plan = plan_step(pos, prompt, stop, rule, false);
        plan.clip = clips.contains(&(pos + plan.n));
        pos += plan.n;
        out.push(plan);
    }
    out
}

/// The plan computation as `prefill_prepare` wrote it before the flag (the
/// next store point is the only horizon).
fn legacy_plan(pos: usize, prompt: usize, point: Option<usize>, r: StepRule, pending: bool) -> ChunkPlan {
    let horizon = point.unwrap_or(prompt);
    let mut n = super::super::prefill_rows(pos, prompt, r.chunk, point);
    if r.pipeline && r.replay && !r.interruptible && n == r.chunk {
        let n2 = super::super::prefill_rows(pos, prompt, 2 * r.chunk, point);
        let skip2 = super::super::skip_replay_chunk(pos, n2, horizon);
        let observe2 = r.draft && !skip2 && pos + n2 > horizon.saturating_sub(128);
        if n2 == 2 * r.chunk && !observe2 {
            n = n2;
        }
    }
    let last = pos + n == prompt;
    let skip_replay = r.replay && super::super::skip_replay_chunk(pos, n, horizon);
    let observe = r.draft && !skip_replay && (r.interruptible || pos + n > horizon.saturating_sub(128));
    let skip_decoder = skip_replay
        || (!r.replay
            && r.prune
            && !r.interruptible
            && !observe
            && !last
            && !pending
            && crate::attention::can_defer_decoder(pos + n, horizon, r.chunk));
    ChunkPlan { pos, n, last, replay: r.replay, observe, skip_decoder, interruptible: r.interruptible, clip: false }
}

/// The DSpark window (rows `[start, end)`, and per row the step that wrote
/// it) after `plans`, from the window `init` (a restored sidecar, or empty).
type Window = (usize, usize, BTreeMap<usize, (usize, usize)>);
fn window(plans: &[ChunkPlan], init: Window) -> Window {
    let (mut start, mut end, mut writer) = init;
    for p in plans.iter().filter(|p| p.observe) {
        let retained = if p.replay { p.n.min(128) } else { p.n };
        let (s, e, write_pos, w) = observe_window(start, end, p.pos + p.n - retained, retained);
        for row in write_pos..write_pos + w {
            writer.insert(row, (p.pos, p.n));
        }
        (start, end) = (s, e);
    }
    writer.retain(|&row, _| (start..end).contains(&row));
    (start, end, writer)
}

/// A synthetic agent conversation: `history` tokens ending in a generation
/// prompt (`<｜Assistant｜>` + one control token), then per request the
/// model's output and a tool result or user message, each again followed by
/// a generation prompt. Returns the prompt of every request.
fn conversation(seed: u32, history: usize, turns: &[(usize, usize)]) -> Vec<Vec<u32>> {
    let mut prompt = tokens(seed, history);
    prompt.extend([A, 8]);
    let mut out = vec![prompt.clone()];
    for (i, &(output, message)) in turns.iter().enumerate() {
        prompt.extend(tokens(seed.wrapping_mul(31).wrapping_add(i as u32 + 1), output));
        prompt.extend(tokens(seed.wrapping_mul(17).wrapping_add(i as u32 + 7), message));
        prompt.extend([A, 8]);
        out.push(prompt.clone());
    }
    out
}

/// (output, message) per request of `chains()`.
const TURNS: [(usize, usize); 14] = [
    (150, 17), (900, 20), (40, 15), (2100, 30), (300, 90), (1200, 12), (60, 120), (3000, 40), (700, 17),
    (8192, 85), (180, 17), (1500, 25), (64, 10), (5000, 20),
];

/// Request chains whose prompts stay in one chunk for a while and cross it.
fn chains() -> Vec<Vec<Vec<u32>>> {
    let mut out = Vec::new();
    for (seed, history) in [(3, 37_000), (5, 40_123), (9, 9_500), (11, 61_000), (13, 25_000), (17, 98_250)] {
        out.push(conversation(seed, history, &TURNS));
    }
    out
}

/// Flag off (no clips): every plan equals the pre-flag computation, for
/// every rule combination and either `decoder_restore_pending` value (64
/// inputs), cold and restored at every candidate.
#[test]
fn without_clips_the_plans_are_the_pre_flag_plans() {
    for chunk in [128, 4096, 8192, 12288, 16384] {
        for prompt in (1..=30).map(|i| i * 13_331 + 7).chain([1, 63, 64, 65, 12288, 12289, 404_000]) {
            let points = checkpoints(prompt, chunk);
            for bits in 0..64u32 {
                let pending = bits & 32 != 0;
                let r = StepRule {
                    chunk,
                    replay: bits & 1 != 0 && chunk > 128,
                    pipeline: bits & 2 != 0,
                    prune: bits & 4 != 0,
                    draft: bits & 8 != 0,
                    interruptible: bits & 16 != 0,
                };
                for from in std::iter::once(0).chain(restore_points(prompt, chunk, true)) {
                    if from >= prompt {
                        continue;
                    }
                    let mut next = points.partition_point(|&p| p <= from);
                    let (mut pos, mut got, mut want) = (from, Vec::new(), Vec::new());
                    while pos < prompt {
                        if points.get(next) == Some(&pos) {
                            next += 1;
                        }
                        let plan = legacy_plan(pos, prompt, points.get(next).copied(), r, pending);
                        got.push(plan_step(pos, prompt, next_stop(points.get(next).copied(), &[], pos), r, pending));
                        pos += plan.n;
                        want.push(plan);
                    }
                    assert_eq!(got, want, "{prompt} @ {chunk} from {from} rule {r:?} pending {pending}");
                }
            }
        }
    }
}

/// Within one prompt: every turn candidate is a cold step end, and a
/// restore there runs exactly the cold plans after it (all fields), with or
/// without the drafter, at every gap.
#[test]
fn restore_at_a_clip_runs_the_cold_plans() {
    let mut restores = 0;
    for chain in chains() {
        for prompt in &chain {
            for chunk in [8192, 12288] {
                for gap in [128, 512, 1024, 2048] {
                    let len = prompt.len();
                    let points = checkpoints(len, chunk);
                    let clips = clips(prompt, chunk, gap, A);
                    assert!(clips.iter().all(|c| !points.contains(c)), "a clip is never a store point");
                    for draft in [false, true] {
                        let r = rule(chunk, draft);
                        let cold = schedule(len, 0, &points, &clips, r, usize::MAX);
                        let ends: Vec<usize> = cold.iter().map(|p| p.pos + p.n).collect();
                        let candidates = turn_candidates(len, &clips, |_| true);
                        assert_eq!(candidates, clips);
                        for &at in candidates.iter().chain(&restore_points(len, chunk, true)) {
                            assert!(ends.contains(&at), "{at} not a cold step end of {len}");
                            let resumed = schedule(len, at, &points, &clips, r, usize::MAX);
                            let tail: Vec<ChunkPlan> = cold.iter().copied().filter(|p| p.pos >= at).collect();
                            assert_eq!(resumed, tail, "resume at {at} of {len} @ {chunk} gap {gap}");
                            restores += 1;
                        }
                        // Clip steps keep their decoder tail and are >= the gap.
                        for p in cold.iter().filter(|p| p.clip) {
                            assert!(!p.skip_decoder && p.n >= gap.min(chunk));
                            assert_eq!(p.observe, draft);
                        }
                    }
                }
            }
        }
    }
    assert!(restores > 1000);
}

/// Across requests (the design's claim): the previous request P_k stored a
/// snapshot at its `last_prefix` B_k. When B_k is a clip of the next prompt
/// P_k+1, P_k's plans up to B_k equal P_k+1's cold plans up to B_k (full
/// tuples, so the stored state is P_k+1's cold state there), the DSpark
/// window P_k stored with it (the sidecar) is P_k+1's cold window there, and
/// P_k+1 restored at B_k with that sidecar ends with the cold window. The
/// restore boundary is the previous request's last snapshot, not any
/// assistant start.
#[test]
fn the_previous_last_prefix_is_restorable_and_identical_to_cold() {
    let (mut tool, mut restorable) = (0, 0);
    for chain in chains() {
        for chunk in [8192, 12288] {
            for gap in [512, 1024] {
                for pair in chain.windows(2) {
                    let (p_k, next) = (&pair[0], &pair[1]);
                    let b_k = floor64(p_k.len() - 1);
                    let clips_next = clips(next, chunk, gap, A);
                    let same_chunk = (p_k.len() - 1) / chunk == (next.len() - 1) / chunk;
                    tool += usize::from(same_chunk);
                    if !clips_next.contains(&b_k) {
                        // Not a clip: never a candidate (the gap, or another chunk).
                        assert!(!turn_candidates(next.len(), &clips_next, |_| true).contains(&b_k));
                        continue;
                    }
                    assert!(same_chunk);
                    restorable += 1;
                    for draft in [false, true] {
                        let r = rule(chunk, draft);
                        let points_k = checkpoints(p_k.len(), chunk);
                        let clips_k = clips(p_k, chunk, gap, A);
                        assert!(points_k.contains(&b_k), "P_k stores its last_prefix");
                        let producer: Vec<ChunkPlan> = schedule(p_k.len(), 0, &points_k, &clips_k, r, usize::MAX)
                            .into_iter()
                            .filter(|p| p.pos + p.n <= b_k)
                            .map(|p| ChunkPlan { clip: false, ..p })
                            .collect();
                        let points_next = checkpoints(next.len(), chunk);
                        let cold = schedule(next.len(), 0, &points_next, &clips_next, r, usize::MAX);
                        let consumer: Vec<ChunkPlan> = cold
                            .iter()
                            .copied()
                            .filter(|p| p.pos + p.n <= b_k)
                            .map(|p| ChunkPlan { clip: false, ..p })
                            .collect();
                        assert_eq!(producer, consumer, "P_k {} -> {} @ {chunk} gap {gap}", p_k.len(), next.len());
                        assert_eq!(producer.last().map(|p| p.pos + p.n), Some(b_k));
                        // The sidecar: the window at B_k is the cold one, and a
                        // restore with it ends with the cold window.
                        let empty: Window = (0, 0, BTreeMap::new());
                        let sidecar = window(&producer, empty.clone());
                        assert_eq!(sidecar, window(&consumer, empty.clone()));
                        let resumed = schedule(next.len(), b_k, &points_next, &clips_next, r, usize::MAX);
                        assert_eq!(window(&resumed, sidecar), window(&cold, empty.clone()));
                        if draft {
                            // Without the sidecar (the grid-only skip) a short
                            // tail would leave a different window.
                            let tail_rows = next.len() - b_k;
                            if tail_rows < 128 {
                                assert_ne!(window(&resumed, empty.clone()), window(&cold, empty));
                            }
                        }
                    }
                }
            }
        }
    }
    // A good share of the same-chunk continuations restore their previous
    // request's snapshot (the rest are closer than the gap to the clip below).
    assert!(restorable * 4 > tool, "{restorable} of {tool}");
}

/// H1 of the review: the idle tool replay of a finished request (its prompt
/// plus its output, `last` = the last 64-token block) on the turn-step
/// schedule. Restored at the previous request's clip it still has work
/// (`idle_grid_checkpoints` accepts a clip start), and it runs the cold steps
/// of the next prompt ending in the same block up to `last`, with the
/// decoder tail kept at every clip and at `last`, so that prompt's restore at
/// `last` (its own `last_prefix`) is identical to cold.
#[test]
fn idle_replay_runs_the_next_prompts_cold_steps() {
    let mut checked = 0;
    for chain in chains() {
        for chunk in [8192, 12288] {
            for gap in [512, 1024] {
                for (k, &(output, _)) in TURNS.iter().enumerate() {
                    // The finished request: P_k + its output (the replay ids).
                    let (p_k, next) = (&chain[k], &chain[k + 1]);
                    let replay_len = p_k.len() + output;
                    let replay = &next[..replay_len];
                    let last = floor64(replay_len - 1);
                    let clips_r = clips(replay, chunk, gap, A);
                    // A next prompt ending in `last`'s block: the replay ids + a
                    // short tool result.
                    let mut follow = replay.to_vec();
                    follow.extend(tokens(99, (last + 64 - replay_len).saturating_sub(3).min(20)));
                    follow.extend([A, 8]);
                    if floor64(follow.len() - 1) != last {
                        continue;
                    }
                    let clips_f = clips(&follow, chunk, gap, A);
                    assert_eq!(clips_r, clips_f, "the replay's clips are the next prompt's");
                    let points_f = checkpoints(follow.len(), chunk);
                    assert_eq!(points_f.last(), Some(&last));
                    // Where the replay's admission restores: the previous
                    // request's clip when it is one, else its last full chunk.
                    let b_k = floor64(p_k.len() - 1);
                    let lc = (replay_len - 1) / chunk * chunk;
                    let starts: Vec<usize> =
                        if clips_r.contains(&b_k) { vec![b_k, lc] } else { vec![lc] };
                    for start in starts {
                        if start >= last {
                            continue;
                        }
                        let idle_points = idle_grid_checkpoints(start, last, chunk, &clips_r);
                        assert_eq!(idle_points.last(), Some(&last), "idle replay from {start} stopped silently");
                        let idle_rule = StepRule { interruptible: true, ..rule(chunk, true) };
                        let replayed = schedule(replay_len, start, &idle_points, &clips_r, idle_rule, last);
                        assert_eq!(replayed.last().map(|p| p.pos + p.n), Some(last));
                        let cold: Vec<ChunkPlan> = schedule(follow.len(), 0, &points_f, &clips_f, rule(chunk, true), usize::MAX)
                            .into_iter()
                            .filter(|p| p.pos >= start && p.pos + p.n <= last)
                            .collect();
                        let shape = |v: &[ChunkPlan]| v.iter().map(|p| (p.pos, p.n)).collect::<Vec<_>>();
                        assert_eq!(shape(&replayed), shape(&cold), "replay from {start} of {replay_len} @ {chunk}");
                        for (a, b) in replayed.iter().zip(&cold) {
                            let end = a.pos + a.n;
                            if end == last || clips_r.contains(&end) {
                                assert!(!a.skip_decoder && !b.skip_decoder, "decoder tail at {end}");
                            }
                        }
                        checked += 1;
                    }
                }
            }
        }
    }
    assert!(checked > 20, "{checked}");
    // Without clips the start rule is today's (a clip start needs a clip).
    assert!(idle_grid_checkpoints(38_464, 39_936, 12288, &[]).is_empty());
    assert_eq!(idle_grid_checkpoints(38_464, 39_936, 12288, &[38_464]), [39_936]);
}

/// `WW_PREFIX_PENDING_PIN` under turn steps keeps the final checkpoint (the
/// next turn's clip) before `last_compute`; flag off unchanged.
#[test]
fn pins_rank_the_final_checkpoint_first_under_turn_steps() {
    use crate::prefix::PinKind::{Compute, Final};
    let points = checkpoints(40_000, 12288);
    assert_eq!(pin_targets(&points, 40_000, 12288, false), [(36_864, Compute), (39_936, Final)]);
    assert_eq!(pin_targets(&points, 40_000, 12288, true), [(39_936, Compute), (36_864, Final)]);
    assert_eq!(pin_targets(&[39_936], 40_000, 12288, true), [(39_936, Final)]);
}

/// The two flags switch at runtime only on an idle engine (409 otherwise),
/// and `requested` follows the published values until a reset.
#[test]
fn runtime_switch_is_idle_only_and_reaches_the_reader() {
    use crate::runtime_flags::{test_lock, Outcome, Store, FLAGS};
    let _g = test_lock();
    // A private store over the real registry (the process store is also
    // serviced by scheduler tests); it publishes into the same reader cells.
    let store = Store::new(&FLAGS, crate::env::flag, || None, |_| None);
    let s = &store;
    let boot = super::requested();
    let send = |pairs: &[(&str, &str)], busy: bool| {
        let body = serde_json::json!({"set": pairs.iter().map(|(k, v)| (k.to_string(), serde_json::Value::from(*v))).collect::<serde_json::Map<_, _>>()});
        let change = s.parse(&body).unwrap();
        let mut rx = s.submit(change);
        s.service(busy);
        rx.try_recv().unwrap()
    };
    let busy = send(&[("WW_PREFIX_TURN_STEPS", "1")], true);
    assert!(matches!(busy, Outcome::Busy(_)), "{busy:?}");
    assert_eq!(super::requested(), boot);
    assert!(matches!(send(&[("WW_PREFIX_TURN_STEPS", "1"), ("WW_PREFIX_TURN_MIN_GAP", "512")], false), Outcome::Applied { .. }));
    assert_eq!(super::requested(), Some(512));
    assert!(matches!(send(&[("WW_PREFIX_TURN_MIN_GAP", "")], false), Outcome::Applied { .. }));
    assert_eq!(super::requested(), Some(super::MIN_GAP_DEFAULT));
    assert!(s.parse(&serde_json::json!({"set": {"WW_PREFIX_TURN_MIN_GAP": "64"}})).is_err());
    let mut rx = s.submit(crate::runtime_flags::Change::Reset);
    s.service(false);
    assert!(matches!(rx.try_recv().unwrap(), Outcome::Applied { .. }));
    assert_eq!(super::requested(), boot);
    assert_eq!(crate::runtime_flags::PREFIX_TURN_STEPS.get(), None);
}
