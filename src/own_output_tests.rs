//! `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV` CPU tests (no GPU): flag
//! parsing, the rendering of a finished response, the idle replay slot
//! (queueing, supersession, interruption), the own-output image, and the
//! planner claim: an own-output replay runs exactly the next prompt's cold
//! steps (full tuples) from any restore it can land on up to its end block,
//! and leaves the cold DSpark window there.
use super::super::{checkpoints, next_stop, own_replay_points, plan_step, ChunkPlan, StepRule};
use super::*;
use crate::draft_attention::observe_window;
use crate::model::prefix_turn::{clips, clips_with};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const A: u32 = 7;
const EOS: u32 = 1;
const USER: u32 = 3;
const OPEN: u32 = 4;
const CLOSE: u32 = 5;
const TOK: Tokens = Tokens { assistant: Some(A), eos: Some(EOS), user: Some(USER), open: Some(OPEN), close: Some(CLOSE) };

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

#[test]
fn flags_parse_strictly() {
    assert_eq!(parse_replay(None).unwrap(), Replay::Off);
    assert_eq!(parse_replay(Some("")).unwrap(), Replay::Off);
    assert_eq!(parse_replay(Some("0")).unwrap(), Replay::Off);
    assert_eq!(parse_replay(Some("1")).unwrap(), Replay::Any);
    assert_eq!(parse_replay(Some("solo")).unwrap(), Replay::Solo);
    for bad in ["2", "on", "Solo", "true", "any"] {
        assert!(parse_replay(Some(bad)).is_err(), "{bad}");
        assert!(!valid_replay(bad), "{bad}");
    }
    assert_eq!((encode_replay(None), encode_replay(Some("1")), encode_replay(Some("solo"))), (0, 1, 2));
    for code in 0..3 {
        assert_eq!(encode_replay(Some(["0", "1", "solo"][code as usize])), code);
        assert_eq!(decode_replay(code), [Replay::Off, Replay::Any, Replay::Solo][code as usize]);
    }
    assert_eq!(parse_max_rows(None).unwrap(), MAX_ROWS_DEFAULT);
    assert_eq!(parse_max_rows(Some("")).unwrap(), MAX_ROWS_DEFAULT);
    assert_eq!(parse_max_rows(Some("0")).unwrap(), 0);
    assert_eq!(parse_max_rows(Some("524288")).unwrap(), 524_288);
    for bad in ["524289", "-1", "+5", "1.5", "1k", " 1"] {
        assert!(!valid_max_rows(bad), "{bad}");
    }
    assert!(parse_max_rows(Some("524289")).is_err() && parse_max_rows(Some("x")).is_err());
    assert_eq!(encode_max_rows(None), MAX_ROWS_DEFAULT as u64);
    assert_eq!(encode_max_rows(Some("4096")), 4096);
    assert!(!parse_kv(None).unwrap() && !parse_kv(Some("0")).unwrap() && parse_kv(Some("1")).unwrap());
    assert!(parse_kv(Some("yes")).is_err());
}

/// The rendering of a finished response: `</think>` only when the prompt
/// opened the thinking segment and no `</think>` was generated; always the
/// end-of-sentence token and the next message's `<｜User｜>`.
#[test]
fn virtual_next_renders_the_template() {
    let prompt = [tokens(1, 100), vec![A, OPEN]].concat();
    let thought = tokens(2, 30);
    // A length stop while thinking: the template closes the reasoning.
    let v = virtual_next(&prompt, &thought, TOK).unwrap();
    assert_eq!(v, [prompt.clone(), thought.clone(), vec![CLOSE, EOS, USER]].concat());
    // A stop after the reasoning closed (or a length stop in the answer).
    let answered = [thought.clone(), vec![CLOSE], tokens(3, 9)].concat();
    let v = virtual_next(&prompt, &answered, TOK).unwrap();
    assert_eq!(v, [prompt.clone(), answered.clone(), vec![EOS, USER]].concat());
    // Thinking off: the generation prompt already closed it.
    let plain = [tokens(1, 100), vec![A, CLOSE]].concat();
    assert_eq!(virtual_next(&plain, &thought, TOK).unwrap(), [plain.clone(), thought.clone(), vec![EOS, USER]].concat());
    // No generation prompt at the end, or a token missing: no rule.
    assert!(virtual_next(&tokens(1, 100), &thought, TOK).is_none());
    assert!(virtual_next(&[OPEN], &thought, TOK).is_none());
    assert!(virtual_next(&prompt, &thought, Tokens { eos: None, ..TOK }).is_none());
    assert!(!Tokens { user: None, ..TOK }.complete() && TOK.complete());
    // The end block: the last 64-token block of the rendering.
    let v = virtual_next(&prompt, &thought, TOK).unwrap();
    assert_eq!(replay_end(&v), floor64(v.len() - 1));
}

#[test]
fn end_clips_are_found_at_the_block_after_an_end_of_sentence() {
    let mut ids = tokens(5, 400);
    ids[190] = EOS; // floor64(191) = 128
    ids[255] = EOS; // floor64(256) = 256
    assert!(is_end_clip(&ids, 128, Some(EOS)));
    assert!(is_end_clip(&ids, 256, Some(EOS)));
    assert!(!is_end_clip(&ids, 192, Some(EOS)));
    assert!(!is_end_clip(&ids, 128, None));
    ids[300] = A; // an assistant start, not an end
    assert!(!is_end_clip(&ids, 256 + 64, Some(EOS)));
    // `clips_with` without an end token is `clips`.
    for chunk in [8192, 12288] {
        let chain = conversation(11, 37_000, &[(900, 20, false), (3000, 85, true), (200, 17, false)]);
        for prompt in &chain {
            assert_eq!(clips_with(prompt, chunk, 512, A, None), clips(prompt, chunk, 512, A));
        }
    }
}

#[test]
fn a_newer_rendering_or_prompt_of_the_same_conversation_supersedes_a_replay() {
    let old = [tokens(1, 50), vec![EOS, USER]].concat();
    let newer = [tokens(1, 50), vec![EOS, USER], tokens(9, 20), vec![A, OPEN]].concat();
    assert!(superseded(&old, &newer));
    assert!(superseded(&old, &old[..old.len() - 1]), "a prompt that stops at the end-of-sentence");
    assert!(!superseded(&old, &tokens(1, 50)));
    let mut other = newer.clone();
    other[10] ^= 1;
    assert!(!superseded(&old, &other));
    assert!(!superseded(&[], &newer));
}

#[test]
fn idle_slot_queues_supersedes_and_interrupts() {
    let now = Instant::now();
    let a = [tokens(1, 50), vec![EOS, USER]].concat();
    let b = [tokens(2, 70), vec![EOS, USER]].concat();
    let c = [tokens(3, 90), vec![EOS, USER]].concat();
    let a2 = [a.clone(), tokens(4, 10), vec![A, OPEN], tokens(5, 30), vec![EOS, USER]].concat();
    let mut slot: IdleSlot<()> = IdleSlot::default();
    assert_eq!(slot.delay(now), None);
    // A tool replay takes an empty slot and waits 200 ms.
    assert!(slot.queue_tool(tokens(9, 10), now));
    assert!(slot.delay(now).is_some_and(|d| d <= Duration::from_millis(200)));
    // An own-output replay replaces a pending tool replay and starts at once.
    assert_eq!(slot.queue_own(a.clone(), now), 0);
    assert_eq!(slot.state(), (Some(Work::Own), false, 0));
    assert_eq!(slot.delay(now), None);
    // A tool replay never displaces own-output work.
    assert!(!slot.queue_tool(tokens(9, 10), now));
    // Another conversation waits in the queue; a newer rendering of the first
    // supersedes it.
    assert_eq!(slot.queue_own(b.clone(), now), 0);
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    assert_eq!(slot.queue_own(a2.clone(), now), 1, "a is superseded by a2");
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    // Order: the current replay (a2 took the slot a left), then the queue.
    let Some(Idle::Pending(first, _, Work::Own)) = slot.take(now) else { panic!() };
    assert_eq!(first, a2);
    let Some(Idle::Pending(second, _, Work::Own)) = slot.take(now) else { panic!() };
    assert_eq!(second, b);
    assert!(slot.take(now).is_none());
    // Running, then a foreground admission: interrupted (its stores stay).
    slot.resume((), Work::Own);
    assert_eq!(slot.state(), (Some(Work::Own), true, 0));
    slot.queue_own(c.clone(), now);
    assert_eq!(slot.admission(Replay::Any), (1, 0));
    // `1`: the queued replay (another conversation) waits for the next idle.
    assert_eq!(slot.state(), (None, false, 1));
    slot.queue_own(a.clone(), now);
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    assert_eq!(slot.admission(Replay::Any), (0, 0));
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    // `solo`: every waiting replay goes at an admission.
    assert_eq!(slot.admission(Replay::Solo), (0, 2));
    assert_eq!(slot.state(), (None, false, 0));
    // A foreground prompt of the same conversation drops its pending replay.
    slot.queue_own(a.clone(), now);
    slot.queue_own(b.clone(), now);
    assert_eq!(slot.drop_superseded(&a2[..a2.len() - 5]), 1);
    assert_eq!(slot.state(), (None, false, 1));
    // The queue holds at most QUEUE; the oldest falls out.
    let mut slot: IdleSlot<()> = IdleSlot::default();
    slot.resume((), Work::Own);
    let mut dropped = 0;
    for i in 0..QUEUE + 3 {
        dropped += slot.queue_own([tokens(100 + i as u32, 40), vec![EOS, USER]].concat(), now);
    }
    assert_eq!((dropped, slot.state().2), (3, QUEUE));
    // A schedule change drops the running replay; without end clips also the waiting ones.
    assert_eq!(slot.schedule_changed(true), (1, 0));
    assert_eq!(slot.state(), (None, false, QUEUE));
    slot.queue_tool(tokens(9, 10), now);
    assert_eq!(slot.schedule_changed(false), (0, QUEUE));
    assert_eq!(slot.state(), (None, false, 0));
    // A tool replay: an admission drops it (not counted), as before.
    let mut slot: IdleSlot<()> = IdleSlot::default();
    assert!(slot.queue_tool(tokens(9, 10), now));
    assert_eq!(slot.admission(Replay::Off), (0, 0));
    assert_eq!(slot.state(), (None, false, 0));
    slot.resume((), Work::Tool);
    assert!(slot.queue_tool(tokens(9, 11), now), "a new tool turn replaces a running tool replay, as before");
}

#[test]
fn own_output_images_round_trip_and_refuse_bad_layouts() {
    let image = encode_image(300, 256, &[1, 2, 3], &[9; 5]);
    let (n, parent, delta, draft) = decode_image(&image).unwrap();
    assert_eq!((n, parent, delta, draft), (300, 256, &[1u8, 2, 3][..], &[9u8; 5][..]));
    assert!(decode_image(&image[..image.len() - 1]).is_err());
    assert!(decode_image(&encode_image(200, 256, &[], &[])).is_err(), "parent above n");
    let mut bad = image.clone();
    bad[0] ^= 1;
    assert!(decode_image(&bad).is_err());
    let ids = tokens(1, 300);
    assert_eq!(fingerprint(&ids, 200), fingerprint(&[tokens(7, 50), ids[136..200].to_vec()].concat(), 114));
    assert_ne!(fingerprint(&ids, 200), fingerprint(&ids, 201));
}

// ---- The planner claim -------------------------------------------------------

/// The production rule (bounded replay, no pipeline, no prune), foreground.
fn rule(chunk: usize, draft: bool) -> StepRule {
    StepRule { chunk, replay: chunk > 128, pipeline: false, prune: false, draft, interruptible: false }
}

/// The plans from `from` to `until` (or the end) of a `prompt`-row prompt
/// with store points `points` and clips `clips` (as `prefill_prepare` runs
/// them; src/prefix_turn_tests.rs `schedule`).
fn schedule(prompt: usize, from: usize, points: &[usize], clips: &[usize], rule: StepRule, until: usize) -> Vec<ChunkPlan> {
    let mut next = points.partition_point(|&p| p <= from);
    let (mut pos, mut out) = (from, Vec::new());
    while pos < prompt.min(until) {
        if points.get(next) == Some(&pos) {
            next += 1;
        }
        let stop = next_stop(points.get(next).copied(), clips, pos);
        let plan = plan_step(pos, prompt, stop, rule, false);
        pos += plan.n;
        out.push(plan);
    }
    out
}

/// The DSpark window after `plans` from `init` (prefix_turn_tests `window`).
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

/// An agent conversation as the chat template renders it: history ending in
/// a generation prompt, then per turn (output, message, thinking closed): the
/// output, `</think>` unless the output closed it, `<｜end▁of▁sentence｜>`,
/// `<｜User｜>`, the message and the next generation prompt. Returns the
/// prompts; `outputs()` gives each turn's generated tokens.
fn conversation(seed: u32, history: usize, turns: &[(usize, usize, bool)]) -> Vec<Vec<u32>> {
    let mut prompt = [tokens(seed, history), vec![A, OPEN]].concat();
    let mut out = vec![prompt.clone()];
    for (i, &(output, message, closed)) in turns.iter().enumerate() {
        let generated = output_of(seed, i, output, closed);
        prompt = virtual_next(&prompt, &generated, TOK).unwrap();
        prompt.extend(tokens(seed.wrapping_mul(17).wrapping_add(i as u32 + 7), message));
        prompt.extend([A, OPEN]);
        out.push(prompt.clone());
    }
    out
}
fn output_of(seed: u32, turn: usize, len: usize, closed: bool) -> Vec<u32> {
    let mut out = tokens(seed.wrapping_mul(31).wrapping_add(turn as u32 + 1), len);
    if closed {
        out[len * 2 / 3] = CLOSE;
    }
    out
}

/// (output, message, thinking closed) per turn: short and long outputs, length
/// stops inside the thinking segment (`closed` false) and answers; one long
/// message (6,000 tokens) makes some next prompts cross a chunk multiple.
const TURNS: [(usize, usize, bool); 14] = [
    (150, 17, true), (900, 20, false), (40, 15, true), (2100, 30, true), (300, 90, false), (1200, 12, true),
    (60, 120, true), (8192, 85, false), (700, 17, true), (5000, 20, false), (64, 10, true), (1500, 25, true),
    (400, 6000, true), (900, 30, false),
];

/// The claim (b) rests on: for every finished response and every point its
/// replay's admission can restore at (0, a chunk multiple, a clip of the
/// rendering), the replay's plans up to the end block E equal the next
/// prompt's cold plans over the same rows, full tuples (rows, decoder skip,
/// DSpark observe, replay); E is a cold step end of the next prompt whenever
/// it is an end clip of it (`end_is_clip` predicts which) or its last 64-token
/// block; the DSpark window at E is the cold one. A next prompt that crosses
/// a chunk multiple is the one case without a match (counted, skipped).
#[test]
fn own_output_replay_runs_the_next_prompts_cold_steps() {
    let (mut checked, mut end_clip_cases, mut block_cases, mut crossing) = (0, 0, 0, 0);
    for (seed, history) in [(3, 37_000), (5, 40_123), (9, 9_500), (11, 61_000), (17, 98_250)] {
        let chain = conversation(seed, history, &TURNS);
        for chunk in [8192, 12288] {
            for gap in [256, 512, 1024] {
                for (k, &(output, _, closed)) in TURNS.iter().enumerate() {
                    let (p_k, next) = (&chain[k], &chain[k + 1]);
                    let v = virtual_next(p_k, &output_of(seed, k, output, closed), TOK).unwrap();
                    assert_eq!(&next[..v.len()], &v[..], "the next prompt starts with the rendering");
                    let end = replay_end(&v);
                    if (v.len() - 1) / chunk != (next.len() - 1) / chunk {
                        crossing += 1;
                        continue;
                    }
                    let clips_v = clips_with(&v, chunk, gap, A, Some(EOS));
                    let clips_n = clips_with(next, chunk, gap, A, Some(EOS));
                    // Prefix stability: the rendering's clips are the next prompt's below E.
                    assert_eq!(clips_v, clips_n.iter().copied().filter(|&c| c < end).collect::<Vec<_>>());
                    let ends = |ids: &[u32], cs: &[usize]| -> Vec<usize> {
                        cs.iter().copied().filter(|&c| is_end_clip(ids, c, Some(EOS))).collect()
                    };
                    let ends_v = ends(&v, &clips_v);
                    // The next prompt's cold run: checkpoints plus its end-clip store points.
                    let mut points_n = checkpoints(next.len(), chunk);
                    points_n.extend(ends(next, &clips_n));
                    points_n.sort_unstable();
                    points_n.dedup();
                    let last_prefix_n = floor64(next.len() - 1);
                    let is_clip = clips_n.contains(&end);
                    if end < last_prefix_n {
                        // A next prompt that continues past E's block.
                        assert_eq!(end_is_clip(end, chunk, &clips_v, gap), is_clip, "end {end} of {} @ {chunk}/{gap}", v.len());
                    }
                    if is_clip {
                        assert!(is_end_clip(next, end, Some(EOS)), "an end clip");
                        end_clip_cases += 1;
                    } else if end == last_prefix_n {
                        block_cases += 1;
                    } else {
                        // Not a step end of the next prompt: the replay was idle time only.
                        continue;
                    }
                    for draft in [false, true] {
                        let r = rule(chunk, draft);
                        let cold = schedule(next.len(), 0, &points_n, &clips_n, r, usize::MAX);
                        let cold_ends: Vec<usize> = cold.iter().map(|p| p.pos + p.n).collect();
                        assert!(cold_ends.contains(&end));
                        let lc = (v.len() - 1) / chunk * chunk;
                        let starts: Vec<usize> = std::iter::once(0)
                            .chain((chunk..=lc).step_by(chunk))
                            .chain(clips_v.iter().copied())
                            .filter(|&at| at < end)
                            .collect();
                        for start in starts {
                            assert!(start == 0 || cold_ends.contains(&start), "restore {start} is a cold step end");
                            let points = own_replay_points(start, v.len(), chunk, &ends_v);
                            assert_eq!(points.last(), Some(&end));
                            let replayed = schedule(v.len(), start, &points, &clips_v, r, end);
                            assert_eq!(replayed.last().map(|p| p.pos + p.n), Some(end));
                            let strip = |p: &ChunkPlan| ChunkPlan { clip: false, ..*p };
                            let want: Vec<ChunkPlan> =
                                cold.iter().filter(|p| p.pos >= start && p.pos + p.n <= end).map(strip).collect();
                            let got: Vec<ChunkPlan> = replayed.iter().map(strip).collect();
                            assert_eq!(got, want, "replay from {start} to {end} of {} @ {chunk}/{gap}", next.len());
                            // The DSpark window at E: the sidecar at `start` (the cold
                            // window there) plus the replay is the cold window at E.
                            let empty: Window = (0, 0, BTreeMap::new());
                            let below: Vec<ChunkPlan> = cold.iter().copied().filter(|p| p.pos + p.n <= start).collect();
                            let upto: Vec<ChunkPlan> = cold.iter().copied().filter(|p| p.pos + p.n <= end).collect();
                            let sidecar = window(&below, empty.clone());
                            assert_eq!(window(&replayed, sidecar), window(&upto, empty));
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(end_clip_cases > 50 && block_cases > 5 && crossing > 0, "{end_clip_cases} {block_cases} {crossing}");
    assert!(checked > 1000, "{checked}");
}

/// A foreground prompt with end clips stores at every end clip it passes
/// (above its restore), so a next turn whose replay never ran restores at
/// the previous end clip instead of far back.
#[test]
fn end_clips_are_store_points_of_the_cold_schedule_and_restorable() {
    let chain = conversation(23, 40_000, &TURNS);
    let (chunk, gap) = (12288, 512);
    let mut restorable = 0;
    for pair in chain.windows(2) {
        let (p_k, next) = (&pair[0], &pair[1]);
        let clips_k = clips_with(p_k, chunk, gap, A, Some(EOS));
        let ends_k: Vec<usize> = clips_k.iter().copied().filter(|&c| is_end_clip(p_k, c, Some(EOS))).collect();
        let clips_n = clips_with(next, chunk, gap, A, Some(EOS));
        for e in ends_k {
            // P_k stored at e; e is a clip of the next prompt too (prefix-stable)
            // when both prompts share the last full chunk.
            if (p_k.len() - 1) / chunk == (next.len() - 1) / chunk {
                assert!(clips_n.contains(&e));
                restorable += 1;
            }
        }
    }
    assert!(restorable > 3, "{restorable}");
}

/// Review 2026-12-12 (F2): without tools a thinking response is re-sent
/// without its reasoning (src/chat.rs `keep_all`; the text-level check is
/// chat.rs `a_resent_response_renders_as_own_output_reuse_assumes`), so
/// neither option stores or replays it; thinking off or tools offered keep it.
#[test]
fn only_responses_the_template_re_sends_whole_are_reused() {
    let thinking = [tokens(1, 100), vec![A, OPEN]].concat();
    let plain = [tokens(1, 100), vec![A, CLOSE]].concat();
    assert!(!history_keeps_output(&thinking, false, TOK));
    assert!(history_keeps_output(&thinking, true, TOK));
    assert!(history_keeps_output(&plain, false, TOK) && history_keeps_output(&plain, true, TOK));
}

/// Review 2026-12-12 (F3): a replay runs `set_prompt_full_path(new rows)`;
/// the next prompt that restores at E runs (cold) `full_path(len)` and
/// accepts E only when `full_path(len - E) == full_path(len)`
/// (`turn_candidates`). With `WW_FULL_TAIL_ROWS` below the chunk, a
/// 2,000-row replay (full-format slots) and a next prompt carrying a
/// 9,000-token tool result (cold: TP2 path, E still a candidate) disagree:
/// such replays are skipped.
#[test]
fn a_replay_runs_only_on_the_expert_path_of_its_next_prompts() {
    let full_path = |new: usize, tail: usize| new < tail;
    let (chunk, e, replay_rows) = (12288, 40_000, 2_000);
    for tail in [64, 1024, 8192, 12288, 24576, 524_288] {
        let replay_full = full_path(replay_rows, tail);
        // Every next prompt that keeps E a step end (len - E < chunk) and a candidate.
        let disagree = (e + 1..e + chunk)
            .step_by(97)
            .any(|len| full_path(len - e, tail) == full_path(len, tail) && replay_full != full_path(len, tail));
        assert_eq!(replay_path_exact(replay_rows, chunk, tail), !disagree, "tail {tail}");
    }
    assert!(replay_path_exact(20_000, chunk, 8192), "a long replay runs the TP2 path as well");
}

/// Review 2026-12-12 (F6): only end clips count as end-clip stores, and none
/// while end clips are off (a power-of-two checkpoint on a start clip).
#[test]
fn end_clip_stores_count_end_clips_only() {
    let mut ids = tokens(5, 70_000);
    ids[65_535] = A; // a start whose block is 65,536 (a power of two)
    ids[66_600] = EOS; // an end whose block is 66,560
    let clips = clips_with(&ids, 12288, 512, A, Some(EOS));
    assert_eq!(clips, [65_536, 66_560]);
    assert!(!end_clip_store_at(&ids, &clips, 65_536, Some(EOS)));
    assert!(end_clip_store_at(&ids, &clips, 66_560, Some(EOS)));
    assert!(!end_clip_store_at(&ids, &clips, 66_560, None), "end clips off");
    assert!(!end_clip_store_at(&ids, &clips, 66_624, Some(EOS)), "not a clip");
}
