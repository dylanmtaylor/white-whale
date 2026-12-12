//! `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV` CPU tests (no GPU): flag
//! parsing, the rendering of a finished response, the idle replay slot
//! (queueing, supersession, interruption), the own-output image, and the
//! planner claim: an own-output replay runs exactly the next prompt's cold
//! steps (full tuples) from any restore it can land on up to its end block,
//! and leaves the cold DSpark window there. Round 3: the per-conversation
//! state machine and its admission-time check over real prefix keys, the
//! replay policy, the RAM budget, the step bound on the cold steps (and why
//! they are never split), the wait accounting and the admission's handoff /
//! preemption split.
use super::super::{checkpoints, next_stop, own_replay_points, plan_step, replay_step_rows, ChunkPlan, StepRule};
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
const DSML: u32 = 8;
const TOK: Tokens =
    Tokens { assistant: Some(A), eos: Some(EOS), user: Some(USER), open: Some(OPEN), close: Some(CLOSE), dsml: Some(DSML) };
const M: Meta = Meta { conv: None, alone: false, arrivals: 0 };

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
    // Round 4: two 12,288-row chunks (an 8,192-token length stop across a chunk multiple).
    assert_eq!(MAX_ROWS_DEFAULT, 24_576);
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
    // Round 3.
    assert!(!parse_first(None).unwrap() && !parse_first(Some("0")).unwrap() && parse_first(Some("1")).unwrap());
    assert!(parse_first(Some("2")).is_err() && parse_first(Some("yes")).is_err());
    assert_eq!(parse_step_rows(None).unwrap(), STEP_ROWS_DEFAULT);
    assert_eq!((parse_step_rows(Some("0")).unwrap(), parse_step_rows(Some("12288")).unwrap()), (0, 12288));
    assert!(parse_step_rows(Some("524289")).is_err() && !valid_step_rows("1k") && !valid_step_rows(" 1"));
    assert_eq!((encode_step_rows(None), encode_step_rows(Some("2048"))), (1024, 2048));
    assert_eq!(parse_watermark(None).unwrap(), RAM_WATERMARK_DEFAULT);
    assert_eq!((parse_watermark(Some("0")).unwrap(), parse_watermark(Some("100")).unwrap()), (0, 100));
    assert!(parse_watermark(Some("101")).is_err() && !valid_watermark("-1") && !valid_watermark("50%"));
    assert_eq!((encode_watermark(None), encode_watermark(Some("75"))), (50, 75));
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
    assert_eq!(slot.queue_own(a.clone(), M, now), 0);
    assert_eq!(slot.state(), (Some(Work::Own), false, 0));
    assert_eq!(slot.delay(now), None);
    // A tool replay never displaces own-output work.
    assert!(!slot.queue_tool(tokens(9, 10), now));
    // Another conversation waits in the queue; a newer rendering of the first
    // supersedes it.
    assert_eq!(slot.queue_own(b.clone(), M, now), 0);
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    assert_eq!(slot.queue_own(a2.clone(), M, now), 1, "a is superseded by a2");
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    // Order: the current replay (a2 took the slot a left), then the queue.
    let Some(Idle::Pending(first, _, Work::Own, _)) = slot.take(now) else { panic!() };
    assert_eq!(first, a2);
    let Some(Idle::Pending(second, _, Work::Own, _)) = slot.take(now) else { panic!() };
    assert_eq!(second, b);
    assert!(slot.take(now).is_none());
    // Running, then a foreground admission: interrupted (its stores stay).
    slot.resume((), Work::Own);
    assert_eq!(slot.state(), (Some(Work::Own), true, 0));
    slot.queue_own(c.clone(), M, now);
    assert_eq!(slot.admission(Replay::Any, |_| false), Admitted { interrupted: 1, preempted: 1, ..Default::default() });
    // `1`: the queued replay (another conversation) waits for the next idle.
    assert_eq!(slot.state(), (None, false, 1));
    slot.queue_own(a.clone(), M, now);
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    assert_eq!(slot.admission(Replay::Any, |_| false), Admitted::default());
    assert_eq!(slot.state(), (Some(Work::Own), false, 1));
    // `solo`: every waiting replay goes at an admission.
    assert_eq!(slot.admission(Replay::Solo, |_| false), Admitted { dropped: 2, ..Default::default() });
    assert_eq!(slot.state(), (None, false, 0));
    // A foreground prompt of the same conversation drops its pending replay.
    slot.queue_own(a.clone(), M, now);
    slot.queue_own(b.clone(), M, now);
    assert_eq!(slot.drop_superseded(&a2[..a2.len() - 5]), 1);
    assert_eq!(slot.state(), (None, false, 1));
    // The queue holds at most QUEUE; the oldest falls out.
    let mut slot: IdleSlot<()> = IdleSlot::default();
    slot.resume((), Work::Own);
    let mut dropped = 0;
    for i in 0..QUEUE + 3 {
        dropped += slot.queue_own([tokens(100 + i as u32, 40), vec![EOS, USER]].concat(), M, now);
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
    assert_eq!(slot.admission(Replay::Off, |_| false), Admitted::default());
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

// ---- Round 3: proof per conversation, wait avoidance, RAM budget -------------

/// The engine side of `Conversations` as `Model` drives it: the prefix tier's
/// key chain (`chunk_keys` at `CONV_SPAN`), `admit` at a foreground
/// admission, `finish` with the rendering's anchor and end block.
struct Engine {
    tier: crate::prefix::PrefixCache,
    convs: Conversations,
}
impl Engine {
    fn new() -> Self {
        Self { tier: crate::prefix::PrefixCache::ram_only_for_tests(1 << 20), convs: Conversations::default() }
    }
    fn keys(&self, ids: &[u32], at: &[usize]) -> Vec<(usize, Key)> {
        at.iter().copied().zip(self.tier.chunk_keys(ids, at, CONV_SPAN).unwrap()).collect()
    }
    fn admit(&mut self, prompt: &[u32]) -> Check {
        let at = self.convs.positions(prompt.len());
        let keys = self.keys(prompt, &at);
        self.convs.admit(prompt.len(), &keys)
    }
    /// `Model::record_prediction`: returns (id, eligible with first off, with first on).
    fn finish(&mut self, id: Option<u64>, prompt: &[u32], output: &[u32]) -> (u64, bool, bool) {
        let s = self.standing(id, prompt, output);
        (s.id, eligible(s.proof, s.proven, s.hinted, false).is_ok(), eligible(s.proof, s.proven, s.hinted, true).is_ok())
    }
    /// The same, with the round 4 prompt proof over the finished prompt.
    fn standing(&mut self, id: Option<u64>, prompt: &[u32], output: &[u32]) -> Standing {
        let v = virtual_next(prompt, output, TOK).unwrap();
        let (anchor, end) = (floor64(prompt.len() - 1), replay_end(&v));
        let mut at = vec![anchor, end];
        at.dedup();
        let keys = self.keys(&v, &at);
        let hint = || resent_reasoning_in_tool_turn(prompt, TOK);
        self.convs.finish(id, prompt.len(), keys[0], *keys.last().unwrap(), reasoned(&v, prompt.len(), TOK), hint)
    }
}

/// The next prompt a client sends after `output`: `exact` re-sends the
/// rendering (Claude Code, omp's anthropic route); otherwise the reasoning is
/// dropped (Codex), so the re-send differs right after the generation prompt.
fn resend(prompt: &[u32], output: &[u32], exact: bool, seed: u32) -> Vec<u32> {
    let kept: Vec<u32> = if exact {
        output.to_vec()
    } else {
        let close = output.iter().position(|&t| t == CLOSE).unwrap_or(output.len());
        output[close..].to_vec()
    };
    let mut next = virtual_next(prompt, &kept, TOK).unwrap();
    next.extend(tokens(seed, 40));
    next.extend([A, OPEN]);
    next
}

/// The state machine `unknown | matches | mismatches(n)` and the replay
/// policy, per client class: an exact client replays from its second turn
/// (or its first with `WW_IDLE_OWN_OUTPUT_FIRST=1`); a client that never
/// re-sends the rendering (Codex) replays never (or only its first turn); a
/// proven client keeps replaying through one miss (Claude Code drops a
/// Bash call's `cd <cwd> &&` 1 in 10) and stops after `MISS_LIMIT` in a row
/// until a re-send matches again. The check needs no replay: it compares the
/// real prompt's keys with the stored prediction at admission.
#[test]
fn conversations_prove_their_clients_at_admission() {
    for (client, pattern) in [
        ("exact", [true; 8]),
        ("codex", [false; 8]),
        ("one miss", [true, true, false, true, true, true, true, true]),
        ("two misses", [true, true, false, false, true, true, true, true]),
    ] {
        let mut e = Engine::new();
        let mut prompt = [tokens(41, 5000), vec![A, OPEN]].concat();
        let (mut id, mut replays_first_off, mut replays_first_on) = (None, Vec::new(), Vec::new());
        for (turn, &exact) in pattern.iter().enumerate() {
            let check = e.admit(&prompt);
            assert_eq!(check.id, id, "{client} turn {turn}: the conversation is recognised");
            if turn > 0 {
                assert_eq!(check.matched, Some(pattern[turn - 1]), "{client} turn {turn}");
            } else {
                assert_eq!(check.matched, None);
            }
            // A retry of the same prompt is not a re-send: no state change.
            let retry = e.admit(&prompt);
            assert_eq!(retry, Check { id, matched: None, neutral: false }, "{client} turn {turn}: retry");
            let output = output_of(41, turn, 300 + 50 * turn, true);
            let (got, off, on) = e.finish(id, &prompt, &output);
            id = Some(got);
            replays_first_off.push(off);
            replays_first_on.push(on);
            prompt = resend(&prompt, &output, exact, 100 + turn as u32);
        }
        let (off, on) = match client {
            "exact" => (vec![false, true, true, true, true, true, true, true], vec![true; 8]),
            "codex" => (vec![false; 8], [vec![true], vec![false; 7]].concat()),
            // Turn 2's re-send misses: turn 3 still replays (one miss after proof).
            "one miss" => (vec![false, true, true, true, true, true, true, true], vec![true; 8]),
            // Turns 2 and 3 miss: turn 4 does not replay; turn 4's re-send matches again.
            _ => (vec![false, true, true, true, false, true, true, true], vec![true, true, true, true, false, true, true, true]),
        };
        assert_eq!((replays_first_off, replays_first_on), (off, on), "{client}");
    }
}

/// Identity is the prefix key chain: another conversation that shares only a
/// system prompt is not this one; a conversation that falls out of the table
/// (`CONVERSATIONS`) starts unknown again; a schedule change clears it.
#[test]
fn conversation_identity_is_the_prefix_key_chain() {
    let mut e = Engine::new();
    let shared = tokens(43, 3000);
    let a = [shared.clone(), tokens(44, 2000), vec![A, OPEN]].concat();
    let b = [shared, tokens(45, 2500), vec![A, OPEN]].concat();
    let out = output_of(43, 0, 200, true);
    let (ida, _, _) = e.finish(None, &a, &out);
    assert_eq!(e.admit(&b).id, None, "a shared system prompt is not a shared conversation");
    let (idb, _, _) = e.finish(None, &b, &out);
    assert_ne!(ida, idb);
    let next_a = resend(&a, &out, true, 7);
    assert_eq!(e.admit(&next_a), Check { id: Some(ida), matched: Some(true), neutral: false });
    assert_eq!(e.convs.proof(ida), Some((Proof::Matches, true)));
    assert_eq!(e.convs.proof(idb), Some((Proof::Unknown, false)));
    // The positions a prompt needs: anchors and pending ends below its length.
    assert!(e.convs.positions(10).is_empty());
    assert!(e.convs.positions(usize::MAX).windows(2).all(|w| w[0] < w[1]));
    // LRU: the oldest conversations fall out.
    for i in 0..CONVERSATIONS as u32 {
        let p = [tokens(1000 + i, 300), vec![A, OPEN]].concat();
        e.finish(None, &p, &out);
    }
    assert_eq!(e.admit(&resend(&b, &out, true, 8)).id, None, "evicted");
    assert!(e.convs.positions(usize::MAX).len() <= 2 * CONVERSATIONS);
    e.convs.clear();
    assert!(e.convs.positions(usize::MAX).is_empty());
}

/// Review r3: two conversations whose prompts are identical (the same task
/// from two clients, admitted before either finished) share an anchor; each
/// exact re-send is checked against its own prediction, not the most recent
/// finish's, so neither flips the other's state.
#[test]
fn conversations_sharing_an_anchor_keep_their_own_predictions() {
    let mut e = Engine::new();
    let prompt = [tokens(47, 3000), vec![A, OPEN]].concat();
    let (out_a, out_b) = (output_of(47, 0, 300, true), output_of(48, 0, 320, true));
    assert_eq!(e.admit(&prompt).id, None);
    let (ida, _, _) = e.finish(None, &prompt, &out_a);
    let (idb, _, _) = e.finish(None, &prompt, &out_b);
    assert_ne!(ida, idb);
    for (id, out, seed) in [(ida, &out_a, 1), (idb, &out_b, 2)] {
        assert_eq!(e.admit(&resend(&prompt, out, true, seed)), Check { id: Some(id), matched: Some(true), neutral: false });
        assert_eq!(e.convs.proof(id), Some((Proof::Matches, true)));
    }
}

#[test]
fn eligibility_follows_the_proof_and_the_first_turn_policy() {
    assert_eq!(eligible(Proof::Unknown, false, false, false), Err(Skip::Unproven));
    assert_eq!(eligible(Proof::Unknown, false, false, true), Ok(()));
    assert_eq!(eligible(Proof::Matches, true, false, false), Ok(()));
    assert_eq!(eligible(Proof::Mismatches(1), false, false, true), Err(Skip::Mismatch), "never proven");
    assert_eq!(eligible(Proof::Mismatches(1), true, false, false), Ok(()), "one miss after proof");
    assert_eq!(eligible(Proof::Mismatches(MISS_LIMIT), true, false, true), Err(Skip::Mismatch));
    // Round 4: the prompt proof credits an unknown conversation only.
    assert_eq!(eligible(Proof::Unknown, false, true, false), Ok(()));
    assert_eq!(eligible(Proof::Mismatches(1), false, true, false), Err(Skip::Mismatch), "the first check decides");
}

// ---- Round 4: the prompt proof, the length-stop restore ------------------------

/// A history assistant turn as the chat template renders it (src/chat.rs):
/// `<｜Assistant｜><think>` reasoning `</think>` text, a tool-call block
/// (`｜DSML｜` control tokens around the calls) or none, `<｜end▁of▁sentence｜>`,
/// then the next message's `<｜User｜>` and text.
fn history_turn(seed: u32, reasoning: usize, calls: bool) -> Vec<u32> {
    let mut out = vec![A, OPEN];
    out.extend(tokens(seed, reasoning));
    out.push(CLOSE);
    out.extend(tokens(seed + 1, 20));
    if calls {
        out.extend([DSML, 900, 901, DSML, 902, DSML, 903]);
    }
    out.extend([EOS, USER]);
    out.extend(tokens(seed + 2, 30));
    out
}

/// The prompt proof (`resent_reasoning_in_tool_turn`): a history tool-call
/// turn with a non-empty reasoning, closed by its end token. Not: an empty
/// reasoning (Codex, tools offered), thinking off (`</think>` only), a
/// reasoning in a turn without calls, the generation prompt at the end, a
/// tool-call token outside the assistant turn, a missing `｜DSML｜` id.
#[test]
fn the_prompt_proof_reads_a_resent_reasoning_in_a_tool_call_turn() {
    let system = tokens(60, 500);
    let gen = vec![A, OPEN];
    let prompt = |turns: &[Vec<u32>]| [vec![system.clone()], turns.to_vec(), vec![gen.clone()]].concat().concat();
    let exact = prompt(&[history_turn(61, 40, true)]);
    assert!(resent_reasoning_in_tool_turn(&exact, TOK), "Claude Code / omp: reasoning re-sent in a tool-call turn");
    // Later turns too: one qualifying turn anywhere in the history suffices.
    assert!(resent_reasoning_in_tool_turn(&prompt(&[history_turn(62, 0, true), history_turn(63, 9, true)]), TOK));
    let codex = prompt(&[history_turn(64, 0, true), history_turn(65, 0, true)]);
    assert!(!resent_reasoning_in_tool_turn(&codex, TOK), "Codex: <think></think>");
    let mut off = prompt(&[history_turn(66, 40, true)]);
    let i = off.iter().position(|&t| t == OPEN).unwrap();
    off.remove(i); // thinking off: <｜Assistant｜></think>
    assert!(!resent_reasoning_in_tool_turn(&off, TOK), "no <think> after <｜Assistant｜>");
    assert!(!resent_reasoning_in_tool_turn(&prompt(&[history_turn(67, 40, false)]), TOK), "no tool call");
    // The generation prompt at the end, even followed by tokens of a
    // continuation, has no end token: not a history turn.
    let open_end = [system.clone(), vec![A, OPEN], tokens(68, 50), vec![CLOSE], vec![DSML, 1000]].concat();
    assert!(!resent_reasoning_in_tool_turn(&open_end, TOK));
    // A tool-call token after the end (in the next message) does not count.
    let mut late = prompt(&[history_turn(69, 40, false)]);
    let user_at = late.iter().position(|&t| t == USER).unwrap();
    late.insert(user_at + 1, DSML);
    assert!(!resent_reasoning_in_tool_turn(&late, TOK));
    // A turn cut by a <｜User｜> before its end does not count either.
    let mut cut = [system.clone(), vec![A, OPEN], tokens(70, 9), vec![CLOSE, DSML, USER, EOS]].concat();
    assert!(!resent_reasoning_in_tool_turn(&cut, TOK));
    cut.retain(|&t| t != USER);
    assert!(resent_reasoning_in_tool_turn(&cut, TOK));
    assert!(!resent_reasoning_in_tool_turn(&exact, Tokens { dsml: None, ..TOK }), "inert without the token");
}

/// The prompt proof in the state machine: a conversation whose first
/// finished prompt shows a re-sent reasoning in a tool-call turn replays its
/// first finish with `FIRST=0` and is credited for the long-step exception;
/// its first checked re-send decides from then on (a miss: no more replays
/// until a match; a match: proven). A Codex-like client's prompts never
/// hint, so it still replays never.
#[test]
fn the_prompt_proof_credits_a_conversations_first_finish_only() {
    let history = [tokens(71, 3000), history_turn(72, 60, true)].concat();
    for (client, hinted_history, pattern) in [
        ("exact", true, [true, true, true, true]),
        ("hinted, then misses", true, [false, false, true, true]),
        ("codex", false, [false; 4]),
    ] {
        let mut e = Engine::new();
        let start = if hinted_history { history.clone() } else { [tokens(71, 3000), history_turn(72, 0, true)].concat() };
        let mut prompt = [start, vec![A, OPEN]].concat();
        let (mut id, mut replays, mut credited) = (None, Vec::new(), Vec::new());
        for (turn, &exact) in pattern.iter().enumerate() {
            e.admit(&prompt);
            let output = output_of(73, turn, 200 + 40 * turn, true);
            let s = e.standing(id, &prompt, &output);
            id = Some(s.id);
            replays.push(eligible(s.proof, s.proven, s.hinted, false).is_ok());
            credited.push(alone_at_finish(false, s.credited()));
            prompt = resend(&prompt, &output, exact, 200 + turn as u32);
        }
        let want = match client {
            "exact" => vec![true; 4],
            // Turn 0 replays on the hint; its re-send misses (never proven): no
            // replay at turn 1; turn 1's re-send misses again; turn 2's matches.
            "hinted, then misses" => vec![true, false, false, true],
            _ => vec![false; 4],
        };
        assert_eq!(replays, want, "{client}");
        assert_eq!(credited, want, "{client}: the long-step exception follows the credit");
    }
    // The scan runs while the conversation is unknown and not yet hinted.
    let mut e = Engine::new();
    let prompt = [tokens(74, 2000), vec![A, OPEN]].concat();
    let out = output_of(74, 0, 100, true);
    let calls = std::cell::Cell::new(0);
    let v = virtual_next(&prompt, &out, TOK).unwrap();
    let at = [floor64(prompt.len() - 1), replay_end(&v)];
    let keys = e.keys(&v, &at);
    let mut finish = |id| {
        e.convs.finish(id, prompt.len(), keys[0], keys[1], true, || {
            calls.set(calls.get() + 1);
            true
        })
    };
    let first = finish(None);
    let again = finish(Some(first.id));
    assert!(first.hinted && again.hinted && calls.get() == 1, "{}", calls.get());
}

/// Review r4 F1: a client that re-sends the reasoning but changes earlier
/// tokens (prunes old tool results, moves a system block) never links to its
/// conversation, so every request opens a new unknown conversation whose
/// prompt passes the proof. Only one unresolved hinted conversation is
/// credited at a time: three such requests replay exactly once. Once the
/// outstanding hint is resolved (its conversation's re-send was checked),
/// another conversation can be credited.
#[test]
fn a_client_that_never_links_gets_one_hinted_replay() {
    let mut e = Engine::new();
    let mut replays = 0;
    for request in 0..3u32 {
        // Each request starts with another first block (a pruned history).
        let prompt = [tokens(90 + request, 3000), history_turn(95, 60, true), vec![A, OPEN]].concat();
        assert_eq!(e.admit(&prompt).id, None, "request {request} does not link");
        let output = output_of(96, request as usize, 200, true);
        let s = e.standing(None, &prompt, &output);
        replays += usize::from(eligible(s.proof, s.proven, s.hinted, false).is_ok());
        assert_eq!(s.credited(), request == 0, "request {request}");
    }
    assert_eq!(replays, 1);
    // Two resumed sessions at once: the second is not credited while the
    // first's hint is outstanding...
    let mut e = Engine::new();
    let a = [tokens(100, 3000), history_turn(101, 60, true), vec![A, OPEN]].concat();
    let b = [tokens(102, 3000), history_turn(103, 60, true), vec![A, OPEN]].concat();
    let (out_a, out_b) = (output_of(104, 0, 200, true), output_of(105, 0, 200, true));
    let sa = e.standing(None, &a, &out_a);
    let sb = e.standing(None, &b, &out_b);
    assert!(sa.hinted && !sb.hinted);
    // ...and is once the first is resolved by its checked re-send (a match
    // or a miss): the cap defers, it does not forbid.
    assert_eq!(e.admit(&resend(&a, &out_a, false, 106)).matched, Some(false));
    assert!(e.standing(Some(sb.id), &b, &out_b).hinted);
    let c = [tokens(107, 3000), history_turn(108, 60, true), vec![A, OPEN]].concat();
    assert!(!e.standing(None, &c, &output_of(109, 0, 200, true)).hinted, "b is outstanding now");
}

// ---- Round 5: proof only from a re-sent non-empty reasoning -------------------

/// `reasoned` over the rendering: a thinking turn with at least one token
/// before `</think>` (or a length stop inside the segment) is reasoned; an
/// empty reasoning (the first generated token is `</think>`, or no output at
/// all), and a thinking-off turn are not.
#[test]
fn only_a_non_empty_reasoning_is_reasoned() {
    let think = [tokens(80, 300), vec![A, OPEN]].concat();
    let off = [tokens(80, 300), vec![A, CLOSE]].concat();
    let case = |prompt: &[u32], output: &[u32]| reasoned(&virtual_next(prompt, output, TOK).unwrap(), prompt.len(), TOK);
    assert!(case(&think, &[900, CLOSE, 901]), "reasoning, then the answer");
    assert!(case(&think, &[900, 901]), "a length stop inside the reasoning");
    assert!(!case(&think, &[CLOSE, 901, 902]), "session R udx2: an empty reasoning (1 reasoning token, the </think>)");
    assert!(!case(&think, &[]), "no output: </think> is appended");
    assert!(!case(&off, &[901, 902]), "thinking off");
    assert!(!reasoned(&virtual_next(&think, &[900, CLOSE], TOK).unwrap(), think.len(), Tokens { close: None, ..TOK }));
}

/// Session R `udx2`: a Codex-like client (it drops every reasoning) re-sends
/// a turn generated with an EMPTY reasoning exactly as the engine renders
/// it. Round 4 counted that as a match and proved the conversation (two
/// replays followed). Round 5: such an exact re-send is neutral (the state
/// does not move: neither proof nor miss); the client's next re-send of a
/// reasoned turn misses as before, so it never replays. An exact client is
/// proven by its first re-send of a non-empty reasoning, whether or not an
/// empty-reasoning turn came first; a hinted conversation keeps its credit
/// through a neutral re-send (its first informative re-send decides).
#[test]
fn an_exact_resend_of_an_empty_reasoning_turn_is_neutral() {
    let empty = |turn: usize| [vec![CLOSE], tokens(120 + turn as u32, 30)].concat();
    // (client, empty-reasoning turns, re-send exact)
    for (client, empties, exact) in [
        ("codex, empty first", vec![0], false),
        ("codex, empty twice", vec![0, 2], false),
        ("exact, empty first", vec![0], true),
        ("exact, empty in the middle", vec![1], true),
    ] {
        let mut e = Engine::new();
        let mut prompt = [tokens(110, 4000), vec![A, OPEN]].concat();
        let (mut id, mut checks, mut replays) = (None, Vec::new(), Vec::new());
        for turn in 0..5 {
            let check = e.admit(&prompt);
            checks.push((check.matched, check.neutral));
            let output = if empties.contains(&turn) { empty(turn) } else { output_of(110, turn, 200, true) };
            let (got, off, _) = e.finish(id, &prompt, &output);
            id = Some(got);
            replays.push(off);
            prompt = resend(&prompt, &output, exact, 130 + turn as u32);
        }
        let id = id.unwrap();
        let (want_checks, want_replays, want_proof) = match client {
            // Turn 1 re-sends turn 0's empty reasoning exactly: neutral.
            // Turn 2 drops turn 1's reasoning: a miss, never proven.
            "codex, empty first" => (
                vec![(None, false), (Some(true), true), (Some(false), false), (Some(false), false), (Some(false), false)],
                vec![false; 5],
                (Proof::Mismatches(3), false),
            ),
            "codex, empty twice" => (
                vec![(None, false), (Some(true), true), (Some(false), false), (Some(true), true), (Some(false), false)],
                vec![false; 5],
                (Proof::Mismatches(2), false),
            ),
            "exact, empty first" => (
                vec![(None, false), (Some(true), true), (Some(true), false), (Some(true), false), (Some(true), false)],
                vec![false, false, true, true, true],
                (Proof::Matches, true),
            ),
            _ => (
                vec![(None, false), (Some(true), false), (Some(true), true), (Some(true), false), (Some(true), false)],
                vec![false, true, true, true, true],
                (Proof::Matches, true),
            ),
        };
        assert_eq!(checks, want_checks, "{client}: (matched, neutral) per admission");
        assert_eq!(replays, want_replays, "{client}: replays with FIRST=0");
        assert_eq!(e.convs.proof(id), Some(want_proof), "{client}");
    }
    // The round 4 behaviour this replaces: the same re-send of a reasoned
    // prediction proves (a non-empty reasoning re-sent = an exact client).
    let mut e = Engine::new();
    let prompt = [tokens(140, 4000), vec![A, OPEN]].concat();
    let output = output_of(140, 0, 200, true);
    let (id, _, _) = e.finish(None, &prompt, &output);
    assert_eq!(e.admit(&resend(&prompt, &output, true, 141)), Check { id: Some(id), matched: Some(true), neutral: false });
    assert_eq!(e.convs.proof(id), Some((Proof::Matches, true)));
    // A hinted conversation keeps its credit through a neutral re-send.
    let mut e = Engine::new();
    let prompt = [tokens(142, 3000), history_turn(143, 60, true), vec![A, OPEN]].concat();
    let s = e.standing(None, &prompt, &empty(0));
    assert!(s.hinted);
    let next = resend(&prompt, &empty(0), false, 144);
    assert_eq!(e.admit(&next), Check { id: Some(s.id), matched: Some(true), neutral: true });
    let again = e.standing(Some(s.id), &next, &output_of(142, 1, 200, true));
    assert!(again.hinted && again.proof == Proof::Unknown && !again.proven);
}

/// Item (3) of round 4, session P's "restore at 36,864 after a length stop"
/// (both arms, ~1 s): not a missing store at the length-stopped end and not
/// the `</think>` the template appends (the rendering is re-sent token for
/// token), but the chunk grid. Session P W `ud1`, plan-configurator-state:
/// prompts 37,944 → 46,221 → 54,477 (two 8,192-token length stops while
/// thinking, chunk 12,288, gap 1,024). Turn 1 keeps 36,864 as its last full
/// chunk: turn 0's `last_prefix` 37,888 is a clip of it and turn 1 restores
/// there (`restore=turn tokens=37888`). Turn 2 crosses 49,152: its cold
/// schedule runs [36,864, 49,152) as one full-chunk step, so turn 1's
/// `last_prefix` 46,208 (and every clip below 49,152) is no cold step end
/// and the furthest restorable point is 36,864 (`restore=grid
/// tokens=36864`). With `WW_IDLE_OWN_OUTPUT` the replay of turn 1's rendering
/// runs exactly those cold steps from 36,864 to its end block 54,400:
/// 17,536 rows, over the round 3 cap 16,384, within round 4's 24,576; its
/// 12,288-row step is above `WW_IDLE_OWN_OUTPUT_STEP_ROWS`, so it starts only
/// for a conversation that is alone.
#[test]
fn the_restore_after_a_length_stop_is_the_chunk_grid() {
    let (chunk, gap) = (12288, 1024);
    let p0 = [tokens(81, 37_942), vec![A, OPEN]].concat();
    let out0 = output_of(81, 0, 8192, false);
    let mut p1 = virtual_next(&p0, &out0, TOK).unwrap();
    p1.extend(tokens(82, 80));
    p1.extend([A, OPEN]);
    let out1 = output_of(81, 1, 8192, false);
    let v1 = virtual_next(&p1, &out1, TOK).unwrap();
    let mut p2 = v1.clone();
    p2.extend(tokens(83, 59));
    p2.extend([A, OPEN]);
    assert_eq!((p0.len(), p1.len(), p2.len()), (37_944, 46_221, 54_477));
    // The length-stopped output is re-sent with the appended `</think>`.
    assert_eq!(v1[p1.len() + 8192], CLOSE);
    assert_eq!(&p2[..v1.len()], &v1[..]);
    let cold_ends = |p: &[u32], ends: bool| -> Vec<usize> {
        let clips = clips_with(p, chunk, gap, A, ends.then_some(EOS));
        let mut points = checkpoints(p.len(), chunk);
        points.extend(clips.iter().copied().filter(|&c| ends && is_end_clip(p, c, Some(EOS))));
        points.sort_unstable();
        points.dedup();
        schedule(p.len(), 0, &points, &clips, rule(chunk, true), usize::MAX).iter().map(|q| q.pos + q.n).collect()
    };
    for ends in [false, true] {
        // Turn 1: same last full chunk as turn 0, its last_prefix is a cold step end.
        assert!(cold_ends(&p1, ends).contains(&floor64(p0.len() - 1)), "turn 1 restores at 37,888");
        // Turn 2: crosses 49,152; no cold step end between 36,864 and 49,152.
        let e2 = cold_ends(&p2, ends);
        let last_prefix_1 = floor64(p1.len() - 1);
        assert_eq!(last_prefix_1, 46_208);
        assert!(!e2.contains(&last_prefix_1) && !e2.contains(&37_888));
        assert_eq!(e2.iter().copied().filter(|&at| at <= last_prefix_1).max(), Some(36_864), "ends {ends}");
        assert!(e2.contains(&49_152));
    }
    // The own-output replay of turn 1 (end clips on): from 36,864 to E.
    let end = replay_end(&v1);
    assert_eq!(end, 54_400);
    let clips_v = clips_with(&v1, chunk, gap, A, Some(EOS));
    assert!(end_is_clip(end, chunk, &clips_v, gap), "E is an end clip of turn 2");
    let ends_v: Vec<usize> = clips_v.iter().copied().filter(|&c| is_end_clip(&v1, c, Some(EOS))).collect();
    let points = own_replay_points(36_864, v1.len(), chunk, &ends_v);
    let rows = replay_step_rows(36_864, v1.len(), &points, &clips_v, rule(chunk, true), end);
    assert_eq!(rows.iter().sum::<usize>(), 17_536);
    assert_eq!(rows.iter().copied().max(), Some(12_288));
    let total = end - 36_864;
    assert!(total > 16_384 && total <= MAX_ROWS_DEFAULT, "capped in round 3, not in round 4");
    assert!(!step_allowed(12_288, STEP_ROWS_DEFAULT, false) && step_allowed(12_288, STEP_ROWS_DEFAULT, true));
}

/// `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`: replay snapshots waiting for their
/// next turn may hold at most the watermark share of the RAM tier; the next
/// turn's admission releases its conversation's, eviction (or a restore
/// that consumed them) prunes; 0 = no check.
#[test]
fn the_ram_budget_skips_replays_over_the_watermark() {
    let key = |i: u8| [i; 32];
    let mut b = Budget::default();
    let limit = 6 << 30;
    // ~0.7 GB per 400k-token snapshot (review M1): four fit under 50 % of 6 GiB.
    let snap = 700 << 20;
    for i in 0..4u8 {
        assert!(b.admit(Some(u64::from(i)), &[(key(i), snap)], limit, 50), "{i}");
    }
    assert!(!b.admit(Some(9), &[(key(9), snap)], limit, 50), "the fifth is over the watermark");
    assert_eq!(b.held(), 4 * snap, "a refused replay records nothing");
    assert!(b.admit(Some(9), &[(key(9), snap)], limit, 100));
    assert!(b.admit(Some(10), &[(key(10), usize::MAX)], limit, 0), "0 = no check");
    b.release(10);
    b.release(9);
    // Conversation 0's next turn arrived; conversation 1's snapshot was evicted.
    b.release(0);
    b.prune(|k| *k != key(1));
    assert_eq!(b.held(), 2 * snap);
    assert!(b.admit(None, &[(key(20), snap), (key(21), snap)], limit, 50), "two stores of one replay");
    assert!(!b.admit(None, &[(key(22), snap)], limit, 50));
    b.clear();
    assert_eq!(b.held(), 0);
}

/// The step bound is checked on the steps that run: `replay_step_rows` is
/// the rows of the next prompt's cold steps from the replay's restore to E
/// (the plan-equality property), and a split of a cold step is another
/// schedule (a step end the next prompt's cold prefill does not have), so
/// the bound never splits: it only decides which replays start.
#[test]
fn the_step_bound_uses_the_cold_steps_and_never_splits_them() {
    // Review r3: the long-step exception needs a proven conversation.
    assert!(alone_at_finish(false, true));
    assert!(!alone_at_finish(false, false) && !alone_at_finish(true, true));
    let (mut checked, mut over) = (0, 0);
    for (seed, history) in [(3, 37_000), (5, 40_123), (9, 9_500), (11, 61_000), (17, 98_250)] {
        let chain = conversation(seed, history, &TURNS);
        for (chunk, gap) in [(8192, 512), (12288, 1024)] {
            for k in 0..TURNS.len() {
                if let Some(above) = step_bound_case(seed, &chain, chunk, gap, k) {
                    checked += 1;
                    over += usize::from(above);
                }
            }
        }
    }
    assert!(checked >= 10 && over >= 2, "{checked} {over}");
}

/// One finished response of `step_bound_case`'s fixture: `None` when its
/// replay is idle time only (no restore at E), else whether its largest step
/// is above the default bound.
fn step_bound_case(seed: u32, chain: &[Vec<u32>], chunk: usize, gap: usize, k: usize) -> Option<bool> {
    let bound = STEP_ROWS_DEFAULT;
    let (output, _, closed) = TURNS[k];
    let (p_k, next) = (&chain[k], &chain[k + 1]);
    let v = virtual_next(p_k, &output_of(seed, k, output, closed), TOK).unwrap();
    let end = replay_end(&v);
    if (v.len() - 1) / chunk != (next.len() - 1) / chunk {
        return None;
    }
    let clips_v = clips_with(&v, chunk, gap, A, Some(EOS));
    let clips_n = clips_with(next, chunk, gap, A, Some(EOS));
    if !clips_n.contains(&end) && end != floor64(next.len() - 1) {
        return None;
    }
    let ends = |ids: &[u32], cs: &[usize]| -> Vec<usize> {
        cs.iter().copied().filter(|&c| is_end_clip(ids, c, Some(EOS))).collect()
    };
    let mut points_n = checkpoints(next.len(), chunk);
    points_n.extend(ends(next, &clips_n));
    points_n.sort_unstable();
    points_n.dedup();
    let r = rule(chunk, true);
    let cold = schedule(next.len(), 0, &points_n, &clips_n, r, usize::MAX);
    // The replay restores at its furthest candidate below E (the usual case:
    // the previous turn's clip), as in the plan-equality test.
    let lc = (v.len() - 1) / chunk * chunk;
    let start = std::iter::once(0)
        .chain((chunk..=lc).step_by(chunk))
        .chain(clips_v.iter().copied())
        .filter(|&at| at < end)
        .max()
        .unwrap();
    let points = own_replay_points(start, v.len(), chunk, &ends(&v, &clips_v));
    let rows = replay_step_rows(start, v.len(), &points, &clips_v, r, end);
    let cold_part: Vec<ChunkPlan> = cold.iter().copied().filter(|p| p.pos >= start && p.pos + p.n <= end).collect();
    assert_eq!(rows, cold_part.iter().map(|p| p.n).collect::<Vec<_>>(), "seed {seed} turn {k} @ {chunk}/{gap}");
    let max = rows.iter().copied().max().unwrap();
    if max <= bound {
        assert!(step_allowed(max, bound, false));
        return Some(false);
    }
    assert!(!step_allowed(max, bound, false) && step_allowed(max, bound, true) && step_allowed(max, 0, false));
    // Splitting the largest step at the bound is not the cold schedule.
    let at = cold_part.iter().find(|p| p.n == max).unwrap().pos + bound;
    let mut split_points = points.clone();
    split_points.push(at / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS);
    split_points.sort_unstable();
    split_points.dedup();
    let split = schedule(v.len(), start, &split_points, &clips_v, r, end);
    let strip = |p: &ChunkPlan| ChunkPlan { clip: false, ..*p };
    assert_ne!(split.iter().map(strip).collect::<Vec<_>>(), cold_part.iter().map(strip).collect::<Vec<_>>());
    Some(true)
}

/// An arrival waits for the replay step in flight from its arrival (or the
/// step's start, if it raced the idle check) to the step's end; none after.
#[test]
fn replay_wait_is_the_overlap_with_the_step_in_flight() {
    let t0 = Instant::now();
    let ms = Duration::from_millis;
    let step = (t0 + ms(100), t0 + ms(300));
    assert_eq!(replay_wait(t0 + ms(150), step), Some(ms(150)));
    assert_eq!(replay_wait(t0 + ms(50), step), Some(ms(200)), "raced the idle check: the whole step");
    assert_eq!(replay_wait(t0 + ms(300), step), None);
    assert_eq!(replay_wait(t0 + ms(400), step), None);
}

/// An admission classifies the running replay it drops: a handoff when the
/// arriving prompt extends the replay's rendering (its next prompt), else a
/// preemption (the step was of no use to it).
#[test]
fn an_admission_tells_handoffs_from_preemptions() {
    let rendering = [tokens(1, 500), vec![EOS, USER]].concat();
    let next = [rendering.clone(), tokens(2, 30), vec![A, OPEN]].concat();
    let mut other = next.clone();
    other[100] ^= 1;
    for (arrival, handoff) in [(&next, true), (&other, false), (&tokens(9, 600), false)] {
        let mut slot: IdleSlot<Vec<u32>> = IdleSlot::default();
        slot.resume(rendering.clone(), Work::Own);
        let a = slot.admission(Replay::Any, |r| superseded(r, arrival));
        assert_eq!((a.interrupted, a.handoff, a.preempted), (1, usize::from(handoff), usize::from(!handoff)));
        assert_eq!(slot.state(), (None, false, 0));
    }
    // A pending replay carries its finish metadata to the replay's admission.
    let mut slot: IdleSlot<()> = IdleSlot::default();
    let meta = Meta { conv: Some(3), alone: true, arrivals: 17 };
    slot.queue_own(rendering.clone(), meta, Instant::now());
    let Some(Idle::Pending(_, _, Work::Own, got)) = slot.take(Instant::now()) else { panic!() };
    assert_eq!(got, meta);
}

/// Round 5 review: a deferral is counted only while own-output reuse is on;
/// with the flag off (tool replays alone) `/metrics` keeps no `own_output`
/// block.
#[test]
fn yields_are_counted_only_with_own_output_on() {
    assert!(!yield_counted(Replay::Off));
    assert!(yield_counted(Replay::Any));
    assert!(yield_counted(Replay::Solo));
}
