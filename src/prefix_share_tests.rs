//! `WW_PREFIX_SHARE` CPU tests: the planner, and a fake engine that runs the
//! real `checkpoints` / `prefill_rows` / `skip_replay_chunk` /
//! `grid_candidates` / `share_valid` rules with a step-split-sensitive state,
//! so a restore is identical to cold prefill only where the engine's would be.
use super::super::{
    checkpoints, grid_candidates, next_stop, prefill_rows, share_step_ends, share_valid, share_valid_at,
    skip_replay_chunk,
};
use super::*;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

const CHUNK: usize = 12288;

fn mix(seed: u64, parts: &[u64]) -> u64 {
    let mut h = DefaultHasher::new();
    seed.hash(&mut h);
    parts.hash(&mut h);
    h.finish()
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

/// The tier key of `ids[..pos]` (a stand-in for `PrefixCache::keys_at`).
fn key(ids: &[u32], pos: usize) -> Key {
    let mut h = Sha256::new();
    for t in &ids[..pos] {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn chunk_keys(ids: &[u32], chunk: usize) -> Vec<Key> {
    let last_compute = (ids.len() - 1) / chunk * chunk;
    (chunk..=last_compute).step_by(chunk).map(|at| key(ids, at)).collect()
}

fn config(window_ms: u64, min_tokens: usize) -> Config {
    Config { window: Duration::from_millis(window_ms), min_tokens }
}

/// Target state after a prefix: `enc` hashes every step's start, row count
/// and tokens (the round 55 row-split sensitivity); `dec` is the decoder
/// window of the last step that ran its decoder tail, which a step of at
/// most 128 rows reads (bounded replay).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct State {
    enc: u64,
    dec: u64,
}

#[derive(Default)]
struct Tier {
    target: HashMap<Key, State>,
    draft: HashMap<Key, u64>,
}

struct Sim {
    arrival: u64,
    ids: Vec<u32>,
    pos: usize,
    points: Vec<usize>,
    next_point: usize,
    state: State,
    /// The DSpark window (value, end position).
    draft: Option<(u64, usize)>,
    member: Member,
    /// The first token (a function of the final state) and the step it came in.
    first: Option<(u64, usize)>,
    rows: usize,
    restored_at_admission: usize,
    /// Turn clips (`Session::clips`, `WW_PREFIX_TURN_STEPS`): extra step
    /// ends, never store points of their own.
    clips: Vec<usize>,
    /// Every step's plan fields (start, rows, horizon, skip replay, observe).
    plans: Vec<StepPlan>,
}

/// The `plan_step` fields the simulated state depends on.
type StepPlan = (usize, usize, usize, bool, bool);

struct Engine {
    chunk: usize,
    share: Option<Config>,
    tier: Tier,
    start: Instant,
    step: usize,
    step_dt: Duration,
    /// Sessions (arrival) present but not running a chunk this step (an
    /// arrival-order mask), and sessions not in the step at all (not ready).
    frozen: HashSet<u64>,
    absent: HashSet<u64>,
    /// Ablation: leaders do not get share points (store only at their own
    /// checkpoints); the identity checks must then fail where it matters.
    no_insert: bool,
    /// `WW_PREFIX_SHARE_EXTENT=step`: sessions take step-end keys at
    /// admission and the planner sees them.
    step_ends: bool,
    /// Sessions (arrival) the prompt order passed over in the last step
    /// (`Member::masked`); use with `frozen` for an arrival-order mask.
    masked: HashSet<u64>,
    outcomes: Vec<(u64, Outcome)>,
    pins: Vec<Vec<Key>>,
    /// (arrival, point) of every inserted share point / every dropped one.
    inserted: HashSet<(u64, usize)>,
    dropped: Vec<(u64, usize)>,
}

impl Engine {
    fn new(chunk: usize, share: Option<Config>) -> Self {
        Self {
            chunk,
            share,
            tier: Tier::default(),
            start: Instant::now(),
            step: 0,
            step_dt: Duration::from_millis(1000),
            frozen: HashSet::new(),
            absent: HashSet::new(),
            no_insert: false,
            step_ends: false,
            masked: HashSet::new(),
            outcomes: Vec::new(),
            pins: Vec::new(),
            inserted: HashSet::new(),
            dropped: Vec::new(),
        }
    }

    fn now(&self) -> Instant {
        self.start + self.step_dt * self.step as u32
    }

    fn legacy(&self, len: usize, at: usize) -> bool {
        checkpoints(len, self.chunk).contains(&at)
    }

    /// `start_request`: restore the furthest grid candidate present.
    fn admit(&mut self, arrival: u64, ids: Vec<u32>) -> Sim {
        self.admit_with(arrival, ids, Vec::new())
    }

    /// `admit` for a prompt with turn clips.
    fn admit_with(&mut self, arrival: u64, ids: Vec<u32>, clips: Vec<usize>) -> Sim {
        let len = ids.len();
        let points = checkpoints(len, self.chunk);
        let candidates = grid_candidates(len, self.chunk, |_| true);
        let hit = candidates.iter().rev().find_map(|&at| self.tier.target.get(&key(&ids, at)).map(|s| (at, *s)));
        let (pos, state) = hit.unwrap_or((0, State { enc: 0, dec: 0 }));
        let draft = (pos > 0 && self.legacy(len, pos))
            .then(|| self.tier.draft.get(&key(&ids, pos)).map(|w| (*w, pos)))
            .flatten();
        let keys = if self.share.is_some() && pos < len { chunk_keys(&ids, self.chunk) } else { Vec::new() };
        // `Model::start_request_seeded`: step-end keys with `step` extents.
        let ends = if self.step_ends && !keys.is_empty() {
            share_step_ends(len, self.chunk, &clips).into_iter().map(|at| (at, key(&ids, at))).collect()
        } else {
            Vec::new()
        };
        Sim {
            arrival,
            next_point: points.partition_point(|&p| p <= pos),
            points,
            pos,
            state,
            draft,
            member: Member { keys, ends, ..Default::default() },
            first: None,
            rows: 0,
            restored_at_admission: pos,
            ids,
            clips,
            plans: Vec::new(),
        }
    }

    fn store(&mut self, s: &Sim) {
        let k = key(&s.ids, s.pos);
        self.tier.target.insert(k, s.state);
        if let Some((window, end)) = s.draft {
            if end == s.pos {
                self.tier.draft.insert(k, window);
            }
        }
    }

    /// `prefill_prepare` + `prefill_run` + `prefill_finish` with bounded
    /// replay on, no pipeline, foreground (not interruptible).
    fn compute(&mut self, s: &mut Sim) {
        let len = s.ids.len();
        if s.points.get(s.next_point) == Some(&s.pos) {
            self.store(s);
            s.next_point += 1;
        }
        // `Session::next_stop`: the next store point or turn clip.
        let stop = next_stop(s.points.get(s.next_point).copied(), &s.clips, s.pos);
        let horizon = stop.unwrap_or(len);
        let (pos, n) = (s.pos, prefill_rows(s.pos, len, self.chunk, stop));
        let skip = skip_replay_chunk(pos, n, horizon);
        let observe = !skip && pos + n > horizon.saturating_sub(128);
        s.plans.push((pos, n, horizon, skip, observe));
        let rows: Vec<u64> = s.ids[pos..pos + n].iter().map(|&t| t as u64).collect();
        let mut enc = mix(s.state.enc, &[pos as u64, n as u64, mix(0, &rows)]);
        if n <= 128 {
            // A short step reads the previous step's decoder window.
            enc = mix(enc, &[s.state.dec]);
        }
        let dec = if skip { s.state.dec } else { mix(enc, &[(pos + n) as u64, 0xdec]) };
        if observe {
            // At least 128 retained rows rewrite the whole window.
            s.draft = Some((mix(enc, &[(pos + n) as u64, 0xd7a]), pos + n));
        }
        s.state = State { enc, dec };
        s.pos += n;
        s.rows += n;
        if s.pos == len {
            s.first = Some((mix(enc, &[dec]), self.step));
        }
    }

    fn live(&self, s: &Sim) -> bool {
        s.pos < s.ids.len() && !self.absent.contains(&s.arrival)
    }

    /// One `step_batch` (round robin): `share_pass`, one chunk per running
    /// prefilling session, then `share_publish`.
    fn step(&mut self, sims: &mut [Sim]) {
        let n = sims.len();
        let mut wait = vec![false; n];
        let mut lead = vec![false; n];
        if let Some(config) = self.share {
            let mut follows: Vec<Follow> = sims.iter().map(|s| s.member.follow).collect();
            let lens: Vec<usize> = sims.iter().map(|s| s.ids.len()).collect();
            let clips: Vec<&[usize]> = sims.iter().map(|s| s.clips.as_slice()).collect();
            let plan = {
                let views: Vec<Option<View<'_>>> = sims
                    .iter()
                    .map(|s| {
                        (self.live(s) && !s.member.keys.is_empty()).then(|| View {
                            arrival: s.arrival,
                            pos: s.pos,
                            keys: &s.member.keys,
                            ends: &s.member.ends,
                            masked: self.masked.contains(&s.arrival),
                        })
                    })
                    .collect();
                let tier = &self.tier;
                let chunk = self.chunk;
                plan(&config, chunk, &views, &mut follows, self.now(), |k| tier.target.contains_key(k), |i, at| {
                    share_valid_at(lens[i], chunk, at, clips[i], |_| true)
                })
            };
            for (s, f) in sims.iter_mut().zip(follows) {
                s.member.follow = f;
            }
            for (i, outcome) in plan.outcomes.iter().enumerate() {
                self.outcomes.push((sims[i].arrival, *outcome));
                match outcome.action {
                    Action::Run => {}
                    Action::Wait => wait[i] = true,
                    Action::Restore(at) => {
                        let s = &mut sims[i];
                        s.member.restored += at - s.pos;
                        let len = s.ids.len();
                        let k = key(&s.ids, at);
                        s.state = self.tier.target[&k];
                        s.draft = self.legacy(len, at).then(|| self.tier.draft.get(&k).map(|w| (*w, at))).flatten();
                        s.pos = at;
                        s.next_point = s.points.partition_point(|&p| p <= at);
                    }
                }
            }
            for (i, extents) in plan.publish.iter().enumerate() {
                let s = &mut sims[i];
                if extents.is_empty() || self.no_insert || s.pos >= s.ids.len() {
                    continue;
                }
                lead[i] = insert_extents(&mut s.points, s.next_point, &mut s.member.points, s.pos, s.ids.len(), extents);
                self.inserted.extend(s.member.points.iter().map(|&p| (s.arrival, p)));
            }
            // `Model::share_pass`: drop superseded share points not pinned.
            for s in sims.iter_mut() {
                for point in superseded(&s.points, s.next_point, &s.member.points) {
                    let k = s.member.key_at(point, self.chunk).unwrap();
                    assert_eq!(k, key(&s.ids, point));
                    if !plan.pins.contains(&k) {
                        self.tier.target.remove(&k);
                        self.tier.draft.remove(&k);
                        s.member.points.retain(|&p| p != point);
                        self.dropped.push((s.arrival, point));
                    }
                }
            }
            self.pins.push(plan.pins);
        }
        for i in 0..n {
            if self.live(&sims[i]) && !wait[i] && !self.frozen.contains(&sims[i].arrival) {
                self.compute(&mut sims[i]);
            }
        }
        for i in 0..n {
            let s = &sims[i];
            if lead[i] && s.pos < s.ids.len() && s.points.get(s.next_point) == Some(&s.pos) {
                self.store(&sims[i]);
                sims[i].next_point += 1;
            }
        }
        self.step += 1;
    }

    fn run(&mut self, sims: &mut [Sim]) {
        for _ in 0..10_000 {
            if sims.iter().all(|s| s.first.is_some()) {
                return;
            }
            self.step(sims);
        }
        panic!("simulation did not finish");
    }
}

/// Final state, drafter window and first token of `ids` prefilled alone on
/// an empty tier.
fn cold(chunk: usize, ids: &[u32]) -> (State, Option<(u64, usize)>, u64) {
    let (state, draft, first, _) = cold_with(chunk, ids, &[]);
    (state, draft, first)
}

/// `cold` for a prompt with turn clips, with every step's plan fields.
fn cold_with(chunk: usize, ids: &[u32], clips: &[usize]) -> (State, Option<(u64, usize)>, u64, Vec<StepPlan>) {
    let mut engine = Engine::new(chunk, None);
    let mut sims = vec![engine.admit_with(0, ids.to_vec(), clips.to_vec())];
    engine.run(&mut sims);
    let s = sims.pop().unwrap();
    (s.state, s.draft, s.first.unwrap().0, s.plans)
}

fn assert_cold(chunk: usize, sims: &[Sim]) {
    for s in sims {
        let (state, draft, first, _) = cold_with(chunk, &s.ids, &s.clips);
        assert_eq!(s.state, state, "target state of arrival {}", s.arrival);
        assert_eq!(s.draft, draft, "drafter window of arrival {}", s.arrival);
        assert_eq!(s.first.unwrap().0, first, "first token of arrival {}", s.arrival);
    }
}

/// The 25.6k edit fixture's shape: a common module and a distinct
/// instruction per stream, 25,625 tokens each.
fn edits(n: usize) -> Vec<Vec<u32>> {
    let common = tokens(7, 25_560);
    (0..n)
        .map(|i| {
            let mut ids = common.clone();
            ids.extend(tokens(100 + i as u32, 65));
            ids
        })
        .collect()
}

fn counts(engine: &Engine) -> (usize, usize, usize, usize) {
    let o = engine.outcomes.iter().map(|(_, o)| o);
    let (mut leaders, mut followers, mut restores, mut fallbacks) = (0, 0, 0, 0);
    for o in o {
        leaders += usize::from(o.new_leader);
        followers += usize::from(o.new_follower);
        restores += usize::from(matches!(o.action, Action::Restore(_)));
        fallbacks += usize::from(o.fallback);
    }
    (leaders, followers, restores, fallbacks)
}

#[test]
fn six_concurrent_edits_compute_the_shared_prefix_once_and_match_cold() {
    let prompts = edits(6);
    // Today: every copy is prefilled.
    let mut base = Engine::new(CHUNK, None);
    let mut today: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| base.admit(i as u64, p.clone())).collect();
    base.run(&mut today);
    assert_eq!(today.iter().map(|s| s.rows).sum::<usize>(), 6 * 25_625);
    assert_cold(CHUNK, &today);

    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    // The leader prefills 25,625 rows, each follower its 1,049-row tail.
    assert_eq!(sims[0].rows, 25_625);
    for s in &sims[1..] {
        assert_eq!(s.rows, 25_625 - 24_576, "arrival {}", s.arrival);
    }
    assert_eq!(sims.iter().map(|s| s.rows).sum::<usize>(), 30_870);
    // Every first token in the same step as the leader's, as in round robin.
    let steps: Vec<usize> = sims.iter().map(|s| s.first.unwrap().1).collect();
    assert!(steps.iter().all(|&s| s == steps[0]), "{steps:?}");
    assert_eq!(steps[0], today[0].first.unwrap().1);
    assert_eq!(counts(&engine), (1, 5, 5, 0));
    // Followers restored once, at the leader's last full chunk.
    let restores: Vec<usize> = engine
        .outcomes
        .iter()
        .filter_map(|(_, o)| if let Action::Restore(at) = o.action { Some(at) } else { None })
        .collect();
    assert_eq!(restores, [24_576; 5]);
    for (arrival, o) in &engine.outcomes {
        if *arrival > 0 && o.action != Action::Run {
            assert_eq!(o.leader, Some(0));
        }
    }
}

#[test]
fn many_share_points_on_a_small_chunk_match_cold_and_need_the_inserted_points() {
    // chunk 1,024: the leader stores at grid-only multiples it would skip,
    // and a follower whose last full chunk (7,168) is grid-only for the
    // leader takes a 64-row step next, which reads the decoder window.
    let chunk = 1024;
    let leader = tokens(11, 10_000);
    let short = leader[..7_268].to_vec();
    let mut branch = leader[..9_000].to_vec();
    branch.extend(tokens(12, 1_500));
    let prompts = [leader.clone(), short.clone(), branch.clone()];
    let mut engine = Engine::new(chunk, Some(config(2000, chunk)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    assert_cold(chunk, &sims);
    assert_eq!(sims[1].rows, 7_268 - 7_168);
    // The branch shares 8 full chunks (8,192 rows; it diverges at 9,000).
    assert_eq!(sims[2].rows, 10_500 - 8_192);
    assert!(engine.inserted.contains(&(0, 7_168)), "the short follower's extent was a leader store point");
    let restored: Vec<(u64, Action)> =
        engine.outcomes.iter().filter(|(_, o)| matches!(o.action, Action::Restore(_))).map(|(a, o)| (*a, o.action)).collect();
    assert_eq!(restored, [(1, Action::Restore(7_168)), (2, Action::Restore(8_192))]);
    // Only the extents are extra snapshots: no other grid-only leader point.
    let extra: Vec<usize> = engine.inserted.iter().filter(|(a, _)| *a == 0).map(|(_, p)| *p).collect();
    assert_eq!(extra, [7_168]);

    // The fake engine is sensitive: a snapshot at 7,168 from a leader step
    // that skipped its decoder tail is not the cold state of `short`.
    let mut ablation = Engine::new(chunk, None);
    let mut alone = vec![ablation.admit(0, leader.clone())];
    while alone[0].pos < 7_168 {
        ablation.step(&mut alone);
    }
    assert_eq!(alone[0].pos, 7_168);
    ablation.store(&alone[0]);
    let mut late = vec![ablation.admit(1, short.clone())];
    assert_eq!(late[0].restored_at_admission, 7_168);
    ablation.run(&mut late);
    assert_ne!(late[0].first.unwrap().0, cold(chunk, &short).2);

    // And without the inserted points the planner's followers would only
    // ever see the leader's own checkpoints (no store at 7,168 at all).
    let mut engine = Engine::new(chunk, Some(config(2000, chunk)));
    engine.no_insert = true;
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    assert_cold(chunk, &sims);
    assert!(sims[1].rows > 7_268 - 7_168, "no share point at 7,168 without insertion");
}

#[test]
fn a_partial_prefix_shares_only_its_full_chunks() {
    let leader = tokens(21, 30_000);
    let mut follower = leader[..15_000].to_vec();
    follower.extend(tokens(22, 15_000));
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims = vec![engine.admit(0, leader), engine.admit(1, follower)];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(sims[1].rows, 30_000 - 12_288);
    assert_eq!(counts(&engine), (1, 1, 1, 0));
}

#[test]
fn no_sharing_below_one_chunk_or_below_min_tokens() {
    // Diverging at 8,000 tokens: less than one chunk in common.
    let leader = tokens(31, 26_000);
    let mut follower = leader[..8_000].to_vec();
    follower.extend(tokens(32, 18_000));
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims = vec![engine.admit(0, leader.clone()), engine.admit(1, follower)];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(sims[1].rows, 26_000);
    assert_eq!(counts(&engine), (0, 0, 0, 0));
    assert!(engine.outcomes.iter().all(|(_, o)| o.action == Action::Run));

    // One chunk in common but WW_PREFIX_SHARE_MIN_TOKENS = two chunks.
    let mut follower = leader[..15_000].to_vec();
    follower.extend(tokens(33, 11_000));
    let mut engine = Engine::new(CHUNK, Some(config(2000, 2 * CHUNK)));
    let mut sims = vec![engine.admit(0, leader), engine.admit(1, follower)];
    engine.run(&mut sims);
    assert_eq!(sims[1].rows, 26_000);
    assert_eq!(counts(&engine), (0, 0, 0, 0));
}

#[test]
fn a_stalled_leader_releases_its_follower_after_the_window_and_it_never_waits_again() {
    let prompts = edits(2);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    // Step 1: the leader computes [0, 12288), the follower waits.
    engine.step(&mut sims);
    assert_eq!((sims[0].pos, sims[1].pos), (12_288, 0));
    // The leader is masked (no progress) for three steps of 1 s.
    engine.frozen.insert(0);
    engine.step(&mut sims);
    engine.step(&mut sims);
    assert_eq!(sims[1].pos, 0, "still inside the 2 s window");
    engine.step(&mut sims);
    // Window expired: restore the published 12,288 and prefill from there.
    assert_eq!(sims[1].pos, 24_576);
    let (_, last) = *engine.outcomes.iter().rfind(|(a, _)| *a == 1).unwrap();
    assert!(last.fallback);
    assert_eq!(last.action, Action::Restore(12_288));
    assert_eq!(last.waited, Duration::from_millis(3000));
    engine.frozen.clear();
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(counts(&engine).3, 1);
    // After the fallback the follower never waits again.
    let after = engine.outcomes.iter().filter(|(a, o)| *a == 1 && o.action == Action::Wait).count();
    assert_eq!(after, 3, "only the three waits before the expiry");
}

#[test]
fn a_leader_that_leaves_the_step_releases_its_followers_at_once() {
    let prompts = edits(3);
    let mut engine = Engine::new(CHUNK, Some(config(60_000, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.step(&mut sims);
    // The leader's stream backs up (not in the step): the followers restore
    // the published 12,288 and go on, the earlier one now leads the other.
    engine.absent.insert(0);
    engine.step(&mut sims);
    assert_eq!(sims[1].pos, 24_576);
    // The other follower now waits for the first one (furthest ahead after
    // its restore) and restores its 24,576 once, one step later.
    assert_eq!(sims[2].pos, 0);
    engine.step(&mut sims);
    let (_, last) = *engine.outcomes.iter().rfind(|(a, _)| *a == 2).unwrap();
    assert_eq!((last.action, last.leader), (Action::Restore(24_576), Some(1)));
    engine.absent.clear();
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(counts(&engine).3, 0, "no window expiry");
}

#[test]
fn late_arrivals_beyond_the_resident_cap_restore_the_shared_prefix_at_admission() {
    // Eight edits, six resident slots: the last two are admitted when the
    // first two finish their prompts and restore at admission.
    let prompts = edits(8);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims: Vec<Sim> = prompts[..6].iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    let mut late: Vec<Sim> = prompts[6..].iter().enumerate().map(|(i, p)| engine.admit(6 + i as u64, p.clone())).collect();
    assert!(late.iter().all(|s| s.restored_at_admission == 24_576));
    engine.run(&mut late);
    assert_cold(CHUNK, &sims);
    assert_cold(CHUNK, &late);
    assert!(late.iter().all(|s| s.rows == 25_625 - 24_576));
    // A late arrival while the six are still prefilling follows like the rest.
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims: Vec<Sim> = prompts[..6].iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.step(&mut sims);
    sims.push(engine.admit(6, prompts[6].clone()));
    // The leader's 12,288 store (published right after its chunk) is
    // restored at admission (every lookup lands in-flight stores first).
    assert_eq!(sims[6].restored_at_admission, 12_288);
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(sims[6].rows, 25_625 - 24_576);
}

#[test]
fn pins_name_the_highest_published_point_while_followers_wait() {
    let prompts = edits(3);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    // Step 1: nothing published yet; step 2: 12,288 (both followers name the
    // same key, pinned once); step 3: the followers restore, nothing pinned.
    assert_eq!(engine.pins[0], Vec::<Key>::new());
    assert_eq!(engine.pins[1], vec![key(&prompts[0], 12_288)]);
    assert!(engine.pins[2..].iter().all(Vec::is_empty));
}

#[test]
fn the_leader_order_is_strict_and_a_chain_resolves_to_its_head() {
    let ids = tokens(41, 40_000);
    let keys = chunk_keys(&ids, CHUNK);
    let c = config(2000, CHUNK);
    let now = Instant::now();
    let view = |arrival, pos| Some(View::chunks(arrival, pos, &keys));
    // Same position: the earliest arrival runs, the others wait for it.
    let views = [view(3, 0), view(1, 0), view(2, 0)];
    let mut follows = [Follow::default(); 3];
    let p = plan(&c, CHUNK, &views, &mut follows, now, |_| false, |_, _| true);
    let actions: Vec<Action> = p.outcomes.iter().map(|o| o.action).collect();
    assert_eq!(actions, [Action::Wait, Action::Run, Action::Wait]);
    assert_eq!(p.outcomes[0].leader, Some(1));
    assert_eq!(p.outcomes[2].leader, Some(1));
    assert_eq!(p.publish, [vec![], vec![36_864], vec![]]);
    assert!(p.outcomes[1].new_leader && !p.outcomes[1].new_follower);
    // A session further ahead leads even a later arrival's earlier peer.
    let views = [view(1, 12_288), view(2, 24_576), view(3, 0)];
    let mut follows = [Follow::default(); 3];
    let p = plan(&c, CHUNK, &views, &mut follows, now, |_| false, |_, _| true);
    assert_eq!(p.outcomes[0].leader, Some(2));
    assert_eq!(p.outcomes[2].leader, Some(2));
    assert_eq!(p.outcomes[1].action, Action::Run);
    // A session with no keys (sharing off for it) is never matched.
    let views = [view(1, 0), Some(View::chunks(2, 0, &[]))];
    let mut follows = [Follow::default(); 2];
    let p = plan(&c, CHUNK, &views, &mut follows, now, |_| false, |_, _| true);
    assert!(p.outcomes.iter().all(|o| o.action == Action::Run));
}

#[test]
fn share_valid_keeps_chunk_multiples_at_or_below_the_last_full_chunk_and_the_cold_expert_path() {
    let full = |_| true;
    assert!(share_valid(25_625, CHUNK, 12_288, full));
    assert!(share_valid(25_625, CHUNK, 24_576, full));
    assert!(!share_valid(25_625, CHUNK, 36_864, full), "above the last full chunk");
    assert!(!share_valid(24_576, CHUNK, 24_576, full), "the prompt's end is not a restore point");
    assert!(!share_valid(25_625, CHUNK, 12_288 + 64, full), "not a chunk multiple");
    assert!(!share_valid(25_625, 128, 128, full), "below 256");
    // A grid-only point that changes the expert path is dropped; a legacy
    // checkpoint is kept as `grid_candidates` keeps it.
    let path = |rows: usize| rows > 40_000;
    assert!(!share_valid(50_000, CHUNK, 36_864, path), "grid-only, path flips");
    assert!(share_valid(50_000, CHUNK, 24_576, path), "legacy point (2 x chunk)");
}

#[test]
fn parse_defaults_bounds_and_inert_reasons() {
    assert_eq!(parse(None, None, None, CHUNK).unwrap(), None);
    assert_eq!(parse(Some("0"), Some("5"), Some("9"), CHUNK).unwrap(), None);
    assert_eq!(parse(Some("1"), None, None, CHUNK).unwrap(), Some(config(WINDOW_MS_DEFAULT, CHUNK)));
    assert_eq!(parse(Some("1"), Some("500"), Some("24576"), CHUNK).unwrap(), Some(config(500, 24_576)));
    for bad in [(Some("2"), None, None), (Some("1"), Some("0"), None), (Some("1"), Some("60001"), None),
                (Some("1"), Some("x"), None), (Some("1"), None, Some("0")), (Some("0"), None, Some("-1"))] {
        assert!(parse(bad.0, bad.1, bad.2, CHUNK).is_err(), "{bad:?}");
    }
    assert!(inert_reason(true, true, CHUNK).is_none());
    assert!(inert_reason(false, true, CHUNK).unwrap().contains("WW_PREFIX_GRID"));
    assert!(inert_reason(true, false, CHUNK).unwrap().contains("WW_PREFIX_RAM_MIB"));
    assert!(inert_reason(true, true, 12_300).is_some());
    assert_eq!(boot(None, true, true, CHUNK), None);
    assert_eq!(boot(Some(config(2000, CHUNK)), false, true, CHUNK), None);
}

#[test]
fn a_chain_resolves_to_the_running_root_and_never_times_out() {
    // M and L share two chunks, L and F three: before the fix F followed L,
    // which waited for M without moving, and F's window expired.
    let base = tokens(51, 40_000);
    let mut m = base[..30_000].to_vec();
    m.extend(tokens(52, 10_000));
    let l = base.clone();
    let mut f = base[..38_000].to_vec();
    f.extend(tokens(53, 2_000));
    let mut engine = Engine::new(CHUNK, Some(config(1500, CHUNK)));
    let mut sims = vec![engine.admit(0, m), engine.admit(1, l), engine.admit(2, f)];
    engine.step(&mut sims);
    let first: Vec<(u64, Option<u64>, Action)> = engine.outcomes.iter().map(|(a, o)| (*a, o.leader, o.action)).collect();
    assert_eq!(first, [(0, None, Action::Run), (1, Some(0), Action::Wait), (2, Some(0), Action::Wait)]);
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(counts(&engine).3, 0, "no window expiry");
    // F rides M to 24,576, then L (same position, earlier arrival) to 36,864.
    assert_eq!(sims[1].rows, 40_000 - 24_576);
    assert_eq!(sims[2].rows, 40_000 - 36_864);
    assert_eq!(sims[2].member.restored, 36_864);
}

#[test]
fn superseded_share_points_leave_the_tier_and_at_most_four_are_held() {
    // Followers sharing 3, 6 and 9 chunks of 1,024 with one leader: the
    // leader stores the three extents (3,072 and 6,144 and 9,216 are not its
    // own checkpoints except 9,216 = its last full chunk), and drops each
    // from RAM once a higher point is stored and nobody is pinned to it.
    let chunk = 1024;
    let leader = tokens(61, 10_000);
    let follower = |shared: usize, seed| {
        let mut ids = leader[..shared + 500].to_vec();
        ids.extend(tokens(seed, 3_000));
        ids
    };
    let prompts = [leader.clone(), follower(3_072, 62), follower(6_144, 63), follower(9_216, 64)];
    let mut engine = Engine::new(chunk, Some(config(2000, chunk)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    assert_cold(chunk, &sims);
    for (i, shared) in [(1, 3_072), (2, 6_144), (3, 9_216)] {
        assert_eq!(sims[i].member.restored, shared, "follower {i}");
    }
    let mut dropped = engine.dropped.clone();
    dropped.sort_unstable();
    assert_eq!(dropped, [(0, 3_072), (0, 6_144)]);
    assert!(!engine.tier.target.contains_key(&key(&leader, 3_072)));
    assert!(!engine.tier.target.contains_key(&key(&leader, 6_144)));
    assert!(engine.tier.target.contains_key(&key(&leader, 9_216)), "the leader's last full chunk stays (a checkpoint)");
    // Its own checkpoints are never dropped.
    assert!(engine.tier.target.contains_key(&key(&leader, 4_096)));

    // The cap: six extents ahead, four inserted (largest first); one that is
    // already a checkpoint costs nothing.
    let mut points = checkpoints(100_000, chunk);
    let mut share = Vec::new();
    let lead = insert_extents(&mut points, 0, &mut share, 0, 100_000, &[3_072, 5_120, 6_144, 7_168, 9_216, 10_240, 8_192]);
    assert!(lead);
    share.sort_unstable();
    assert_eq!(share, [6_144, 7_168, 9_216, 10_240]);
    assert!(points.contains(&8_192) && !points.contains(&3_072));
    // Extents at or below the position or at the prompt end are ignored.
    let mut share = Vec::new();
    assert!(!insert_extents(&mut points, 0, &mut share, 20_480, 100_000, &[9_216, 20_480]));
    assert!(!insert_extents(&mut vec![], 0, &mut share, 0, 4_096, &[4_096]));
    // superseded: only stored share points below the highest stored point.
    let points = vec![1_024, 2_048, 3_072, 4_096, 6_144, 8_192];
    assert_eq!(superseded(&points, 4, &[3_072, 6_144]), [3_072]);
    assert_eq!(superseded(&points, 3, &[3_072, 6_144]), Vec::<usize>::new());
    assert_eq!(superseded(&points, 6, &[3_072, 6_144]), [3_072, 6_144]);
}

#[test]
fn a_cancelled_waiting_follower_closes_its_wait_and_leaves_no_state_behind() {
    let ids = tokens(71, 30_000);
    let keys = chunk_keys(&ids, CHUNK);
    let c = config(2000, CHUNK);
    let t0 = Instant::now();
    let view = |arrival, pos| Some(View::chunks(arrival, pos, &keys));
    let mut follows = [Follow::default(); 2];
    let p = plan(&c, CHUNK, &[view(0, 0), view(1, 0)], &mut follows, t0, |_| false, |_, _| true);
    assert_eq!(p.outcomes[1].action, Action::Wait);
    assert!(!follows[1].idle());
    // The follower's stream closed (the scheduler drops its slot): not in
    // the next step. Its wait is closed and counted; the leader runs alone.
    let t1 = t0 + Duration::from_millis(700);
    let p = plan(&c, CHUNK, &[view(0, 12_288), None], &mut follows, t1, |_| true, |_, _| true);
    assert_eq!(p.outcomes[1], Outcome { waited: Duration::from_millis(700), ..Outcome::default() });
    assert!(follows[1].idle());
    assert!(p.publish[0].is_empty() && p.pins.is_empty(), "no follower left: no share point, no pin");
}

#[test]
fn record_folds_outcomes_into_the_counters() {
    let before: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let o = Outcome {
        action: Action::Restore(24_576),
        new_follower: true,
        new_leader: false,
        fallback: true,
        waited: Duration::from_millis(1_500),
        leader: Some(0),
        masked_restart: false,
    };
    record(&o, 24_576, CHUNK);
    record(&Outcome { new_leader: true, ..Outcome::default() }, 0, CHUNK);
    let after: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let delta: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
    // leaders, followers, restores, chunks, rows, wait us, fallbacks,
    // restores at step ends, masked window restarts
    assert_eq!(delta, [1, 1, 1, 2, 24_576, 1_500_000, 1, 0, 0]);
    let before: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let at_end = Outcome { action: Action::Restore(25_600), masked_restart: true, ..Outcome::default() };
    record(&at_end, 1_024, CHUNK);
    let after: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let delta: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
    assert_eq!(delta, [0, 0, 1, 0, 1_024, 0, 0, 1, 1]);
}

// ---- docs/notes/burst-ttft-and-share-extents-2026-12-13.md §4-5 --------------

/// The session G six-edit fixture as tokenized (§4.2): six 25,625-token
/// prompts whose first difference is at token 25,603 (the start-function
/// number), so their keys agree at 25,600 = every prompt's `last_prefix`.
fn edits_first_differing_at(n: usize, first_diff: usize) -> Vec<Vec<u32>> {
    let common = tokens(7, first_diff);
    (0..n)
        .map(|i| {
            let mut ids = common.clone();
            ids.extend(tokens(300 + i as u32, 25_625 - first_diff));
            ids
        })
        .collect()
}

fn restores(engine: &Engine) -> Vec<usize> {
    engine
        .outcomes
        .iter()
        .filter_map(|(_, o)| if let Action::Restore(at) = o.action { Some(at) } else { None })
        .collect()
}

/// The 25,600 case: the shared extent is the common cold step end 25,600
/// (both prompts' `last_prefix`, a checkpoint every request stores), the
/// followers restore there and prefill only their 25 final rows, and every
/// session's state, drafter window and first token equal cold prefill's.
#[test]
fn step_extents_share_the_six_edits_at_their_common_last_prefix_and_match_cold() {
    let prompts = edits_first_differing_at(6, 25_603);
    assert!(prompts.iter().all(|p| p.len() == 25_625));
    assert_eq!(checkpoints(25_625, CHUNK), [12_288, 24_576, 25_600]);
    assert_eq!(share_step_ends(25_625, CHUNK, &[]), [25_600]);
    for p in &prompts[1..] {
        assert_eq!(key(p, 25_600), key(&prompts[0], 25_600), "the keys agree at 25,600");
        assert_ne!(key(p, 25_625 - 1), key(&prompts[0], 25_625 - 1));
    }
    // Today (`chunk`): restores at the last full chunk, 1,049-row tails.
    let mut chunked = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    let mut base: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| chunked.admit(i as u64, p.clone())).collect();
    chunked.run(&mut base);
    assert_cold(CHUNK, &base);
    assert_eq!(restores(&chunked), [24_576; 5]);
    // `step`: one leader step more, then 25-row tails.
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    assert!(sims.iter().all(|s| s.member.ends == [(25_600, key(&s.ids, 25_600))]));
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [25_600; 5]);
    assert_eq!(sims[0].rows, 25_625);
    for s in &sims[1..] {
        assert_eq!(s.rows, 25, "arrival {}", s.arrival);
        assert_eq!(s.member.restored, 25_600);
    }
    assert_eq!(counts(&engine), (1, 5, 5, 0));
    // No new store: 25,600 is the leader's own checkpoint, never inserted.
    assert!(engine.inserted.is_empty(), "{:?}", engine.inserted);
    // Every first token in the step of the leader's, as in round robin.
    let steps: Vec<usize> = sims.iter().map(|s| s.first.unwrap().1).collect();
    assert!(steps.iter().all(|&s| s == steps[0]), "{steps:?}");
    assert_eq!(steps[0], base[0].first.unwrap().1);
    // A fixture diverging below 25,600 has no common step end above the
    // last full chunk: the extent falls back to 24,576.
    let early = edits(6);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims: Vec<Sim> = early.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [24_576; 5]);
}

/// Prompts of unequal length: equal keys up to the shorter one's
/// `last_prefix`, but the longer one's cold schedule has no step end there
/// (its last full chunk differs): no step extent.
#[test]
fn step_extents_need_the_same_steps_below_the_extent() {
    let long = tokens(9, 40_000);
    let short = long[..25_625].to_vec();
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims = vec![engine.admit(0, long.clone()), engine.admit(1, short.clone())];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [24_576]);
}

/// `shared_extent` on synthetic schedules (§4.2 design steps 1-2): the
/// largest common step end with equal keys and equal step ends below it.
#[test]
fn shared_extent_takes_the_largest_common_step_end_with_equal_steps_below() {
    let ids = tokens(5, 30_000);
    let keys = chunk_keys(&ids[..25_625], CHUNK);
    assert_eq!(keys.len(), 2);
    let k = |at: usize| key(&ids, at);
    let other = |at: usize| {
        let mut x = k(at);
        x[0] ^= 1;
        x
    };
    let mk = |keys: &[Key], ends: Vec<(usize, Key)>| (keys.to_vec(), ends);
    let check = |f: &(Vec<Key>, Vec<(usize, Key)>), l: &(Vec<Key>, Vec<(usize, Key)>)| {
        let fv = View { arrival: 1, pos: 0, keys: &f.0, ends: &f.1, masked: false };
        let lv = View { arrival: 0, pos: 0, keys: &l.0, ends: &l.1, masked: false };
        shared_extent(&fv, &lv, CHUNK)
    };
    // The 25,600 case.
    let a = mk(&keys, vec![(25_600, k(25_600))]);
    assert_eq!(check(&a, &a), 25_600);
    // Chunk rule (no step ends on either side): the chunk multiples only.
    let plain = mk(&keys, vec![]);
    assert_eq!(check(&plain, &a), 24_576);
    assert_eq!(check(&a, &plain), 24_576);
    // A common turn clip, then different last blocks: the clip.
    let f = mk(&keys, vec![(24_832, k(24_832)), (25_600, k(25_600))]);
    let l = mk(&keys, vec![(24_832, k(24_832)), (25_600, other(25_600))]);
    assert_eq!(check(&f, &l), 24_832);
    // One side has a step end the other has not (a clip only the leader's
    // schedule has): the schedules differ above the last full chunk.
    let f = mk(&keys, vec![(25_600, k(25_600))]);
    let l = mk(&keys, vec![(24_832, k(24_832)), (25_600, k(25_600))]);
    assert_eq!(check(&f, &l), 24_576);
    // Different last full chunks (unequal chunk-key counts): no step extent.
    let three = [keys[0], keys[1], k(29_952)];
    let l = mk(&three, vec![(25_600, k(25_600))]);
    assert_eq!(check(&a, &l), 24_576);
    // A chunk key differs: the common chunk multiples only.
    let l = mk(&[keys[0], other(24_576)], vec![(25_600, k(25_600))]);
    assert_eq!(check(&a, &l), 12_288);
    // The member key lookup covers both kinds of points.
    let m = Member { keys: keys.clone(), ends: vec![(25_600, k(25_600))], ..Default::default() };
    assert_eq!(m.key_at(12_288, CHUNK), Some(keys[0]));
    assert_eq!(m.key_at(24_576, CHUNK), Some(keys[1]));
    assert_eq!(m.key_at(25_600, CHUNK), Some(k(25_600)));
    assert_eq!(m.key_at(36_864, CHUNK), None);
    assert_eq!(m.key_at(25_536, CHUNK), None);
    assert!(step_end(25_600, CHUNK) && !step_end(24_576, CHUNK));
}

/// `share_valid_at`: chunk multiples as `share_valid`; above the last full
/// chunk only `last_prefix` and the turn clips that keep the expert path.
#[test]
fn share_valid_at_accepts_last_prefix_and_clips_above_the_last_full_chunk() {
    let full = |_| true;
    assert!(share_valid_at(25_625, CHUNK, 24_576, &[], full));
    assert!(share_valid_at(25_625, CHUNK, 25_600, &[], full), "last_prefix");
    assert!(!share_valid_at(25_625, CHUNK, 25_536, &[], full), "not a step end");
    assert!(share_valid_at(25_625, CHUNK, 24_832, &[24_832], full), "a turn clip");
    let path = |rows: usize| rows > 1_000;
    assert!(!share_valid_at(25_625, CHUNK, 24_832, &[24_832], path), "a clip that flips the expert path");
    assert!(share_valid_at(25_625, CHUNK, 25_600, &[], path), "last_prefix is a legacy checkpoint");
    assert!(!share_valid_at(25_600, CHUNK, 25_600, &[], full), "the prompt's end is not a restore point");
    assert!(!share_valid_at(25_625, CHUNK, 12_352, &[12_352], full), "below the last full chunk");
    assert_eq!(share_step_ends(25_625, CHUNK, &[24_832, 12_352, 25_700]), [24_832, 25_600]);
    assert_eq!(share_step_ends(24_577, CHUNK, &[]), Vec::<usize>::new(), "last_prefix = last_compute");
}

/// §5 (B2): under arrival order a leader masked by an earlier arrival does
/// not age the window: its followers keep waiting for 10 windows and then
/// restore at the extent once it runs. Without the mask flag (a leader that
/// was offered a chunk and did not move) the window still expires.
#[test]
fn a_masked_leader_does_not_age_the_window_and_its_followers_keep_the_dedup() {
    let prompts = edits(3);
    let mut engine = Engine::new(CHUNK, Some(config(500, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.step(&mut sims);
    assert_eq!((sims[0].pos, sims[1].pos, sims[2].pos), (12_288, 0, 0));
    // Ten 500 ms windows (1 s steps) behind an earlier arrival.
    engine.frozen.insert(0);
    engine.masked.insert(0);
    for _ in 0..10 {
        engine.step(&mut sims);
    }
    assert_eq!((sims[0].pos, sims[1].pos, sims[2].pos), (12_288, 0, 0), "followers still wait");
    assert_eq!(counts(&engine).3, 0, "no window expiry");
    // The first of the ten steps sees the leader's move to 12,288 (a plain
    // restart); the nine after it are masked restarts, for both followers.
    let restarts = engine.outcomes.iter().filter(|(_, o)| o.masked_restart).count();
    assert_eq!(restarts, 2 * 9, "both followers restart their window every masked step");
    // The order offers the leader a chunk again. The plan of that step still
    // sees the mask of the step before (`Member::masked` is the last step's),
    // so it restarts the window once more; the next plan sees the leader move.
    engine.frozen.clear();
    engine.step(&mut sims);
    assert_eq!(sims[0].pos, 24_576);
    assert_eq!(counts(&engine).3, 0, "no window expiry");
    engine.masked.clear();
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(counts(&engine), (1, 2, 2, 0));
    assert_eq!(restores(&engine), [24_576; 2]);
    for s in &sims[1..] {
        assert_eq!(s.rows, 25_625 - 24_576);
    }
    // The same stall without the mask flag expires the window (today's rule).
    let mut engine = Engine::new(CHUNK, Some(config(500, CHUNK)));
    let mut sims: Vec<Sim> = prompts.iter().enumerate().map(|(i, p)| engine.admit(i as u64, p.clone())).collect();
    engine.step(&mut sims);
    engine.frozen.insert(0);
    engine.step(&mut sims);
    engine.step(&mut sims);
    assert_eq!(counts(&engine).3, 2, "an unmasked stall still falls back");
}

// ---- review 2026-12-13 A2: step extents with turn clips ------------------------

/// Two 25,625-token prompts equal up to `first_diff`, with turn clips.
fn clipped_pair(first_diff: usize) -> (Vec<u32>, Vec<u32>) {
    let common = tokens(11, first_diff);
    let tail = |seed| {
        let mut ids = common.clone();
        ids.extend(tokens(seed, 25_625 - first_diff));
        ids
    };
    (tail(401), tail(402))
}

/// The steps a session ran after its last restore equal its cold run's
/// steps from that position on (start, rows, horizon, skip, observe).
fn assert_cold_plans(chunk: usize, s: &Sim, from: usize) {
    let (_, _, _, cold) = cold_with(chunk, &s.ids, &s.clips);
    let cold: Vec<StepPlan> = cold.into_iter().filter(|p| p.0 >= from).collect();
    let ran: Vec<StepPlan> = s.plans.iter().copied().filter(|p| p.0 >= from).collect();
    assert_eq!(ran, cold, "plan fields of arrival {} from {from}", s.arrival);
    assert_eq!(cold.first().map(|p| p.0), Some(from), "{from} is a cold step start of arrival {}", s.arrival);
}

/// A leader/follower pair with a common turn clip in the shared region
/// (24,832, above the last full chunk 24,576) and a clip of each in its own
/// tail (after the first difference at 25,000): the step extent is the
/// common clip, the leader stores there (a share point at its own clip, a
/// new kind of tier entry), the follower restores there, and its state,
/// drafter window, first token and every plan field after the restore are
/// its cold run's.
#[test]
fn step_extents_restore_at_a_common_turn_clip_and_match_the_cold_plan() {
    let (lead, follow) = clipped_pair(25_000);
    let (lead_clips, follow_clips) = (vec![24_832, 25_216], vec![24_832, 25_408]);
    assert_eq!(share_step_ends(25_625, CHUNK, &lead_clips), [24_832, 25_216, 25_600]);
    assert_eq!(key(&lead, 24_832), key(&follow, 24_832));
    assert_ne!(key(&lead, 25_216), key(&follow, 25_216));
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims = vec![engine.admit_with(0, lead, lead_clips), engine.admit_with(1, follow, follow_clips)];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [24_832]);
    assert_eq!(counts(&engine), (1, 1, 1, 0));
    assert!(engine.inserted.contains(&(0, 24_832)), "the leader stores at its own clip: {:?}", engine.inserted);
    assert_eq!(sims[1].rows, 25_625 - 24_832);
    assert_cold_plans(CHUNK, &sims[0], 0);
    assert_cold_plans(CHUNK, &sims[1], 24_832);
    // The ablation: a leader that does not store at the clip publishes
    // nothing above 24,576 and the follower restores there instead.
    let (lead, follow) = clipped_pair(25_000);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    engine.no_insert = true;
    let mut sims =
        vec![engine.admit_with(0, lead, vec![24_832, 25_216]), engine.admit_with(1, follow, vec![24_832, 25_408])];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [24_576]);
    assert_cold_plans(CHUNK, &sims[1], 24_576);
}

/// A clip only the leader has in the shared region: the two cold schedules
/// differ above the last full chunk (the follower has no step end there), so
/// the extent is the last full chunk, and the follower's plan after the
/// restore is its cold one (no step end at the leader's clip).
#[test]
fn step_extents_ignore_a_clip_only_the_leader_has() {
    let (lead, follow) = clipped_pair(25_000);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims = vec![engine.admit_with(0, lead, vec![24_832]), engine.admit_with(1, follow, Vec::new())];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [24_576]);
    assert!(sims[1].plans.iter().all(|p| p.0 != 24_832), "{:?}", sims[1].plans);
    assert_cold_plans(CHUNK, &sims[1], 24_576);
    // The same pair where both have the clip and also the same 25,600 key
    // (first difference at 25,603): the extent is 25,600, above the clip.
    let (lead, follow) = clipped_pair(25_603);
    let mut engine = Engine::new(CHUNK, Some(config(2000, CHUNK)));
    engine.step_ends = true;
    let mut sims = vec![engine.admit_with(0, lead, vec![24_832]), engine.admit_with(1, follow, vec![24_832])];
    engine.run(&mut sims);
    assert_cold(CHUNK, &sims);
    assert_eq!(restores(&engine), [25_600]);
    assert_cold_plans(CHUNK, &sims[1], 25_600);
}
