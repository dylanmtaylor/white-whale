//! `WW_PREFIX_SHARE=1` (boot-only, default off): concurrent prompts with a
//! common prefix of at least one chunk compute it once
//! (docs/notes/shared-prefix-dedup-2026-12-10.md).
//!
//! Per step (`Model::step_batch`), `plan` pairs every prefilling session F
//! with a leader L: a prefilling session ahead of F in (position, earlier
//! arrival) order whose prompt shares at least `WW_PREFIX_SHARE_MIN_TOKENS`
//! rows with F's, compared on the prefix tier's own chunk keys. While L is
//! still computing the shared chunks and makes progress within
//! `WW_PREFIX_SHARE_WINDOW_MS`, F waits (an empty step). L stores every shared
//! chunk multiple right after the chunk that ends there (`publish`), so F
//! restores the highest published point once L is through and prefills only
//! its tail. Restores land only at chunk multiples, where cold prefill ends a
//! step (the `WW_PREFIX_GRID` identity argument), so outputs equal the cold
//! path. Nothing here touches the GPU: `Model` executes the plan.
//!
//! `WW_PREFIX_SHARE_EXTENT=chunk|step` (runtime, default `chunk` = the rule
//! above; docs/notes/burst-ttft-and-share-extents-2026-12-13.md §4): with
//! `step` the shared extent may also be a step end above the last full chunk
//! (a turn clip or `last_prefix`) that both cold schedules have, with equal
//! keys and equal step ends below it (`shared_extent`). Such a point is a step
//! end of the follower's own cold prefill, so a restore there is still the
//! cold state; `last_prefix` is a store point every request already has.
//!
//! The window (`WW_PREFIX_SHARE_WINDOW_MS`) counts only steps in which the
//! prompt order offered the leader a chunk: a leader masked by an earlier
//! arrival (`View::masked`) restarts the clock like a moved position, so under
//! `WW_PROMPT_ORDER=arrival*` a queued leader's followers keep their dedup.
use crate::prefix::Key;
use anyhow::{bail, ensure, Context, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// `WW_PREFIX_SHARE_WINDOW_MS` default: how long a follower waits for its
/// leader's next chunk before prefilling itself.
pub(crate) const WINDOW_MS_DEFAULT: u64 = 2000;
pub(crate) const WINDOW_MS_MAX: u64 = 60_000;

/// The effective settings of a share boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub window: Duration,
    /// The least shared extent (rows) worth waiting for; shares happen at
    /// chunk multiples, so a value below one chunk acts as one chunk.
    pub min_tokens: usize,
}

fn flag(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_SHARE must be 0 or 1, got {other:?}"),
    }
}

/// The three variables; a bad value fails the boot whether or not sharing is
/// on. `None` = off.
pub(crate) fn parse(on: Option<&str>, window_ms: Option<&str>, min_tokens: Option<&str>, chunk: usize) -> Result<Option<Config>> {
    let on = flag(on)?;
    let window = match window_ms.map(str::trim).filter(|v| !v.is_empty()) {
        None => WINDOW_MS_DEFAULT,
        Some(v) => {
            let ms: u64 = v.parse().with_context(|| format!("WW_PREFIX_SHARE_WINDOW_MS must be an integer, got {v:?}"))?;
            ensure!((1..=WINDOW_MS_MAX).contains(&ms), "WW_PREFIX_SHARE_WINDOW_MS must be between 1 and {WINDOW_MS_MAX}");
            ms
        }
    };
    let min_tokens = match min_tokens.map(str::trim).filter(|v| !v.is_empty()) {
        None => chunk,
        Some(v) => {
            let n: usize = v.parse().with_context(|| format!("WW_PREFIX_SHARE_MIN_TOKENS must be an integer, got {v:?}"))?;
            ensure!((1..=524_288).contains(&n), "WW_PREFIX_SHARE_MIN_TOKENS must be between 1 and 524288");
            n
        }
    };
    Ok(on.then_some(Config { window: Duration::from_millis(window), min_tokens }))
}

/// `parse` on the environment.
pub(crate) fn configured(chunk: usize) -> Result<Option<Config>> {
    let var = |name| crate::env::var(name).ok();
    parse_extent(var("WW_PREFIX_SHARE_EXTENT").as_deref())?;
    parse(
        var("WW_PREFIX_SHARE").as_deref(),
        var("WW_PREFIX_SHARE_WINDOW_MS").as_deref(),
        var("WW_PREFIX_SHARE_MIN_TOKENS").as_deref(),
        chunk,
    )
}

/// `WW_PREFIX_SHARE_EXTENT`: `chunk` (unset, the default) or `step`; `true` = step.
pub(crate) fn parse_extent(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("chunk") => Ok(false),
        Some("step") => Ok(true),
        Some(other) => bail!("WW_PREFIX_SHARE_EXTENT must be chunk or step, got {other:?}"),
    }
}

/// `/admin/flags` validator and cell code (src/runtime_flags.rs).
pub(crate) fn valid_extent(v: &str) -> bool {
    matches!(v, "chunk" | "step")
}
pub(crate) fn encode_extent(v: Option<&str>) -> u64 {
    parse_extent(v).unwrap_or(false).into()
}

/// The extent rule in effect: a runtime override wins over the boot value.
/// Read at admission (whether a prompt takes step-end keys) and once per step
/// (whether the planner looks at them).
pub(crate) fn extent_step() -> bool {
    static BOOT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::runtime_flags::PREFIX_SHARE_EXTENT.flag().unwrap_or_else(|| {
        *BOOT.get_or_init(|| parse_extent(crate::env::var("WW_PREFIX_SHARE_EXTENT").ok().as_deref()).unwrap_or(false))
    })
}

/// Why a requested share is inert, or `None` when it is in effect.
pub(crate) fn inert_reason(grid: bool, ram_tier: bool, chunk: usize) -> Option<&'static str> {
    if !grid {
        return Some("needs an active WW_PREFIX_GRID (restores only at chunk multiples, where cold prefill ends a step)");
    }
    if !ram_tier {
        return Some("WW_PREFIX_RAM_MIB=0: a leader's share points are published in the RAM tier");
    }
    if !chunk.is_multiple_of(crate::prefix::PREFIX_BLOCK_TOKENS) {
        return Some("the prefill chunk is not a multiple of the 64-token prefix block");
    }
    None
}

/// The boot decision: the effective config (or `None`) and its boot line.
pub(crate) fn boot(requested: Option<Config>, grid: bool, ram_tier: bool, chunk: usize) -> Option<Config> {
    let reason = inert_reason(grid, ram_tier, chunk);
    // Recorded whether or not sharing is requested: a runtime `WW_PREFIX_SHARE=1`
    // is refused where it would be inert (`runtime_flags::condition_refusal`).
    let _ = BOOT_INERT.set(reason);
    let config = requested?;
    match reason {
        None => eprintln!(
            "prefix share: on (followers wait up to {} ms per leader chunk; at least {} shared tokens; chunk {chunk})",
            config.window.as_millis(),
            config.min_tokens
        ),
        Some(why) => eprintln!("prefix share: requested but inert: {why}"),
    }
    ACTIVE.store(reason.is_none(), Relaxed);
    reason.is_none().then_some(config)
}

/// The boot's `inert_reason` (set once by `boot`).
static BOOT_INERT: std::sync::OnceLock<Option<&'static str>> = std::sync::OnceLock::new();

/// Why sharing could not be in effect on this boot (`None` = it can); before
/// the prefix tier is open, a reason as well.
pub(crate) fn inert_on_boot() -> Option<&'static str> {
    *BOOT_INERT.get().unwrap_or(&Some("the prefix tier is not open yet"))
}

/// The share configuration in effect now: `boot` (the `Model::open`
/// decision) unless a runtime override of `WW_PREFIX_SHARE`,
/// `_WINDOW_MS` or `_MIN_TOKENS` is published (`POST /admin/flags`; the
/// switch itself only on an idle engine), then the merged values. Never on a
/// boot where sharing is inert. Read at admission (share keys) and once per
/// step (`Model::share_pass`).
pub(crate) fn effective(boot: Option<Config>, chunk: usize) -> Option<Config> {
    effective_with(boot, chunk, inert_on_boot())
}

/// `effective` with the boot's inert reason given (tests).
pub(crate) fn effective_with(boot: Option<Config>, chunk: usize, inert: Option<&str>) -> Option<Config> {
    use crate::runtime_flags::{PREFIX_SHARE, PREFIX_SHARE_MIN_TOKENS, PREFIX_SHARE_WINDOW_MS};
    if PREFIX_SHARE.get().is_none() && PREFIX_SHARE_WINDOW_MS.get().is_none() && PREFIX_SHARE_MIN_TOKENS.get().is_none() {
        return boot;
    }
    if inert.is_some() {
        return None;
    }
    let var = |name| crate::env::var(name).ok();
    let on = PREFIX_SHARE.flag().unwrap_or_else(|| flag(var("WW_PREFIX_SHARE").as_deref()).unwrap_or(false));
    if !on {
        return None;
    }
    // The boot validated the environment's values (a bad one fails the boot).
    let env = parse(Some("1"), var("WW_PREFIX_SHARE_WINDOW_MS").as_deref(), var("WW_PREFIX_SHARE_MIN_TOKENS").as_deref(), chunk)
        .ok()
        .flatten()
        .unwrap_or(Config { window: Duration::from_millis(WINDOW_MS_DEFAULT), min_tokens: chunk });
    Some(Config {
        window: PREFIX_SHARE_WINDOW_MS.get().map_or(env.window, Duration::from_millis),
        min_tokens: match PREFIX_SHARE_MIN_TOKENS.get() {
            None => env.min_tokens,
            Some(0) => chunk,
            Some(n) => n as usize,
        },
    })
}

/// After a runtime change of `WW_PREFIX_SHARE`: `/metrics`
/// `prefix_share.active` follows the switch in effect.
pub(crate) fn republish() {
    use crate::runtime_flags::PREFIX_SHARE;
    let on = PREFIX_SHARE
        .flag()
        .unwrap_or_else(|| flag(crate::env::var("WW_PREFIX_SHARE").ok().as_deref()).unwrap_or(false));
    ACTIVE.store(on && inert_on_boot().is_none(), Relaxed);
}

/// Per-session share state (`Session::share`).
#[derive(Clone, Debug, Default)]
pub(crate) struct Member {
    /// The tier key of the prompt at every chunk multiple up to its last
    /// full chunk: `keys[k]` covers `(k + 1) * chunk` tokens. Empty when
    /// sharing is off, for idle tool replays and the warm-up, and for a
    /// prompt with no full chunk below its last token.
    pub keys: Vec<Key>,
    /// Points inserted into this session's store points as a leader (stored
    /// RAM-only; its own checkpoints are stored as before). A point leaves
    /// this list when it is dropped from the RAM tier (`superseded`).
    pub points: Vec<usize>,
    pub follow: Follow,
    /// Prompt rows this session skipped by share restores (after admission):
    /// the scheduler moves them from prefilled to restored (`/metrics`
    /// `prompt_tokens`, `prefix_reused_tokens`, the API's cached tokens).
    pub restored: usize,
    /// `WW_PREFIX_SHARE_EXTENT=step` at admission: the step ends of the cold
    /// schedule above the last full chunk (turn clips, then `last_prefix`),
    /// ascending, with their tier keys. Empty otherwise.
    pub ends: Vec<(usize, Key)>,
    /// The prompt order passed over this prefilling session in the last step
    /// (an arrival-order mask): as a leader its followers' window restarts.
    pub masked: bool,
}

impl Member {
    /// The tier key of this prompt at a share point `at`: a chunk multiple up
    /// to the last full chunk, or one of the step ends above it.
    pub(crate) fn key_at(&self, at: usize, chunk: usize) -> Option<Key> {
        key_of(&self.keys, &self.ends, at, chunk).copied()
    }
}

fn key_of<'a>(keys: &'a [Key], ends: &'a [(usize, Key)], at: usize, chunk: usize) -> Option<&'a Key> {
    if at > 0 && at.is_multiple_of(chunk) && at / chunk <= keys.len() {
        return keys.get(at / chunk - 1);
    }
    ends.iter().find(|(p, _)| *p == at).map(|(_, k)| k)
}

/// At most this many inserted share points per leader at a time (the
/// largest extents win); with `superseded` a leader holds at most this many
/// RAM-only share snapshots.
pub(crate) const POINTS_MAX: usize = 4;

/// Executor side of `Plan::publish` for one leader at `pos` (after this
/// step's restores): insert the followers' extents above `pos` (at most
/// `POINTS_MAX` held, largest first) into its store `points` (sorted, from
/// `next_point` on) and record them in `share_points`. Every extent is a
/// chunk multiple at or below the leader's last full chunk, or (step extents)
/// one of its cold step ends above it, so the row split of its steps does not
/// change. Returns whether the leader has a share
/// point ahead (store right after the chunk that reaches it).
pub(crate) fn insert_extents(
    points: &mut Vec<usize>,
    next_point: usize,
    share_points: &mut Vec<usize>,
    pos: usize,
    prompt_len: usize,
    extents: &[usize],
) -> bool {
    let mut wanted: Vec<usize> = extents.iter().copied().filter(|&e| e > pos && e < prompt_len).collect();
    wanted.sort_unstable_by(|a, b| b.cmp(a));
    wanted.dedup();
    let mut lead = false;
    for e in wanted {
        if !share_points.contains(&e) {
            match points.binary_search(&e) {
                // Already one of its own checkpoints: stored as before.
                Ok(_) => {}
                Err(at) => {
                    if share_points.iter().filter(|&&p| p > pos).count() >= POINTS_MAX {
                        continue;
                    }
                    debug_assert!(at >= next_point);
                    points.insert(at, e);
                    share_points.push(e);
                }
            }
        }
        lead = true;
    }
    lead
}

/// Inserted share points of a leader that are stored and superseded: a
/// higher store point (its own checkpoint or another share point) is
/// already stored. The caller keeps those a follower is pinned to and drops
/// the rest from the RAM tier.
pub(crate) fn superseded(points: &[usize], next_point: usize, share_points: &[usize]) -> Vec<usize> {
    let stored = &points[..next_point.min(points.len())];
    let Some(&top) = stored.last() else { return Vec::new() };
    share_points.iter().copied().filter(|&p| p < top && stored.contains(&p)).collect()
}

/// A session's follower bookkeeping, carried across steps.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Follow {
    /// Fell back after a window expiry: prefills itself from here on.
    done: bool,
    /// Counted once as a follower / a leader (`/metrics`).
    counted: bool,
    led: bool,
    /// The current wait began here (closed by the next non-wait decision).
    wait_started: Option<Instant>,
    /// The leader (arrival) and its position when last seen to move.
    progress: Option<(u64, usize, Instant)>,
    /// The shared extent with the leader last followed: when that leader
    /// leaves the step, what it published up to here is still restored.
    extent: usize,
}

impl Follow {
    /// No wait open and no leader tracked: a step without prefilling
    /// sessions has nothing to close for this session.
    pub(crate) fn idle(&self) -> bool {
        self.wait_started.is_none() && self.progress.is_none()
    }
}

/// A prefilling session as the planner sees it.
pub(crate) struct View<'a> {
    pub arrival: u64,
    pub pos: usize,
    pub keys: &'a [Key],
    /// `Member::ends` while `WW_PREFIX_SHARE_EXTENT=step` is in effect, else empty.
    pub ends: &'a [(usize, Key)],
    /// `Member::masked`: the prompt order passed over it in the last step.
    pub masked: bool,
}

impl<'a> View<'a> {
    /// A view with no step ends that was not masked (the chunk rule).
    #[cfg(test)]
    pub(crate) fn chunks(arrival: u64, pos: usize, keys: &'a [Key]) -> Self {
        Self { arrival, pos, keys, ends: &[], masked: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Action {
    /// Prefill as usual.
    Run,
    /// An empty step: the leader is computing the shared chunks.
    Wait,
    /// Restore at this chunk multiple, then prefill from there.
    Restore(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Outcome {
    pub action: Action,
    /// Counted as a follower for the first time in this step.
    pub new_follower: bool,
    /// Counted as a leader for the first time in this step.
    pub new_leader: bool,
    /// A window expiry: this session prefills itself from now on.
    pub fallback: bool,
    /// The wait that ended in this step (zero otherwise).
    pub waited: Duration,
    /// The leader's arrival when this session follows one (logging).
    pub leader: Option<u64>,
    /// The leader was masked by the prompt order in the last step: the
    /// window restarted instead of ageing.
    pub masked_restart: bool,
}
impl Default for Outcome {
    fn default() -> Self {
        Self {
            action: Action::Run,
            new_follower: false,
            new_leader: false,
            fallback: false,
            waited: Duration::ZERO,
            leader: None,
            masked_restart: false,
        }
    }
}

/// Whether a share restore at `at` is at a step end above the last full
/// chunk (`WW_PREFIX_SHARE_EXTENT=step`) rather than at a chunk multiple.
/// Step ends above `last_compute` are never chunk multiples.
pub(crate) fn step_end(at: usize, chunk: usize) -> bool {
    !at.is_multiple_of(chunk)
}

pub(crate) struct Plan {
    pub outcomes: Vec<Outcome>,
    /// Per leader with waiting followers: their shared extents. The executor
    /// inserts them as store points (`insert_extents`) and the leader stores
    /// each right after the chunk that reaches it. Only the extents, not
    /// every chunk multiple: followers restore once, at the extent.
    pub publish: Vec<Vec<usize>>,
    /// The highest published share point per waiting follower: pin these.
    pub pins: Vec<Key>,
}

/// Rows `a` and `b` share on the chunk grid: equal leading chunk keys.
pub(crate) fn shared_rows(a: &[Key], b: &[Key], chunk: usize) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count() * chunk
}

/// The shared extent of `f` and `l`: the common chunk multiples
/// (`shared_rows`) and, when both carry step ends (`WW_PREFIX_SHARE_EXTENT=
/// step`), the largest step end X above the last full chunk such that
///
/// 1. both prompts have the same last full chunk and equal keys at every
///    chunk multiple up to it (so the same cold steps up to there),
/// 2. X is a step end of both cold schedules with equal keys (the same tokens
///    below X), and
/// 3. both have the same step ends between the last full chunk and X.
///
/// Then both cold schedules run the same steps over the same tokens up to X,
/// so the leader's state at X is the follower's cold state at X. The step
/// ends are compared in order, position and key, so the first difference
/// ends the extent (condition 3).
pub(crate) fn shared_extent(f: &View<'_>, l: &View<'_>, chunk: usize) -> usize {
    let rows = shared_rows(f.keys, l.keys, chunk);
    if f.ends.is_empty() || l.ends.is_empty() || f.keys.len() != l.keys.len() || rows != f.keys.len() * chunk {
        return rows;
    }
    f.ends.iter().zip(l.ends).take_while(|(a, b)| a == b).last().map_or(rows, |(end, _)| end.0)
}

fn ahead(l: &View<'_>, f: &View<'_>) -> bool {
    (l.pos, std::cmp::Reverse(l.arrival)) > (f.pos, std::cmp::Reverse(f.arrival))
}

/// One step's share decisions. `views[i]` is `Some` for a live prefilling
/// session with chunk keys; `follows[i]` is its carried state (updated).
/// `published(key)`: a snapshot under `key` is in the RAM tier or landing.
/// `valid(i, x)`: restoring session `i` at chunk multiple `x` keeps the cold
/// expert path and block alignment (`Model::share_valid`).
pub(crate) fn plan(
    config: &Config,
    chunk: usize,
    views: &[Option<View<'_>>],
    follows: &mut [Follow],
    now: Instant,
    published: impl Fn(&Key) -> bool,
    valid: impl Fn(usize, usize) -> bool,
) -> Plan {
    let n = views.len();
    debug_assert_eq!(follows.len(), n);
    let mut out = Plan { outcomes: vec![Outcome::default(); n], publish: vec![Vec::new(); n], pins: Vec::new() };
    // Decide in (position, earlier arrival) order, furthest first: a
    // session's leader is decided before it, and a waiting session is never
    // a leader (its position would not move), so a chain F -> L -> M
    // resolves to M, which F matches at least as far as L does with M.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| match (&views[a], &views[b]) {
        (Some(x), Some(y)) => (y.pos, std::cmp::Reverse(y.arrival)).cmp(&(x.pos, std::cmp::Reverse(x.arrival))),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.cmp(&b),
    });
    for i in order {
        let Some(f) = &views[i] else {
            // Not prefilling this step (suspended, finished, not ready):
            // an open wait ends here; it re-plans when it comes back.
            close_wait(&mut follows[i], now, &mut out.outcomes[i]);
            follows[i].progress = None;
            continue;
        };
        if follows[i].done || !f.pos.is_multiple_of(chunk) {
            close_wait(&mut follows[i], now, &mut out.outcomes[i]);
            continue;
        }
        // The leader: the largest shared extent, then the furthest ahead.
        let mut best: Option<(usize, usize)> = None;
        for (j, l) in views.iter().enumerate() {
            let Some(l) = l.as_ref().filter(|l| j != i && ahead(l, f)) else { continue };
            if out.outcomes[j].action == Action::Wait {
                continue;
            }
            let shared = shared_extent(f, l, chunk);
            if shared < config.min_tokens || shared <= f.pos {
                continue;
            }
            let better = best.is_none_or(|(b, s)| {
                let b = views[b].as_ref().unwrap();
                shared > s || (shared == s && ahead(l, b))
            });
            if better {
                best = Some((j, shared));
            }
        }
        let Some((j, shared)) = best else {
            // The leader left the step (not ready, suspended, cancelled):
            // restore what it published within the extent, then prefill.
            let state = &mut follows[i];
            let extent = std::mem::take(&mut state.extent);
            if state.progress.take().is_some() && extent > f.pos {
                if let Some(x) = highest_published(f, i, extent, chunk, &published, &valid) {
                    out.outcomes[i].action = Action::Restore(x);
                }
            }
            close_wait(state, now, &mut out.outcomes[i]);
            continue;
        };
        let leader = views[j].as_ref().unwrap();
        out.outcomes[i].leader = Some(leader.arrival);
        let published_at = highest_published(f, i, shared, chunk, &published, &valid);
        let state = &mut follows[i];
        state.extent = shared;
        match state.progress {
            // The window counts only steps in which the prompt order offered
            // the leader a chunk: a masked step restarts it, like a move.
            Some((arrival, pos, _)) if arrival == leader.arrival && pos == leader.pos && !leader.masked => {}
            Some((arrival, pos, _)) if arrival == leader.arrival && pos == leader.pos => {
                out.outcomes[i].masked_restart = true;
                state.progress = Some((leader.arrival, leader.pos, now));
            }
            _ => state.progress = Some((leader.arrival, leader.pos, now)),
        }
        let stalled = now.saturating_duration_since(state.progress.unwrap().2) >= config.window;
        // The leader still computes shared rows: its next store lands at a
        // later step. Once it is past `shared`, nothing more is coming.
        let expecting = leader.pos < shared;
        let outcome = &mut out.outcomes[i];
        if expecting && !stalled {
            outcome.action = Action::Wait;
            state.wait_started.get_or_insert(now);
            if !state.counted {
                state.counted = true;
                outcome.new_follower = true;
            }
            if !out.publish[j].contains(&shared) {
                out.publish[j].push(shared);
            }
            if let Some(&key) = published_at.and_then(|x| key_of(f.keys, f.ends, x, chunk)) {
                out.pins.push(key);
            }
            continue;
        }
        if expecting {
            state.done = true;
            outcome.fallback = true;
        }
        state.progress = None;
        state.extent = 0;
        if let Some(x) = published_at {
            outcome.action = Action::Restore(x);
            if !state.counted {
                state.counted = true;
                outcome.new_follower = true;
            }
        }
        close_wait(state, now, outcome);
    }
    // Leaders are counted once, when a follower first waits for them.
    for j in 0..n {
        if !out.publish[j].is_empty() && !follows[j].led {
            follows[j].led = true;
            out.outcomes[j].new_leader = true;
        }
    }
    out.pins.sort_unstable();
    out.pins.dedup();
    out
}

/// The highest share point in `(f.pos, extent]` that is a valid restore for
/// session `i` and published: a step end of `f.ends` (step extents), else a
/// chunk multiple.
fn highest_published(
    f: &View<'_>,
    i: usize,
    extent: usize,
    chunk: usize,
    published: &impl Fn(&Key) -> bool,
    valid: &impl Fn(usize, usize) -> bool,
) -> Option<usize> {
    let ends = f.ends.iter().rev().filter(|(x, _)| *x > f.pos && *x <= extent).map(|(x, key)| (*x, key));
    let chunks = (f.pos / chunk + 1..=(extent / chunk).min(f.keys.len()))
        .rev()
        .map(|k| (k * chunk, &f.keys[k - 1]));
    ends.chain(chunks).find(|&(x, key)| valid(i, x) && published(key)).map(|(x, _)| x)
}

fn close_wait(state: &mut Follow, now: Instant, outcome: &mut Outcome) {
    if let Some(started) = state.wait_started.take() {
        outcome.waited += now.saturating_duration_since(started);
    }
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
// leaders, followers, restores, chunks shared, rows saved, wait us, fallbacks,
// restores at step ends (`WW_PREFIX_SHARE_EXTENT=step`), masked window restarts.
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static PINNED: AtomicU64 = AtomicU64::new(0);

/// Fold one step's outcome and, for a restore, the rows it skipped.
pub(crate) fn record(outcome: &Outcome, rows_saved: usize, chunk: usize) {
    let at_step_end = matches!(outcome.action, Action::Restore(at) if step_end(at, chunk));
    let add = |i: usize, n: u64| {
        if n > 0 {
            COUNTS[i].fetch_add(n, Relaxed);
        }
    };
    add(0, u64::from(outcome.new_leader));
    add(1, u64::from(outcome.new_follower));
    add(2, u64::from(rows_saved > 0));
    add(3, (rows_saved / chunk.max(1)) as u64);
    add(4, rows_saved as u64);
    add(5, outcome.waited.as_micros() as u64);
    add(6, u64::from(outcome.fallback));
    add(7, u64::from(rows_saved > 0 && at_step_end));
    add(8, u64::from(outcome.masked_restart));
}

/// The share pins held now (`PrefixCache::set_share_pins`).
pub(crate) fn set_pinned(n: usize) {
    PINNED.store(n as u64, Relaxed);
}

/// `/metrics` `prefix_share`.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// `false` when requested but inert (`inert_reason`) or off.
    pub active: bool,
    /// Sessions that led (a follower waited for their chunks), once each.
    pub leaders: u64,
    /// Sessions that waited for or restored from a leader, once each.
    pub followers: u64,
    /// Share restores, the chunks and rows they skipped.
    pub restores: u64,
    /// The restores by extent kind: at a chunk multiple, or at a common cold
    /// step end above the last full chunk (`WW_PREFIX_SHARE_EXTENT=step`).
    pub restores_chunk: u64,
    pub restores_step_end: u64,
    /// `WW_PREFIX_SHARE_EXTENT` in effect: `chunk` or `step`.
    pub extent: &'static str,
    /// Steps in which a follower's window restarted because the prompt order
    /// had passed over its leader (instead of ageing towards a fallback).
    pub window_masked_restarts: u64,
    pub chunks_shared: u64,
    pub rows_saved: u64,
    /// Follower time spent in waiting steps.
    pub waits_ms: u64,
    /// Window expiries (the follower then prefilled itself).
    pub fallbacks: u64,
    /// Share pins held in the RAM tier now.
    pub pinned: u64,
    /// Superseded share entries (targets and DSpark sidecars) dropped from
    /// the RAM tier (`superseded`).
    pub dropped: u64,
}

/// `/metrics` `prefix_share`: present whenever `WW_PREFIX_SHARE` is set.
pub(crate) fn stats() -> Option<Stats> {
    if crate::runtime_flags::PREFIX_SHARE.get().is_none() {
        crate::env::var_os("WW_PREFIX_SHARE")?;
    }
    let c = |i: usize| COUNTS[i].load(Relaxed);
    Some(Stats {
        active: ACTIVE.load(Relaxed),
        leaders: c(0),
        followers: c(1),
        restores: c(2),
        restores_chunk: c(2).saturating_sub(c(7)),
        restores_step_end: c(7),
        extent: if extent_step() { "step" } else { "chunk" },
        window_masked_restarts: c(8),
        chunks_shared: c(3),
        rows_saved: c(4),
        waits_ms: c(5) / 1000,
        fallbacks: c(6),
        pinned: PINNED.load(Relaxed),
        dropped: crate::prefix::tier_stats::SHARE_DROPPED.load(Relaxed),
    })
}

#[cfg(test)]
#[path = "prefix_share_tests.rs"]
mod tests;
