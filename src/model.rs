use crate::{
    attention::AttentionState,
    draft::{self, DraftInput, DraftState},
    engram::Engram,
    prefix::{PrefixCache, PREFIX_BLOCK_TOKENS},
    restore_timing::{timed, Host},
    runtime::{Dev, Runtime},
    swap::{SwapHandle, SwapStore},
};
use anyhow::{bail, ensure, Context, Result};
use rand::{rngs::StdRng, RngCore, SeedableRng};
use std::{path::Path, sync::Arc};
use tokenizers::Tokenizer;

#[path = "batch.rs"]
pub(crate) mod batch;
#[path = "prompt_lookup.rs"]
pub(crate) mod prompt_lookup;
#[path = "prompt_order.rs"]
pub(crate) mod prompt_order;
#[path = "prefix_share.rs"]
pub(crate) mod prefix_share;
#[path = "prefix_turn.rs"]
pub(crate) mod prefix_turn;
#[path = "own_output.rs"]
pub(crate) mod own_output;
#[path = "prompt_lanes.rs"]
pub(crate) mod prompt_lanes;
#[path = "prompt_lanes_forward.rs"]
mod prompt_lanes_forward;
#[path = "residual.rs"]
pub(crate) mod residual;
#[path = "spec_width.rs"]
pub(crate) mod spec_width;
#[path = "round_trace.rs"]
pub(crate) mod round_trace;
#[path = "spec_probe.rs"]
pub(crate) mod spec_probe;
#[path = "spec_tree.rs"]
pub(crate) mod spec_tree;
#[path = "gate_levers.rs"]
pub(crate) mod gate_levers;
#[path = "spec_sampling.rs"]
pub(crate) mod spec_sampling;
#[path = "spec_feed.rs"]
pub(crate) mod spec_feed;
#[path = "spec_verify_split.rs"]
pub(crate) mod spec_verify_split;
#[path = "spec_accept.rs"]
pub(crate) mod spec_accept;

pub const DIM: usize = 5120;
#[cfg(test)]
#[inline(always)]
pub fn bf(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

struct Target {
    logits: Option<crate::runtime::Logits>,
    features: Option<Dev>,
}

pub(crate) fn spec_k() -> Result<usize> {
    spec_k_from(&|name| crate::env::var(name).ok())
}

/// [`spec_k`] over a lookup: the boot check runs it before the model opens (review pass 2, N2).
pub(crate) fn spec_k_from(var: crate::env_registry::Lookup) -> Result<usize> {
    let mode = var("WW_DRAFTER").unwrap_or_else(|| "none".into());
    let default = match mode.as_str() {
        "none" => return Ok(0),
        "released" => 5,
        "code" => 7,
        _ => bail!("WW_DRAFTER must be none, released or code"),
    };
    let width = match var("WW_SPEC_K").filter(|v| !v.is_empty()) {
        Some(v) => v.parse::<usize>().with_context(|| format!("invalid WW_SPEC_K {v:?}"))?,
        None => default,
    };
    ensure!(
        (1..=draft::MAX_DRAFT_WIDTH).contains(&width),
        "WW_SPEC_K must be in 1..={}",
        draft::MAX_DRAFT_WIDTH
    );
    Ok(width)
}

/// Decode warm-up shape (`WW_WARMUP_DECODE`): tokens the single boot
/// request decodes with the drafter, the forced lookup-shaped verification
/// widths that follow (each capped at `WW_LOOKUP_K`), the concurrent wave
/// (6 sessions, of which 4 run longer, clamped to `WW_MAX_SEQS`), its prompt
/// length (above the indexer's top-512 threshold of both compression ratios
/// with margin), the tokens per wave session and the step cap of each loop.
const WARMUP_SINGLE_TOKENS: usize = 16;
const WARMUP_LOOKUP_WIDTHS: [usize; 3] = [16, 64, 128];
/// Room for the drafter rounds plus every forced width at full length.
const WARMUP_SINGLE_LIMIT: usize = 256;
const WARMUP_WAVE_SESSIONS: usize = 6;
const WARMUP_WAVE_LONG: usize = 4;
const WARMUP_CONCURRENT_PROMPT: usize = 2304;
const WARMUP_WAVE_TOKENS: usize = 8;
const WARMUP_MAX_STEPS: usize = 64;

/// The concurrent warm-up wave under the resident limit (`WW_MAX_SEQS`):
/// `(sessions, long)`. The `sessions - long` short sessions finish after
/// ~`WARMUP_WAVE_TOKENS` tokens, so the batch shrinks from `sessions` to
/// `long` rows on its own. `None` when only one session fits.
fn warm_up_wave(max_seqs: usize) -> Option<(usize, usize)> {
    let sessions = WARMUP_WAVE_SESSIONS.min(max_seqs);
    (sessions > 1).then(|| (sessions, WARMUP_WAVE_LONG.min(sessions)))
}

/// `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` in effect: the runtime override when one
/// is published, else `boot` (already clamped); clamped to `max_ctx` as at boot.
pub(crate) fn idle_tool_limit_now(boot: usize, max_ctx: usize) -> usize {
    crate::runtime_flags::IDLE_TOOL_PREFILL_MAX_TOKENS
        .get()
        .map_or(boot, |v| (v as usize).min(max_ctx))
}

/// Deterministic synthetic token IDs for the boot warm-up (xorshift32).
fn warm_up_tokens(seed: u32, len: usize) -> Vec<u32> {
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

/// `WW_POOL_TRIM=1`: trim the transient pools once a large prompt has finished.
fn pool_trim() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_POOL_TRIM").as_deref() == Ok("1"))
}
/// `WW_RANK_DROP=1`: free the prompt rank shards once no prompt is in progress.
fn rank_drop() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::env::var("WW_RANK_DROP").as_deref() == Ok("1"))
}
pub(crate) fn bounded_replay() -> Result<bool> {
    match crate::env::var("WW_PREFILL_BOUNDED_REPLAY").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => bail!("WW_PREFILL_BOUNDED_REPLAY must be 0 or 1"),
    }
}

// Preserve the encoder batch at every boundary. A following short chunk can
// still read this one when fewer than 129 prompt rows remain.
fn skip_replay_chunk(pos: usize, rows: usize, horizon: usize) -> bool {
    rows > 128 && pos + rows + 128 < horizon
}

// Geometric boundaries bound the number of snapshots on long prefills while
// retaining branches well before the final complete chunk.
fn checkpoints(prompt: usize, chunk: usize) -> Vec<usize> {
    let last_compute = (prompt - 1) / chunk * chunk;
    let last_prefix = (prompt - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    let last = last_compute.min(last_prefix);
    let mut points = Vec::new();
    let mut boundary = chunk;
    while boundary < last {
        if boundary >= 256 && boundary.is_multiple_of(PREFIX_BLOCK_TOKENS) {
            points.push(boundary);
        }
        boundary *= 2;
    }
    if last_compute > 0
        && last_compute.is_multiple_of(PREFIX_BLOCK_TOKENS)
        && points.last() != Some(&last_compute)
    {
        points.push(last_compute);
    }
    if last_prefix > 0 && points.last() != Some(&last_prefix) {
        points.push(last_prefix);
    }
    points.sort_unstable();
    points.dedup();
    points
}

/// `WW_PREFIX_GRID=1`: grid-only restore candidates per prompt, the chunk
/// multiples right below `last_compute` (an agent's next turn restores its
/// previous turn's `last_compute`, a few chunks back). Bounds the lookup's
/// disk probes on a miss.
const GRID_CANDIDATES: usize = 8;

/// `WW_PREFIX_GRID=1`: restore candidates for a new prompt. Adds the
/// `GRID_CANDIDATES` chunk multiples below its last full chunk to `checkpoints()` (powers of two, the
/// last full chunk and the last 64-token block). With pipeline prefill off,
/// cold prefill ends a chunk at every `k * chunk` up to `last_compute`
/// (`prefill_rows` only clips at checkpoints, all of which are chunk
/// multiples there), so resuming at one runs the same row split as cold
/// prefill (docs/notes/prefix-grid-2026-12-09.md). Only the lookup widens:
/// the prompt still stores at its own `checkpoints()`.
fn restore_points(prompt: usize, chunk: usize, grid: bool) -> Vec<usize> {
    let mut points = checkpoints(prompt, chunk);
    if grid {
        let last_compute = (prompt - 1) / chunk * chunk;
        let first = last_compute
            .saturating_sub(GRID_CANDIDATES * chunk)
            .max(chunk);
        points.extend(
            (first..last_compute)
                .step_by(chunk)
                .filter(|&at| at >= 256 && at.is_multiple_of(PREFIX_BLOCK_TOKENS)),
        );
        points.sort_unstable();
        points.dedup();
    }
    points
}

/// `WW_PREFIX_GRID=1`: `restore_points` without the grid-only points at which
/// a resume would pick a different expert path than cold prefill
/// (`full_path(new_tokens)`, `moe::prompt_full_path`: `WW_FULL_TAIL_ROWS`
/// compares the rows left to prefill). Legacy points are kept as they are.
fn grid_candidates(prompt: usize, chunk: usize, full_path: impl Fn(usize) -> bool) -> Vec<usize> {
    let legacy = checkpoints(prompt, chunk);
    let cold = full_path(prompt);
    restore_points(prompt, chunk, true)
        .into_iter()
        .filter(|at| legacy.contains(at) || full_path(prompt - at) == cold)
        .collect()
}

/// `WW_PREFIX_TURN_STEPS`: the turn clips usable as restore candidates, those
/// at which a resume keeps cold prefill's expert path (`grid_candidates`'
/// filter; inert in production, where `WW_FULL_TAIL_ROWS` is the max context).
/// A clip is the `last_prefix` an earlier request of the same conversation
/// stored; nothing is ever stored at a clip itself.
fn turn_candidates(prompt: usize, clips: &[usize], full_path: impl Fn(usize) -> bool) -> Vec<usize> {
    let cold = full_path(prompt);
    clips.iter().copied().filter(|&at| at < prompt && full_path(prompt - at) == cold).collect()
}

/// `WW_PROMPT_ORDER`'s candidates for this step: the live prefilling
/// sessions, except a `WW_PREFIX_SHARE` follower waiting for its leader (an
/// arrival-order mask must give the step's chunk to the leader, not to a
/// follower that runs nothing).
fn prompt_candidates(sessions: &[&mut Session], share_wait: &[bool]) -> Vec<Option<prompt_order::Candidate>> {
    sessions
        .iter()
        .zip(share_wait)
        .map(|(s, &waiting)| {
            (!s.is_suspended() && !s.finished && s.is_prefill() && !waiting).then_some(prompt_order::Candidate {
                arrival: s.arrival,
                remaining: s.prompt_len - s.pos,
            })
        })
        .collect()
}

/// `WW_PREFIX_SHARE=1`: a follower of `prompt` tokens may restore a
/// leader's snapshot at `at`: a chunk multiple (multiple of 64, at least 256)
/// at or below its last full chunk, where cold prefill ends a step, and,
/// unless `at` is one of its own checkpoints, without changing the expert
/// path (`grid_candidates`' filter).
fn share_valid(prompt: usize, chunk: usize, at: usize, full_path: impl Fn(usize) -> bool) -> bool {
    let last_compute = prompt.saturating_sub(1) / chunk * chunk;
    at >= 256
        && at.is_multiple_of(chunk)
        && at.is_multiple_of(PREFIX_BLOCK_TOKENS)
        && at <= last_compute
        && (checkpoints(prompt, chunk).contains(&at) || full_path(prompt - at) == full_path(prompt))
}

/// `WW_PREFIX_SHARE_EXTENT=step`: `share_valid` extended to the step ends
/// above the last full chunk (`prefix_share::shared_extent`): the prompt's
/// `last_prefix` (one of its own checkpoints) or one of its turn `clips` at
/// which a resume keeps the cold expert path (`turn_candidates`' filter).
/// Chunk multiples are `share_valid`'s.
fn share_valid_at(prompt: usize, chunk: usize, at: usize, clips: &[usize], full_path: impl Fn(usize) -> bool) -> bool {
    if at.is_multiple_of(chunk) {
        return share_valid(prompt, chunk, at, full_path);
    }
    let last_compute = prompt.saturating_sub(1) / chunk * chunk;
    let last_prefix = prompt.saturating_sub(1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    at >= 256
        && at.is_multiple_of(PREFIX_BLOCK_TOKENS)
        && at > last_compute
        && at < prompt
        && (at == last_prefix || (clips.contains(&at) && full_path(prompt - at) == full_path(prompt)))
}

/// `WW_PREFIX_SHARE_EXTENT=step`: the positions of a prompt's cold step ends
/// above its last full chunk, ascending: its turn clips (all strictly between
/// `last_compute` and `last_prefix`) and `last_prefix`.
fn share_step_ends(prompt: usize, chunk: usize, clips: &[usize]) -> Vec<usize> {
    let last_compute = prompt.saturating_sub(1) / chunk * chunk;
    let last_prefix = prompt.saturating_sub(1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    let mut ends: Vec<usize> = clips.iter().copied().filter(|&at| at > last_compute && at < last_prefix).collect();
    if last_prefix > last_compute {
        ends.push(last_prefix);
    }
    ends.sort_unstable();
    ends.dedup();
    ends
}

/// `WW_PREFIX_GRID=1`: the idle tool prefill's store points, the chunk
/// multiples in `(start, last]` and `last` itself (`last` = the last 64-token
/// block of the finished turn). Every step but the final one is a full chunk
/// starting at a chunk multiple, as in cold prefill. The final step
/// `[last chunk multiple, last)` is the step cold prefill of a next prompt
/// ending in the same 64-token block runs before its own `last_prefix`
/// (its `last_compute` is that same multiple), with the decoder tail kept on
/// both sides, so a short tool result restores `last` as before. Empty (no
/// idle work) when `start` is off the grid or not below `last`.
///
/// `WW_PREFIX_TURN_STEPS`: `clips` are the replayed prompt's turn clips
/// (`prefix_turn::clips`, horizons of the replay as of cold prefill, not
/// stores). A start at a clip (the replay restored the previous request's
/// `last_prefix`) is on the turn-step schedule too: the replay then runs the
/// cold steps `[clip, next clip) ... [last clip, last)` of the next prompt
/// ending in the same 64-token block, and stores at `last` only (no chunk
/// multiple lies between a clip and `last`). Empty `clips`: as before.
fn idle_grid_checkpoints(start: usize, last: usize, chunk: usize, clips: &[usize]) -> Vec<usize> {
    if chunk == 0 || !(start.is_multiple_of(chunk) || clips.contains(&start)) || start >= last {
        return Vec::new();
    }
    let mut points: Vec<usize> = (start + chunk..=last)
        .step_by(chunk)
        .filter(|at| at.is_multiple_of(PREFIX_BLOCK_TOKENS))
        .collect();
    if points.last() != Some(&last) {
        points.push(last);
    }
    points
}

/// `WW_IDLE_OWN_OUTPUT`: the store points of an own-output replay of the
/// rendered next prompt (`prompt` tokens, ending one token past its end
/// block) restored at `start`: its `checkpoints()` above `start` (the powers
/// of two and the last full chunk below the end block, which a next prompt
/// with the same last full chunk has as well, then the end block itself)
/// and its end clips above `start` (`ends`, store points of every foreground
/// prompt with end clips). So every step of the replay has the horizon the
/// same step of the next prompt's cold prefill has, and the plans are equal
/// (src/own_output_tests.rs). Empty when `start` is at or past the end block.
fn own_replay_points(start: usize, prompt: usize, chunk: usize, ends: &[usize]) -> Vec<usize> {
    if prompt == 0 || chunk == 0 {
        return Vec::new();
    }
    let last = (prompt - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    if start >= last {
        return Vec::new();
    }
    let mut points: Vec<usize> = checkpoints(prompt, chunk)
        .into_iter()
        .chain(ends.iter().copied().filter(|&at| at < last))
        .filter(|&at| at > start)
        .collect();
    points.sort_unstable();
    points.dedup();
    points
}

/// `WW_IDLE_OWN_OUTPUT_STEP_ROWS`: the rows of each step an own-output
/// replay restored at `pos` runs up to `until` (its end block), with store
/// points `points` and clips `clips`, exactly as `idle_tool_step` runs them
/// (`prefill_prepare_with`: store at a point, then `next_stop` and
/// `plan_step`). These are the next prompt's cold steps
/// (src/own_output_tests.rs), so the bound is checked on the steps that run.
fn replay_step_rows(pos: usize, prompt: usize, points: &[usize], clips: &[usize], rule: StepRule, until: usize) -> Vec<usize> {
    let mut next = points.partition_point(|&p| p <= pos);
    let (mut pos, mut out) = (pos, Vec::new());
    while pos < prompt.min(until) {
        if points.get(next) == Some(&pos) {
            next += 1;
        }
        let plan = plan_step(pos, prompt, next_stop(points.get(next).copied(), clips, pos), rule, false);
        if plan.n == 0 {
            break;
        }
        pos += plan.n;
        out.push(plan.n);
    }
    out
}

/// `WW_PREFIX_GRID=1` accounting: which kind of point a restore at `pos`
/// landed on, for a prompt of `prompt` tokens with legacy `points` and turn
/// `clips` (`WW_PREFIX_TURN_STEPS`; empty when off).
fn restore_kind(pos: usize, prompt: usize, chunk: usize, points: &[usize], clips: &[usize]) -> crate::prefix::grid::Kind {
    use crate::prefix::grid::Kind;
    let last_compute = (prompt - 1) / chunk * chunk;
    let last_prefix = (prompt - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    if clips.contains(&pos) {
        Kind::Turn
    } else if !points.contains(&pos) {
        Kind::Grid
    } else if pos == last_compute {
        Kind::LastCompute
    } else if pos == last_prefix {
        Kind::LastPrefix
    } else {
        Kind::Pow2
    }
}

/// `WW_PREFIX_GRID=1` accounting for a restore at `pos`: rows skipped beyond
/// `legacy_present`, the furthest legacy checkpoint below `pos` that was
/// present (0 when none or when `pos` itself is a legacy checkpoint).
fn grid_rows_saved(pos: usize, legacy_present: usize) -> usize {
    pos.saturating_sub(legacy_present)
}

/// `WW_PREFIX_PENDING_PIN`: the checkpoints of a finished prompt to pin,
/// among those it passed (`passed` = `points[..next_point]`, ascending):
/// `last_compute`, the last full-chunk checkpoint, which an agent's next,
/// longer turn restores while its prompt ends in the same chunk (its own
/// `checkpoints()` list contains it), and the final checkpoint, which only an
/// identical re-send restores. `Compute` first; at the pin cap `Final` pins
/// are dropped first.
///
/// `turn` (`WW_PREFIX_TURN_STEPS` in effect): the final checkpoint is a
/// turn clip of the agent's next, longer prompt (the restore that saves the
/// most rows), so it takes the kept rank and `last_compute` the dropped one.
fn pin_targets(passed: &[usize], prompt: usize, chunk: usize, turn: bool) -> Vec<(usize, crate::prefix::PinKind)> {
    use crate::prefix::PinKind;
    let mut out = Vec::new();
    let last_compute = prompt.saturating_sub(1) / chunk * chunk;
    if last_compute > 0 && passed.contains(&last_compute) {
        out.push((last_compute, PinKind::Compute));
    }
    if let Some(&last) = passed.last().filter(|&&last| last != last_compute) {
        out.push((last, PinKind::Final));
    }
    if turn && out.len() == 2 {
        out = vec![(out[1].0, PinKind::Compute), (out[0].0, PinKind::Final)];
    }
    out
}

// At most eight RAM checkpoints for an idle replay, even at the full window.
fn idle_checkpoints(start: usize, last: usize) -> Vec<usize> {
    if start >= last {
        return Vec::new();
    }
    let stride = (last - start)
        .div_ceil(8)
        .max(512)
        .div_ceil(PREFIX_BLOCK_TOKENS)
        * PREFIX_BLOCK_TOKENS;
    ((start + stride..last).step_by(stride))
        .chain(std::iter::once(last))
        .collect()
}

/// The next step end a prompt at `pos` must stop at: its next store point
/// (`Session::points`) or, with `WW_PREFIX_TURN_STEPS`, its next turn clip
/// (`Session::clips`), whichever comes first. No clips: the store point, as
/// before the flag existed.
fn next_stop(point: Option<usize>, clips: &[usize], pos: usize) -> Option<usize> {
    match (point, clips.iter().copied().find(|&clip| clip > pos)) {
        (Some(point), Some(clip)) => Some(point.min(clip)),
        (point, clip) => point.or(clip),
    }
}

/// The settings a prompt step's plan depends on besides the session's
/// position and next stop (`plan_step`).
#[derive(Clone, Copy, Debug)]
struct StepRule {
    chunk: usize,
    /// `WW_PREFILL_BOUNDED_REPLAY=1` with a chunk above 128 rows.
    replay: bool,
    /// `WW_PIPELINE_PREFILL=1`.
    pipeline: bool,
    /// `WW_PREFILL_DECODER_PRUNE=1`.
    prune: bool,
    /// The session runs the DSpark drafter.
    draft: bool,
    /// An idle tool replay (`idle_tool_step`).
    interruptible: bool,
}

/// One prompt step's shape and replay decisions at `pos` of a `prompt`-row
/// prompt whose next step end is `stop` (`next_stop`; `None` = the prompt's
/// end). `prefill_prepare` and the tests share it: a restore is identical
/// to cold prefill only where the whole sequence of these plans is.
fn plan_step(pos: usize, prompt: usize, stop: Option<usize>, rule: StepRule, decoder_restore_pending: bool) -> ChunkPlan {
    let horizon = stop.unwrap_or(prompt);
    let mut n = prefill_rows(pos, prompt, rule.chunk, stop);
    // Two chunks per step (`WW_PIPELINE_PREFILL`) when the pair is a plain
    // bounded-replay pair: not the final rows the drafter observes and not
    // an interruptible agent turn.
    if rule.pipeline && rule.replay && !rule.interruptible && n == rule.chunk {
        let n2 = prefill_rows(pos, prompt, 2 * rule.chunk, stop);
        let skip2 = skip_replay_chunk(pos, n2, horizon);
        let observe2 = rule.draft && !skip2 && pos + n2 > horizon.saturating_sub(128);
        if n2 == 2 * rule.chunk && !observe2 {
            n = n2;
        }
    }
    let last = pos + n == prompt;
    let skip_replay = rule.replay && skip_replay_chunk(pos, n, horizon);
    let observe = rule.draft && !skip_replay && (rule.interruptible || pos + n > horizon.saturating_sub(128));
    let skip_decoder = skip_replay
        || (!rule.replay
            && rule.prune
            && !rule.interruptible
            && !observe
            && !last
            && !decoder_restore_pending
            && crate::attention::can_defer_decoder(pos + n, horizon, rule.chunk));
    ChunkPlan {
        pos,
        n,
        last,
        replay: rule.replay,
        observe,
        skip_decoder,
        interruptible: rule.interruptible,
        clip: false,
    }
}

fn prefill_rows(pos: usize, prompt: usize, chunk: usize, next_checkpoint: Option<usize>) -> usize {
    let rows = chunk.min(prompt - pos);
    next_checkpoint
        .filter(|&point| point > pos)
        .map_or(rows, |point| rows.min(point - pos))
}

fn cached<T>(result: Result<T>, operation: &str) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) => {
            eprintln!("prefix {operation} skipped: {error:#}");
            None
        }
    }
}

/// Opt-in host wall-clock split of concurrent decode steps (`WW_STEP_TIMING=1`).
/// Prints averages over every 256 steps with at least two decoding requests.
pub(crate) mod step_timing {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::OnceLock;
    pub(super) const DRAFT: usize = 0;
    pub(super) const FORWARD: usize = 1;
    pub(super) const FINISH: usize = 2;
    // Phases of the current step, then window totals: draft/forward/finish
    // nanoseconds, steps, sessions, base rows and requested draft width.
    static STEP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static TOTAL: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    /// The same seven sums as `TOTAL`, never windowed: `/metrics`
    /// `step_timing` (the harness diffs two samples per arm).
    static CUMULATIVE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    pub(crate) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        if let Some(on) = crate::runtime_flags::STEP_TIMING.flag() {
            return on;
        }
        *ON.get_or_init(|| crate::env::var("WW_STEP_TIMING").as_deref() == Ok("1"))
    }
    /// The runtime-flag generation of the open window: a window never mixes
    /// two generations (a change drops the partial window, like `reset`).
    static WINDOW_GENERATION: AtomicU64 = AtomicU64::new(0);
    /// Drop the boot warm-up's partial window (and its cumulative sums).
    pub(super) fn reset() {
        for value in STEP.iter().chain(TOTAL.iter()).chain(CUMULATIVE.iter()) {
            value.store(0, Relaxed);
        }
    }

    /// `/metrics` `step_timing`: monotonic sums since serving started over
    /// the steps the `step-timing` log line averages (decode steps with two
    /// or more sessions, while `WW_STEP_TIMING` is on).
    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
    pub(crate) struct Stats {
        pub steps: u64,
        pub draft_ms_sum: f64,
        pub forward_ms_sum: f64,
        pub finish_ms_sum: f64,
        pub sessions_sum: u64,
        pub rows_sum: u64,
        pub draft_tokens_sum: u64,
    }

    /// Present while step timing is on, or once it has counted a step.
    pub(crate) fn stats() -> Option<Stats> {
        let c: Vec<u64> = CUMULATIVE.iter().map(|v| v.load(Relaxed)).collect();
        (enabled() || c[3] != 0).then(|| Stats {
            steps: c[3],
            draft_ms_sum: c[0] as f64 / 1e6,
            forward_ms_sum: c[1] as f64 / 1e6,
            finish_ms_sum: c[2] as f64 / 1e6,
            sessions_sum: c[4],
            rows_sum: c[5],
            draft_tokens_sum: c[6],
        })
    }
    pub(super) fn add(phase: usize, started: std::time::Instant) {
        if enabled() {
            STEP[phase].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
    }
    /// The forward phase of the last decode step (ns + 1; 0 = none since the last take), for the
    /// `/metrics` `step_time_ms.forward_ms_*` ring. Set only while step timing is on.
    static LAST_FORWARD: AtomicU64 = AtomicU64::new(0);
    /// The last decode step's forward time (ms), once; `None` without step timing.
    pub(crate) fn take_last_forward_ms() -> Option<f64> {
        match LAST_FORWARD.swap(0, Relaxed) {
            0 => None,
            ns => Some((ns - 1) as f64 / 1e6),
        }
    }
    pub(crate) fn step(sessions: usize, rows: usize, draft_tokens: usize) {
        if !enabled() {
            return;
        }
        let phases: Vec<u64> = STEP.iter().map(|p| p.swap(0, Relaxed)).collect();
        LAST_FORWARD.store(phases[FORWARD] + 1, Relaxed);
        let generation = crate::runtime_flags::generation();
        if WINDOW_GENERATION.swap(generation, Relaxed) != generation {
            for value in &TOTAL {
                value.store(0, Relaxed);
            }
        }
        if sessions < 2 {
            return;
        }
        for (i, value) in phases.into_iter().chain([1, sessions as u64, rows as u64, draft_tokens as u64]).enumerate() {
            TOTAL[i].fetch_add(value, Relaxed);
            CUMULATIVE[i].fetch_add(value, Relaxed);
        }
        if TOTAL[3].load(Relaxed) == 256 {
            let t: Vec<f64> = TOTAL.iter().map(|v| v.swap(0, Relaxed) as f64).collect();
            // ` generation=N` only after a runtime flag change: the boot
            // line is unchanged.
            let tag = if generation == 0 { String::new() } else { format!(" generation={generation}") };
            eprintln!(
                "step-timing steps=256 sessions={:.2} base_rows={:.1} draft_width={:.1} draft_ms={:.2} forward_ms={:.2} finish_ms={:.2}{tag}",
                t[4] / 256.,
                t[5] / 256.,
                t[6] / 256.,
                t[0] / 256e6,
                t[1] / 256e6,
                t[2] / 256e6
            );
        }
    }
}

// The target draws one independent sample for each candidate position on GPU.
// Rejected suffix samples are discarded with the corresponding target state.
struct Scores(Vec<u32>);
impl Scores {
    fn sample(&self, row: usize) -> Result<u32> {
        self.0.get(row).copied().context("missing target sample")
    }
}
// Consume independent target draws only through the first rejection. The next
// anchor is always sampled by the target, including when every proposal agrees.
/// `WW_TREE_PROBE=1`: how often a depth-1 branch (the drafter's runner-up
/// for the first position) would rescue a round whose first draft is rejected.
fn tree_probe(accepted: usize, proposed: usize, next: u32, runner: u32) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ROUNDS: AtomicU64 = AtomicU64::new(0);
    static FIRST_REJECTED: AtomicU64 = AtomicU64::new(0);
    static RESCUED: AtomicU64 = AtomicU64::new(0);
    static ACCEPTED: AtomicU64 = AtomicU64::new(0);
    let rounds = ROUNDS.fetch_add(1, Relaxed) + 1;
    ACCEPTED.fetch_add(accepted as u64, Relaxed);
    if proposed > 0 && accepted == 0 {
        FIRST_REJECTED.fetch_add(1, Relaxed);
        if next == runner {
            RESCUED.fetch_add(1, Relaxed);
        }
    }
    if rounds % 500 == 0 {
        eprintln!(
            "tree-probe rounds={rounds} accepted={} first_rejected={} rescued_by_runner_up={}",
            ACCEPTED.load(Relaxed),
            FIRST_REJECTED.load(Relaxed),
            RESCUED.load(Relaxed)
        );
    }
}

/// `verify_proposals`, then (with `probe`) the `WW_SPEC_PROBE` class of the
/// round. The probe only reads the verified result: the accepted length and
/// the next token are `verify_proposals`'s whatever `probe` is.
fn verify_and_probe(
    proposals: &[u32],
    draw: impl FnMut(usize) -> Result<u32>,
    learned: bool,
    candidates: Option<&spec_probe::Candidates>,
    probe: bool,
) -> Result<(usize, u32, Option<spec_probe::Step>)> {
    let (accepted, next) = verify_proposals(proposals, draw)?;
    let step = probe.then(|| spec_probe::classify(learned, proposals.len(), accepted, next, candidates));
    Ok((accepted, next, step))
}

fn verify_proposals(
    proposals: &[u32],
    mut draw: impl FnMut(usize) -> Result<u32>,
) -> Result<(usize, u32)> {
    for (i, &proposed) in proposals.iter().enumerate() {
        let token = draw(i)?;
        if token != proposed || token == 1 {
            return Ok((i, token));
        }
    }
    Ok((proposals.len(), draw(proposals.len())?))
}

/// One chain round's verification on its `WW_SPEC_ACCEPT` route. `Exact`
/// and `Fallback` run today's code unchanged (`own` = the target's own
/// tokens, `verify_and_probe`); `Typical` runs the typical-acceptance kernel
/// (`typical` = (accepted, own token) per row) and the host scan. The
/// context goes to whichever closure runs, so both may use the same mutable
/// engine state. Returns (accepted, next, probe step, per accepted draft
/// whether only the lenient rule accepted it: empty on the exact routes);
/// the counts are taken once the commit is final (`spec_accept::counts`,
/// after `cut_at_boundary`).
#[allow(clippy::too_many_arguments)]
fn verify_chain<C>(
    route: spec_accept::Route,
    proposals: &[u32],
    learned: bool,
    candidates: Option<&spec_probe::Candidates>,
    probe: bool,
    cx: &mut C,
    own: impl FnOnce(&mut C) -> Result<Scores>,
    typical: impl FnOnce(&mut C, f32, f32) -> Result<Vec<(bool, u32)>>,
) -> Result<(usize, u32, Option<spec_probe::Step>, Vec<bool>)> {
    match route {
        spec_accept::Route::Exact | spec_accept::Route::Fallback => {
            let scores = own(cx)?;
            let (accepted, next, step) =
                verify_and_probe(proposals, |row| scores.sample(row), learned, candidates, probe)?;
            Ok((accepted, next, step, Vec::new()))
        }
        spec_accept::Route::Typical(eps, delta) => {
            let rows = typical(cx, eps, delta)?;
            let (accepted, next, lenient) = spec_accept::scan(proposals, &rows)?;
            let step = probe.then(|| spec_probe::classify(learned, proposals.len(), accepted, next, candidates));
            Ok((accepted, next, step, lenient))
        }
    }
}

/// `thinking_temperature`: when the step's verified chain accepted the
/// `boundary` token (`</think>`, set only while the thinking value differs
/// from the request's), commit the chain only up to and including it: the
/// boundary becomes the step's last token (`next`) and the accepted drafts
/// after it are dropped. Under the exact rule the kept tokens are the same
/// valid samples (an accepted draft equals the target's draw at its row), so
/// this is a shorter acceptance, as a rejection there would be. Under
/// `WW_SPEC_ACCEPT=typical` an accepted draft need not equal the target's
/// draw (it passed the lenient threshold), and the cut keeps exactly those
/// typical-accepted tokens up to and including the boundary: still a prefix
/// of what the round accepted, no new token is introduced. Any source
/// (learned, lookup), any length. Returns (accepted, next, cut).
fn cut_at_boundary(proposed: &[u32], accepted: usize, next: u32, boundary: Option<u32>) -> (usize, u32, bool) {
    match boundary.and_then(|b| proposed[..accepted].iter().position(|&t| t == b)) {
        Some(i) => (i, proposed[i], true),
        None => (accepted, next, false),
    }
}

/// One proposal source's draft counts (`/metrics` `spec.learned`,
/// `spec.lookup`): the fields of its `speculative source=` line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct SourceCounts {
    pub proposed: u64,
    pub accepted: u64,
    pub rounds: u64,
}
impl SourceCounts {
    fn since(self, earlier: Self) -> Self {
        Self {
            proposed: self.proposed.saturating_sub(earlier.proposed),
            accepted: self.accepted.saturating_sub(earlier.accepted),
            rounds: self.rounds.saturating_sub(earlier.rounds),
        }
    }
    pub(crate) fn add(&mut self, other: Self) {
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.rounds += other.rounds;
    }
    fn max(self, other: Self) -> Self {
        Self {
            proposed: self.proposed.max(other.proposed),
            accepted: self.accepted.max(other.accepted),
            rounds: self.rounds.max(other.rounds),
        }
    }
}

/// Draft counts by proposal source (learned drafter, prompt lookup).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct DraftSplit {
    pub learned: SourceCounts,
    pub lookup: SourceCounts,
}
impl DraftSplit {
    pub(crate) fn proposed(&self) -> u64 {
        self.learned.proposed + self.lookup.proposed
    }
    pub(crate) fn accepted(&self) -> u64 {
        self.learned.accepted + self.lookup.accepted
    }
    /// Per-source growth since `earlier` (clamped at 0).
    pub(crate) fn since(self, earlier: Self) -> Self {
        Self { learned: self.learned.since(earlier.learned), lookup: self.lookup.since(earlier.lookup) }
    }
    pub(crate) fn add(&mut self, other: Self) {
        self.learned.add(other.learned);
        self.lookup.add(other.lookup);
    }
    pub(crate) fn max(self, other: Self) -> Self {
        Self { learned: self.learned.max(other.learned), lookup: self.lookup.max(other.lookup) }
    }
}

/// A request's prefix restore for `/metrics` `requests[]`: `kind` (`none`,
/// `grid`, `turn`, `own-output-exact`, `own-output-kv`, `share`, `exact`),
/// `label` (the `prefix grid restore=` label; `exact` restores keep theirs:
/// `pow2`, `last_compute`, `last_prefix`, or `exact` without `WW_PREFIX_GRID`,
/// which logs no line) and `rows`: the `rows_saved` of every restore line of
/// the request, summed (what `prefix_grid`, `own_output` and `prefix_share`
/// count; 0 for an exact restore). The restored rows themselves are
/// `restored_prefix_tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Restore {
    pub kind: &'static str,
    pub label: &'static str,
    pub rows: u64,
    /// The admission restore's disk read (read + SHA-256 wall time, us; on
    /// the scheduler thread, or in a `WW_PREFIX_RESTORE_ASYNC` reader);
    /// `None` without a disk read.
    pub disk_us: Option<u64>,
}
impl Default for Restore {
    fn default() -> Self {
        Self { kind: "none", label: "none", rows: 0, disk_us: None }
    }
}
impl Restore {
    /// The admission restore: `kind` = the logged restore kind (None: no
    /// restore line), `pos` = the restored position, `saved` = its rows_saved.
    pub(crate) fn admission(kind: Option<crate::prefix::grid::Kind>, pos: usize, saved: usize) -> Self {
        use crate::prefix::grid::Kind;
        match kind {
            None if pos == 0 => Self::default(),
            None => Self { kind: "exact", label: "exact", rows: 0, disk_us: None },
            Some(k) => Self {
                kind: match k {
                    Kind::Grid => "grid",
                    Kind::Pow2 | Kind::LastCompute | Kind::LastPrefix => "exact",
                    Kind::Turn => "turn",
                    Kind::OwnExact => "own-output-exact",
                    Kind::OwnKv => "own-output-kv",
                },
                label: k.label(),
                rows: saved as u64,
                disk_us: None,
            },
        }
    }
    /// A `WW_PREFIX_SHARE` restore (`prefix share restore ... rows_saved=`).
    pub(crate) fn share(&mut self, saved: usize) {
        self.kind = "share";
        self.label = "share";
        self.rows += saved as u64;
    }
}

#[derive(PartialEq, Eq, Copy, Clone)]
enum ProposalSource {
    Target,
    Learned,
    Lookup,
}

#[derive(Default)]
struct DraftStats {
    learned: Counts,
    lookup: Counts,
    /// Learned rounds drafted at `WW_SPEC_K_SOLO` (logged only with it set).
    learned_solo: Counts,
    /// `WW_SPEC_PROBE=1`: this request's solo steps by class.
    probe: spec_probe::Counts,
    /// `WW_TREE_LOWCONF=1`: this request's tree rounds.
    tree: spec_tree::Counts,
    /// `WW_GATE_MIN_CHAIN` / `WW_DRAFT_SKIP`: skip state and counts.
    levers: gate_levers::SessionLevers,
    /// `WW_SPEC_SAMPLING`: this request's sampled rounds.
    spec_sampling: spec_sampling::Counts,
    /// `WW_SPEC_ACCEPT=typical`: this request's typical / fallback rounds.
    spec_accept: spec_accept::Counts,
    /// `thinking_temperature`: the value in effect and the boundary cuts.
    thinking: ThinkingStats,
}

#[derive(Default)]
struct ThinkingStats {
    temperature: Option<f32>,
    cuts: usize,
    /// `think_style` other than none (src/think_style.rs), set at admission.
    style: Option<&'static str>,
}
impl ThinkingStats {
    /// Suffix of the per-request `speculative` lines: only with a thinking
    /// temperature or a reasoning style in effect (the lines are unchanged otherwise).
    fn suffix(&self) -> String {
        let mut s =
            self.temperature.map_or(String::new(), |t| format!(" thinking_temperature={t} boundary_cuts={}", self.cuts));
        if let Some(style) = self.style {
            s.push_str(&format!(" think_style={style}"));
        }
        s
    }
}

#[derive(Default)]
struct Counts {
    rounds: usize,
    proposed: usize,
    accepted: usize,
}

impl DraftStats {
    fn record(&mut self, source: ProposalSource, proposed: usize, accepted: usize) {
        let counts = match source {
            ProposalSource::Target => return,
            ProposalSource::Learned => &mut self.learned,
            ProposalSource::Lookup => &mut self.lookup,
        };
        counts.rounds += 1;
        counts.proposed += proposed;
        counts.accepted += accepted;
    }
    fn record_solo(&mut self, source: ProposalSource, proposed: usize, accepted: usize) {
        if source == ProposalSource::Learned {
            self.learned_solo.rounds += 1;
            self.learned_solo.proposed += proposed;
            self.learned_solo.accepted += accepted;
        }
    }
    /// The per-request line; the `solo_*` fields appear only with
    /// `WW_SPEC_K_SOLO` on (`solo_width`), so the line is unchanged without it.
    fn line(name: &str, count: &Counts, solo: Option<(usize, &Counts)>) -> String {
        let mut line = format!(
            "speculative source={name} rounds={} proposed={} accepted={}",
            count.rounds, count.proposed, count.accepted
        );
        if let Some((width, solo)) = solo {
            line.push_str(&format!(
                " solo_width={width} solo_rounds={} solo_proposed={} solo_accepted={}",
                solo.rounds, solo.proposed, solo.accepted
            ));
        }
        line
    }
}

impl Drop for DraftStats {
    fn drop(&mut self) {
        let solo = spec_width::solo_width();
        let probe = spec_probe::enabled();
        // `WW_SPEC_ACCEPT`: on the request's first line, only once counted.
        let mut accept = (!self.spec_accept.is_empty()).then(|| self.spec_accept.suffix());
        for (name, count) in [("learned", &self.learned), ("lookup", &self.lookup)] {
            if count.rounds != 0 {
                let solo = solo.filter(|_| name == "learned").map(|w| (w, &self.learned_solo));
                let mut line = Self::line(name, count, solo);
                if probe && name == "learned" {
                    line.push_str(&self.probe.suffix());
                }
                // Only once a tree was attempted: the line is unchanged otherwise.
                if name == "learned" && !self.tree.is_empty() {
                    line.push_str(&self.tree.suffix());
                }
                if name == "learned" {
                    line.push_str(&self.levers.counts.suffix());
                    // Only once a sampled round was verified.
                    if !self.spec_sampling.is_empty() {
                        line.push_str(&self.spec_sampling.suffix());
                    }
                }
                if let Some(suffix) = accept.take() {
                    line.push_str(&suffix);
                }
                line.push_str(&self.thinking.suffix());
                eprintln!("{line}");
            }
        }
        if probe && self.probe.steps() != 0 {
            eprintln!("{}", self.probe.summary());
        }
    }
}

/// Trace fields of a `WW_TREE_LOWCONF` round (`WW_CONFIDENCE_TRACE=1`).
fn tree_trace_suffix(tree: &spec_tree::Layout, walk: &spec_tree::Walk) -> String {
    format!(
        " tree_width={} tree_depth={} tree_branch={} tree_accepted={}",
        tree.width(),
        tree.depth(),
        walk.branch.map_or(-1, |k| k as i64),
        walk.accepted
    )
}

struct ForwardItem<'a> {
    /// The session's home device (None = layer-staged).
    home: Option<i32>,
    cache: &'a mut AttentionState,
    ids: &'a [u32],
    pos: usize,
    rows: usize,
    logit_rows: usize,
    capture_features: bool,
    /// `WW_SPEC_SAMPLING_DEVICE`: rows 1..=L of this item are the drawn ids
    /// still on the device (`ids` holds placeholders there); the embedding
    /// scatters them and the Engram gather waits for them (`spec_feed`).
    feed: Option<spec_feed::Slot>,
}

/// One request's model state. After the last prefill chunk, ids[pos] is the
/// sampled anchor already delivered to the client and awaiting target KV.
pub(crate) struct Session {
    /// Home device of this session's attention state (None = layer-staged).
    home: Option<i32>,
    ids: Vec<u32>,
    prompt_len: usize,
    pos: usize,
    limit: usize,
    /// The temperature of the next step: the request's, or the thinking
    /// temperature inside the thinking segment (`set_temperature`).
    temperature: f32,
    rng: Option<StdRng>,
    /// The request `seed`: a stream created later (`set_temperature`) uses it too.
    seed: Option<u64>,
    /// `thinking_temperature`: the `</think>` id while the thinking value
    /// differs from the request's; an accepted chain is cut right after it
    /// (`cut_at_boundary`). None otherwise (nothing is ever cut).
    boundary: Option<u32>,
    suspended: Option<SwapHandle>,
    cache: AttentionState,
    draft: Option<DraftState>,
    lookup: prompt_lookup::PromptLookup,
    stats: DraftStats,
    points: Vec<usize>,
    next_point: usize,
    /// `WW_PREFIX_TURN_STEPS`: the prompt's turn clips (`prefix_turn::clips`),
    /// step ends that are not store points. Empty when the flag is off.
    clips: Vec<usize>,
    reused: usize,
    started: std::time::Instant,
    /// Admission number (`Model::arrivals`): `WW_PROMPT_ORDER=arrival` runs
    /// the prompt chunk of the smallest one first.
    arrival: u64,
    emitted: usize,
    finished: bool,
    /// Boot warm-up only: verify these tokens as a lookup proposal at the
    /// next decode step (consumed by `step_batch`; always empty otherwise).
    warm_proposal: Vec<u32>,
    /// `WW_CONFIDENCE_TRACE=1`: this session's trace id (0 when off) and
    /// verified decode rounds so far.
    trace_id: u64,
    trace_rounds: u64,
    /// `WW_SPEC_PROBE=1`: the last verified round's class, waiting for the
    /// step's wall time (`step_batch` counts it on solo steps).
    probe_step: Option<spec_probe::Step>,
    /// `WW_PREFIX_SHARE=1`: chunk keys and leader/follower state.
    share: prefix_share::Member,
    /// The last sampled token when the request stopped at its limit (it is
    /// emitted but never fed, so it is not in `ids`); `None` otherwise.
    /// `WW_IDLE_OWN_OUTPUT` renders the whole output from `ids` and it.
    final_token: Option<u32>,
    /// `WW_PREFIX_OWN_OUTPUT_KV` in effect at admission: the finish stores a
    /// decode-KV snapshot (src/own_output.rs).
    own_kv: bool,
    /// The state descends from a decode-KV snapshot (restored one at
    /// admission): every store and pin of this session keys in the derived
    /// domain (`Model::with_domain`), never in the exact one.
    own_derived: bool,
    /// A derived session's parent for its own finish snapshot when it stores
    /// no newer point: the parent of the own-output snapshot it restored.
    own_parent: Option<(usize, crate::prefix::Key)>,
    /// `WW_IDLE_OWN_OUTPUT`: the conversation this prompt continues
    /// (`own_output::Conversations`, matched at admission); its finish
    /// records the next prediction under it.
    own_conv: Option<u64>,
    /// `/metrics` `requests[].restore_kind` / `restore_label` / `restore_rows`:
    /// the last prefix restore of this request (admission or share) and the
    /// rows its restores skipped (`Restore`).
    restore: Restore,
}

/// One prompt chunk's shape and replay decisions (`Model::prefill_prepare`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkPlan {
    pos: usize,
    n: usize,
    last: bool,
    replay: bool,
    observe: bool,
    skip_decoder: bool,
    interruptible: bool,
    /// `WW_PREFIX_TURN_STEPS`: the step ends at a turn clip (timing label).
    clip: bool,
}

#[derive(Default)]
pub(crate) struct Step {
    pub tokens: Vec<u32>,
    pub eos: bool,
    pub finished: bool,
}

/// How a request ended (`Model::finished_response`, from the scheduler).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Finished {
    /// It made tool calls (today's idle tool replay applies).
    pub tool: bool,
    /// It ended without an error and no stop string cut its output: the
    /// client re-sends exactly its token ids.
    pub clean: bool,
    /// Another session was resident or waiting when it finished.
    pub others: bool,
    /// The request offered tools: the chat template re-sends its reasoning
    /// (`own_output::history_keeps_output`).
    pub tools: bool,
}

/// Borrowed canonical checkpoint candidates while this foreground prompt is resident.
pub(crate) struct PendingPrefix<'a> {
    pub tokens: &'a [u32],
    pub points: &'a [usize],
    pub needs_draft: bool,
}
pub(crate) const PREFIX_WAIT_MIN_ROWS: usize = 8192;
impl PendingPrefix<'_> {
    pub(crate) fn shared_boundary(&self, peer: &Self) -> usize {
        if self.tokens.len().min(128) != peer.tokens.len().min(128) {
            return 0;
        }
        let mut matched = 0;
        for &point in self.points {
            if peer.points.binary_search(&point).is_err() {
                continue;
            }
            if self.tokens[matched..point] != peer.tokens[matched..point] {
                break;
            }
            matched = point;
        }
        matched
    }

    fn publishable_boundary(&self, donor: &Self, draft_from: Option<usize>,
                            can_publish: impl Fn(usize) -> bool) -> Option<usize> {
        let matched = self.shared_boundary(donor);
        self.points.iter().copied().rev().find(|&at| {
            at >= PREFIX_WAIT_MIN_ROWS && at <= matched && donor.points.binary_search(&at).is_ok()
                && (!self.needs_draft || draft_from.is_some_and(|from| at >= from))
                && can_publish(at)
        })
    }
}

impl Session {
    pub(crate) fn pending_prefix(&self) -> PendingPrefix<'_> {
        PendingPrefix {
            tokens: &self.ids[..self.prompt_len],
            points: &self.points[self.next_point..],
            needs_draft: self.draft.is_some(),
        }
    }

    /// Number of committed target input positions currently in this request's KV.
    pub(crate) fn processed_tokens(&self) -> usize {
        self.pos
    }

    /// `WW_PREFIX_SHARE`: prompt rows skipped by share restores so far
    /// (the scheduler counts them as restored, not prefilled).
    pub(crate) fn share_restored(&self) -> usize {
        self.share.restored
    }

    /// `WW_PREFIX_SHARE`: a leader's followers wait up to `extents`; insert
    /// them as store points (`prefix_share::insert_extents`). True when a
    /// share point lies ahead (store right after the chunk reaching it).
    fn share_insert(&mut self, extents: &[usize]) -> bool {
        prefix_share::insert_extents(
            &mut self.points,
            self.next_point,
            &mut self.share.points,
            self.pos,
            self.prompt_len,
            extents,
        )
    }

    /// `WW_PREFIX_SHARE`: the bookkeeping of a share restore at `pos` (the
    /// cache is already replaced): position, reused rows (the expert-path
    /// decision, `share_valid`) and the next store point after `pos`.
    fn share_resumed(&mut self, pos: usize) {
        debug_assert!(pos > self.pos && pos < self.prompt_len);
        self.pos = pos;
        self.reused = pos;
        self.next_point = self.points.partition_point(|&p| p <= pos);
    }

    /// The next step end: store point or turn clip (`next_stop`).
    fn next_stop(&self) -> Option<usize> {
        next_stop(self.points.get(self.next_point).copied(), &self.clips, self.pos)
    }

    /// `WW_PREFIX_SHARE`: the chunk that just ran ended at the next store
    /// point of a prompt still prefilling (`share_store` stores it now).
    fn share_store_due(&self) -> bool {
        !self.finished && self.is_prefill() && self.points.get(self.next_point) == Some(&self.pos)
    }

    /// Draft tokens (proposed, accepted) so far, learned and lookup proposals (`/metrics`).
    /// Draft rounds, proposals and acceptances so far by source (the
    /// request's `speculative source=` lines; `/metrics` `spec`).
    pub(crate) fn draft_split(&self) -> DraftSplit {
        let c = |c: &Counts| SourceCounts { proposed: c.proposed as u64, accepted: c.accepted as u64, rounds: c.rounds as u64 };
        DraftSplit { learned: c(&self.stats.learned), lookup: c(&self.stats.lookup) }
    }

    /// The request's last prefix restore (`/metrics` `requests[]`).
    pub(crate) fn restore(&self) -> Restore {
        self.restore
    }

    /// `WW_THINKING_TEMPERATURE` / `thinking_temperature`: the scheduler
    /// sets the effective temperature between steps (src/thinking_temperature.rs);
    /// every draw of the next step reads it. A session that started greedy
    /// gets its random stream at its first sampled step, seeded as
    /// `start_request_seeded` would have seeded it. Setting the request's own
    /// temperature (the flag off) changes nothing.
    pub(crate) fn set_sampling(&mut self, step: crate::thinking_temperature::Step) {
        self.set_temperature(step.temperature);
        self.boundary = step.boundary;
        if step.thinking.is_some() {
            self.stats.thinking.temperature = step.thinking;
        }
    }

    /// `think_style` (src/think_style.rs): the request's reasoning style, for
    /// its `speculative` log lines (the scheduler sets it at admission, only
    /// for a style other than none).
    pub(crate) fn set_think_style(&mut self, style: &'static str) {
        self.stats.thinking.style = Some(style);
    }

    fn set_temperature(&mut self, temperature: f32) {
        debug_assert!(temperature.is_finite() && temperature >= 0., "invalid temperature");
        self.temperature = temperature;
        if temperature > 0. && self.rng.is_none() {
            self.rng = Some(self.seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64));
        }
    }

    pub(crate) fn is_suspended(&self) -> bool {
        self.suspended.is_some()
    }

    fn scores(&mut self, rt: &mut Runtime, target: &Target, rows: usize) -> Result<Scores> {
        let logits = target.logits.as_ref().context("missing target scores")?;
        // Ids selected by the step's batched split selection already drew
        // this step's seed (`Model::preselect_split`); one draw per step.
        let seed = match logits {
            crate::runtime::Logits::Selected(_) => 0,
            _ => self.next_seed(),
        };
        Ok(Scores(rt.sample_logits(logits, rows, self.temperature, seed)?))
    }

    /// `WW_SPEC_SAMPLING`'s request for this session's next learned round,
    /// at the step's effective temperature (`set_sampling`): none for a
    /// greedy step (a thinking step at 0), which then drafts the greedy chain.
    fn draft_sampling(&mut self, on: bool, draft_temp: f32) -> Option<spec_sampling::Request> {
        spec_sampling::request(on, draft_temp, self.temperature, || self.next_seed())
    }

    /// The per-step selection seed (0 for greedy sessions without an rng).
    fn next_seed(&mut self) -> u64 {
        self.rng.as_mut().map_or(0, RngCore::next_u64)
    }

    pub(crate) fn is_prefill(&self) -> bool {
        !self.finished && self.pos < self.prompt_len
    }

    fn emit(&mut self, mut tokens: Vec<u32>, next: u32) -> Step {
        self.emitted += tokens.len() + 1;
        let eos = next == 1;
        self.finished = eos || self.emitted == self.limit;
        if !eos {
            tokens.push(next);
            if !self.finished {
                self.ids.push(next);
            } else {
                self.final_token = Some(next);
            }
        }
        Step {
            tokens,
            eos,
            finished: self.finished,
        }
    }
}

struct Proposal {
    source: ProposalSource,
    tokens: Vec<u32>,
    learned_width: usize,
    /// The step drafted at `WW_SPEC_K_SOLO` (one verifying session).
    solo_width: bool,
    /// `WW_TREE_LOWCONF`: `tokens` are this tree's rows 1.. (not a chain).
    tree: Option<spec_tree::Layout>,
}

fn rotation_payload(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    let (body, footer) = bytes.split_at(bytes.len().saturating_sub(16));
    ensure!(
        footer.len() == 16 && &footer[8..] == b"DS4LIVE1",
        "invalid live session payload"
    );
    let draft_len: usize = u64::from_le_bytes(footer[..8].try_into()?).try_into()?;
    let target_len = body
        .len()
        .checked_sub(draft_len)
        .context("invalid live draft size")?;
    ensure!(target_len >= 16, "missing live target cache");
    Ok(body.split_at(target_len))
}

struct DecodePlan {
    source: ProposalSource,
    rows: usize,
    solo_width: bool,
    /// `WW_TREE_LOWCONF`: the round verifies this tree (`finish_tree`).
    tree: Option<spec_tree::Layout>,
    /// `WW_CONFIDENCE_TRACE=1` only: the step this round verifies in.
    trace: Option<round_trace::StepInfo>,
}

struct DecodeWork<'a> {
    index: usize,
    session: &'a mut Session,
    plan: DecodePlan,
}

// Only input IDs cross from a completed decode into the idle replay worker
// (`Model::idle`, src/own_output.rs `IdleSlot`). Every KV value it publishes
// is recomputed by the ordinary prompt-prefill kernels.
use own_output::{Idle, Work as IdleWork};

pub struct Model {
    gpu_fault: Option<String>,
    /// The idle replays: today's tool replay (`finished_tool`) and the
    /// own-output replays (`WW_IDLE_OWN_OUTPUT`, `finished_response`).
    idle: own_output::IdleSlot<Box<Session>>,
    idle_tool_limit: usize,
    prefix: PrefixCache,
    spec_k: usize,
    /// `WW_SPEC_K_SOLO`: the learned width for steps with one verifying
    /// session (`None` = `spec_k` for every step). The step rule is built
    /// from `spec_k` each step, so the two cannot disagree.
    spec_k_solo: Option<usize>,
    lookup: prompt_lookup::Config,
    batch_drafter: bool,
    adaptive_budget: bool,
    adaptive_costs: draft::confidence::CostProfile,
    rt: Runtime,
    engram: Arc<Engram>,
    overlap_prefill_engram: bool,
    prune_prefill_decoder: bool,
    bounded_replay: bool,
    /// `WW_PREFIX_GRID`: the admission in progress is an idle tool replay
    /// (its restore is counted apart from foreground ones).
    idle_admission: bool,
    max_ctx: usize,
    chunk: usize,
    /// Set during `warm_up`: the synthetic prompt bypasses the prefix store.
    warming: bool,
    /// A large prompt chunk ran since the transient pools were last trimmed.
    prompt_dirty: bool,
    /// `WW_PROMPT_BUFFER_RELEASE=1`: a prompt chunk ran since the last
    /// release of the prompt-sized buffers.
    prompt_buffers_dirty: bool,
    /// `WW_PROMPT_BUFFER_RELEASE=1`: consecutive steps with no prompt in
    /// flight (`WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS`).
    prompt_release_streak: usize,
    /// `WW_PROMPT_BUFFER_RELEASE=1`: steps left in which the scheduler issues
    /// the released buffers' completed deferred frees.
    prompt_release_collect: usize,
    /// Sessions admitted so far (alternates homes under `WW_HOMES=2`).
    homes_assigned: usize,
    /// Admissions so far: the next `Session::arrival`.
    arrivals: u64,
    /// `WW_PROMPT_ORDER`: which prefilling sessions run a chunk per step.
    prompt_order: prompt_order::Scheduler,
    /// `WW_PREFIX_PENDING_PIN`: pin a finished prompt's last checkpoint in
    /// the RAM prefix tier until no prompt is left prefilling (or a later
    /// admission restores it).
    pending_pin: bool,
    /// `WW_PROMPT_LANES`: 2 when the second prompt lane was created at boot,
    /// else 1 (today's path).
    prompt_lanes: usize,
    /// `WW_PREFIX_SHARE=1` in effect (`prefix_share::boot`): concurrent
    /// prompts compute a common prefix once.
    share: Option<prefix_share::Config>,
    /// `WW_PREFIX_TURN_STEPS` in effect: the minimum gap (`None` = off). The
    /// prefix tier keys in the same namespace (`PrefixCache::set_turn`);
    /// both change together, between admissions (`sync_turn_steps`).
    turn: Option<usize>,
    /// `WW_IDLE_OWN_OUTPUT` in effect with `turn`: the turn-step schedule
    /// also clips at assistant ends, foreground prompts store there, and
    /// finished responses are replayed at idle (src/own_output.rs). Changes
    /// with `turn`, between admissions (`sync_turn_steps`).
    turn_ends: bool,
    /// The chat-template tokens own-output reuse renders with.
    own_tokens: own_output::Tokens,
    /// The prompt step in flight is an own-output replay step (the
    /// `prefill-timing` line's `own_output=1`).
    own_step: bool,
    /// `WW_IDLE_OWN_OUTPUT` round 3: the per-conversation proof (a finish
    /// records its prediction, the next admission checks it) and the RAM
    /// budget of replay snapshots not yet used (src/own_output.rs).
    own_convs: own_output::Conversations,
    own_budget: own_output::Budget,
    /// The last idle replay step was an own-output step (the scheduler
    /// charges an arrival's wait for it, `requests[].own_output_wait_ms`).
    last_idle_own: bool,
    /// Foreground admissions so far (`Session::arrival` also counts idle
    /// replays): a replay's conversation is alone while none happened since
    /// its finish (`own_output::Meta::arrivals`).
    foreground_admissions: u64,
    /// The `<｜Assistant｜>` token id (`prefix_turn::clips`).
    assistant: Option<u32>,
    /// Tests: force one lane (1) or allow two (2) for the next steps.
    force_lanes: Option<usize>,
    /// `WW_PREFIX_STORE_ASYNC=1`: pinned image slots and the stores whose
    /// copies are queued (waited for at the end of the chunk that follows).
    /// (Declared in this order: pending stores wait for their copies before
    /// the pinned slots are freed; `prefix` above lands its workers first.)
    store_pending: Vec<crate::prefix_store::GpuPending>,
    store_stager: crate::prefix_store::Stager,
}
impl Model {
    pub fn open(
        pack: &Path,
        tok: &Tokenizer,
        devices: [i32; 2],
        max_ctx: usize,
        chunk: usize,
    ) -> Result<Self> {
        let open_started = std::time::Instant::now();
        // The 1214 pack only (src/pack.rs): refuse any other checkpoint before anything is loaded.
        crate::pack::boot(pack)?;
        let tp2 = crate::moe::tp2_prefill_enabled()?;
        let preload =
            crate::moe::encoder_preload_layers(crate::env::var("WW_TP2_PRELOAD_LAYERS"), tp2)?;
        let max_chunk = if tp2 && crate::runtime::tp_dense() {
            16384
        } else {
            512
        };
        ensure!(
            (1..=max_chunk).contains(&chunk) && (1..=524288).contains(&max_ctx),
            "chunk must be 1..={max_chunk} and context must be 1..=524288"
        );
        let cfg: serde_json::Value =
            serde_json::from_reader(std::fs::File::open(pack.join("config.json"))?)?;
        ensure!(
            cfg["model_type"] == "deepseek_v41"
                && cfg["text_config"]["hidden_size"] == DIM
                && cfg["text_config"]["num_hidden_layers"] == 40
                && cfg["eos_token_id"] == 1,
            "unexpected model configuration"
        );
        let idle_tool_limit = match crate::env::var("WW_IDLE_TOOL_PREFILL_MAX_TOKENS") {
            Ok(value) => value
                .parse::<usize>()
                .context("invalid WW_IDLE_TOOL_PREFILL_MAX_TOKENS")?,
            Err(std::env::VarError::NotPresent) => 0,
            Err(e) => return Err(e.into()),
        };
        let batch_drafter = match crate::env::var("WW_BATCH_DRAFT").as_deref() {
            Ok("0") => false,
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            _ => bail!("WW_BATCH_DRAFT must be 0 or 1"),
        };
        let adaptive_budget = match crate::env::var("WW_ADAPTIVE_DRAFT_BUDGET").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            Ok("1") => true,
            _ => bail!("WW_ADAPTIVE_DRAFT_BUDGET must be 0 or 1"),
        };
        ensure!(
            !adaptive_budget || batch_drafter,
            "WW_ADAPTIVE_DRAFT_BUDGET requires WW_BATCH_DRAFT=1"
        );
        let spec_k = spec_k()?;
        let spec_width = spec_width::SpecWidth::configured(spec_k)?;
        spec_width::publish(&spec_width);
        if let Some(line) = spec_width.boot_line(crate::env::var("WW_SPEC_K_SOLO").ok().as_deref()) {
            eprintln!("{line}");
        }
        // `WW_CONFIDENCE_POLICY[_SOLO]`: parsed once here (a bad value fails
        // the boot); unset prints nothing and the threshold gate is unchanged.
        if let Some(policy) = draft::confidence::policy::configured()? {
            eprintln!("{}", policy.boot_line());
        }
        // `WW_GATE_MIN_CHAIN` / `WW_DRAFT_SKIP*`: a bad value fails the boot.
        gate_levers::validate_env()?;
        // `WW_SPEC_SAMPLING[_DRAFT_TEMP]`: likewise; the line only when on.
        spec_sampling::validate_env()?;
        if let Some(line) = spec_sampling::boot_line() {
            eprintln!("{line}");
        }
        // `WW_SPEC_SAMPLING_DEVICE`: likewise.
        spec_feed::validate_env()?;
        if let Some(line) = spec_feed::boot_line() {
            eprintln!("{line}");
        }
        // `WW_SPEC_VERIFY_SPLIT`: likewise.
        spec_verify_split::validate_env()?;
        if let Some(line) = spec_verify_split::boot_line() {
            eprintln!("{line}");
        }
        // `WW_SPEC_ACCEPT[_EPS|_DELTA]`: likewise; the line only when typical.
        spec_accept::validate_env()?;
        if let Some(line) = spec_accept::boot_line() {
            eprintln!("{line}");
        }
        if let Some(line) = gate_levers::boot_line() {
            eprintln!("{line}");
        }
        // `WW_PROMPT_ORDER` / `WW_HEAD_PARALLEL_MIXED`: parsed once here (a
        // bad value fails the boot); unset prints and reports nothing.
        let order = prompt_order::configured()?;
        if order.reported || order.pending_pin {
            prompt_order::stats::enable();
            eprintln!(
                "prompt order: {} (head-parallel prompt attention in steps that also decode: {}; \
                 pending prefix pins: {})",
                order.order.label(),
                if order.head_parallel_mixed { "on" } else { "off" },
                if order.pending_pin { "on" } else { "off" }
            );
        }
        // `WW_PROMPT_LANES`: parsed once here (a bad value fails the boot);
        // `2` with an unaudited setting refuses to boot.
        let lanes = prompt_lanes::configured()?;
        if lanes.lanes == 2 {
            prompt_lanes::check_refusals()?;
        }
        // `WW_PREFIX_SHARE`: a bad value fails the boot; in effect only on an
        // active grid (decided once the prefix tier is open, below).
        let share_requested = prefix_share::configured(chunk)?;
        prompt_order::check_lanes(order.order, lanes.lanes)?;
        if lanes.reported {
            prompt_lanes::stats::enable(lanes.lanes);
        }
        prefix_turn::validate_env()?;
        own_output::validate_env()?;
        crate::moe::validate_cold_resident_first()?;
        let model = Self {
            prompt_lanes: 1,
            share: None,
            turn: None,
            turn_ends: false,
            own_tokens: own_output::Tokens::of(tok),
            own_step: false,
            own_convs: Default::default(),
            own_budget: Default::default(),
            last_idle_own: false,
            foreground_admissions: 0,
            assistant: tok.token_to_id(prefix_turn::ASSISTANT),
            force_lanes: None,
            homes_assigned: 0,
            arrivals: 0,
            prompt_order: prompt_order::Scheduler::new(order.order),
            pending_pin: order.pending_pin,
            gpu_fault: None,
            idle: Default::default(),
            idle_tool_limit: idle_tool_limit.min(max_ctx),
            prefix: PrefixCache::new(pack, chunk, max_ctx)?,
            spec_k,
            spec_k_solo: spec_width.solo,
            lookup: prompt_lookup::configured(tok)?,
            batch_drafter,
            adaptive_budget,
            adaptive_costs: draft::confidence::CostProfile::default(),
            rt: Runtime::open(pack, devices)?,
            engram: Arc::new(Engram::new(tok)?),
            bounded_replay: bounded_replay()?,
            idle_admission: false,
            prune_prefill_decoder: match crate::env::var("WW_PREFILL_DECODER_PRUNE").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("0") => false,
                Ok("1") => true,
                _ => anyhow::bail!("WW_PREFILL_DECODER_PRUNE must be 0 or 1"),
            },
            overlap_prefill_engram: match crate::env::var("WW_OVERLAP_PREFILL_ENGRAM").as_deref() {
                Ok("1") => true,
                Ok("0") | Err(std::env::VarError::NotPresent) => false,
                _ => bail!("WW_OVERLAP_PREFILL_ENGRAM must be 0 or 1"),
            },
            max_ctx,
            chunk,
            warming: false,
            prompt_dirty: false,
            prompt_buffers_dirty: false,
            prompt_release_streak: 0,
            prompt_release_collect: 0,
            store_stager: Default::default(),
            store_pending: Vec::new(),
        };
        // Pin the token embedding table before serving so the first prompt
        // does not pay for it.
        residual::warm_embed_table(&model.rt)?;
        eprintln!("{}", model.prefix.boot_line());
        // `WW_PROMPT_LANES=2`: the second lane's streams and objects. Any
        // failure serves with one lane (logged, never a boot failure).
        let mut model = model;
        model.share = prefix_share::boot(share_requested, model.prefix.grid(), model.prefix.ram_tier(), chunk);
        // `WW_PREFIX_TURN_STEPS`: in effect only on an active grid.
        if let Some(gap) = prefix_turn::requested() {
            if !model.prefix.grid() || model.assistant.is_none() {
                eprintln!(
                    "prefix turn steps: requested (min gap {gap}) but inert: {}",
                    if model.prefix.grid() { "no <｜Assistant｜> token" } else { "needs an active WW_PREFIX_GRID" }
                );
            }
        }
        model.sync_turn_steps();
        // `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV`: one line when set.
        if let Some(line) = model.own_output_boot_line() {
            eprintln!("{line}");
        }
        if lanes.lanes == 2 {
            let opened = match model.rt.open_prompt_lanes() {
                Ok(bytes) => bytes,
                Err(error) => {
                    eprintln!("prompt lanes: the second lane could not be created ({error:#})");
                    None
                }
            };
            if opened.is_some() {
                model.prompt_lanes = 2;
            }
            prompt_lanes::stats::boot(opened);
            if let Some(line) = prompt_lanes::boot_line(2, opened) {
                eprintln!("{line}");
            }
        }
        #[cfg(feature = "recipe-prefill")]
        let mut model = model;
        #[cfg(feature = "recipe-prefill")]
        if preload > 0 {
            let started = std::time::Instant::now();
            let slots = crate::moe::preload_encoder(&mut model.rt, devices, preload)?;
            let bytes = slots.map(|n| n * crate::moe::RANK_SLOT_BYTES);
            eprintln!("tp2_preload requested_layers={preload} devices={devices:?} slots={slots:?} bytes={bytes:?} preload_seconds={:.3} model_open_seconds={:.3}",
                      started.elapsed().as_secs_f64(), open_started.elapsed().as_secs_f64());
        }
        #[cfg(not(feature = "recipe-prefill"))]
        let _ = (preload, open_started);
        Ok(model)
    }
    pub fn max_context(&self) -> usize {
        self.max_ctx
    }
    /// The lasting GPU fault (a failed cache snapshot/restore), once set: every later admission
    /// and step fails, so the server reports itself down (`api::liveness`, review H1).
    pub fn gpu_fault(&self) -> Option<&str> {
        self.gpu_fault.as_deref()
    }
    /// A failed DSpark snapshot or restore. `gpu_fault` latches (every later admission and step
    /// fails, and the server reports itself down and restarts) only when the devices hold a sticky
    /// CUDA error (`crate::cuda_fault::probe`). Anything else, such as a sidecar that fails
    /// `validate_snapshot` or an allocation failure the runtime reset, fails this request only:
    /// since the fault exit, a latch on a stale sidecar would restart production every time that
    /// prefix is requested (review of fix/api-liveness, F5). Returns the error context's outcome.
    fn draft_fault(&mut self, error: &anyhow::Error) -> &'static str {
        match crate::cuda_fault::probe() {
            Some(sticky) => {
                self.gpu_fault = Some(format!("{error:#} ({sticky})"));
                "engine marked unavailable"
            }
            None => {
                eprintln!("DSpark state error without a sticky CUDA error: this request fails, the engine stays up: {error:#}");
                "no sticky CUDA error: this request fails, the engine stays up"
            }
        }
    }
    /// `WW_WARMUP=1`: before serving, run one synthetic prompt (two full
    /// chunks and a tail) so the first request after a boot does not pay the
    /// first-use cost of the prompt kernels (~1 s at 60k). With
    /// `WW_WARMUP_DECODE=1` (the default under `WW_WARMUP`) the same request
    /// keeps the drafter on and decodes ~16 tokens, then forces three wide
    /// lookup-shaped verifications, and one wave of 6 concurrent sessions
    /// (clamped to `max_seqs`) decodes until two of them finish and the batch
    /// shrinks to 4. Every warm-up
    /// prompt bypasses the prefix store and every session is dropped before
    /// serving. Decode warm-up failures are logged and non-fatal unless the
    /// CUDA context is left unusable. See docs/notes/decode-warmup-2026-12-05.md.
    pub fn warm_up(&mut self, max_seqs: usize) -> Result<()> {
        if crate::env::var("WW_WARMUP").as_deref() != Ok("1") {
            return Ok(());
        }
        let decode = match crate::env::var("WW_WARMUP_DECODE").as_deref() {
            Ok("1") | Err(std::env::VarError::NotPresent) => true,
            Ok("0") => false,
            _ => bail!("WW_WARMUP_DECODE must be 0 or 1"),
        };
        let started = std::time::Instant::now();
        let len = (2 * self.chunk + 200).min(self.max_ctx - 8);
        let ids = warm_up_tokens(0x9e37_79b9, len);
        crate::boot_progress::begin(crate::boot_progress::Step::WarmPrompt, len as u64);
        self.warming = true;
        let result = if decode {
            self.warm_up_prompt_and_decode(ids)
        } else {
            // Two tokens: a one-token request takes a much slower prefill path (19 s).
            self.generate(&ids, 2, 0., |_| true).map(|_| true)
        };
        let result = match result {
            Ok(single_ok) if decode => {
                if single_ok {
                    let assigned = self.homes_assigned;
                    let multi = self.warm_up_concurrent_decode(max_seqs);
                    // Under `WW_HOMES=2` keep the first real request on the
                    // same home as with the prompt-only warm-up.
                    self.homes_assigned = assigned;
                    match multi {
                        Ok(Some(summary)) => eprintln!("warm-up decode: {summary}"),
                        Ok(None) => eprintln!(
                            "warm-up decode: no concurrent wave (WW_MAX_SEQS={max_seqs})"
                        ),
                        Err(error) => eprintln!(
                            "warm-up concurrent decode failed (continuing without it): {error:#}"
                        ),
                    }
                } else {
                    eprintln!("warm-up decode: concurrent wave skipped after the single-client failure");
                }
                let fault = self.gpu_fault.clone();
                self.rt
                    .debug_sync_force("decode warm-up")
                    .and_then(|()| match fault {
                        Some(fault) => Err(anyhow::anyhow!("engine marked unavailable: {fault}")),
                        None => Ok(()),
                    })
                    .context(
                        "the CUDA context is unusable after the decode warm-up \
                         (set WW_WARMUP_DECODE=0 to boot with the prompt-only warm-up)",
                    )
            }
            other => other.map(|_| ()),
        };
        self.warming = false;
        // Leave no warm-up trace in state a request or the metrics read.
        self.adaptive_costs = draft::confidence::CostProfile::default();
        batch::reset_target_batch_stats();
        step_timing::reset();
        spec_probe::reset();
        spec_tree::reset();
        spec_sampling::reset();
        spec_accept::reset();
        gate_levers::reset();
        spec_width::reset();
        result.context("boot warm-up")?;
        let freed = if crate::env::var("WW_WARMUP_TRIM").as_deref() != Ok("0") {
            self.rt.trim_pools()
        } else {
            0
        };
        // The warm-up prompt (two production chunks) sized the prompt buffers.
        self.release_prompt_buffers();
        eprintln!(
            "warm-up: {len} tokens in {:.1} s, {:.1} GiB of idle transients released",
            started.elapsed().as_secs_f64(),
            freed as f64 / (1u64 << 30) as f64
        );
        if crate::runtime::decode_full_dense() {
            eprintln!(
                "decode full dense: {:.2} GiB of owner-side copies so far",
                crate::runtime::FULL_DENSE_BYTES.load(std::sync::atomic::Ordering::Relaxed) as f64
                    / (1u64 << 30) as f64
            );
        }
        Ok(())
    }

    /// `WW_PROMPT_BUFFER_RELEASE=1`: one release pass (no-op when the flag
    /// is off or refused). A failed pass is logged and counted; buffers whose
    /// free was not submitted stay owned and are reused or regrown as before.
    fn release_prompt_buffers(&mut self) {
        let Some(config) = crate::runtime::prompt_release::config() else { return };
        self.prompt_buffers_dirty = false;
        match self.rt.release_prompt_buffers(config.floor) {
            Ok(released) => {
                crate::runtime::prompt_release::record(&released);
                if released.total() >= 64 << 20 {
                    eprintln!("prompt buffers released: {released}");
                }
                if released.total() > 0 {
                    // The plain frees wait behind their fences; issue them
                    // from the next steps so the expert cache sees the bytes.
                    self.prompt_release_collect = crate::runtime::prompt_release::COLLECT_STEPS;
                }
            }
            Err(error) => {
                crate::runtime::prompt_release::record_failure();
                eprintln!("prompt buffer release failed: {error:#}");
            }
        }
    }

    /// The boot prompt with the drafter on (a limit above two), then a short
    /// single-client decode. Prompt failures are fatal as before; decode
    /// failures are logged, the session is dropped and `Ok(false)` tells the
    /// caller to skip the concurrent wave.
    fn warm_up_prompt_and_decode(&mut self, ids: Vec<u32>) -> Result<bool> {
        let mut session = self.start_request(ids, WARMUP_SINGLE_LIMIT, 0.)?;
        while session.is_prefill() {
            self.step_batch(&mut [&mut session]).pop().unwrap()?;
            crate::boot_progress::set(crate::boot_progress::Step::WarmPrompt, session.pos.min(session.prompt_len) as u64);
        }
        // Boot progress: the single-session decode is 1 of 5 parts, the concurrent wave the rest.
        crate::boot_progress::begin(crate::boot_progress::Step::WarmDecode, 5);
        let started = std::time::Instant::now();
        match self.warm_up_single_decode(&mut session) {
            Ok(steps) => {
                crate::boot_progress::set(crate::boot_progress::Step::WarmDecode, 1);
                eprintln!(
                    "warm-up decode: 1 session at {} tokens, {} tokens in {steps} steps, {:.2} s",
                    session.prompt_len,
                    session.emitted,
                    started.elapsed().as_secs_f64()
                );
                Ok(true)
            }
            Err(error) => {
                eprintln!("warm-up single-client decode failed (continuing without it): {error:#}");
                Ok(false)
            }
        }
    }

    fn warm_up_single_decode(&mut self, session: &mut Session) -> Result<usize> {
        let mut steps = 0;
        // Drafter (or prompt lookup) rounds with verification rows 1..=k+1.
        while !session.finished
            && session.emitted <= WARMUP_SINGLE_TOKENS
            && steps < WARMUP_MAX_STEPS
        {
            self.step_batch(&mut [&mut *session]).pop().unwrap()?;
            steps += 1;
        }
        // Lookup-sized verifications (adaptive lookup widths 16, 64 and the
        // `WW_LOOKUP_K` maximum): the first coding request verifies such
        // spans, which random warm-up text never proposes by itself. Widths
        // are clamped to the configured lookup; none without prompt lookup.
        let mut widths: Vec<usize> = WARMUP_LOOKUP_WIDTHS
            .iter()
            .map(|&w| w.min(self.lookup.max_width()))
            .filter(|&w| w > 0)
            .collect();
        widths.dedup();
        for (n, width) in widths.into_iter().enumerate() {
            if session.finished {
                break;
            }
            session.warm_proposal = warm_up_tokens(0x5bd1_e995 ^ n as u32, width);
            self.step_batch(&mut [&mut *session]).pop().unwrap()?;
            steps += 1;
        }
        Ok(steps)
    }

    /// One wave of 6 concurrent sessions (at most `max_seqs`): one joint
    /// prompt step, one forced lookup verification on every session (16
    /// tokens on the long sessions, 8 on the short ones; none without prompt
    /// lookup), then drafter rounds. The short sessions reach their limit
    /// after ~8 tokens and the batch continues with 4 rows for ~8 more, so
    /// both the 6- and the 4-session shapes run with six prompts. `None` when
    /// `max_seqs` leaves no room for a wave.
    fn warm_up_concurrent_decode(&mut self, max_seqs: usize) -> Result<Option<String>> {
        let prompt = WARMUP_CONCURRENT_PROMPT.min(self.max_ctx.saturating_sub(64));
        let Some((n, long)) = warm_up_wave(max_seqs).filter(|_| prompt > 256) else {
            return Ok(None);
        };
        let started = std::time::Instant::now();
        // Limits: the anchor from the prompt step, the forced block's anchor
        // and WARMUP_WAVE_TOKENS more; long sessions decode as many again.
        let short_limit = 2 + WARMUP_WAVE_TOKENS;
        let long_limit = short_limit + WARMUP_WAVE_TOKENS;
        let mut sessions = (0..n)
            .map(|i| {
                let ids = warm_up_tokens(0x2545_f491 ^ ((n * 8 + i) as u32), prompt);
                self.start_request(ids, if i < long { long_limit } else { short_limit }, 0.)
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut steps, mut forced, mut widest) = (0, false, 0);
        while steps < WARMUP_MAX_STEPS && sessions.iter().any(|s| !s.finished) {
            if !forced && sessions.iter().all(|s| s.finished || !s.is_prefill()) {
                // `step_batch` trims each block to the session's remaining limit.
                let width = WARMUP_LOOKUP_WIDTHS[0].min(self.lookup.max_width());
                for (i, s) in sessions.iter_mut().enumerate() {
                    s.warm_proposal = warm_up_tokens(0x68e3_1da4 ^ i as u32, width);
                }
                forced = true;
            }
            let mut live: Vec<&mut Session> =
                sessions.iter_mut().filter(|s| !s.finished).collect();
            widest = widest.max(live.len());
            for result in self.step_batch(&mut live) {
                result?;
            }
            steps += 1;
        }
        let tokens = sessions.iter().map(|s| s.emitted).sum::<usize>();
        Ok(Some(format!(
            "{n} sessions ({long} long) at {prompt} tokens, up to {widest} per step, \
             {tokens} tokens in {steps} steps, {:.2} s",
            started.elapsed().as_secs_f64()
        )))
    }
    pub fn generate(
        &mut self,
        input: &[u32],
        limit: usize,
        temperature: f32,
        emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.generate_cancellable(input, limit, temperature, || false, emit)
    }
    pub fn generate_cancellable(
        &mut self,
        input: &[u32],
        limit: usize,
        temperature: f32,
        cancelled: impl Fn() -> bool,
        mut emit: impl FnMut(u32) -> bool,
    ) -> Result<usize> {
        let mut session = self.start_request(input.to_vec(), limit, temperature)?;
        let mut delivered = 0;
        while !session.finished {
            ensure!(!cancelled(), "request cancelled");
            let step = self.step_batch(&mut [&mut session]).pop().unwrap()?;
            for token in step.tokens {
                ensure!(!cancelled(), "request cancelled");
                delivered += 1;
                if !emit(token) {
                    return Ok(delivered);
                }
            }
            if step.eos {
                ensure!(!cancelled(), "request cancelled");
                delivered += 1;
            }
        }
        Ok(delivered)
    }

    fn foreground_points(&self, len: usize, limit: usize) -> Vec<usize> {
        if len > 0 && limit > 0 && self.prefix.enabled() && !self.warming {
            checkpoints(len, self.chunk)
        } else {
            Vec::new()
        }
    }

    pub(crate) fn pending_shared_rows(&self, ids: &[u32], limit: usize, donor: &Session) -> usize {
        let limit = limit.min(self.max_ctx.saturating_sub(ids.len()));
        let needs_draft = self.spec_k > 0 && limit > 2;
        let points = self.foreground_points(ids.len(), limit);
        let entrant = PendingPrefix { tokens: ids, points: &points, needs_draft };
        // A cold draft needs a complete attention window at the boundary.
        // A donor restored with its sidecar can also publish a nearer point.
        let draft_from = donor.draft.as_ref().map(|draft| {
            if draft.ready(donor.pos) { donor.pos } else { donor.pos + 128 }
        });
        let Some(boundary) = entrant.publishable_boundary(&donor.pending_prefix(), draft_from,
            |at| self.prefix.can_publish(at, needs_draft)) else { return 0 };
        self.prefix.best_present(ids, &points, ids.len().min(128))
            .map_or(0, |present| boundary.saturating_sub(present))
    }

    /// A foreground prompt's store points, turn clips and restore candidates,
    /// as `start_request` computes them at admission. `limit` is already
    /// clamped to the context.
    fn restore_candidates(&self, ids: &[u32], limit: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let prompt_len = ids.len();
        let points = self.foreground_points(prompt_len, limit);
        // Turn clips: step ends, not store points (`Session::clips`).
        // `WW_IDLE_OWN_OUTPUT`: assistant ends are clips too.
        let ends = if self.turn_ends { self.own_tokens.eos } else { None };
        let clips = match (self.turn, self.assistant) {
            (Some(gap), Some(assistant)) if !points.is_empty() => {
                prefix_turn::clips_with(ids, self.chunk, gap, assistant, ends)
            }
            _ => Vec::new(),
        };
        let candidates = if self.prefix.grid() && !points.is_empty() {
            let mut candidates = grid_candidates(prompt_len, self.chunk, crate::moe::prompt_full_path);
            candidates.extend(turn_candidates(prompt_len, &clips, crate::moe::prompt_full_path));
            candidates.sort_unstable();
            candidates.dedup();
            candidates
        } else {
            points.clone()
        };
        (points, clips, candidates)
    }

    /// `WW_PREFIX_RESTORE_ASYNC` (src/prefix_restore.rs): when a foreground
    /// job is queued, start reading the disk snapshot its admission would
    /// restore, off the scheduler thread. The candidates are `start_request`'s
    /// (computed with the state of now; if they differ at admission the staged
    /// bytes are simply not used). Off, warming, a faulted engine or an
    /// invalid prompt: nothing.
    ///
    /// `WW_PREFIX_QUEUE_PIN`: when the admission's deepest present snapshot
    /// is in RAM, pin it there until the job is admitted or dropped (with or
    /// without `WW_PREFIX_RESTORE_ASYNC`).
    pub(crate) fn prefetch_restore(&mut self, ids: &[u32], limit: usize) -> crate::prefix::restore_pool::Prefetch {
        use crate::prefix::restore_pool::{self, Prefetch};
        let prompt_len = ids.len();
        let (read, pin) = (restore_pool::async_now(), restore_pool::queue_pin_now());
        if !(read || pin)
            || self.warming
            || self.gpu_fault.is_some()
            || prompt_len == 0
            || prompt_len > self.max_ctx
        {
            return Prefetch::NotNeeded;
        }
        let limit = limit.min(self.max_ctx - prompt_len);
        let (_, _, candidates) = self.restore_candidates(ids, limit);
        cached(
            self.prefix.prefetch_with(
                ids,
                &candidates,
                prompt_len.min(128),
                read.then(restore_pool::readers_now),
                pin,
            ),
            "async restore",
        )
        .unwrap_or(Prefetch::NotNeeded)
    }

    /// A reader slot is free (`WW_PREFIX_RESTORE_READERS`): the scheduler
    /// retries the jobs refused with `Prefetch::Full`.
    pub(crate) fn restore_room(&self) -> bool {
        self.prefix.restore_room(crate::prefix::restore_pool::readers_now())
    }

    pub(crate) fn start_request(
        &mut self,
        ids: Vec<u32>,
        limit: usize,
        temperature: f32,
    ) -> Result<Session> {
        self.start_request_seeded(ids, limit, temperature, None)
    }

    /// `start_request` with the request's `seed`: a sampled session's random
    /// stream (every target draw, and with `WW_SPEC_SAMPLING` every draft
    /// draw) comes from `StdRng::seed_from_u64(seed)`, so a repeated request
    /// with the same seed and the same logits samples the same tokens.
    /// Without a seed the stream is seeded from entropy, as before.
    pub(crate) fn start_request_seeded(
        &mut self,
        ids: Vec<u32>,
        limit: usize,
        temperature: f32,
        seed: Option<u64>,
    ) -> Result<Session> {
        ensure!(
            self.gpu_fault.is_none(),
            "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {}",
            self.gpu_fault.as_deref().unwrap_or_default()
        );
        let prompt_len = ids.len();
        ensure!(
            prompt_len > 0 && prompt_len <= self.max_ctx && ids.iter().all(|t| *t < 129280),
            "invalid prompt length or token ID"
        );
        ensure!(
            temperature.is_finite() && temperature >= 0.,
            "invalid temperature"
        );
        let limit = limit.min(self.max_ctx - prompt_len);
        // `WW_PREFIX_TURN_STEPS`: adopt a runtime change before anything is
        // keyed (no session is resident: the flag is idle-only).
        self.sync_turn_steps();
        let mut own_conv = None;
        if !self.idle_admission {
            self.foreground_admissions += 1;
            // `WW_IDLE_OWN_OUTPUT`: this prompt computes what a pending replay
            // of the same conversation would.
            self.drop_superseded_own(&ids);
            // Round 3: which conversation the prompt continues, and whether
            // it re-sent the predicted rendering (replay or not).
            own_conv = self.own_admission_check(&ids);
        }
        let (mut points, clips, candidates) = self.restore_candidates(&ids, limit);
        let ends = if self.turn_ends { self.own_tokens.eos } else { None };
        let span = prompt_len.min(128);
        let home = self.rt.home_for(self.homes_assigned);
        self.homes_assigned += 1;
        self.rt.set_home(home);
        // `WW_PREFIX_EVICT`: a foreground prompt begins prefilling, so a burst
        // is open from here (its admission restore belongs to it).
        if !self.idle_admission && !self.warming {
            self.prefix.burst_admit();
        }
        let (mut pos, mut cache, mut timing) = (!candidates.is_empty())
            .then(|| cached(self.prefix.restore_at(&ids, &candidates, span), "restore").flatten())
            .flatten()
            .unwrap_or_default();
        // `requests[].restore_disk_ms`: the disk read of this restore, if any.
        let restore_disk = if candidates.is_empty() { None } else { self.prefix.last_disk_read() };
        use crate::prefix::grid::Kind;
        // The restore's kind and rows saved, logged once below (after the
        // own-output lookup, which may supersede it).
        let mut restore_line = None;
        if self.prefix.grid() && pos > 0 {
            let mut kind = restore_kind(pos, prompt_len, self.chunk, &points, &clips);
            if kind == Kind::Turn && own_output::is_end_clip(&ids, pos, ends) {
                kind = Kind::OwnExact;
            }
            // Rows saved beyond the best point present below `pos` without
            // this kind of point: legacy checkpoints for a grid restore,
            // every grid candidate for a turn restore.
            let below: Vec<usize> = match kind {
                Kind::Grid => points.iter().copied().filter(|&at| at < pos).collect(),
                Kind::Turn | Kind::OwnExact => {
                    candidates.iter().copied().filter(|&at| at < pos && !clips.contains(&at)).collect()
                }
                _ => Vec::new(),
            };
            let saved = if below.is_empty() {
                if matches!(kind, Kind::Grid | Kind::Turn | Kind::OwnExact) { pos } else { 0 }
            } else {
                grid_rows_saved(pos, cached(self.prefix.best_present(&ids, &below, span), "grid probe").unwrap_or(0))
            };
            restore_line = Some((kind, saved));
        }
        // `WW_PREFIX_OWN_OUTPUT_KV` (src/own_output.rs): a decode-KV snapshot
        // past the exact restore (never one an exact restore reaches the
        // block of). Read at admission: the finish stores one only if it was
        // on here. A session restored from one is derived: it stores only its
        // `last_prefix`, in the derived domain, and shares nothing.
        let own_kv = !self.idle_admission && !points.is_empty() && own_output::kv_on();
        let mut own_hit = None;
        if own_kv {
            if let Some((n, state, window, parent)) =
                cached(self.prefix.restore_own(&ids, pos, span), "own-output restore").flatten()
            {
                let saved = n - pos;
                own_output::kv_restored(saved);
                restore_line = Some((Kind::OwnKv, saved));
                pos = n;
                cache = state;
                timing = None;
                own_hit = Some((window, parent));
            }
        }
        if let Some((kind, saved)) = restore_line {
            crate::prefix::grid::record(kind, saved, self.idle_admission);
            if kind == Kind::OwnExact && !self.idle_admission {
                own_output::restore_exact(saved);
            }
            eprintln!(
                "prefix grid restore={} tokens={pos} prompt={prompt_len} rows_saved={saved}{}",
                kind.label(),
                if self.idle_admission { " idle" } else { "" }
            );
        }
        let last_prefix = (prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        if own_hit.is_some() {
            points.retain(|&at| at == last_prefix && at > pos);
        } else if ends.is_some() && !self.idle_admission {
            // `WW_IDLE_OWN_OUTPUT`: the end clips this prompt passes are store
            // points (a next turn restores there when the idle replay of its
            // own output did not run or was interrupted).
            let stores: Vec<usize> =
                clips.iter().copied().filter(|&at| at > pos && own_output::is_end_clip(&ids, at, ends)).collect();
            if !stores.is_empty() {
                points.extend(stores);
                points.sort_unstable();
                points.dedup();
            }
        }
        let clip_steps = clips.iter().filter(|&&clip| clip > pos).count();
        if clip_steps > 0 {
            prefix_turn::record_clips(clip_steps);
            eprintln!(
                "prefix turn clips={clip_steps} prompt={prompt_len} from={pos}{}",
                if self.idle_admission { " idle" } else { "" }
            );
        }
        let mut draft = (self.spec_k > 0 && limit > 2).then(DraftState::new);
        // A grid-only restore point lies below `last_compute`: the step that
        // ends there observes >= 128 rows and rewrites the whole DSpark window
        // (`draft_attention::observe_window`), so a restored sidecar would be
        // overwritten before the first proposal. Skip the read. A turn clip
        // lies above `last_compute`: a short tail after it observes fewer
        // than 128 rows before the first proposal, so the window rows before
        // the clip come only from the sidecar (stored with the previous
        // request's `last_prefix`): read it, as at a legacy point.
        let grid_only = pos > 0 && !points.contains(&pos) && !clips.contains(&pos);
        if let Some((window, _)) = own_hit.as_ref().filter(|_| draft.is_some()) {
            // The decode-time DSpark window stored with the own-output snapshot.
            if !window.is_empty() {
                match DraftState::restore(&mut self.rt, pos, window) {
                    Ok(state) => draft = Some(state),
                    Err(error) => {
                        let outcome = self.draft_fault(&error);
                        return Err(error).context(format!(
                            "restoring an own-output DSpark window at {pos} tokens; {outcome}"
                        ));
                    }
                }
            }
        } else if pos > 0 && draft.is_some() && !grid_only {
            let (sidecar, read_time) =
                timed(timing.is_some(), || self.prefix.read_draft(&ids, pos, span));
            if let Some(profile) = &mut timing {
                profile.draft_read(read_time);
            }
            if let Some((tier, bytes)) = cached(sidecar, "DSpark restore").flatten() {
                let (restored, elapsed) = timed(timing.is_some(), || {
                    DraftState::restore(&mut self.rt, pos, &bytes)
                });
                if let Some(profile) = &mut timing {
                    profile.draft_restore(tier, bytes.len(), elapsed, restored.is_ok());
                }
                match restored {
                    Ok(state) => {
                        eprintln!("prefix DSpark tokens={pos}");
                        draft = Some(state);
                    }
                    Err(error) => {
                        let outcome = self.draft_fault(&error);
                        return Err(error).context(format!(
                            "restoring cached DSpark state at {pos} tokens; {outcome}"
                        ));
                    }
                }
            }
        }
        let next_point = points.partition_point(|&at| at <= pos);
        // `WW_PREFIX_SHARE=1`: the tier keys at every chunk multiple up to the
        // last full chunk, compared with the other prefilling prompts' keys
        // each step (`share_pass`). Idle replays run outside `step_batch`.
        let mut share = prefix_share::Member {
            keys: match prefix_share::effective(self.share, self.chunk) {
                Some(_) if !points.is_empty() && !self.idle_admission && own_hit.is_none() && pos < prompt_len => {
                    let last_compute = (prompt_len - 1) / self.chunk * self.chunk;
                    let at: Vec<usize> = (self.chunk..=last_compute).step_by(self.chunk).collect();
                    cached(self.prefix.chunk_keys(&ids, &at, span), "share keys").unwrap_or_default()
                }
                _ => Vec::new(),
            },
            ..Default::default()
        };
        // `WW_PREFIX_SHARE_EXTENT=step`: also the keys at the cold step ends
        // above the last full chunk (turn clips, `last_prefix`).
        if !share.keys.is_empty() && prefix_share::extent_step() {
            let at = share_step_ends(prompt_len, self.chunk, &clips);
            if let Some(keys) = cached(self.prefix.chunk_keys(&ids, &at, span), "share step-end keys") {
                share.ends = at.into_iter().zip(keys).collect();
            }
        }
        // The lookup configuration in effect at admission (runtime overrides
        // included); the request keeps it to its end.
        let lookup = prompt_lookup::PromptLookup::new(&ids, prompt_lookup::current(&self.lookup));
        cache.begin_prefill_with_limit(prompt_len, prompt_len + limit);
        if let Some(profile) = timing {
            cache.profile_restore(profile.probe(pos));
        }
        Ok(Session {
            home,
            ids,
            prompt_len,
            pos,
            limit,
            temperature,
            rng: (temperature > 0.).then(|| seed.map_or_else(StdRng::from_entropy, StdRng::seed_from_u64)),
            seed,
            boundary: None,
            suspended: None,
            cache,
            draft,
            lookup,
            stats: DraftStats::default(),
            points,
            next_point,
            clips,
            reused: pos,
            started: std::time::Instant::now(),
            arrival: {
                self.arrivals += 1;
                self.arrivals - 1
            },
            emitted: 0,
            finished: limit == 0,
            warm_proposal: Vec::new(),
            trace_id: round_trace::next_session(),
            trace_rounds: 0,
            probe_step: None,
            share,
            final_token: None,
            own_kv,
            own_derived: own_hit.is_some(),
            own_parent: own_hit.and_then(|(_, parent)| parent),
            own_conv,
            restore: Restore {
                disk_us: restore_disk.map(|d| d.as_micros() as u64),
                ..Restore::admission(restore_line.map(|(kind, _)| kind), pos, restore_line.map_or(0, |(_, saved)| saved))
            },
        })
    }

    /// `WW_PREFIX_TURN_STEPS` / `WW_PREFIX_TURN_MIN_GAP`: adopt the value in
    /// effect (environment, or a runtime change through `/admin/flags`) when
    /// it differs from the one this model runs. Called at every admission and
    /// idle replay step. The flags are idle-only (no resident or waiting
    /// session when a change is adopted), so the schedule and the snapshot
    /// namespace change together for every later admission, and no session
    /// stores or restores under a mix of the two. An idle replay already
    /// running was admitted under the old schedule: it is dropped (a pending
    /// one holds only token ids and is admitted under the new value).
    /// Snapshot copies already queued keep the keys they were made with.
    ///
    /// `WW_IDLE_OWN_OUTPUT` (idle-only too) rides on the same adoption: end
    /// clips are in effect only with turn steps, and change the schedule and
    /// namespace the same way. Without end clips no own-output replay is kept.
    fn sync_turn_steps(&mut self) {
        let want = match (self.prefix.grid(), self.assistant) {
            (true, Some(_)) => prefix_turn::requested(),
            _ => None,
        };
        let ends = want.is_some()
            && self.own_tokens.complete()
            && own_output::replay_mode() != own_output::Replay::Off;
        if want == self.turn && ends == self.turn_ends {
            return;
        }
        let (interrupted, dropped) = self.idle.schedule_changed(ends);
        own_output::replay_interrupted(interrupted);
        own_output::replay_dropped(dropped);
        // The conversation keys live in the old namespace.
        self.own_convs.clear();
        self.own_budget.clear();
        let (turn_changed, ends_changed) = (want != self.turn, ends != self.turn_ends);
        self.turn = want;
        self.turn_ends = ends;
        self.prefix.set_turn(want);
        self.prefix.set_turn_ends(ends);
        prefix_turn::publish(want);
        own_output::publish_ends(ends);
        if turn_changed {
            eprintln!(
                "prefix turn steps: {}",
                match want {
                    Some(gap) => format!(
                        "on (cold prefill also ends a step at assistant starts in the last chunk, min gap {gap} rows; \
                         snapshots in the turn-step namespace)"
                    ),
                    None => "off (snapshots in the grid namespace)".to_string(),
                }
            );
        }
        if ends_changed {
            eprintln!(
                "own-output replay: {}",
                if ends {
                    "end clips on (cold prefill also ends a step at assistant ends; prompts store there; finished \
                     responses are prefilled at idle up to their end block; snapshots in the end-clip namespace)"
                } else {
                    "end clips off"
                }
            );
        }
    }

    /// `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV`: the boot line, when
    /// either is set.
    fn own_output_boot_line(&self) -> Option<String> {
        let set = |name| crate::env::var_os(name).is_some();
        if !set("WW_IDLE_OWN_OUTPUT") && !set("WW_PREFIX_OWN_OUTPUT_KV") {
            return None;
        }
        let replay = match own_output::replay_mode() {
            own_output::Replay::Off => "off".to_string(),
            mode => {
                let mode = if mode == own_output::Replay::Solo { "solo" } else { "1" };
                match (self.turn_ends, self.turn.is_some(), self.own_tokens.complete()) {
                    (true, _, _) => format!("{mode} (max rows {})", own_output::max_rows()),
                    (false, false, _) => format!("{mode} but inert: needs WW_PREFIX_TURN_STEPS in effect"),
                    (false, true, _) => format!("{mode} but inert: a chat-template token is missing"),
                }
            }
        };
        let kv = if own_output::kv_on() {
            "on (decode-KV snapshots: a new output class)"
        } else {
            "off"
        };
        Some(format!("own-output reuse: idle replay {replay}; decode-KV snapshots {kv}"))
    }

    /// `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` in effect: a runtime override
    /// (`POST /admin/flags`, read when a turn finishes) or the boot value;
    /// both clamped to the max context.
    pub(crate) fn idle_tool_limit(&self) -> usize {
        idle_tool_limit_now(self.idle_tool_limit, self.max_ctx)
    }

    /// A request finished (the scheduler, for every request that ended
    /// without an error). `clean`: no stop string cut its output, so its
    /// token ids are what the client re-sends. `others`: another session was
    /// resident or waiting. With both own-output flags off this is
    /// `finished_tool` for tool turns, as before.
    pub(crate) fn finished_response(&mut self, session: Session, finish: Finished) {
        self.rt.set_home(session.home);
        // Without tools a thinking response's reasoning is dropped from the
        // re-sent history: neither option could hit (review 2026-12-12, F2).
        let kept = own_output::history_keeps_output(&session.ids[..session.prompt_len], finish.tools, self.own_tokens);
        if finish.clean && kept && session.own_kv && session.finished && !self.warming {
            if let Err(error) = self.store_own_kv(&session) {
                eprintln!("own-output snapshot skipped: {error:#}");
            }
        }
        if finish.clean && kept && self.queue_own_replay(&session, finish.others) {
            return;
        }
        if finish.tool {
            self.finished_tool(session);
        }
    }

    /// `WW_IDLE_OWN_OUTPUT`: queue the idle replay of a finished response
    /// (src/own_output.rs `virtual_next`). True when queued (it supersedes
    /// the tool replay of the same turn, which stops earlier).
    fn queue_own_replay(&mut self, session: &Session, others: bool) -> bool {
        let mode = own_output::replay_mode();
        if !self.turn_ends
            || mode == own_output::Replay::Off
            || !session.finished
            || self.warming
            || !self.prefix.enabled()
        {
            return false;
        }
        let fed = session.pos.min(session.ids.len()).max(session.prompt_len);
        let mut output = session.ids[session.prompt_len..fed].to_vec();
        output.extend(session.final_token);
        let Some(ids) = own_output::virtual_next(&session.ids[..session.prompt_len], &output, self.own_tokens) else {
            return false;
        };
        if ids.len() > self.max_ctx {
            return false;
        }
        // Round 3: record the prediction whether or not it is replayed (the
        // next admission of the conversation checks it), then decide.
        let recorded = self.record_prediction(session, &ids);
        if mode == own_output::Replay::Solo && others {
            return false;
        }
        let (conv, proof, proven, hinted) = recorded
            .map_or((None, own_output::Proof::Unknown, false, false), |s| (Some(s.id), s.proof, s.proven, s.hinted));
        if let Err(why) = own_output::eligible(proof, proven, hinted, own_output::first_on()) {
            own_output::skipped(why, 1);
            return false;
        }
        own_output::replay_queued();
        let alone = own_output::alone_at_finish(others, recorded.is_some_and(|s| s.credited()));
        let meta = own_output::Meta { conv, alone, arrivals: self.foreground_admissions };
        own_output::dropped_busy(self.idle.queue_own(ids, meta, std::time::Instant::now()));
        true
    }

    /// `WW_IDLE_OWN_OUTPUT` round 3: record the prediction `ids` (the
    /// rendered next prompt) of the finished `session` under its
    /// conversation, keyed with the prefix tier's own key chain
    /// (`own_output::Conversations`). Returns the conversation's standing
    /// (round 4: with the prompt proof over the finished prompt while no
    /// re-send was checked); `None` when the prompt is too short to anchor
    /// (under 65 tokens) or the keys failed.
    fn record_prediction(&mut self, session: &Session, ids: &[u32]) -> Option<own_output::Standing> {
        let anchor = (session.prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        let end = own_output::replay_end(ids);
        if anchor == 0 || end < anchor {
            return None;
        }
        let mut at = vec![anchor, end];
        at.dedup();
        let keys = cached(self.prefix.chunk_keys(ids, &at, own_output::CONV_SPAN), "own-output prediction keys")?;
        let (anchor_key, end_key) = (keys[0], *keys.last()?);
        let (prompt, tokens) = (&session.ids[..session.prompt_len], self.own_tokens);
        let hint = || own_output::resent_reasoning_in_tool_turn(prompt, tokens);
        // Round 5: only a re-send of a non-empty reasoning can prove.
        let reasoned = own_output::reasoned(ids, session.prompt_len, tokens);
        Some(self.own_convs.finish(session.own_conv, session.prompt_len, (anchor, anchor_key), (end, end_key), reasoned, hint))
    }

    /// `WW_IDLE_OWN_OUTPUT` round 3, at a foreground admission of `ids`: the
    /// conversation it continues and, for a re-send, whether its first E
    /// tokens are the stored prediction's (by key, one hash pass over the
    /// prompt up to the furthest tracked position). Releases the
    /// conversation's replay snapshots from the RAM budget.
    fn own_admission_check(&mut self, ids: &[u32]) -> Option<u64> {
        if !self.turn_ends || own_output::replay_mode() == own_output::Replay::Off {
            return None;
        }
        let at = self.own_convs.positions(ids.len());
        if at.is_empty() {
            return None;
        }
        let keys = cached(self.prefix.chunk_keys(ids, &at, own_output::CONV_SPAN), "own-output conversation keys")?;
        let keyed: Vec<(usize, crate::prefix::Key)> = at.into_iter().zip(keys).collect();
        let check = self.own_convs.admit(ids.len(), &keyed);
        own_output::resend_checked(check);
        if let Some(id) = check.id {
            self.own_budget.release(id);
        }
        check.id
    }

    /// `WW_IDLE_OWN_OUTPUT`: a foreground prompt of `ids` computes what a
    /// waiting replay of the same conversation would: drop it (it never ran:
    /// the engine was busy until the next turn arrived).
    fn drop_superseded_own(&mut self, ids: &[u32]) {
        own_output::dropped_busy(self.idle.drop_superseded(ids));
    }

    /// `WW_PREFIX_OWN_OUTPUT_KV`: store the finished request's decode-written
    /// state at its last fed position N (src/own_output.rs): the delta over
    /// its newest stored snapshot (the parent: a point it passed that the
    /// tier holds, in its own domain; else, for a derived session, the parent
    /// it restored), plus the DSpark window. RAM tier only.
    fn store_own_kv(&mut self, session: &Session) -> Result<()> {
        let started = std::time::Instant::now();
        let n = session.pos;
        let prompt = &session.ids[..session.prompt_len];
        if n <= session.prompt_len || !self.prefix.ram_tier() || session.ids.len() < n {
            return Ok(());
        }
        let span = session.prompt_len.min(128);
        let passed: Vec<usize> = session.points[..session.next_point].iter().copied().filter(|&at| at <= n).collect();
        let parent = self.with_domain(session.own_derived, |m| -> Result<Option<(usize, crate::prefix::Key)>> {
            let present = m.prefix.best_present(prompt, &passed, span)?;
            Ok(if present > 0 { Some((present, m.prefix.key_at(prompt, present, span)?)) } else { None })
        })?;
        let parent = parent.or(session.own_parent.filter(|&(at, _)| at <= n));
        let from = parent.map_or(0, |(at, _)| at);
        let delta = session.cache.encode_snapshot_from(n, from)?;
        let window = match session.draft.as_ref().filter(|d| d.ready(n)) {
            Some(draft) => draft.snapshot(&mut self.rt, n)?,
            None => Vec::new(),
        };
        let image = own_output::encode_image(n, from, &delta, &window);
        let bytes = image.len();
        if self.prefix.store_own(&session.ids[..n], n, span, parent, image)? {
            own_output::kv_stored(bytes, started.elapsed());
        }
        Ok(())
    }

    /// Run `f` with the prefix tier keyed in the own-output-derived domain
    /// (`derived`) or the exact one; the tier is back in the exact domain
    /// afterwards (`PrefixCache::set_derived`).
    fn with_domain<T>(&mut self, derived: bool, f: impl FnOnce(&mut Self) -> T) -> T {
        if !derived {
            return f(self);
        }
        self.prefix.set_derived(true);
        let out = f(self);
        self.prefix.set_derived(false);
        out
    }

    pub(crate) fn finished_tool(&mut self, mut session: Session) {
        self.rt.set_home(session.home);
        if session.pos > self.idle_tool_limit()
            || !self.prefix.can_warm(session.pos)
            || !session.finished
            || session.emitted >= session.limit
            || session.pos.saturating_sub(session.prompt_len) < 512
        {
            return;
        }
        session.ids.truncate(session.pos);
        self.idle.queue_tool(session.ids, std::time::Instant::now());
    }

    /// The wait before the pending tool replay starts (`IdleSlot::delay`).
    pub(crate) fn idle_tool_delay(&self) -> Option<std::time::Duration> {
        self.idle.delay(std::time::Instant::now())
    }

    /// A foreground admission of `ids` (`IdleSlot::admission`): a running
    /// own-output replay is dropped after the step in flight, as a handoff
    /// when `ids` is its next prompt, else as a preemption.
    pub(crate) fn interrupt_tool_prefill(&mut self, ids: &[u32]) {
        // Foreground admission must never perform a speculative snapshot write.
        let admitted =
            self.idle.admission(own_output::replay_mode(), |replay: &Box<Session>| own_output::superseded(&replay.ids, ids));
        own_output::admitted(admitted);
        own_output::dropped_busy(admitted.dropped);
    }

    /// An idle replay waits or runs (`own_output::IdleSlot::pending`).
    pub(crate) fn idle_pending(&self) -> bool {
        self.idle.pending()
    }

    /// The last idle replay step was an own-output replay step.
    pub(crate) fn last_idle_step_own(&self) -> bool {
        self.last_idle_own
    }

    /// One idle replay step: the running replay's next prompt step, or the
    /// admission of the next waiting replay followed by its first step.
    /// Returns the rows prefilled; 0 only when no work is left.
    pub(crate) fn idle_tool_step(&mut self) -> Result<usize> {
        ensure!(
            self.gpu_fault.is_none(),
            "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {}",
            self.gpu_fault.as_deref().unwrap_or_default()
        );
        // A runtime `WW_PREFIX_TURN_STEPS` change drops a replay admitted
        // under the old schedule (`sync_turn_steps`).
        self.sync_turn_steps();
        self.last_idle_own = false;
        loop {
            let Some(item) = self.idle.take(std::time::Instant::now()) else {
                return Ok(0);
            };
            let (mut warm, work) = match item {
                Idle::Pending(ids, _, work, meta) => match self.admit_idle(ids, work, meta)? {
                    Some(w) => (w, work),
                    None => continue,
                },
                Idle::Running(warm, work) => (warm, work),
            };
            let before = warm.pos;
            let last = (warm.prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
            if work == IdleWork::Tool {
                if before >= last {
                    if before > warm.reused {
                        self.store_replay(&warm)?;
                        self.finish_store_copies();
                    }
                    // Done: the next waiting replay, if any.
                    continue;
                }
                self.prefill_step(&mut warm, true)?;
                let rows = warm.pos - before;
                self.idle.resume(warm, work);
                return Ok(rows);
            }
            // Own-output replay: the foreground (cold) step rule, RAM-only
            // stores, each made right after the step that reaches it, so an
            // admission that drops the replay after this step keeps it.
            if before >= last {
                continue;
            }
            let started = std::time::Instant::now();
            self.own_step = true;
            self.last_idle_own = true;
            let stepped = self.prefill_step_with(&mut warm, false, true);
            self.own_step = false;
            stepped?;
            if warm.points.get(warm.next_point) == Some(&warm.pos) {
                self.store_replay(&warm)?;
                warm.next_point += 1;
                self.finish_store_copies();
            }
            let rows = warm.pos - before;
            own_output::replay_step(rows, started.elapsed());
            if warm.pos >= last {
                own_output::replay_completed();
            } else {
                self.idle.resume(warm, work);
            }
            return Ok(rows);
        }
    }

    /// Admit an idle replay of `ids` (its prompt; three output positions
    /// keep the normal drafter; no token is sampled), restored at its best
    /// candidate, with store points up to its last 64-token block. `None`
    /// when it has nothing to do, or (own-output replay) end clips are off or
    /// it needs more rows than `WW_IDLE_OWN_OUTPUT_MAX_ROWS`.
    fn admit_idle(&mut self, ids: Vec<u32>, work: IdleWork, meta: own_output::Meta) -> Result<Option<Box<Session>>> {
        if work == IdleWork::Own && !self.turn_ends {
            own_output::replay_dropped(1);
            return Ok(None);
        }
        self.idle_admission = true;
        let started = self.start_request(ids, 3, 0.);
        self.idle_admission = false;
        let mut w = started?;
        let last = (w.prompt_len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        if work == IdleWork::Tool {
            if !w.is_prefill() {
                return Ok(None);
            }
            // `WW_PREFIX_TURN_STEPS`: the replay keeps the clips of its
            // admission (`w.clips`, the cold schedule of a next prompt
            // ending in `last`'s block), and may start at one.
            w.points = if self.prefix.grid() {
                idle_grid_checkpoints(w.pos, last, self.chunk, &w.clips)
            } else {
                idle_checkpoints(w.pos, last)
            };
        } else {
            debug_assert_eq!(last, own_output::replay_end(&w.ids));
            // The next prompt's own stops above the restore: its checkpoints
            // below `last` (the next prompt has the same last full chunk) and
            // its end-clip store points, then `last` (its end block).
            let ends: Vec<usize> =
                w.clips.iter().copied().filter(|&at| own_output::is_end_clip(&w.ids, at, self.own_tokens.eos)).collect();
            w.points = if w.is_prefill() { own_replay_points(w.pos, w.prompt_len, self.chunk, &ends) } else { Vec::new() };
            // The replay must run the expert path of the next prompts that
            // accept its end block (`own_output::replay_path_exact`).
            let exact_path = own_output::replay_path_exact(
                w.prompt_len - w.reused,
                self.chunk,
                crate::moe::full_tail_rows(),
            );
            if w.points.is_empty() || !exact_path {
                own_output::replay_skipped();
                return Ok(None);
            }
            let cap = own_output::max_rows();
            if cap > 0 && last - w.pos > cap {
                own_output::replay_capped();
                return Ok(None);
            }
            // Round 3. The steps this replay will run (its cold steps, never
            // split: `own_output::step_allowed`); above the bound only for a
            // conversation still alone (no admission since its finish).
            let rule = self.step_rule(&w, false);
            let max_step = replay_step_rows(w.pos, w.prompt_len, &w.points, &w.clips, rule, last).into_iter().max();
            let alone = meta.alone && meta.arrivals == self.foreground_admissions;
            if !own_output::step_allowed(max_step.unwrap_or(0), own_output::step_rows(), alone) {
                own_output::skipped(own_output::Skip::StepRows, 1);
                return Ok(None);
            }
            // The RAM budget: the replay's full snapshots (RAM tier only)
            // next to the replay snapshots still waiting for their turn.
            if !self.own_budget_admit(&w, meta.conv) {
                own_output::skipped(own_output::Skip::Watermark, 1);
                return Ok(None);
            }
            let end_clip = self.turn.is_some_and(|gap| own_output::end_is_clip(last, self.chunk, &w.clips, gap));
            own_output::replay_started(end_clip);
            eprintln!(
                "own-output replay tokens={last} from={} rows={} end_clip={}",
                w.pos,
                last - w.pos,
                u8::from(end_clip)
            );
        }
        if w.points.is_empty() {
            return Ok(None);
        }
        w.next_point = 0;
        Ok(Some(Box::new(w)))
    }

    /// Persist committed state before releasing either GPU cache. A failed
    /// backing allocation leaves this request runnable in its original slot.
    pub(crate) fn suspend(&mut self, session: &mut Session, backing: &SwapStore) -> Result<()> {
        self.rt.set_home(session.home);
        ensure!(!session.finished, "cannot suspend a finished request");
        if session.is_suspended() {
            return Ok(());
        }
        let draft = session
            .draft
            .as_ref()
            .map(|d| d.rotation_snapshot(&mut self.rt, session.pos))
            .transpose()?;
        let draft = draft.as_deref().unwrap_or_default();
        let tail = draft.len() + 16;
        let bytes = AttentionState::snapshot_bytes(session.pos)?
            .checked_add(tail)
            .context("live KV image size overflow")?;
        let handle = backing.put_with(bytes, || {
            let mut payload = session.cache.encode_snapshot_with_tail(session.pos, tail)?;
            payload.extend_from_slice(draft);
            payload.extend_from_slice(&(draft.len() as u64).to_le_bytes());
            payload.extend_from_slice(b"DS4LIVE1");
            Ok(payload)
        })?;
        session.suspended = Some(handle);
        session.cache = AttentionState::default();
        if let Some(draft) = session.draft.take() {
            draft.release_device();
        }
        Ok(())
    }

    /// Rebuild both caches at the recorded position without generating or
    /// sampling. Keep the handle until both caches are ready to commit.
    pub(crate) fn resume(&mut self, session: &mut Session) -> Result<()> {
        self.rt.set_home(session.home);
        let Some(handle) = session.suspended.as_ref() else {
            return Ok(());
        };
        let mut timing = Host::start("live");
        let bytes = handle.read()?;
        if let Some(profile) = &mut timing {
            profile.backing_read(handle.tier());
        }
        let (decoded, elapsed) = timed(timing.is_some(), || -> Result<_> {
            let (target, draft) = rotation_payload(&bytes)?;
            let cache = AttentionState::restore_rotation(
                target,
                session.pos,
                session.prompt_len,
                session.prompt_len + session.limit,
            )?;
            Ok((cache, target.len(), draft))
        });
        let (mut cache, target_bytes, draft) = decoded?;
        if let Some(profile) = &mut timing {
            profile.decoded(target_bytes, elapsed);
        }
        let draft = if draft.is_empty() {
            None
        } else {
            let (restored, elapsed) = timed(timing.is_some(), || {
                DraftState::restore_rotation(&mut self.rt, session.pos, draft)
            });
            let state = restored?;
            if let Some(profile) = &mut timing {
                profile.draft_restore(handle.tier(), draft.len(), elapsed, true);
            }
            Some(state)
        };
        if let Some(profile) = timing {
            cache.profile_restore(profile.probe(session.pos));
        }
        session.cache = cache;
        session.draft = draft;
        session.suspended = None;
        Ok(())
    }

    /// Advance each admitted request by one prefill chunk or one verification
    /// round. Each result corresponds to its input slot. Drop failed sessions.
    pub(crate) fn step_batch(&mut self, sessions: &mut [&mut Session]) -> Vec<Result<Step>> {
        if let Some(fault) = &self.gpu_fault {
            let message = format!(
                "CUDA runtime is unavailable after a prior cache snapshot/restore failure: {fault}"
            );
            return (0..sessions.len())
                .map(|_| Err(anyhow::anyhow!(message.clone())))
                .collect();
        }
        // `WW_PREFIX_STORE_ASYNC=1`: no store copy crosses a step boundary
        // (normally none is pending here: the chunk after the store point
        // waited for it), and finished images are published.
        if crate::prompt_rebalance::store_async() {
            self.finish_store_copies();
        }
        let mut results: Vec<_> = (0..sessions.len()).map(|_| None).collect();
        // Sessions that verify in this step: exactly the ones the loop below
        // puts in `decoding` (not mid-prompt, suspended or finished).
        let verifying = sessions
            .iter()
            .filter(|s| !s.is_suspended() && !s.finished && !s.is_prefill())
            .count();
        let single_client = verifying == 1;
        // `WW_SPEC_K_SOLO`: the learned width for this step's session count.
        let rule = spec_width::SpecWidth {
            multi: self.spec_k,
            solo: self.spec_k_solo,
        };
        let step_k = rule.for_step(verifying);
        let solo_width = rule.solo_step(verifying);
        spec_width::count_step(&rule, verifying);
        self.rt.moe_cache.set_decoders_active(
            sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && !s.is_prefill()),
        );
        #[cfg(feature = "recipe-prefill")]
        if rank_drop()
            && !sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && s.is_prefill())
        {
            let freed = self.rt.moe_cache.drop_rank_slots();
            if freed > 0 {
                eprintln!("rank shards dropped: {:.1} GiB", freed as f64 / (1u64 << 30) as f64);
            }
        }
        // `WW_POOL_TRIM=1`: once no prompt is in progress after a large one,
        // free the transient pools' idle prompt-sized buffers so decode can
        // pool its own (a full pool made every decode transient cudaMalloc +
        // cudaFree, ~13 % of host time at 400k contexts).
        if pool_trim()
            && self.prompt_dirty
            && !sessions
                .iter()
                .any(|s| !s.is_suspended() && !s.finished && s.is_prefill())
        {
            self.prompt_dirty = false;
            let freed = self.rt.trim_pools();
            if freed > (1 << 30) {
                eprintln!("transient pools trimmed: {:.1} GiB", freed as f64 / (1u64 << 30) as f64);
            }
        }
        // `WW_PROMPT_BUFFER_RELEASE=1` (R4-1c): once no prompt is in
        // progress, free the grow-only buffers its chunks sized (TP staging,
        // dense prompt scratch, rank I/O, MoE kernel/cold scratch, peer link)
        // so the expert cache can grow into that memory during decode.
        if let Some(config) = crate::runtime::prompt_release::config() {
            if self.prompt_release_collect > 0 {
                self.prompt_release_collect = if self.rt.collect_released_frees() {
                    0
                } else {
                    self.prompt_release_collect - 1
                };
            }
            if crate::runtime::prompt_release::due(
                config.idle_steps,
                &mut self.prompt_release_streak,
                self.prompt_buffers_dirty,
                sessions
                    .iter()
                    .any(|s| !s.is_suspended() && !s.finished && s.is_prefill()),
            ) {
                self.release_prompt_buffers();
            }
        }
        // `WW_PREFIX_SHARE=1`: followers restore their leader's published
        // prefix or wait for it; leaders get their next share point.
        let (share_wait, share_lead) = self.share_pass(sessions);
        if let Some(fault) = &self.gpu_fault {
            let message = format!("CUDA runtime is unavailable after a cache snapshot/restore failure: {fault}");
            return (0..sessions.len()).map(|_| Err(anyhow::anyhow!(message.clone()))).collect();
        }
        // `WW_PROMPT_ORDER=arrival[:N]`: the one prefilling session that runs
        // a chunk this step (`None` = round robin: all of them, unchanged).
        // The boot warm-up keeps round robin: its concurrent wave relies on
        // one joint prompt step.
        let prompt_mask = if self.warming {
            None
        } else {
            // `WW_PROMPT_ORDER` at runtime: the order in effect this step.
            self.prompt_order.sync(prompt_order::current());
            // `remaining` is read every step: a prompt's class under
            // `arrival:short=T` follows its progress.
            // `WW_PREFIX_SHARE`: a waiting follower is not a candidate, so the
            // step's one chunk goes to its leader (or another prompt).
            let prefilling = prompt_candidates(sessions, &share_wait);
            let mask = self.prompt_order.select_lanes_candidates(&prefilling, self.lanes_now());
            // `WW_PREFIX_SHARE`: a candidate the order passed over is masked;
            // as a leader its followers' window restarts next step.
            for (index, session) in sessions.iter_mut().enumerate() {
                session.share.masked =
                    prefilling[index].is_some() && mask.as_ref().is_some_and(|mask| !mask[index]);
            }
            mask
        };
        let decoders_active = self.rt.moe_cache.decoders_active();
        let first_token_watch: Option<Vec<bool>> =
            ((prompt_order::stats::enabled() || self.pending_pin) && !self.warming)
                .then(|| sessions.iter().map(|s| s.is_prefill()).collect());
        // `WW_PROMPT_LANES=2`: this step's prompt chunks run here, paired
        // where they can be (`prompt_lanes`); the loop below skips them.
        let mut lanes_ran = vec![false; sessions.len()];
        if self.lanes_now() == 2 && !self.warming {
            let prefilling: Vec<Option<u64>> = sessions
                .iter()
                .map(|s| (!s.is_suspended() && !s.finished && s.is_prefill()).then_some(s.arrival))
                .collect();
            let run = prompt_lanes::run_order(&prefilling, prompt_mask.as_deref());
            if run.len() >= 2 {
                if let Some(fault) = self.step_lanes(sessions, &run, decoders_active, &mut results, &mut lanes_ran) {
                    return fault;
                }
            }
        }
        let mut decoding = Vec::new();
        for (index, session) in sessions.iter_mut().enumerate() {
            if lanes_ran[index] {
                // Ran in `step_lanes` (its result is set).
            } else if session.is_suspended() {
                results[index] = Some(Err(anyhow::anyhow!(
                    "suspended request must resume before execution"
                )));
            } else if session.finished {
                results[index] = Some(Ok(Step {
                    finished: true,
                    ..Step::default()
                }));
            } else if session.is_prefill() && share_wait[index] {
                // `WW_PREFIX_SHARE`: the leader computes the shared chunks.
                results[index] = Some(Ok(Step::default()));
            } else if session.is_prefill()
                && prompt_mask.as_ref().is_some_and(|mask| !mask[index])
            {
                // Waits for the earlier arrival's prompt: no work, no tokens.
                prompt_order::stats::deferred();
                results[index] = Some(Ok(Step::default()));
            } else if session.is_prefill() {
                if !self.warming {
                    prompt_order::stats::chunk(decoders_active);
                }
                results[index] = Some(self.prefill_step(session, false));
                if share_lead[index] && matches!(results[index], Some(Ok(_))) {
                    self.share_store(session);
                }
                if self.gpu_fault.is_some() {
                    let fault = self.gpu_fault.as_deref().unwrap_or_default();
                    let message = format!(
                        "CUDA runtime is unavailable after a cache snapshot/restore failure: {fault}"
                    );
                    return (0..sessions.len())
                        .map(|_| Err(anyhow::anyhow!(message.clone())))
                        .collect();
                }
            } else {
                let remaining = session.limit - session.emitted - 1;
                let width = step_k.min(remaining);
                let ready =
                    width > 0 && session.draft.as_ref().is_some_and(|d| d.ready(session.pos));
                let forced = std::mem::take(&mut session.warm_proposal);
                // Lookup sees the drafter's readiness, not the skip decision
                // (its proposals are the same with `WW_DRAFT_SKIP` on or off).
                let tokens = if forced.is_empty() {
                    session
                        .lookup
                        .propose(&session.ids, remaining, ready, single_client)
                } else {
                    forced.into_iter().take(remaining).collect()
                };
                // `WW_DRAFT_SKIP` (lever B): only a step that would run the
                // learned drafter is decided; a skip makes it target-only.
                let decision = if ready && tokens.is_empty() {
                    session.stats.levers.skip.decide(gate_levers::skip_config(), single_client)
                } else {
                    gate_levers::Decision::Draft
                };
                session.stats.levers.decided(decision, single_client);
                let learned = ready && decision != gate_levers::Decision::Skip;
                let source = if !tokens.is_empty() {
                    ProposalSource::Lookup
                } else if learned {
                    ProposalSource::Learned
                } else {
                    ProposalSource::Target
                };
                decoding.push((
                    index,
                    &mut **session,
                    Proposal {
                        source,
                        tokens,
                        learned_width: width,
                        solo_width,
                        tree: None,
                    },
                ));
            }
        }
        // `WW_SPEC_PROBE`: the decode part of the step (draft, verification,
        // commit), attributed to the solo session's round class below.
        let decode_started = std::time::Instant::now();
        let mut inputs = Vec::new();
        let mut slots = Vec::new();
        let concurrent_sessions = decoding.len();
        let two_homes = decoding.windows(2).any(|w| w[0].1.home != w[1].1.home);
        let base_rows = decoding
            .iter()
            .map(|(_, _, plan)| 1 + plan.tokens.len())
            .sum::<usize>();
        let adaptive_eligible = decoding.iter().all(|(_, _, plan)| plan.tokens.is_empty());
        let sampling_requests = decoding.len();
        let context_bucket = if decoding.is_empty() {
            0
        } else {
            decoding.iter().map(|(_, s, _)| s.pos).sum::<usize>() / decoding.len() / 8192
        };
        // `WW_SPEC_SAMPLING`: read once per step (flags change between steps).
        // `WW_SPEC_ACCEPT=typical` verifies greedy drafts: no sampled chains.
        let (spec_on, spec_draft_temp) =
            (spec_sampling::enabled() && !spec_accept::typical_on(), spec_sampling::draft_temp());
        for (slot, (_, s, plan)) in decoding.iter_mut().enumerate() {
            if plan.source == ProposalSource::Learned {
                slots.push(slot);
                let sampling = s.draft_sampling(spec_on, spec_draft_temp);
                inputs.push(DraftInput {
                    home: s.home,
                    tree_ready: s.cache.tree_ready(),
                    state: s.draft.as_mut().unwrap(),
                    pos: s.pos,
                    seed: s.ids[s.pos],
                    width: plan.learned_width,
                    sampling,
                });
            }
        }
        let draft_count = inputs.len();
        let draft_tokens = inputs.iter().map(|input| input.width).sum::<usize>();
        let adaptive_cost = (self.adaptive_budget && adaptive_eligible && draft_count > 1)
            .then(|| {
                self.adaptive_costs.curve(
                    context_bucket,
                    draft_count,
                    sampling_requests,
                    draft_tokens,
                    base_rows,
                    sampling_requests,
                )
            })
            .flatten();
        // `WW_DECODE_ARENA=1|2`: drafting and the target passes below take
        // their transients from the decode arena (prompt chunks above did
        // not). v2 sits out steps whose sessions span two homes.
        self.rt.set_decode_arena_two_homes(two_homes);
        self.rt.set_decode_arena_scope(concurrent_sessions > 0);
        let draft_started = std::time::Instant::now();
        // `WW_GATE_MIN_CHAIN`: no forced mark survives from an earlier step.
        gate_levers::take_forced();
        let drafter = self.rt.set_arena_class(crate::runtime::decode_arena_v2::Class::Drafter);
        let (drafts, grouped_draft) =
            self.learned_proposals(&mut inputs, concurrent_sessions, adaptive_cost);
        self.rt.set_arena_class(drafter);
        step_timing::add(step_timing::DRAFT, draft_started);
        if self.adaptive_budget
            && adaptive_eligible
            && draft_count > 1
            && grouped_draft
            && drafts.iter().all(Result::is_ok)
        {
            self.adaptive_costs.observe_draft(
                context_bucket,
                draft_count,
                draft_tokens,
                draft_started.elapsed().as_secs_f64() * 1e9,
            );
        }
        for (slot, proposed) in slots.into_iter().zip(drafts) {
            match proposed {
                Ok(tokens) => decoding[slot].2.tokens = tokens,
                Err(e) => results[decoding[slot].0] = Some(Err(e)),
            }
            // `WW_TREE_LOWCONF`: a solo learned round the confidence gate
            // emptied verifies the drafter's tree instead of the anchor alone.
            // The drafter's tree is taken every round, so none outlives its step.
            let (index, session, plan) = &mut decoding[slot];
            let tree = session.draft.as_mut().and_then(|d| d.tree.take());
            // (A skip is counted also when the gate gave the round the min chain.)
            if results[*index].is_none() && concurrent_sessions == 1 {
                let mut delta = spec_tree::Counts::default();
                match tree {
                    Some(spec_tree::Draft::Fire { layout, cost_ns })
                        if session.cache.tree_ready() && plan.tokens.is_empty() =>
                    {
                        delta.draft_ms = cost_ns as f64 / 1e6;
                        plan.tokens = layout.tokens();
                        plan.tree = Some(layout);
                    }
                    Some(spec_tree::Draft::Fire { .. }) => delta.skip(spec_tree::Skip::Other),
                    Some(spec_tree::Draft::Skip(why)) => delta.skip(why),
                    None => {}
                }
                if !delta.is_empty() {
                    session.stats.tree.merge(&delta);
                    spec_tree::record(&delta);
                }
            }
        }
        let mut work = Vec::new();
        let mut rows = 0;
        let trace_step = (round_trace::enabled() && concurrent_sessions > 0)
            .then(round_trace::next_step);
        for (index, session, proposal) in decoding {
            if results[index].is_some() {
                continue;
            }
            let trace = trace_step.map(|step| round_trace::StepInfo {
                step,
                sessions: concurrent_sessions,
                width: proposal.learned_width,
                solo: proposal.solo_width,
            });
            match Self::plan_decode(session, proposal) {
                Ok(mut plan) => {
                    plan.trace = trace;
                    if rows + plan.rows > 512 {
                        self.decode_group(&mut work, &mut results);
                        work.clear();
                        rows = 0;
                    }
                    rows += plan.rows;
                    work.push(DecodeWork {
                        index,
                        session,
                        plan,
                    });
                }
                Err(e) => results[index] = Some(Err(e)),
            }
        }
        if !work.is_empty() {
            self.decode_group(&mut work, &mut results);
        }
        if spec_probe::enabled() {
            let ns = decode_started.elapsed().as_nanos() as u64;
            for session in sessions.iter_mut() {
                // Multi-session steps are not counted (the pending class is dropped).
                if let Some(step) = session.probe_step.take().filter(|_| concurrent_sessions == 1) {
                    session.stats.probe.add(&step, ns);
                    spec_probe::record(&step, ns);
                }
            }
        }
        self.rt.set_decode_arena_scope(false);
        if concurrent_sessions > 0 {
            step_timing::step(concurrent_sessions, base_rows, draft_tokens);
        }
        // `WW_PREFIX_SHARE=1`: no leader's store copy crosses the step
        // boundary (a rotation may suspend the leader before the next step).
        if share_lead.iter().any(|&lead| lead) && !self.store_pending.is_empty() {
            self.finish_store_copies();
        }
        // Server-side first-token time: admission to the end of the step that
        // returns the token (the API streams it right after this returns).
        if let Some(was_prefill) = first_token_watch {
            let views: Vec<prompt_order::PinView> = sessions
                .iter()
                .zip(was_prefill)
                .zip(&results)
                .map(|((s, was_prefill), result)| prompt_order::PinView {
                    was_prefill,
                    is_prefill: s.is_prefill(),
                    live_prefill: !s.is_suspended() && !s.finished && s.is_prefill(),
                    ok: matches!(result, Some(Ok(_))),
                })
                .collect();
            let (ended, burst_over) = prompt_order::pin_events(&views);
            for index in ended {
                if prompt_order::stats::enabled() {
                    prompt_order::stats::first_token(sessions[index].started.elapsed());
                }
                if self.pending_pin {
                    self.pin_finished_prompt(&*sessions[index]);
                }
            }
            // The burst is over: plain LRU from here, pinned entries newest.
            if self.pending_pin && burst_over {
                self.prefix.release_pending();
            }
        }
        // `WW_PREFIX_EVICT`: the burst ends with the first step after which no
        // prompt is left prefilling.
        if !self.warming {
            let prefilling = sessions.iter().any(|s| !s.is_suspended() && !s.finished && s.is_prefill());
            self.prefix.burst_tick(prefilling);
        }
        results.into_iter().map(Option::unwrap).collect()
    }

    /// `WW_PREFIX_SHARE=1`, at the start of a step: plan leaders and
    /// followers among the live prefilling sessions (`prefix_share::plan`),
    /// restore the followers whose leader is through (or stalled), insert
    /// each leader's next share point into its store points, and pin the
    /// points followers wait for. Returns (wait, lead) per session: `wait`
    /// = an empty step for a follower, `lead` = store right after the chunk.
    fn share_pass(&mut self, sessions: &mut [&mut Session]) -> (Vec<bool>, Vec<bool>) {
        let n = sessions.len();
        let (mut wait, mut lead) = (vec![false; n], vec![false; n]);
        // The configuration in effect this step (a runtime override of the
        // window or the floor applies from the next step; the switch itself
        // changes only on an idle engine). Off: release any share pin left
        // from the last sharing step (a no-op when none is held).
        let Some(config) = prefix_share::effective(self.share, self.chunk).filter(|_| !self.warming) else {
            self.prefix.set_share_pins(&[]);
            return (wait, lead);
        };
        let chunk = self.chunk;
        let lens: Vec<usize> = sessions.iter().map(|s| s.prompt_len).collect();
        let clips: Vec<Vec<usize>> = sessions.iter().map(|s| s.clips.clone()).collect();
        // `WW_PREFIX_SHARE_EXTENT`, in effect this step: `chunk` ignores the
        // step-end keys taken at admission.
        let step_ends = prefix_share::extent_step();
        let mut follows: Vec<prefix_share::Follow> = sessions.iter().map(|s| s.share.follow).collect();
        let plan = {
            let views: Vec<Option<prefix_share::View<'_>>> = sessions
                .iter()
                .map(|s| {
                    (!s.is_suspended() && !s.finished && s.is_prefill() && !s.share.keys.is_empty()).then(|| {
                        prefix_share::View {
                            arrival: s.arrival,
                            pos: s.pos,
                            keys: &s.share.keys,
                            ends: if step_ends { &s.share.ends[..] } else { &[] },
                            masked: s.share.masked,
                        }
                    })
                })
                .collect();
            if views.iter().all(Option::is_none) && follows.iter().all(|f| f.idle()) {
                self.prefix.set_share_pins(&[]);
                return (wait, lead);
            }
            let prefix = &self.prefix;
            prefix_share::plan(
                &config,
                chunk,
                &views,
                &mut follows,
                std::time::Instant::now(),
                |key| prefix.published(key),
                |i, at| share_valid_at(lens[i], chunk, at, &clips[i], crate::moe::prompt_full_path),
            )
        };
        for (session, follow) in sessions.iter_mut().zip(follows) {
            session.share.follow = follow;
        }
        // `WW_PREFIX_EVICT=burst`: the points followers wait for or restore
        // now are never kept out of RAM (review M1).
        let mut awaited = Vec::new();
        for (index, outcome) in plan.outcomes.iter().enumerate() {
            if let prefix_share::Action::Restore(at) = outcome.action {
                awaited.extend(sessions[index].share.key_at(at, chunk));
            }
            awaited.extend(plan.publish[index].iter().filter_map(|&at| sessions[index].share.key_at(at, chunk)));
        }
        crate::prefix::evict::set_awaited(awaited);
        for (index, outcome) in plan.outcomes.iter().enumerate() {
            let mut saved = 0;
            match outcome.action {
                prefix_share::Action::Run => {}
                prefix_share::Action::Wait => wait[index] = true,
                prefix_share::Action::Restore(at) => {
                    let session = &mut *sessions[index];
                    let before = session.pos;
                    match self.share_restore(session, at) {
                        Ok(true) => {
                            saved = at - before;
                            session.share.restored += saved;
                            session.restore.share(saved);
                            eprintln!(
                                "prefix share restore tokens={at} prompt={} rows_saved={saved} waited_ms={}{}{}",
                                session.prompt_len,
                                outcome.waited.as_millis(),
                                if outcome.fallback { " fallback" } else { "" },
                                if prefix_share::step_end(at, chunk) { " extent=step" } else { "" }
                            );
                        }
                        Ok(false) => {}
                        // A DSpark restore failure marks the engine unavailable
                        // (`gpu_fault`); the step returns that error.
                        Err(error) => eprintln!("prefix share restore failed: {error:#}"),
                    }
                }
            }
            if outcome.fallback {
                eprintln!(
                    "prefix share fallback prompt={} pos={} waited_ms={}",
                    sessions[index].prompt_len,
                    sessions[index].pos,
                    outcome.waited.as_millis()
                );
            }
            prefix_share::record(outcome, saved, chunk);
        }
        for (index, extents) in plan.publish.iter().enumerate() {
            let session = &mut *sessions[index];
            if extents.is_empty() || session.finished || !session.is_prefill() {
                continue;
            }
            lead[index] = session.share_insert(extents);
        }
        self.prefix.set_share_pins(&plan.pins);
        // RAM-tier churn bound: a leader's stored share point is dropped once
        // a higher point of its prompt is stored and no follower is pinned
        // to it (`prefix_share::superseded`).
        for session in sessions.iter_mut() {
            for point in prefix_share::superseded(&session.points, session.next_point, &session.share.points) {
                let Some(key) = session.share.key_at(point, chunk) else { continue };
                if !plan.pins.contains(&key) && self.prefix.forget_share_point(&key) {
                    session.share.points.retain(|&p| p != point);
                }
            }
        }
        (wait, lead)
    }

    /// `WW_PREFIX_SHARE=1`: restore a resident prefilling session at the
    /// share point `at` (a chunk multiple above its position; the follower's
    /// computed rows below `at` are replaced by the leader's, which equal
    /// them). As at admission, the DSpark sidecar is read only at one of the
    /// prompt's own checkpoints; at a grid-only point the window starts
    /// fresh and the step ending at `last_compute` rewrites it. `Ok(false)`:
    /// the snapshot was gone (the session prefills on).
    fn share_restore(&mut self, session: &mut Session, at: usize) -> Result<bool> {
        self.rt.set_home(session.home);
        let len = session.prompt_len;
        let span = len.min(128);
        let Some((pos, mut cache, _)) =
            cached(self.prefix.restore_at(&session.ids[..len], &[at], span), "share restore").flatten()
        else {
            return Ok(false);
        };
        debug_assert_eq!(pos, at);
        if let Some(old) = session.draft.take() {
            old.release_device();
            let mut draft = DraftState::new();
            // A turn clip (`WW_PREFIX_SHARE_EXTENT=step`) reads the sidecar as
            // admission does: the tail after it observes fewer than 128 rows.
            if checkpoints(len, self.chunk).contains(&pos) || session.clips.contains(&pos) {
                if let Some((_, bytes)) = cached(self.prefix.read_draft(&session.ids[..len], pos, span), "DSpark restore").flatten() {
                    match DraftState::restore(&mut self.rt, pos, &bytes) {
                        Ok(state) => {
                            eprintln!("prefix DSpark tokens={pos}");
                            draft = state;
                        }
                        Err(error) => {
                            let outcome = self.draft_fault(&error);
                            session.draft = Some(draft);
                            return Err(error).context(format!(
                                "restoring cached DSpark state at {pos} tokens; {outcome}"
                            ));
                        }
                    }
                }
            }
            session.draft = Some(draft);
        }
        cache.begin_prefill_with_limit(len, len + session.limit);
        session.cache = cache;
        session.share_resumed(pos);
        Ok(true)
    }

    /// `WW_PREFIX_SHARE=1`, right after a leader's chunk: if the chunk ended
    /// at a store point, store it now (RAM-only for an inserted share point,
    /// as its own checkpoint otherwise) and move past it: exactly the store
    /// `prefill_prepare` would make before the next chunk, one step earlier,
    /// so the snapshot is published at the start of the next step. The copy
    /// overlaps the step's remaining chunks and decode.
    fn share_store(&mut self, session: &mut Session) {
        if !session.share_store_due() {
            return;
        }
        let ram_only = session.share.points.contains(&session.pos);
        if let Err(error) = self.store_prefill(session, ram_only) {
            eprintln!("prefix share store at {} failed: {error:#}", session.pos);
        }
        session.next_point += 1;
    }

    /// `WW_PREFIX_PENDING_PIN`: the session's prompt ended in this step; pin
    /// its last full-chunk checkpoint and its final checkpoint (stored or
    /// restored) in the RAM prefix tier (`pin_targets`).
    fn pin_finished_prompt(&mut self, session: &Session) {
        let prompt = &session.ids[..session.prompt_len];
        let targets = pin_targets(&session.points[..session.next_point], prompt.len(), self.chunk, self.turn.is_some());
        self.with_domain(session.own_derived, |m| {
            for (point, kind) in targets {
                cached(m.prefix.pin_pending(prompt, point, prompt.len().min(128), kind), "pin");
            }
        });
    }

    /// Lanes for this step: 2 only when lane B was created at boot (tests may
    /// force one lane).
    fn lanes_now(&self) -> usize {
        match self.force_lanes {
            Some(n) => n.min(self.prompt_lanes),
            None => self.prompt_lanes,
        }
    }

    /// `WW_PROMPT_LANES=2`: the step's prompt chunks (`run`, in issue order):
    /// prepare each (prefix stores as `prefill_step` does them), pair the
    /// pairable ones (`prompt_lanes::group`), run pairs as two lanes and the
    /// rest alone. Sets `results` and `ran` for every slot of `run`. Returns
    /// the step's results early on a GPU fault, as the main loop does.
    fn step_lanes(
        &mut self,
        sessions: &mut [&mut Session],
        run: &[usize],
        decoders_active: bool,
        results: &mut [Option<Result<Step>>],
        ran: &mut [bool],
    ) -> Option<Vec<Result<Step>>> {
        let fault = |model: &Self, n: usize| -> Option<Vec<Result<Step>>> {
            let fault = model.gpu_fault.as_deref()?;
            let message = format!("CUDA runtime is unavailable after a cache snapshot/restore failure: {fault}");
            Some((0..n).map(|_| Err(anyhow::anyhow!(message.clone()))).collect())
        };
        let mut plans: Vec<Option<ChunkPlan>> = vec![None; sessions.len()];
        let mut live = Vec::with_capacity(run.len());
        for &i in run {
            ran[i] = true;
            prompt_order::stats::chunk(decoders_active);
            match self.prefill_prepare(sessions[i], false) {
                Ok(plan) => {
                    plans[i] = Some(plan);
                    live.push(i);
                }
                Err(error) => results[i] = Some(Err(error)),
            }
            if let Some(out) = fault(self, sessions.len()) {
                return Some(out);
            }
        }
        let pairable: Vec<bool> = (0..sessions.len())
            .map(|i| plans[i].as_ref().is_some_and(|p| self.chunk_pairable(sessions[i], p)))
            .collect();
        for group in prompt_lanes::group(&live, |i| pairable[i]) {
            let singles: Vec<usize> = match group {
                prompt_lanes::Group::Single(i) => vec![i],
                prompt_lanes::Group::Pair(a, b) => {
                    let (plan_a, plan_b) = (plans[a].unwrap(), plans[b].unwrap());
                    let (sa, sb) = if a < b {
                        let (left, right) = sessions.split_at_mut(b);
                        (&mut *left[a], &mut *right[0])
                    } else {
                        let (left, right) = sessions.split_at_mut(a);
                        (&mut *right[0], &mut *left[b])
                    };
                    match self.prefill_pair(sa, &plan_a, sb, &plan_b) {
                        Some([ra, rb]) => {
                            results[a] = Some(ra);
                            results[b] = Some(rb);
                            Vec::new()
                        }
                        None => vec![a, b],
                    }
                }
            };
            for i in singles {
                prompt_lanes::stats::fallback_one();
                let plan = plans[i].unwrap();
                results[i] = Some(self.prefill_run(sessions[i], plan));
            }
            if let Some(out) = fault(self, sessions.len()) {
                return Some(out);
            }
        }
        None
    }

    /// An idle own-output or tool replay image: RAM-only, and under
    /// `WW_PREFIX_EVICT=chain` + `WW_PREFIX_PROTECT_LAST` it supersedes the
    /// conversation's older entries and takes over their protection (review C1).
    fn store_replay(&mut self, session: &Session) -> Result<()> {
        self.prefix.set_replay_store(true);
        let stored = self.store_prefill(session, true);
        self.prefix.set_replay_store(false);
        stored
    }

    fn store_prefill(&mut self, session: &Session, ram_only: bool) -> Result<()> {
        // `WW_PREFIX_OWN_OUTPUT_KV`: a derived session stores in its own domain.
        self.with_domain(session.own_derived, |m| m.store_prefill_in_domain(session, ram_only))
    }

    fn store_prefill_in_domain(&mut self, session: &Session, ram_only: bool) -> Result<()> {
        self.rt.set_home(session.home);
        let ends = if self.turn_ends { self.own_tokens.eos } else { None };
        if own_output::end_clip_store_at(&session.ids, &session.clips, session.pos, ends) {
            // `WW_IDLE_OWN_OUTPUT`: end clips are store points.
            own_output::end_clip_store();
        }
        // `WW_PREFIX_STORE_ASYNC=1`: copy-stream store, published when the
        // bytes landed; anything it cannot take runs the synchronous store.
        if crate::prompt_rebalance::store_async() && self.prompt_lanes < 2 && crate::runtime::lanes::current() < 0 {
            match self.store_prefill_async(session, ram_only) {
                Ok(true) => return Ok(()),
                Ok(false) => {}
                Err(error) => {
                    if self.gpu_fault.is_some() {
                        return Err(error);
                    }
                    crate::prompt_rebalance::STORE_SYNC_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("prefix store: asynchronous copy declined ({error:#}); storing synchronously");
                }
            }
        }
        let pos = session.pos;
        let prompt = &session.ids[..session.prompt_len];
        let span = prompt.len().min(128);
        if cached(
            self.prefix
                .store(prompt, pos, span, &session.cache, ram_only),
            "store",
        )
        .is_some()
        {
            if let Some(draft) = session.draft.as_ref().filter(|d| d.ready(pos)) {
                let data = match draft.snapshot(&mut self.rt, pos) {
                    Ok(data) => data,
                    Err(error) => {
                        let outcome = self.draft_fault(&error);
                        return Err(error).context(format!("snapshotting cached DSpark state; {outcome}"));
                    }
                };
                cached(
                    self.prefix.write_draft(prompt, pos, span, &data, ram_only),
                    "DSpark store",
                );
            }
        }
        Ok(())
    }

    /// `WW_PREFIX_STORE_ASYNC=1`: queue the store's copies (`Ok(true)`), or
    /// `Ok(false)` for the synchronous store (nothing to encode, or a part
    /// that can only be read synchronously). The DSpark sidecar is
    /// snapshotted now, as the synchronous store does, and written when the
    /// target lands.
    fn store_prefill_async(&mut self, session: &Session, ram_only: bool) -> Result<bool> {
        let pos = session.pos;
        let prompt = &session.ids[..session.prompt_len];
        let span = prompt.len().min(128);
        let Some(key) = self.prefix.needs_encode(prompt, pos, span, ram_only, false)? else {
            // Review N5: a store of the key is in flight or issued this step
            // (made durable above if this one is): it publishes the
            // snapshot, so the synchronous fallback would only wait for its
            // landing. Fall back only to add a sidecar it lacks.
            let key = self.prefix.key_at(prompt, pos, span)?;
            let ready_draft = session.draft.as_ref().is_some_and(|d| d.ready(pos));
            return Ok(self.prefix.store_pending(&key).is_some_and(|draft| draft || !ready_draft));
        };
        let Some(plan) = session.cache.snapshot_copy_plan(pos)? else {
            crate::prompt_rebalance::STORE_SYNC_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(false);
        };
        let draft = match session.draft.as_ref().filter(|d| d.ready(pos)) {
            Some(draft) => match draft.snapshot(&mut self.rt, pos) {
                Ok(data) => Some((self.prefix.draft_key_at(prompt, pos, span)?, pos, data)),
                Err(error) => {
                    let outcome = self.draft_fault(&error);
                    return Err(error).context(format!("snapshotting cached DSpark state; {outcome}"));
                }
            },
            None => None,
        };
        let has_draft = draft.is_some();
        let pending = crate::prefix_store::issue(&mut self.store_stager, plan, key, ram_only, draft)?;
        self.store_pending.push(pending);
        self.prefix.note_issued(key, ram_only, has_draft);
        Ok(true)
    }

    /// `WW_PREFIX_STORE_ASYNC=1`: wait (host) for the queued store copies
    /// and hand their images to the workers; the tier publishes them when
    /// ready (non-blocking here, blocking before any lookup). Called after
    /// the forward of the chunk that follows a store point, at the start of
    /// every step and after a store outside a prompt chunk, so no copy
    /// outlives the chunk it overlapped.
    pub(crate) fn finish_store_copies(&mut self) {
        for mut pending in std::mem::take(&mut self.store_pending) {
            let (key, ram_only, draft) = (pending.key, pending.ram_only, pending.draft.take());
            let image = crate::prefix_store::finish(&mut self.store_stager, pending);
            self.prefix.push_inflight(crate::prefix::Inflight { key, ram_only, image, draft });
        }
        self.prefix.clear_issued();
        self.prefix.land(false);
    }

    /// Review N2 (docs/notes/code-review-prefix-pass2-2026-12-13.md): the
    /// prefix tier has work without a request (stores to publish, parked or
    /// failed disk writes); the idle scheduler then calls
    /// `prefix_idle_tick` every `IDLE_TICK` instead of waiting for the next
    /// request.
    pub(crate) fn prefix_idle_work(&self) -> bool {
        !self.store_pending.is_empty() || self.prefix.idle_work()
    }
    pub(crate) fn prefix_idle_tick(&mut self) {
        if !self.store_pending.is_empty() {
            self.finish_store_copies();
        }
        self.prefix.idle_tick();
    }

    /// `prefill_step` up to its forward: the prefix store due at this chunk's
    /// start, then the chunk's shape and replay decisions. Shared with the
    /// two-lane path (`WW_PROMPT_LANES=2`), which prepares both chunks of a
    /// pair before issuing either.
    fn prefill_prepare(&mut self, session: &mut Session, interruptible: bool) -> Result<ChunkPlan> {
        self.prefill_prepare_with(session, interruptible, interruptible)
    }

    /// `prefill_prepare` with the store's tier choice apart from the step
    /// rule (`WW_IDLE_OWN_OUTPUT`: an idle replay on the foreground rule
    /// stores in RAM only).
    fn prefill_prepare_with(&mut self, session: &mut Session, interruptible: bool, ram_only: bool) -> Result<ChunkPlan> {
        self.rt.set_home(session.home);
        let pos = session.pos;
        if session.points.get(session.next_point) == Some(&pos) {
            self.rt.debug_sync("before prefix store")?;
            self.store_prefill(session, ram_only)?;
            self.rt.debug_sync_with(|| format!("prefix store at {pos}"))?;
            session.next_point += 1;
        }
        // The next step end: a store point or (`WW_PREFIX_TURN_STEPS`) a
        // turn clip, a horizon that is not stored.
        let stop = session.next_stop();
        let rule = self.step_rule(session, interruptible);
        let mut plan = plan_step(pos, session.prompt_len, stop, rule, session.cache.decoder_restore_pending());
        plan.clip = !session.clips.is_empty() && session.clips.contains(&(pos + plan.n));
        Ok(plan)
    }

    /// The step rule of `session`'s prompt steps (`plan_step`).
    fn step_rule(&self, session: &Session, interruptible: bool) -> StepRule {
        StepRule {
            chunk: self.chunk,
            replay: self.bounded_replay && self.chunk > 128,
            pipeline: batch::pipeline_prefill(),
            prune: self.prune_prefill_decoder,
            draft: session.draft.is_some(),
            interruptible,
        }
    }

    /// `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`: admit the replay `w` (its store
    /// points, full snapshots in the RAM tier) to the budget of replay
    /// snapshots not yet used by their next turn. False: over the watermark.
    fn own_budget_admit(&mut self, w: &Session, conv: Option<u64>) -> bool {
        let prefix = &self.prefix;
        self.own_budget.prune(|key| prefix.published(key));
        let span = w.prompt_len.min(128);
        let Some(keys) = cached(self.prefix.chunk_keys(&w.ids, &w.points, span), "own-output budget keys") else {
            return true;
        };
        let stores: Vec<(crate::prefix::Key, usize)> = keys
            .into_iter()
            .zip(&w.points)
            .map(|(key, &at)| (key, AttentionState::snapshot_bytes(at).unwrap_or(usize::MAX / 2)))
            .collect();
        self.own_budget.admit(conv, &stores, self.prefix.ram_limit(), own_output::ram_watermark())
    }

    /// The expert cache's view of the coming chunk and the release flags
    /// (`prefill_step` right before its forward).
    fn prefill_apply(&mut self, session: &Session, plan: &ChunkPlan) {
        self.rt.moe_cache.set_prompt_remaining(session.prompt_len - plan.pos);
        if plan.n >= 4096 {
            self.prompt_dirty = true;
        }
        self.prompt_buffers_dirty = true;
        self.rt
            .moe_cache
            .set_prompt_full_path(session.prompt_len - session.reused);
    }

    /// `prefill_step` after its forward: the DSpark observe rows, the position
    /// and, for a prompt's last chunk, the first token.
    fn prefill_finish(&mut self, session: &mut Session, plan: &ChunkPlan, target: Result<Target>) -> Result<Step> {
        let ChunkPlan { pos, n, last, replay, observe, skip_decoder, .. } = *plan;
        let target = target?;
        self.rt.debug_sync_with(|| format!(
            "prefill chunk pos {pos} rows {n} skip_decoder {skip_decoder}"
        ))?;
        if let Some(draft) = session.draft.as_mut().filter(|_| observe) {
            let features = target
                .features
                .as_ref()
                .context("missing DSpark prefill features")?;
            let retained = if replay { n.min(128) } else { n };
            draft.observe(&mut self.rt, features, pos + n - retained, retained)?;
            self.rt.debug_sync("prefill DSpark observe")?;
        }
        session.pos += n;
        if !last {
            return Ok(Step::default());
        }
        let token = session.scores(&mut self.rt, &target, 1)?.sample(0)?;
        eprintln!(
            "prefill tokens={} reused={} seconds={:.3}",
            session.prompt_len,
            session.reused,
            session.started.elapsed().as_secs_f64()
        );
        Ok(session.emit(Vec::new(), token))
    }

    fn prefill_step(&mut self, session: &mut Session, interruptible: bool) -> Result<Step> {
        let plan = self.prefill_prepare(session, interruptible)?;
        self.prefill_run(session, plan)
    }

    /// `prefill_step` with a separate store tier choice (`prefill_prepare_with`).
    fn prefill_step_with(&mut self, session: &mut Session, interruptible: bool, ram_only: bool) -> Result<Step> {
        let plan = self.prefill_prepare_with(session, interruptible, ram_only)?;
        self.prefill_run(session, plan)
    }

    /// `prefill_step` after `prefill_prepare`: one chunk alone.
    fn prefill_run(&mut self, session: &mut Session, plan: ChunkPlan) -> Result<Step> {
        self.prefill_apply(session, &plan);
        // `WW_TRANSIENT_FLOOR_MIB`: native growth of the previous chunk may
        // have left less than the floor free (no-op with the floor off).
        self.rt.moe_cache.keep_transient_floor()?;
        crate::runtime::phase::reset();
        crate::runtime::phase::mark_chunk_start();
        let chunk_timer = crate::runtime::phase::start();
        self.rt.target_prefill = true;
        let ChunkPlan { pos, n, last, observe, skip_decoder, .. } = plan;
        let prompt = &session.ids[..session.prompt_len];
        let target = self.forward_prefill(
            ForwardItem {
                home: session.home,
                cache: &mut session.cache,
                ids: prompt,
                pos,
                rows: n,
                logit_rows: usize::from(last),
                capture_features: observe,
                feed: None,
            },
            skip_decoder,
        );
        self.rt.target_prefill = false;
        session.cache.replay_fresh_window = false;
        if !self.store_pending.is_empty() {
            self.finish_store_copies();
        }
        // `prompt` / `reused` / `clip` (turn-clip step end) let a bracket
        // attribute each step to its request (`WW_PREFILL_TIMING=1`).
        crate::runtime::phase::report(
            chunk_timer,
            &format!(
                "pos={pos} rows={n} skip_decoder={skip_decoder} prompt={} reused={} clip={}{}",
                session.prompt_len,
                session.reused,
                u8::from(plan.clip),
                if self.own_step { " own_output=1" } else { "" }
            ),
        );
        crate::runtime::phase::mark_chunk_end();
        self.prefill_finish(session, &plan, target)
    }

    fn learned_proposals(
        &mut self,
        inputs: &mut [DraftInput<'_>],
        concurrent_sessions: usize,
        adaptive_cost: Option<draft::confidence::CostCurve>,
    ) -> (Vec<Result<Vec<u32>>>, bool) {
        if inputs.is_empty() {
            return (Vec::new(), false);
        }
        // Drafts of sessions on different homes run on different devices:
        // propose them one at a time under each session's home.
        if inputs.iter().any(|i| i.home != inputs[0].home) {
            let mut out = Vec::with_capacity(inputs.len());
            for r in inputs.iter_mut() {
                self.rt.set_home(r.home);
                out.push(match self.rt.layer(39) {
                    Ok(()) => r
                        .state
                        .propose(&mut self.rt, r.pos, r.seed, r.width, concurrent_sessions, r.sampling),
                    Err(e) => Err(anyhow::anyhow!("{e:#}")),
                });
            }
            return (out, false);
        }
        self.rt.set_home(inputs[0].home);
        if let Err(e) = self.rt.layer(39) {
            return (
                inputs
                    .iter()
                    .map(|_| Err(anyhow::anyhow!("{e:#}")))
                    .collect(),
                false,
            );
        }
        if self.batch_drafter && inputs.len() > 1 {
            match draft::propose_many(&mut self.rt, inputs, concurrent_sessions, adaptive_cost) {
                Ok(proposals) => return (proposals.into_iter().map(Ok).collect(), true),
                // No target or draft KV has been modified. Retry on the smaller
                // per-request workspace, isolating a malformed individual ring.
                Err(e) => eprintln!("grouped DSpark proposal failed: {e:#}; retrying separately"),
            }
        }
        (
            inputs
                .iter_mut()
                .map(|r| {
                    r.state
                        .propose(&mut self.rt, r.pos, r.seed, r.width, concurrent_sessions, r.sampling)
                })
                .collect(),
            false,
        )
    }

    fn plan_decode(session: &mut Session, proposal: Proposal) -> Result<DecodePlan> {
        if proposal.source == ProposalSource::Learned {
            ensure!(
                proposal.tokens.len() <= proposal.learned_width
                    && proposal.tokens.iter().all(|&t| t < 129280),
                "invalid DSpark proposal"
            );
        }
        let rows = proposal.tokens.len() + 1;
        match &proposal.tree {
            Some(tree) => {
                ensure!(
                    proposal.source == ProposalSource::Learned && tree.rows() == rows,
                    "invalid tree proposal"
                );
                session.cache.begin_verify_tree(session.pos, tree.clone())?;
            }
            None if rows > 1 => session.cache.begin_verify(session.pos, rows)?,
            None => {}
        }
        session.ids.extend_from_slice(&proposal.tokens);
        Ok(DecodePlan {
            source: proposal.source,
            rows,
            solo_width: proposal.solo_width,
            tree: proposal.tree,
            trace: None,
        })
    }

    fn decode_group(&mut self, work: &mut [DecodeWork<'_>], results: &mut [Option<Result<Step>>]) {
        let started = std::time::Instant::now();
        let target_requests = work.len();
        let target_rows = work.iter().map(|w| w.plan.rows).sum::<usize>();
        let cost_profile_eligible = work.iter().all(|w| w.plan.source != ProposalSource::Lookup);
        let context_bucket =
            work.iter().map(|w| w.session.pos).sum::<usize>() / work.len().max(1) / 8192;
        // `WW_SPEC_SAMPLING_DEVICE`: fed rounds hand their device ids to the
        // forward when it can take them; otherwise they resolve here, before
        // it (the read-back path's wait, one step later). A failed resolve is
        // reported after the forward (the placeholders stay in place).
        let on_device = self.feed_on_device(work);
        if !on_device {
            for w in work.iter_mut() {
                if Self::pending_feed(w.session).is_some() {
                    spec_feed::record(spec_sampling::Counts { device_feed_eager: 1, ..Default::default() });
                    let _ = Self::resolve_feed(w.session);
                }
            }
        }
        let mut items: Vec<_> = work
            .iter_mut()
            .map(|w| {
                let feed = if on_device { Self::pending_feed(w.session) } else { None };
                ForwardItem {
                    home: w.session.home,
                    cache: &mut w.session.cache,
                    ids: &w.session.ids,
                    pos: w.session.pos,
                    rows: w.plan.rows,
                    logit_rows: w.plan.rows,
                    capture_features: w.session.draft.is_some(),
                    feed,
                }
            })
            .collect();
        self.rt.verification = items.len() > 1 || items[0].rows > 1;
        let forward_started = std::time::Instant::now();
        // `WW_PDL` (src/pdl.rs): read once for this step's target forward;
        // the drafter, sampling tail and prompt chunks stay outside.
        let pdl = crate::pdl::arm();
        // `WW_DECODE_FUSE` (src/decode_fuse.rs): the same window, read once.
        let fuse = crate::decode_fuse::arm();
        let mut targets = self.forward_batch(&mut items);
        drop(fuse);
        drop(pdl);
        // The items' feed slots (`Arc`s of the draw buffers) end with them.
        drop(items);
        self.rt.verification = false;
        // `WW_HOP_FUSION`, early check (`hop::StepCheck`): a poller timeout
        // already counted fails the step through the error path. The step's
        // last pollers may still be spinning here (nothing was read back
        // yet); the late check after `finish_decode` below covers them.
        if let Err(e) = crate::hop::check_step(crate::hop::StepCheck::Early) {
            targets = Err(e);
        }
        if crate::moe::slot_table_verify() {
            if let Err(e) = self.rt.moe_cache.verify_slot_tables() {
                eprintln!("slot table verify failed: {e:#}");
            }
        }
        step_timing::add(step_timing::FORWARD, forward_started);
        let finish_started = std::time::Instant::now();
        let observed = matches!(&targets, Ok(targets) if targets.len() == work.len());
        match targets {
            Ok(mut targets) if targets.len() == work.len() => {
                if crate::runtime::split_argmax::mode().on() {
                    self.preselect_split(work, &mut targets);
                }
                for (one, target) in work.iter_mut().zip(targets) {
                    // `WW_SPEC_SAMPLING_DEVICE`: the drawn tokens replace the
                    // placeholders before anything reads the round.
                    results[one.index] = Some(target.and_then(|t| {
                        Self::resolve_feed(one.session)?;
                        self.finish_decode(one.session, &one.plan, t)
                    }));
                }
                // `WW_HOP_FUSION`, late check (`hop::StepCheck::Late`): the
                // results were read back, so every poller of the step has
                // ended and written its count. A timeout found now fails this
                // group's step; nothing has left the engine yet (the
                // scheduler streams after `step_batch` returns, and drops a
                // failed session without storing its prefix).
                fail_group_on_timeout(
                    work.iter().map(|w| w.index),
                    results,
                    crate::hop::check_step(crate::hop::StepCheck::Late),
                );
            }
            other => {
                let message = other.err().map_or_else(
                    || "wrong number of target outputs".to_string(),
                    |e| format!("{e:#}"),
                );
                for one in work {
                    let _ = Self::resolve_feed(one.session);
                    results[one.index] =
                        Some(Err(anyhow::anyhow!("target forward failed: {message}")));
                }
            }
        }
        step_timing::add(step_timing::FINISH, finish_started);
        crate::runtime::phase::decode_step_done();
        if self.adaptive_budget && observed && cost_profile_eligible {
            self.adaptive_costs.observe_verify(
                context_bucket,
                target_requests,
                target_rows,
                started.elapsed().as_secs_f64() * 1e9,
            );
        }
    }

    /// `WW_SPLIT_ARGMAX`: select every split session of the step in one
    /// batched call per head pass (`Runtime::select_split_batch`) before the
    /// per-session finish, instead of one selection round trip (event pair,
    /// candidate copy, merge, read-back) per session. Each selected session's
    /// target then carries its ids (`Logits::Selected`); its seed is drawn
    /// here, in session order, exactly once, as `Session::scores` would. A
    /// failed call fails only the sessions in it. Sessions not on the split
    /// path (full logits, `greedy`'s sampled gather) are left untouched.
    fn preselect_split(&mut self, work: &mut [DecodeWork<'_>], targets: &mut [Result<Target>]) {
        use crate::runtime::split_argmax;
        let mode = split_argmax::mode();
        let members: Vec<Option<(usize, usize)>> = work
            .iter()
            .zip(targets.iter())
            .map(|(one, target)| {
                let (halves, _, rows) = target.as_ref().ok()?.logits.as_ref()?.split_rows()?;
                // `WW_SPEC_SAMPLING` rounds verify on the full rows.
                let sampled = one.session.draft.as_ref().is_some_and(|d| d.spec_sampling.is_some());
                // So do `WW_SPEC_ACCEPT=typical` chain rounds (`spec_accept::route`).
                let typical = one.plan.rows > 1 && one.plan.tree.is_none() && spec_accept::typical_on();
                (rows == one.plan.rows
                    && !sampled
                    && !typical
                    && split_argmax::path(mode, one.session.temperature) == split_argmax::Path::Split)
                    .then(|| (std::rc::Rc::as_ptr(halves) as usize, rows))
            })
            .collect();
        for group in split_argmax::batch_groups(&members, crate::runtime::SPLIT_MAX_SESSIONS, 512) {
            // Every member shares one head pass, so one home.
            let home = work[group[0]].session.home;
            if group.iter().any(|&i| work[i].session.home != home) {
                continue;
            }
            self.rt.set_home(home);
            let seeds: Vec<u64> = group.iter().map(|&i| work[i].session.next_seed()).collect();
            let result = {
                let requests: Vec<_> = group
                    .iter()
                    .zip(&seeds)
                    .map(|(&i, &seed)| crate::runtime::SplitRequest {
                        logits: targets[i].as_ref().ok().and_then(|t| t.logits.as_ref()).expect("split member"),
                        rows: work[i].plan.rows,
                        temperature: work[i].session.temperature,
                        seed,
                    })
                    .collect();
                self.rt.select_split_batch(&requests)
            };
            match result {
                Ok(ids) => {
                    for (&i, ids) in group.iter().zip(ids) {
                        match ids {
                            Ok(ids) => {
                                if let Ok(t) = targets[i].as_mut() {
                                    t.logits = Some(crate::runtime::Logits::Selected(ids));
                                }
                            }
                            Err(e) => targets[i] = Err(e.context("split selection")),
                        }
                    }
                }
                Err(e) => {
                    let message = format!("{e:#}");
                    for &i in &group {
                        targets[i] = Err(anyhow::anyhow!("batched split selection failed: {message}"));
                    }
                }
            }
        }
    }

    fn finish_decode(
        &mut self,
        session: &mut Session,
        plan: &DecodePlan,
        target: Target,
    ) -> Result<Step> {
        self.rt.set_home(session.home);
        if crate::runtime::Runtime::home_trace() {
            eprintln!(
                "home-trace: finish_decode home {:?} device {} pos {} rows {}",
                session.home, self.rt.device, session.pos, plan.rows
            );
        }
        if let Some(tree) = &plan.tree {
            if spec_accept::typical_on() {
                session.stats.spec_accept.merge(&spec_accept::Counts::fallback());
                spec_accept::record(&spec_accept::Counts::fallback());
            }
            return self.finish_tree(session, plan, tree, target);
        }
        let pos = session.pos;
        // `WW_SPEC_SAMPLING`: the round's sampled chain (taken every round,
        // so none outlives the round it was drawn for).
        let sampled = session.draft.as_mut().and_then(|d| d.spec_sampling.take());
        let sampled = sampled.filter(|_| plan.source == ProposalSource::Learned);
        let probe = spec_probe::enabled();
        let candidates = if probe {
            session.draft.as_mut().and_then(|d| d.spec_probe.take())
        } else {
            None
        };
        let proposed = session.ids[pos + 1..].to_vec();
        // `WW_SPEC_ACCEPT`: the chain route and its lenient flags, counted
        // after the thinking-boundary cut below.
        let mut accept_round = None;
        let (accepted, next, probe_step) = match sampled {
            Some(draft) => {
                let (accepted, next, counts) = self.verify_sampled(session, &target, plan, &proposed, draft)?;
                session.stats.spec_sampling.merge(&counts);
                spec_sampling::record(&counts);
                if spec_accept::typical_on() {
                    session.stats.spec_accept.merge(&spec_accept::Counts::fallback());
                    spec_accept::record(&spec_accept::Counts::fallback());
                }
                let step = probe.then(|| spec_probe::classify(true, proposed.len(), accepted, next, candidates.as_ref()));
                (accepted, next, step)
            }
            None => {
                // `WW_SPEC_ACCEPT`: exact mode is `Route::Exact`, today's path.
                let selected = matches!(target.logits, Some(crate::runtime::Logits::Selected(_)));
                let route = spec_accept::route(spec_accept::mode(), proposed.len(), selected);
                let rows = plan.rows;
                let (accepted, next, step, lenient) = verify_chain(
                    route,
                    &proposed,
                    plan.source == ProposalSource::Learned,
                    candidates.as_ref(),
                    probe,
                    &mut (&mut self.rt, &mut *session),
                    |(rt, s)| s.scores(rt, &target, rows),
                    |(rt, s), eps, delta| {
                        let logits = target.logits.as_ref().context("missing target scores")?;
                        let seed = s.next_seed();
                        rt.spec_typical(logits, rows, &proposed, s.temperature, seed, eps, delta)
                    },
                )?;
                accept_round = Some((route, lenient));
                (accepted, next, step)
            }
        };
        let proposed = &proposed[..];
        // `thinking_temperature`: no visible token at the thinking value.
        let (accepted, next, cut) = cut_at_boundary(proposed, accepted, next, session.boundary);
        session.stats.thinking.cuts += usize::from(cut);
        if let Some((route, lenient)) = accept_round {
            let counts = spec_accept::counts(route, proposed.len(), accepted, cut, &lenient);
            session.stats.spec_accept.merge(&counts);
            spec_accept::record(&counts);
        }
        session.probe_step = probe_step;
        if plan.source == ProposalSource::Learned {
            if let Some(runner) = session.draft.as_mut().and_then(|d| d.runner_up.take()) {
                tree_probe(accepted, proposed.len(), next, runner);
            }
        }
        let committed = accepted + 1;
        if plan.rows > 1 {
            session.cache.finish_verify(committed)?;
        }
        // Levers A and B: the forced-chain mark of a solo learned round, and
        // the round's outcome for the skip state.
        let forced = if plan.source == ProposalSource::Learned { gate_levers::take_forced() } else { 0 };
        let decision = session.stats.levers.decision;
        let outcome = match plan.source {
            ProposalSource::Learned => gate_levers::Outcome::Learned { accepted, solo: session.stats.levers.solo },
            ProposalSource::Lookup => gate_levers::Outcome::Lookup { accepted },
            ProposalSource::Target => gate_levers::Outcome::Target,
        };
        session.stats.levers.verified(outcome, forced, proposed.len());
        session.stats.record(plan.source, proposed.len(), accepted);
        if plan.solo_width {
            session.stats.record_solo(plan.source, proposed.len(), accepted);
        }
        let confidence = match session.draft.as_mut() {
            Some(draft) if plan.source == ProposalSource::Learned => draft.take_confidence(),
            _ => None,
        };
        if let Some(info) = &plan.trace {
            let mut committed = proposed[..accepted].to_vec();
            committed.push(next);
            let source = match plan.source {
                ProposalSource::Learned => "learned",
                ProposalSource::Lookup => "lookup",
                ProposalSource::Target => "target",
            };
            let round = round_trace::Round {
                session: session.trace_id,
                round: session.trace_rounds,
                source,
                pos,
                prompt: session.prompt_len,
                committed: &committed,
            };
            let mut text = round_trace::line(
                proposed.len(),
                accepted,
                confidence.as_deref(),
                info,
                &round,
                draft::confidence::policy::trace_name(),
            );
            text.push_str(&gate_levers::trace_suffix(forced, decision));
            if let Some(rank) = session.probe_step.as_ref().and_then(gate_levers::probe_rank) {
                text.push_str(&format!(" probe_rank={rank}"));
            }
            eprintln!("{text}");
            session.trace_rounds += 1;
        }
        if let Some(draft) = session.draft.as_mut() {
            let features = target
                .features
                .as_ref()
                .context("missing DSpark verification features")?;
            self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Drafter, |rt| {
                draft.observe(rt, features, pos, committed)
            })?;
        }
        let tokens = proposed[..accepted].to_vec();
        session.pos += committed;
        session.ids.truncate(session.pos);
        Ok(session.emit(tokens, next))
    }

    /// `WW_SPEC_SAMPLING_DEVICE`: whether this step's forward takes device-fed
    /// draft ids (`forward_layers` on one home with the FP32 device embedding
    /// gather, outside a decode-graph recording). Elsewhere (two homes, the
    /// pipelined lanes, the host embedding) fed rounds resolve first.
    fn feed_on_device(&self, work: &[DecodeWork<'_>]) -> bool {
        let Some(first) = work.first() else { return false };
        work.iter().all(|w| w.session.home == first.session.home)
            && !(batch::decode_pipeline() && work.len() >= 2)
            && residual::gpu_embed()
            && !residual::h_bf16(&self.rt)
            && !crate::decode_graph::capturing()
    }

    /// The session's unresolved device-fed chain, if any.
    fn pending_feed(session: &Session) -> Option<spec_feed::Slot> {
        let draft = session.draft.as_ref()?.spec_sampling.as_ref()?;
        draft.pending.then(|| draft.feed.clone()).flatten()
    }

    /// `WW_SPEC_SAMPLING_DEVICE`: replace a fed round's placeholders (the
    /// session's history rows pos + 1 ..= pos + L and the stored chain) by
    /// the drawn tokens, waiting for their read-back if it has not been
    /// waited for yet; count the adaptive draft's positions as the read-back
    /// path does at the draw. A no-op for other rounds and once resolved. A
    /// history that no longer ends in the chain's rows (never by
    /// construction) drops the stored chain: the round then verifies with
    /// the plain rule, as any round without one.
    fn resolve_feed(session: &mut Session) -> Result<()> {
        let pos = session.pos;
        let Some(draft) = session.draft.as_mut().and_then(|d| d.spec_sampling.as_mut()) else {
            return Ok(());
        };
        if !draft.pending {
            return Ok(());
        }
        let slot = draft.feed.clone().context("a device-fed chain without its device ids")?;
        if session.ids.len() != pos + 1 + slot.rows {
            if let Some(d) = session.draft.as_mut() {
                d.spec_sampling = None;
            }
            return Ok(());
        }
        let tokens = spec_feed::patch(&mut session.ids, pos, &slot)?;
        if draft.adaptive {
            let argmax = slot.pending.argmax(slot.index, slot.rows)?;
            spec_sampling::record_adaptive(argmax as u64, (slot.rows - argmax) as u64);
        }
        draft.tokens = tokens;
        draft.pending = false;
        Ok(())
    }

    /// `WW_SPEC_SAMPLING`: verify a learned round whose chain was drawn from
    /// the drafter (`spec_sampling`): the exact rule on the device
    /// (`Runtime::spec_verify`) when the stored rows match the proposal and
    /// the logits are rows, else the plain rule (the target's own draws),
    /// which is exact for any draft. One seed draw per round either way.
    fn verify_sampled(
        &mut self,
        session: &mut Session,
        target: &Target,
        plan: &DecodePlan,
        proposed: &[u32],
        mut draft: spec_sampling::Draft,
    ) -> Result<(usize, u32, spec_sampling::Counts)> {
        let logits = target.logits.as_ref().context("missing target scores")?;
        let selected = matches!(logits, crate::runtime::Logits::Selected(_));
        let mode = spec_sampling::mode(&draft.tokens, proposed, selected, draft.q.device() == self.rt.device);
        ensure!(!draft.pending, "a device-fed chain reached its verification unresolved");
        let (accepted, next, residual) = match mode {
            spec_sampling::Mode::Exact => {
                let seed = session.next_seed();
                let rows = self.rt.spec_verify(
                    logits,
                    plan.rows,
                    &draft.q,
                    draft.q_norm.take(),
                    proposed,
                    draft.feed.as_ref(),
                    session.temperature,
                    draft.q_temperature,
                    seed,
                )?;
                spec_sampling::scan(proposed, &rows)?
            }
            spec_sampling::Mode::Plain => {
                let scores = session.scores(&mut self.rt, target, plan.rows)?;
                let (accepted, next) = verify_proposals(proposed, |row| scores.sample(row))?;
                (accepted, next, false)
            }
        };
        Ok((accepted, next, spec_sampling::Counts::round(mode, proposed.len(), accepted, residual)))
    }

    /// `finish_decode` for a `WW_TREE_LOWCONF` round: the acceptance walk
    /// (`spec_tree::walk`: the target's root token, then the branch it
    /// names, checked as a chain), the commit (`finish_verify_tree`: the
    /// branch's rows move to the committed positions, every other tentative
    /// row is discarded), the drafter's observation of the committed rows
    /// only, and the tokens. Counted as a learned round with no proposal (as
    /// the gated round it replaces) plus the `spec_tree` counters.
    fn finish_tree(
        &mut self,
        session: &mut Session,
        plan: &DecodePlan,
        tree: &spec_tree::Layout,
        target: Target,
    ) -> Result<Step> {
        let pos = session.pos;
        ensure!(session.ids.len() == pos + plan.rows, "tree rows missing from the history");
        if let Some(draft) = session.draft.as_mut() {
            draft.spec_sampling = None;
        }
        let scores = session.scores(&mut self.rt, &target, plan.rows)?;
        let walk = spec_tree::walk(tree, |row| scores.sample(row))?;
        if spec_probe::enabled() {
            // Classified against the root token: the one a gated step commits.
            let candidates = session.draft.as_mut().and_then(|d| d.spec_probe.take());
            session.probe_step = Some(spec_probe::classify(true, 0, 0, walk.root, candidates.as_ref()));
        }
        if let Some(draft) = session.draft.as_mut() {
            draft.runner_up = None;
        }
        let committed = walk.accepted + 1;
        session.cache.finish_verify_tree(&mut self.rt, committed, walk.branch)?;
        // Levers A and B, as `finish_decode`: a tree round is a learned round
        // (never forced: the gate yielded it), and its accepted nodes count
        // for the skip state (an accepted node ends a skip like any draft).
        let forced = gate_levers::take_forced();
        let decision = session.stats.levers.decision;
        let solo = session.stats.levers.solo;
        session.stats.levers.verified(spec_tree::lever_outcome(&walk, solo), forced, 0);
        session.stats.record(ProposalSource::Learned, 0, 0);
        if plan.solo_width {
            session.stats.record_solo(ProposalSource::Learned, 0, 0);
        }
        let mut delta = spec_tree::Counts::default();
        delta.add(&walk, tree);
        session.stats.tree.merge(&delta);
        spec_tree::record(&delta);
        let tokens: Vec<u32> = walk.branch.map_or(Vec::new(), |k| tree.branch(k)[..walk.accepted].to_vec());
        let confidence = session.draft.as_mut().and_then(DraftState::take_confidence);
        if let Some(info) = &plan.trace {
            let mut committed_tokens = tokens.clone();
            committed_tokens.push(walk.next);
            let round = round_trace::Round {
                session: session.trace_id,
                round: session.trace_rounds,
                source: "learned",
                pos,
                prompt: session.prompt_len,
                committed: &committed_tokens,
            };
            let mut text = round_trace::line(0, 0, confidence.as_deref(), info, &round, draft::confidence::policy::trace_name());
            text.push_str(&gate_levers::trace_suffix(forced, decision));
            if let Some(rank) = session.probe_step.as_ref().and_then(gate_levers::probe_rank) {
                text.push_str(&format!(" probe_rank={rank}"));
            }
            text.push_str(&tree_trace_suffix(tree, &walk));
            eprintln!("{text}");
            session.trace_rounds += 1;
        }
        if let Some(draft) = session.draft.as_mut() {
            let features = target
                .features
                .as_ref()
                .context("missing DSpark verification features")?;
            let rows = walk.committed_rows(tree);
            self.rt.with_arena_class(crate::runtime::decode_arena_v2::Class::Drafter, |rt| {
                // The committed rows, in position order (the anchor and the
                // chosen branch's accepted nodes; contiguous for branch 0).
                if rows.iter().enumerate().all(|(i, &r)| r == i) {
                    return draft.observe(rt, features, pos, committed);
                }
                let cols = features.len() / plan.rows;
                let mut compact = rt.buffer(rows.len() * cols)?;
                let anchor = rt.slice(features, 0, cols)?;
                rt.copy_into(&mut compact, 0, &anchor)?;
                let nodes = rt.slice(features, rows[1] * cols, (rows.len() - 1) * cols)?;
                rt.copy_into(&mut compact, cols, &nodes)?;
                draft.observe(rt, &compact, pos, committed)
            })?;
        }
        session.ids.truncate(pos + 1);
        session.ids.extend_from_slice(&tokens);
        session.pos += committed;
        session.ids.truncate(session.pos);
        Ok(session.emit(tokens, walk.next))
    }
}

/// `decode_group`'s late hop-fusion check (review R1): a failed `check`
/// turns every finished result of the group (`indices`) into the step error,
/// so a step with a timed-out poller returns no tokens. Results that already
/// failed keep their own error.
fn fail_group_on_timeout<T>(
    indices: impl IntoIterator<Item = usize>,
    results: &mut [Option<Result<T>>],
    check: Result<()>,
) {
    let Err(e) = check else { return };
    let message = format!("{e:#}");
    for index in indices {
        if matches!(results[index], Some(Ok(_))) {
            results[index] = Some(Err(anyhow::anyhow!("target forward failed: {message}")));
        }
    }
}

#[cfg(test)]
mod tests {
    /// Review R1 (docs/notes/code-review-runtime-2026-12-13.md): a CPU model
    /// of `decode_group`'s step sequence over the hop status page. Per step:
    /// the forward is enqueued, the pollers that ended before its last host
    /// wait have written their counts, the early check runs, the read-back
    /// (`finish_decode`) lets the step's last pollers end, the late check
    /// runs. A timeout injected into a last poller of step 2 must fail step 2
    /// with no tokens and leave steps 1 and 3 healthy; the early check alone
    /// (the code before the fix) failed step 3 instead.
    #[test]
    fn hop_timeout_in_a_last_poller_fails_its_own_step() {
        use crate::hop::{judge, StepCheck};
        use std::sync::atomic::AtomicU64;
        // (timeouts before the last host wait, timeouts of the step's last pollers)
        let steps = [(0u64, 0u64), (0, 1), (0, 0)];
        let run = |late_check: bool| -> Vec<Result<Vec<u32>, String>> {
            let seen = AtomicU64::new(0);
            let mut page = [0u64; 5];
            let mut out = Vec::new();
            for (step, &(early, late)) in steps.iter().enumerate() {
                page[0] += early;
                let mut results: Vec<Option<anyhow::Result<Vec<u32>>>> = vec![None, None];
                match judge(&seen, &page, StepCheck::Early) {
                    Err(e) => results.iter_mut().for_each(|r| *r = Some(Err(anyhow::anyhow!("{e:#}")))),
                    Ok(()) => {
                        // The read-back: the step's last pollers end and count.
                        page[0] += late;
                        for (session, r) in results.iter_mut().enumerate() {
                            *r = Some(Ok(vec![step as u32 * 10 + session as u32]));
                        }
                        if late_check {
                            super::fail_group_on_timeout(0..2, &mut results, judge(&seen, &page, StepCheck::Late));
                        }
                    }
                }
                // The scheduler streams only what the step returned.
                for r in results {
                    out.push(r.unwrap().map_err(|e| format!("{e:#}")));
                }
            }
            out
        };
        let fixed = run(true);
        assert!(fixed[..2].iter().all(Result::is_ok), "step 1 healthy: {fixed:?}");
        for r in &fixed[2..4] {
            let e = r.as_ref().expect_err("step 2 (the timed-out one) fails");
            assert!(e.contains("poller timeout") && e.contains("found after the read-back"), "{e}");
        }
        assert!(fixed[4..].iter().all(Result::is_ok), "step 3 healthy: {fixed:?}");
        // The early check alone: step 2 streams its tokens, healthy step 3 fails.
        let early_only = run(false);
        assert!(early_only[..4].iter().all(Result::is_ok) && early_only[4..].iter().all(Result::is_err));
        // A result that already failed keeps its own error.
        let mut results = vec![Some(Ok(1u32)), Some(Err(anyhow::anyhow!("own error"))), None];
        super::fail_group_on_timeout([0, 1], &mut results, Err(anyhow::anyhow!("poller timeout")));
        assert_eq!(format!("{:#}", results[0].as_ref().unwrap().as_ref().unwrap_err()), "target forward failed: poller timeout");
        assert_eq!(format!("{:#}", results[1].as_ref().unwrap().as_ref().unwrap_err()), "own error");
        assert!(results[2].is_none());
    }

    #[test]
    fn prefix_wait_requires_a_pending_publishable_target_and_draft_boundary() {
        let ids = vec![5; 32769];
        let points = [8192, 16384, 32768];
        let candidate = super::PendingPrefix { tokens: &ids, points: &points, needs_draft: true };
        let donor = super::PendingPrefix { tokens: &ids, points: &points[1..], needs_draft: true };
        assert_eq!(candidate.publishable_boundary(&donor, None, |_| true), None);
        assert_eq!(candidate.publishable_boundary(&donor, Some(16385), |at| at <= 16384), None);
        assert_eq!(candidate.publishable_boundary(&donor, Some(16384), |at| at <= 16384), Some(16384));
        assert_eq!(candidate.publishable_boundary(&donor, Some(16512), |_| true), Some(32768));
        let target_only = super::PendingPrefix { needs_draft: false, ..candidate };
        assert_eq!(target_only.publishable_boundary(&donor, None, |at| at <= 8192), None);
        assert_eq!(target_only.publishable_boundary(&donor, None, |_| true), Some(32768));
    }
    use super::*;

    #[test]
    fn replay_preserves_encoder_chunks_and_short_final_dependencies() {
        for tail in 1..=128 {
            assert!(!skip_replay_chunk(0, 8192, 8192 + tail));
        }
        assert!(skip_replay_chunk(0, 8192, 8192 + 129));
        assert!(!skip_replay_chunk(8192, 8, 8200));
        assert!(!skip_replay_chunk(0, 128, 10000));
    }

    #[test]
    fn decoder_history_rounds_every_local_dependency_to_a_clean_chunk() {
        for chunk in [1, 48, 64, 127, 129, 512] {
            let end = 4096;
            let history =
                19 * 127_usize.next_multiple_of(chunk) + 128_usize.next_multiple_of(chunk);
            assert!(!crate::attention::can_defer_decoder(
                end,
                end + history - 1,
                chunk
            ));
            assert!(crate::attention::can_defer_decoder(
                end,
                end + history,
                chunk
            ));
            assert!(crate::attention::can_defer_decoder(
                end,
                end + history + 1,
                chunk
            ));
        }
    }

    #[test]
    #[ignore = "requires both inference GPUs, bounded replay and a private RAM prefix tier"]
    fn replay_prefix_matches_independent_physical_chunks() -> Result<()> {
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids: Vec<u32> = (0..2311).map(|i| 1000 + (i * 37 % 7800) as u32).collect();
        let mut model = Model::open(&pack, &tok, [0, 1], 4096, 512)?;
        assert!(model.bounded_replay && model.prefix.enabled());
        let mut idle = model.start_request(ids[..1701].to_vec(), 4, 0.)?;
        let mut cold = model.start_request(ids.clone(), 4, 0.)?;
        let mut short = model.start_request(ids[..1701].to_vec(), 4, 0.)?;
        assert_eq!((idle.pos, cold.pos, short.pos), (0, 0, 0));
        // 1536 is a final, non-geometric reusable checkpoint for the short
        // request. Process it independently through the idle entry point.
        idle.points = vec![1536];
        while idle.pos < 1536 {
            model.prefill_step(&mut idle, true)?;
        }
        while short.pos < 1536 {
            model.prefill_step(&mut short, false)?;
        }
        assert_eq!(
            idle.cache.encode_snapshot(1536)?,
            short.cache.encode_snapshot(1536)?
        );
        assert_eq!(
            idle.draft.as_ref().unwrap().snapshot(&mut model.rt, 1536)?,
            short
                .draft
                .as_ref()
                .unwrap()
                .snapshot(&mut model.rt, 1536)?
        );
        model.store_prefill(&idle, true)?;
        let mut branch = model.start_request(ids, 4, 0.)?;
        assert_eq!(branch.pos, 1536);
        let mut samples = Vec::new();
        for session in [&mut cold, &mut branch] {
            let mut out = Vec::new();
            while !session.finished {
                out.extend(model.step_batch(&mut [session]).pop().unwrap()?.tokens);
            }
            samples.push((out, session.cache.encode_snapshot(session.pos)?));
        }
        assert_eq!(samples[0].0, samples[1].0);
        ensure!(
            samples[0].1 == samples[1].1,
            "restored continuation diverged"
        );
        Ok(())
    }

    /// The first forward after `Model::open` must compute what every later one does (session pack-1214-inv,
    /// benchmarks/reports/session-pack-1214-inv-20261215.md). The hyper-connection side-stream tail
    /// (`WW_HC_SIDE_STREAM=1` decode, `WW_PROMPT_PEER_WORK=1` prompt chunks, both at `WW_FUSE_RESIDUAL=1`
    /// boundaries) uploaded its projection weight on first use inside the side-stream region: a kernel on that
    /// non-blocking stream could read the weight before the upload landed, so the first request's KV and tokens
    /// varied from process to process. The same 3-token request twice: tokens and KV snapshot equal. Run with
    /// production.env's WW_* (as the PDL identity test, tools/test_gpu.sh header) or at least
    /// `WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 WW_H_BF16=1`; repeat a few times (a race).
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and WW_FUSE_RESIDUAL=1 WW_HC_SIDE_STREAM=1 (production.env)"]
    fn cuda_first_forward_matches_the_warm_forward() -> Result<()> {
        ensure!(
            residual::fuse_residual() && residual::hc_side_stream()?,
            "set WW_FUSE_RESIDUAL=1 and WW_HC_SIDE_STREAM=1 (production.env)"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut model = Model::open(&pack, &tok, [0, 1], 128, 16)?;
        let run = |model: &mut Model| -> Result<(Vec<u32>, Vec<u8>)> {
            let mut session = model.start_request(vec![123, 221, 222], 2, 0.)?;
            let mut out = Vec::new();
            while !session.finished {
                out.extend(model.step_batch(&mut [&mut session]).pop().unwrap()?.tokens);
            }
            Ok((out, session.cache.encode_snapshot(session.pos)?))
        };
        let first = run(&mut model)?;
        let warm = run(&mut model)?;
        eprintln!("first forward {:?}, warm {:?}, KV equal: {}", first.0, warm.0, first.1 == warm.1);
        assert_eq!(first.0, warm.0);
        ensure!(first.1 == warm.1, "the first forward's KV differs from the warm one");
        Ok(())
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK, a drafter (WW_DRAFTER=released), independent prefix tiers and both inference GPUs"]
    fn deferred_decoder_rebuilds_every_target_and_draft_checkpoint() -> Result<()> {
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let text: String = (0..1400)
            .map(|i| {
                format!(
                    "def checksum_{i}(x):\n    return (x * {} + {}) % 65519\n",
                    2 * i + 1,
                    i * 31
                )
            })
            .collect();
        let prompt = tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ids = &prompt.get_ids()[..9607];
        let extended = [ids, &prompt.get_ids()[9607..9615]].concat();
        for chunk in [64, 127] {
            let mut model = Model::open(&pack, &tok, [0, 1], 16384, chunk)?;
            assert!(model.prefix.enabled() && model.spec_k > 0);
            let mut control = model.start_request(ids.to_vec(), 12, 0.)?;
            let mut trial = model.start_request(ids.to_vec(), 12, 0.)?;
            let mut uncached = model.start_request(extended.clone(), 12, 0.)?;
            assert_eq!((control.pos, trial.pos, uncached.pos), (0, 0, 0));
            let ram = SwapStore::new(512 << 20, 0, None)?;
            let mut control_prefix = PrefixCache::new(&pack, chunk, 16384)?;
            let mut rotated = false;
            let mut compared = 0;
            while !control.finished {
                model.prune_prefill_decoder = false;
                std::mem::swap(&mut model.prefix, &mut control_prefix);
                let a = model.step_batch(&mut [&mut control]).pop().unwrap()?;
                std::mem::swap(&mut model.prefix, &mut control_prefix);
                model.prune_prefill_decoder = true;
                let b = model.step_batch(&mut [&mut trial]).pop().unwrap()?;
                assert_eq!((a.tokens, a.eos, a.finished), (b.tokens, b.eos, b.finished));
                assert_eq!(control.pos, trial.pos);
                let pos = trial.pos;
                if trial.is_prefill() && trial.cache.has_deferred_decoder_window() && !rotated {
                    model.suspend(&mut trial, &ram)?;
                    model.resume(&mut trial)?;
                    rotated = true;
                }
                if trial.points.contains(&pos) {
                    let expected = control.cache.encode_snapshot(pos)?;
                    let actual = trial.cache.encode_snapshot(pos)?;
                    ensure!(
                        actual == expected,
                        "target checkpoint mismatch at {pos}, chunk {chunk}"
                    );
                    let expected = control
                        .draft
                        .as_ref()
                        .unwrap()
                        .snapshot(&mut model.rt, pos)?;
                    let actual = trial.draft.as_ref().unwrap().snapshot(&mut model.rt, pos)?;
                    ensure!(
                        actual == expected,
                        "draft checkpoint mismatch at {pos}, chunk {chunk}"
                    );
                    compared += 1;
                }
            }
            assert!(rotated && compared == trial.points.len());
            let mut cached = model.start_request(extended.clone(), 12, 0.)?;
            // The deepest store point of `ids` (`checkpoints()`): its last 64-token block (9,600) since the store
            // points were decoupled from the prefill chunks (2026-11-27, a day after this test); with chunk 127
            // that is past the last full chunk (9,525), so the restore resumes mid-chunk.
            assert_eq!(Some(cached.pos), checkpoints(ids.len(), chunk).last().copied());
            let mut outputs = Vec::new();
            for (session, prune) in [(&mut uncached, false), (&mut cached, true)] {
                model.prune_prefill_decoder = prune;
                let mut out = Vec::new();
                while !session.finished {
                    out.extend(model.step_batch(&mut [session]).pop().unwrap()?.tokens);
                }
                outputs.push(out);
            }
            assert_eq!(outputs[0], outputs[1]);
        }
        Ok(())
    }

    #[test]
    fn idle_checkpoints_are_aligned_bounded_and_include_the_last_reusable_token_block() {
        for (start, last) in [(0, 524224), (2752, 6848), (0, 512), (64, 128), (128, 128)] {
            let points = idle_checkpoints(start, last);
            assert!(points.len() <= 8);
            assert!(points
                .iter()
                .all(|&p| p > start && p <= last && p % PREFIX_BLOCK_TOKENS == 0));
            assert!(points.windows(2).all(|p| p[0] < p[1]));
            assert_eq!(points.last().copied(), (start < last).then_some(last));
        }
    }

    /// Cold prefill's step ends for `prompt` with pipeline prefill off: the
    /// positions `prefill_prepare` reaches with `prefill_rows`, clipped at the
    /// prompt's own `checkpoints()` (the store points it passes).
    fn cold_step_ends(prompt: usize, chunk: usize) -> Vec<usize> {
        let points = checkpoints(prompt, chunk);
        let (mut pos, mut next, mut ends) = (0, 0, Vec::new());
        while pos < prompt {
            if points.get(next) == Some(&pos) {
                next += 1;
            }
            pos += prefill_rows(pos, prompt, chunk, points.get(next).copied());
            ends.push(pos);
        }
        ends
    }

    /// `WW_PREFIX_GRID`: legacy vs grid restore candidates at the documented
    /// prompt lengths for the production chunk (12288) and 8192.
    #[test]
    fn prefix_grid_restore_points_at_example_lengths() {
        let cases: [(usize, usize, &[usize], &[usize]); 8] = [
            (10_000, 12288, &[9984], &[9984]),
            (30_000, 12288, &[12288, 24576, 29952], &[12288, 24576, 29952]),
            (61_000, 12288, &[12288, 24576, 49152, 60992], &[12288, 24576, 36864, 49152, 60992]),
            (98_000, 12288, &[12288, 24576, 49152, 86016, 97984],
                &[12288, 24576, 36864, 49152, 61440, 73728, 86016, 97984]),
            (10_000, 8192, &[8192, 9984], &[8192, 9984]),
            (30_000, 8192, &[8192, 16384, 24576, 29952], &[8192, 16384, 24576, 29952]),
            (61_000, 8192, &[8192, 16384, 32768, 57344, 60992],
                &[8192, 16384, 24576, 32768, 40960, 49152, 57344, 60992]),
            (98_000, 8192, &[8192, 16384, 32768, 65536, 90112, 97984],
                &[8192, 16384, 24576, 32768, 40960, 49152, 57344, 65536, 73728, 81920, 90112, 97984]),
        ];
        for (prompt, chunk, legacy, grid) in cases {
            assert_eq!(checkpoints(prompt, chunk), legacy, "legacy {prompt} @ {chunk}");
            assert_eq!(restore_points(prompt, chunk, false), legacy, "off {prompt} @ {chunk}");
            assert_eq!(restore_points(prompt, chunk, true), grid, "grid {prompt} @ {chunk}");
        }
        // 404k (the C1 guard length): legacy powers of two plus the
        // `GRID_CANDIDATES` chunk multiples right below `last_compute`.
        for (chunk, legacy, len) in [
            (12288, vec![12288, 24576, 49152, 98304, 196608, 393216, 403968], 15),
            (8192, vec![8192, 16384, 32768, 65536, 131072, 262144, 401408, 403968], 16),
        ] {
            assert_eq!(checkpoints(404_000, chunk), legacy);
            let grid = restore_points(404_000, chunk, true);
            assert_eq!(grid.len(), len);
            let last_compute = 403_999 / chunk * chunk;
            let extra: Vec<usize> = grid.iter().copied().filter(|at| !legacy.contains(at)).collect();
            let expect: Vec<usize> =
                ((last_compute - GRID_CANDIDATES * chunk)..last_compute).step_by(chunk).collect();
            assert_eq!(extra, expect);
        }
        // The cap: never more than `GRID_CANDIDATES` grid-only points, at
        // any length up to the full window.
        for chunk in [8192, 12288] {
            for prompt in (1..=64).map(|i| i * 8191 + 7) {
                let legacy = checkpoints(prompt, chunk);
                let extra = restore_points(prompt, chunk, true).iter().filter(|at| !legacy.contains(at)).count();
                assert!(extra <= GRID_CANDIDATES, "{prompt} @ {chunk}: {extra}");
            }
        }
    }

    /// The identity argument in code: every grid restore point is a position
    /// where cold prefill of the same prompt ends a step, and the steps after
    /// it are the cold steps (same row counts), so a resume reproduces the
    /// cold split. Legacy points, by contrast, are the prompt's own.
    #[test]
    fn prefix_grid_points_are_cold_step_ends_and_resume_replays_the_cold_split() {
        for chunk in [8192, 12288, 16384] {
            for prompt in (1..=48).map(|i| i * 10_007 + 13).chain([12288, 12289, 24577, 98304, 404_000, 524_288]) {
                let cold = cold_step_ends(prompt, chunk);
                let legacy = checkpoints(prompt, chunk);
                for at in restore_points(prompt, chunk, true) {
                    assert!(cold.contains(&at), "{at} not a cold step end of {prompt} @ {chunk}");
                    // Resume at `at` as `start_request` does (store points
                    // stay the legacy ones).
                    let mut next = legacy.partition_point(|&p| p <= at);
                    let (mut pos, mut ends) = (at, Vec::new());
                    while pos < prompt {
                        if legacy.get(next) == Some(&pos) {
                            next += 1;
                        }
                        pos += prefill_rows(pos, prompt, chunk, legacy.get(next).copied());
                        ends.push(pos);
                    }
                    let tail: Vec<usize> = cold.iter().copied().filter(|&e| e > at).collect();
                    assert_eq!(ends, tail, "resume at {at} of {prompt} @ {chunk}");
                }
            }
        }
    }

    /// `WW_PREFIX_GRID`: a grid-only point whose rows left would flip the
    /// expert path against cold prefill is dropped; legacy points stay.
    #[test]
    fn prefix_grid_drops_points_that_change_the_expert_path() {
        // Production (`WW_FULL_TAIL_ROWS=524288`): every prompt is full-path.
        assert_eq!(grid_candidates(98_000, 12288, |n| n < 524_288), restore_points(98_000, 12288, true));
        // compose.yml default 24576: cold 61,000 rows run TP2 shards; a
        // resume at 36,864 leaves 24,136 rows (full path): dropped.
        assert_eq!(
            grid_candidates(61_000, 12288, |n| n < 24_576),
            [12288, 24576, 49152, 60992]
        );
        assert_eq!(
            grid_candidates(98_000, 12288, |n| n < 24_576),
            [12288, 24576, 36864, 49152, 61440, 86016, 97984]
        );
        // Threshold 0 (full path off): nothing dropped.
        assert_eq!(grid_candidates(61_000, 12288, |_| false), restore_points(61_000, 12288, true));
    }

    /// `WW_PREFIX_GRID`: idle tool prefill stores only on the grid, ends at
    /// the last chunk multiple, runs only full chunks from a chunk multiple
    /// (cold step ends of any longer prompt), and does nothing off the grid.
    #[test]
    fn prefix_grid_restricts_idle_checkpoints_to_chunk_multiples() {
        let chunk = 12288;
        assert_eq!(idle_grid_checkpoints(0, 30_016, chunk, &[]), [12288, 24576, 30_016]);
        assert_eq!(idle_grid_checkpoints(12288, 30_016, chunk, &[]), [24576, 30_016]);
        assert_eq!(idle_grid_checkpoints(24576, 30_016, chunk, &[]), [30_016]);
        assert_eq!(idle_grid_checkpoints(30_016, 30_016, chunk, &[]), Vec::<usize>::new());
        assert_eq!(idle_grid_checkpoints(0, 24576, chunk, &[]), [12288, 24576]);
        // A turn under one chunk replays to its last 64-token block.
        assert_eq!(idle_grid_checkpoints(0, 12_224, chunk, &[]), [12_224]);
        // A start off the grid (a legacy point) gets no idle work.
        assert_eq!(idle_grid_checkpoints(9984, 30_016, chunk, &[]), Vec::<usize>::new());
        assert_eq!(idle_grid_checkpoints(0, 32_704, 8192, &[]), [8192, 16384, 24576, 32_704]);
        for (start, last) in [(0, 32_704), (8192, 65_472), (0, 524_224), (0, 5_056)] {
            let points = idle_grid_checkpoints(start, last, 8192, &[]);
            assert_eq!(points.last(), Some(&last));
            let mut pos = start;
            let mut next = 0;
            let mut steps = Vec::new();
            while pos < last {
                if points.get(next) == Some(&pos) {
                    next += 1;
                }
                let rows = prefill_rows(pos, last + 64, 8192, points.get(next).copied());
                steps.push((pos, rows));
                pos += rows;
            }
            // Full chunks from chunk multiples, then the tail to `last`.
            let (&(tail_pos, tail_rows), full) = steps.split_last().unwrap();
            assert!(full.iter().all(|&(p, n)| p.is_multiple_of(8192) && n == 8192));
            assert_eq!(tail_pos + tail_rows, last);
            assert!(tail_pos.is_multiple_of(8192));
            // Each chunk-multiple store is a cold step end of the next,
            // longer turn, and a restore candidate within the cap.
            let next_turn = last + 5000;
            let last_compute = (next_turn - 1) / 8192 * 8192;
            for &at in points.iter().filter(|at| at.is_multiple_of(8192)) {
                assert!(cold_step_ends(next_turn, 8192).contains(&at), "{at}");
                if at + GRID_CANDIDATES * 8192 >= last_compute {
                    assert!(restore_points(next_turn, 8192, true).contains(&at), "{at}");
                }
            }
        }
    }

    /// Regression (review of 32da772): a ~20.6k turn whose tool result is
    /// under 64 tokens ends in the same 64-token block. The legacy idle
    /// replay stored that block (`last`) and the next turn restored it; the
    /// grid replay must too. The idle steps up to `last` are the cold steps
    /// of the next prompt (identity), with `last` its `last_prefix`.
    #[test]
    fn prefix_grid_idle_keeps_the_same_block_restore_for_short_tool_results() {
        let chunk = 12288;
        let turn = 20_600; // prompt + generated tokens, idle replay length
        let last = (turn - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        assert_eq!(last, 20_544);
        for next_prompt in [turn + 1, last + 64] {
            // Same 64-token block: `last` is the next prompt's `last_prefix`.
            assert_eq!((next_prompt - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS, last);
            let legacy_idle = idle_checkpoints(0, last);
            let grid_idle = idle_grid_checkpoints(0, last, chunk, &[]);
            for (grid, stored) in [(false, &legacy_idle), (true, &grid_idle)] {
                let restored = restore_points(next_prompt, chunk, grid)
                    .into_iter()
                    .filter(|at| stored.contains(at))
                    .max()
                    .unwrap_or(0);
                assert_eq!(restored, 20_544, "grid {grid}");
            }
            // Cold steps of the next prompt end at 12,288 and 20,544; the
            // grid idle replay runs exactly those up to `last`.
            let cold = cold_step_ends(next_prompt, chunk);
            assert_eq!(&cold[..2], [12288, 20_544]);
            assert_eq!(grid_idle, [12288, 20_544]);
        }
        // A turn under one chunk now gets idle work (legacy did too).
        assert_eq!(idle_grid_checkpoints(0, 9_984, chunk, &[]), [9_984]);
        assert!(cold_step_ends(10_000, chunk).starts_with(&[9_984]));
    }

    /// The DSpark window at the first proposal is the same after a resume at
    /// a grid-only point (sidecar not read: a fresh state) as after cold
    /// prefill: the step ending at `last_compute` (a checkpoint) observes its
    /// last 128 rows, rewriting the whole window, and the steps after it are
    /// the cold ones. Simulates `prefill_prepare`'s observe rule with bounded
    /// replay and `draft_attention::observe_window`, recording which step
    /// wrote each window row.
    #[test]
    fn prefix_grid_resume_leaves_the_cold_drafter_window() {
        use crate::draft_attention::observe_window;
        // Window rows `[start, end)` and, per row, the (step pos, step rows)
        // whose observation wrote it.
        fn run(prompt: usize, chunk: usize, from: usize) -> (usize, usize, Vec<(usize, (usize, usize))>) {
            let points = checkpoints(prompt, chunk);
            let mut next = points.partition_point(|&p| p <= from);
            let (mut pos, mut start, mut end) = (from, 0, 0);
            let mut writer = std::collections::BTreeMap::new();
            while pos < prompt {
                if points.get(next) == Some(&pos) {
                    next += 1;
                }
                let horizon = points.get(next).copied().unwrap_or(prompt);
                let n = prefill_rows(pos, prompt, chunk, points.get(next).copied());
                let skip = skip_replay_chunk(pos, n, horizon);
                let observe = !skip && pos + n > horizon.saturating_sub(128);
                if observe {
                    let retained = n.min(128);
                    let (s, e, write_pos, w) = observe_window(start, end, pos + n - retained, retained);
                    for row in write_pos..write_pos + w {
                        writer.insert(row, (pos, n));
                    }
                    (start, end) = (s, e);
                }
                pos += n;
            }
            let window = (start..end).map(|row| (row, writer[&row])).collect();
            (start, end, window)
        }
        for chunk in [8192, 12288] {
            for prompt in [30_000, 61_000, 98_000, 100_003, 404_000] {
                let cold = run(prompt, chunk, 0);
                assert_eq!(cold.1, prompt);
                assert_eq!(cold.1 - cold.0, 128);
                let legacy = checkpoints(prompt, chunk);
                for at in restore_points(prompt, chunk, true).into_iter().filter(|at| !legacy.contains(at)) {
                    assert_eq!(run(prompt, chunk, at), cold, "resume at {at} of {prompt} @ {chunk}");
                }
            }
        }
        // `observe_window` itself: a window not ending at `pos` is dropped,
        // and 128+ rows replace it entirely.
        assert_eq!(observe_window(0, 0, 5000, 128), (5000, 5128, 5000, 128));
        assert_eq!(observe_window(4872, 5000, 5000, 64), (4936, 5064, 5000, 64));
        assert_eq!(observe_window(4872, 5000, 9000, 300), (9172, 9300, 9172, 128));
        assert_eq!(observe_window(10, 20, 20, 0), (10, 20, 20, 0));
    }

    #[test]
    fn prefix_grid_classifies_restore_points() {
        use crate::prefix::grid::Kind;
        let (prompt, chunk) = (98_000, 12288);
        let points = checkpoints(prompt, chunk);
        assert_eq!(restore_kind(61_440, prompt, chunk, &points, &[]), Kind::Grid);
        assert_eq!(restore_kind(49_152, prompt, chunk, &points, &[]), Kind::Pow2);
        assert_eq!(restore_kind(86_016, prompt, chunk, &points, &[]), Kind::LastCompute);
        assert_eq!(restore_kind(97_984, prompt, chunk, &points, &[]), Kind::LastPrefix);
        // A last_compute that is also a power of two counts as last_compute.
        let points = checkpoints(100_000, chunk);
        assert_eq!(restore_kind(98_304, 100_000, chunk, &points, &[]), Kind::LastCompute);
    }

    /// `WW_PREFIX_GRID` rows saved for an agent's next turn whose prompt
    /// crossed into a later chunk: the previous turn stored its own
    /// `checkpoints()`, the next turn restores the furthest candidate stored.
    #[test]
    fn prefix_grid_rows_saved_for_a_turn_crossing_a_chunk_boundary() {
        fn restored(prev: usize, next: usize, chunk: usize, grid: bool) -> usize {
            let stored = checkpoints(prev, chunk);
            restore_points(next, chunk, grid)
                .into_iter()
                .filter(|at| stored.contains(at))
                .max()
                .unwrap_or(0)
        }
        let chunk = 12288;
        for (prev, next, legacy, grid) in [
            (70_000, 90_000, 49152, 61440),
            (80_000, 98_000, 49152, 73728),
            (90_000, 100_000, 49152, 86016),
            (40_000, 50_000, 24576, 36864),
            // Same chunk: the legacy last full chunk already matches.
            (63_000, 70_000, 61440, 61440),
            // Under one chunk: nothing on either path (cold every turn).
            (8_000, 11_000, 0, 0),
        ] {
            let (l, g) = (restored(prev, next, chunk, false), restored(prev, next, chunk, true));
            assert_eq!((l, g), (legacy, grid), "{prev} -> {next}");
            let saved = grid_rows_saved(g, if g == l { g } else { l });
            assert_eq!(saved, grid - legacy);
        }
        assert_eq!(grid_rows_saved(86016, 49152), 36864);
        assert_eq!(grid_rows_saved(49152, 49152), 0);
        assert_eq!(grid_rows_saved(12288, 0), 12288);
    }

    #[test]
    fn live_payload_checks_trailer_and_lengths() {
        let target = [42; 16];
        let mut bytes = target.to_vec();
        bytes.extend_from_slice(b"draft");
        bytes.extend_from_slice(&5u64.to_le_bytes());
        bytes.extend_from_slice(b"DS4LIVE1");
        assert_eq!(
            rotation_payload(&bytes).unwrap(),
            (&target[..], &b"draft"[..])
        );
        for short in [
            &bytes[..0],
            &bytes[..8],
            &bytes[1..],
            &bytes[..bytes.len() - 1],
        ] {
            assert!(rotation_payload(short).is_err());
        }
        let len = bytes.len();
        bytes[len - 16..len - 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(rotation_payload(&bytes).is_err());
    }

    #[test]
    #[ignore = "requires WW_TEST_PACK and CUDA_VISIBLE_DEVICES set to both inference GPUs"]
    fn cuda_live_session_rotates_before_prefill_mid_prompt_and_during_sampled_decode() -> Result<()>
    {
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let req = serde_json::json!({
            "messages":[{"role":"user","content": format!(
                "Transcript {}. Print the numbers from one through one hundred, one number per line. Start immediately with one.", rand::random::<u64>()
            )}],"reasoning_effort":"none"});
        let (chat, _, _) = crate::chat::render(&req)?;
        let ids = chat.encode(&tok, &plain, None)?;
        let mut model = Model::open(&pack, &tok, [0, 1], 256, 8)?;
        model.spec_k = 4; // The base pack also ships its three learned MTP stages.
        let mut reference = model.start_request(ids.clone(), 16, 0.5)?;
        let mut rotated = model.start_request(ids, 16, 0.5)?;
        reference.rng = Some(StdRng::seed_from_u64(194));
        rotated.rng = reference.rng.clone();
        let dir = tempfile::tempdir()?;
        let ram = SwapStore::new(32 << 20, 0, None)?;
        let disk = SwapStore::new(0, 32 << 20, Some(dir.path().to_owned()))?;
        let tiny = SwapStore::new(1, 0, None)?;
        let (mut before, mut mid, mut decoding) = (false, false, false);
        let mut ticks = 0;
        while !reference.finished {
            let pos = rotated.pos;
            before |= pos == 0;
            mid |= pos > 0 && rotated.is_prefill();
            decoding |= !rotated.is_prefill();
            let target = rotated.cache.encode_snapshot(pos)?;
            let draft = rotated
                .draft
                .as_ref()
                .unwrap()
                .rotation_snapshot(&mut model.rt, pos)?;
            if ticks < 2 {
                assert!(model.suspend(&mut rotated, &tiny).is_err());
                assert!(!rotated.is_suspended() && rotated.draft.is_some());
            }
            let store = if ticks % 2 == 0 { &ram } else { &disk };
            model.suspend(&mut rotated, store)?;
            assert!(rotated.is_suspended() && rotated.draft.is_none());
            assert_eq!(
                rotated.cache.encode_snapshot(0)?,
                AttentionState::default().encode_snapshot(0)?
            );
            if ticks == 0 {
                // A malformed drafter can fail after decoding a valid target.
                // Preserve the failed handle and keep all state unpublished.
                let saved = rotated.suspended.take().unwrap();
                let mut broken = saved.read()?.to_vec();
                broken[target.len()] ^= 1;
                rotated.suspended = Some(store.put(broken)?);
                assert!(model.resume(&mut rotated).is_err());
                assert!(rotated.is_suspended() && rotated.draft.is_none());
                assert_eq!(
                    rotated.cache.encode_snapshot(0)?,
                    AttentionState::default().encode_snapshot(0)?
                );
                rotated.suspended = Some(saved);
            }
            let mut both = model
                .step_batch(&mut [&mut rotated, &mut reference])
                .into_iter();
            assert!(both.next().unwrap().is_err());
            let expected = both.next().unwrap()?;
            assert_eq!(rotated.processed_tokens(), pos);
            model.resume(&mut rotated)?;
            assert_eq!(rotated.cache.encode_snapshot(pos)?, target);
            assert_eq!(
                rotated
                    .draft
                    .as_ref()
                    .unwrap()
                    .rotation_snapshot(&mut model.rt, pos)?,
                draft
            );
            assert_eq!(store.stats().ram_bytes + store.stats().disk_bytes, 0);
            let got = model.step_batch(&mut [&mut rotated]).pop().unwrap()?;
            assert_eq!(
                (got.tokens, got.eos, got.finished),
                (expected.tokens, expected.eos, expected.finished)
            );
            assert_eq!(
                (rotated.pos, rotated.emitted, &rotated.ids),
                (reference.pos, reference.emitted, &reference.ids)
            );
            ticks += 1;
        }
        assert!(before && mid && decoding);
        assert!(ram.stats().ram_reads > 0 && disk.stats().disk_reads > 0);
        Ok(())
    }

    #[test]
    fn decode_warm_up_wave_respects_the_resident_limit() {
        assert_eq!(warm_up_wave(6), Some((6, 4)));
        assert_eq!(warm_up_wave(5), Some((5, 4)));
        assert_eq!(warm_up_wave(4), Some((4, 4)));
        assert_eq!(warm_up_wave(3), Some((3, 3)));
        assert_eq!(warm_up_wave(2), Some((2, 2)));
        assert_eq!(warm_up_wave(1), None);
    }

    #[test]
    fn warm_up_prompt_matches_the_prompt_only_generator() {
        // The prompt-only warm-up generated its prompt inline; keep it identical.
        let mut x = 0x9e37_79b9u32;
        let inline: Vec<u32> = (0..24776)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                1000 + x % 100_000
            })
            .collect();
        assert_eq!(warm_up_tokens(0x9e37_79b9, 24776), inline);
        assert!(warm_up_tokens(0, 64).iter().all(|&t| (1000..101_000).contains(&t)));
    }

    /// A CPU-only session at the start of its prompt (`len` tokens, chunk
    /// 12,288 checkpoints; no cache, no drafter).
    fn prefilling(len: usize, arrival: u64) -> Session {
        let mut s = sequence(8);
        s.ids = (0..len as u32).collect();
        s.prompt_len = len;
        s.pos = 0;
        s.points = checkpoints(len, 12_288);
        s.arrival = arrival;
        s
    }

    #[test]
    fn prefix_share_session_bookkeeping_inserts_extents_stores_once_and_resumes_past_points() {
        let mut leader = prefilling(50_000, 0);
        assert_eq!(leader.points, [12_288, 24_576, 49_152, 49_984]);
        // A follower waits up to 36,864 (grid-only for the leader).
        assert!(leader.share_insert(&[36_864]));
        assert_eq!(leader.points, [12_288, 24_576, 36_864, 49_152, 49_984]);
        assert_eq!(leader.share.points, [36_864]);
        assert!(leader.share_insert(&[36_864]), "naming it again inserts nothing new");
        assert_eq!(leader.points.len(), 5);
        // `share_store` fires exactly when a chunk ends at the next point.
        assert!(!leader.share_store_due());
        leader.pos = 12_288;
        assert!(leader.share_store_due());
        leader.next_point += 1;
        assert!(!leader.share_store_due(), "stored once; prefill_prepare will not store it again");
        leader.pos = 24_576;
        leader.next_point = 2;
        leader.finished = true;
        assert!(!leader.share_store_due(), "a finished session stores nothing");
        // A follower restored at 24,576 resumes before its next point and
        // reuses the restored rows (expert path, `share_valid`).
        let mut follower = prefilling(30_000, 1);
        follower.share_resumed(24_576);
        assert_eq!((follower.pos, follower.reused, follower.next_point), (24_576, 24_576, 2));
        assert_eq!(follower.points[follower.next_point], 29_952);
    }

    #[test]
    fn prefix_share_waiting_followers_are_not_prompt_order_candidates() {
        let mut leader = prefilling(30_000, 1);
        let mut follower = prefilling(30_000, 0);
        let mut other = prefilling(20_000, 2);
        let sessions = [&mut follower, &mut leader, &mut other];
        let wait = [true, false, false];
        let candidates = prompt_candidates(&sessions, &wait);
        assert!(candidates[0].is_none() && candidates[1].is_some() && candidates[2].is_some());
        // Arrival order: the earliest arrival (the follower, arrival 0)
        // would win; while it waits the step's chunk goes to its leader.
        let mut order = prompt_order::Scheduler::new(prompt_order::Order::arrival(None));
        assert_eq!(order.select_candidates(&candidates), Some(vec![false, true, false]));
        let all = prompt_candidates(&sessions, &[false; 3]);
        assert_eq!(order.select_candidates(&all), Some(vec![true, false, false]));
    }

    /// A CPU-only decoding session (no cache, no drafter).
    fn sequence(limit: usize) -> Session {
        let ids = vec![5, 6, 7];
        Session {
            home: None,
            prompt_len: ids.len(),
            pos: ids.len(),
            limit,
            temperature: 0.,
            rng: None,
            seed: None,
            boundary: None,
            suspended: None,
            cache: AttentionState::default(),
            draft: None,
            lookup: prompt_lookup::PromptLookup::new(&ids, Default::default()),
            stats: DraftStats::default(),
            points: vec![],
            next_point: 0,
            reused: 0,
            started: std::time::Instant::now(),
            arrival: 0,
            emitted: 0,
            finished: false,
            warm_proposal: vec![],
            trace_id: 0,
            trace_rounds: 0,
            probe_step: None,
            clips: vec![],
            share: Default::default(),
            final_token: None,
            own_kv: false,
            own_derived: false,
            own_parent: None,
            own_conv: None,
            restore: Restore::default(),
            ids,
        }
    }

    #[test]
    fn independent_sessions_emit_verified_tokens_and_count_eos_once() {
        let mut length = sequence(3);
        let mut stop = sequence(12);
        let first = length.emit(vec![], 20);
        assert_eq!(first.tokens, [20]);
        assert!(!first.finished && !first.eos);
        assert_eq!(length.ids[length.pos], 20);
        let last = length.emit(vec![30], 40);
        assert_eq!(last.tokens, [30, 40]);
        assert!(last.finished && !last.eos);
        assert_eq!(length.emitted, 3);
        assert_eq!(stop.emitted, 0);
        let first = stop.emit(vec![], 22);
        assert_eq!(first.tokens, [22]);
        let last = stop.emit(vec![90, 91], 1);
        assert_eq!(last.tokens, [90, 91]);
        assert!(last.finished && last.eos);
        assert_eq!(stop.emitted, 4);
        // `WW_IDLE_OWN_OUTPUT`: a length stop keeps its last (never fed)
        // token for the rendering; an end-of-sentence stop has none.
        assert_eq!(length.final_token, Some(40));
        assert_eq!(stop.final_token, None);
    }

    /// `thinking_temperature` x `WW_SPEC_ACCEPT=typical`. (1) A thinking
    /// step at an effective temperature of 0 is a greedy step: typical
    /// acceptance computes P at T = 1 there (the greedy rule) and the own
    /// token is the argmax. (2) The boundary cut also truncates a chain whose
    /// `</think>` was accepted leniently: the round commits up to and
    /// including it, and the counts are taken after the cut.
    #[test]
    fn typical_acceptance_at_a_greedy_thinking_step_and_the_boundary_cut() -> Result<()> {
        use crate::thinking_temperature::Step;
        use spec_accept::reference::{entropy, threshold, typical_row};
        const CLOSE: u32 = 9;
        let (eps, delta) = (spec_accept::DEFAULT_EPS, spec_accept::DEFAULT_DELTA);
        let mut s = sequence(8);
        s.temperature = 1.;
        s.set_sampling(Step { temperature: 0., boundary: Some(CLOSE), thinking: Some(0.) });
        assert_eq!((s.temperature, s.boundary), (0., Some(CLOSE)));
        // A row where the draft (id 3) passes at T = 1 (P ~ 0.24 > tau) and is not the argmax.
        let mut row = vec![-30.0f32; 16];
        row[2] = 1.0;
        row[3] = 0.6;
        row[4] = 0.55;
        row[5] = 0.5;
        let p1 = spec_sampling::reference::probabilities(&row, 1.);
        let tau1 = threshold(entropy(&row, 1.), eps, delta);
        assert!(p1[3] > tau1);
        // The step's effective temperature (0) selects T = 1 for P and the argmax as the own token.
        assert_eq!(typical_row(&row, s.temperature, Some(3), s.next_seed(), 0, eps, delta), Some((true, 2)));
        // At a hypothetical sampled 0.05 the row is peaked and the same draft fails: T = 1 is what ran.
        let p05 = spec_sampling::reference::probabilities(&row, 0.05);
        assert!(p05[3] <= threshold(entropy(&row, 0.05), eps, delta));
        // (2) Drafts [a, </think>, b]: `</think>` accepted leniently (own token 7), then b.
        let proposed = [40u32, CLOSE, 41];
        let rows = [(true, 40), (true, 7), (true, 41), (false, 42)];
        let (accepted, next, lenient) = spec_accept::scan(&proposed, &rows)?;
        assert_eq!((accepted, next, lenient.clone()), (3, 42, vec![false, true, false]));
        let (accepted, next, cut) = cut_at_boundary(&proposed, accepted, next, s.boundary);
        assert_eq!((accepted, next, cut), (1, CLOSE, true), "no token after the leniently accepted </think>");
        let route = spec_accept::Route::Typical(eps, delta);
        let counts = spec_accept::counts(route, proposed.len(), accepted, cut, &lenient);
        assert_eq!(counts, spec_accept::Counts::round(3, 1, 1), "the committed lenient </think> is counted");
        // Without the cut (equal values: no boundary), the whole chain and both flags stand.
        assert_eq!(cut_at_boundary(&proposed, 3, 42, None), (3, 42, false));
        Ok(())
    }

    /// `thinking_temperature`'s boundary cut: a chain crossing `</think>`
    /// (id 9 here) commits only up to and including it, for a learned chain
    /// (up to MAX_DRAFT_WIDTH = 16) and a lookup chain (up to WW_LOOKUP_K =
    /// 128) alike; without a boundary (flag off, or equal values) nothing changes.
    #[test]
    fn an_accepted_chain_is_cut_right_after_the_thinking_boundary() {
        const CLOSE: u32 = 9;
        // Learned: 16 drafts, all accepted, `</think>` at index 5.
        let learned: Vec<u32> = (100..116).map(|t| if t == 105 { CLOSE } else { t }).collect();
        assert_eq!(cut_at_boundary(&learned, 16, 77, Some(CLOSE)), (5, CLOSE, true));
        // The boundary first in the chain: only `</think>` is committed.
        let first: Vec<u32> = std::iter::once(CLOSE).chain(200..215).collect();
        assert_eq!(cut_at_boundary(&first, 16, 77, Some(CLOSE)), (0, CLOSE, true));
        // Lookup: a 128-token chain copying code from the reasoning, `</think>` at 40.
        let lookup: Vec<u32> = (0..128).map(|i| if i == 40 { CLOSE } else { 1000 + i }).collect();
        assert_eq!(cut_at_boundary(&lookup, 128, 5, Some(CLOSE)), (40, CLOSE, true));
        // Not accepted (beyond the acceptance): nothing to cut.
        assert_eq!(cut_at_boundary(&lookup, 40, 5, Some(CLOSE)), (40, 5, false));
        // `</think>` as the target's own token (`next`): already the last one.
        assert_eq!(cut_at_boundary(&learned, 3, CLOSE, Some(CLOSE)), (3, CLOSE, false));
        // No boundary (flag unset, or the thinking value equals the request's): identical.
        for (chain, accepted, next) in [(&learned, 16, 77), (&lookup, 128, 5), (&first, 16, 77)] {
            assert_eq!(cut_at_boundary(chain, accepted, next, None), (accepted, next, false));
        }
    }

    /// The per-step value reaches `WW_SPEC_SAMPLING`'s gate through the
    /// session (`draft_sampling`, what `step_batch` calls per learned round):
    /// a thinking step at 0 asks for no sampled chain and draws no seed; the
    /// visible step at the request temperature samples at T x draft temp.
    #[test]
    fn the_step_value_reaches_the_spec_sampling_gate() {
        use crate::thinking_temperature::Step;
        let mut s = sequence(8);
        s.rng = Some(StdRng::seed_from_u64(11));
        s.temperature = 1.;
        s.set_sampling(Step { temperature: 0., boundary: Some(9), thinking: Some(0.) });
        assert_eq!(s.draft_sampling(true, 0.5), None);
        assert_eq!(s.boundary, Some(9));
        let mut reference = StdRng::seed_from_u64(11);
        s.set_sampling(Step { temperature: 1., boundary: None, thinking: Some(0.) });
        let request = s.draft_sampling(true, 0.5).unwrap();
        assert_eq!((request.temperature, request.rng), (0.5, reference.next_u64()), "no seed drawn while greedy");
        assert_eq!(s.boundary, None);
        s.set_sampling(Step { temperature: 0.3, boundary: Some(9), thinking: Some(0.3) });
        assert_eq!(s.draft_sampling(true, 0.5).unwrap().temperature, 0.3 * 0.5);
        assert_eq!(s.draft_sampling(false, 0.5), None, "flag off");
        // The speculative line: suffix only with a thinking value in effect.
        assert_eq!(ThinkingStats::default().suffix(), "");
        s.stats.thinking.cuts = 2;
        assert_eq!(s.stats.thinking.suffix(), " thinking_temperature=0.3 boundary_cuts=2");
        s.set_think_style("terse");
        assert_eq!(s.stats.thinking.suffix(), " thinking_temperature=0.3 boundary_cuts=2 think_style=terse");
    }

    /// `thinking_temperature`: the scheduler's per-step value. The request's
    /// own temperature (flag off) changes nothing; a greedy session stays
    /// without a random stream at 0 and gets one, seeded from the request
    /// `seed`, at its first sampled step; a sampled session keeps its stream.
    #[test]
    fn set_temperature_switches_the_step_value_and_creates_the_stream_lazily() {
        let mut greedy = sequence(8);
        greedy.set_temperature(0.);
        assert!(greedy.rng.is_none() && greedy.temperature == 0.);
        assert_eq!(greedy.next_seed(), 0, "a greedy session draws nothing");
        let mut seeded = sequence(8);
        seeded.seed = Some(194);
        seeded.set_temperature(0.3);
        assert_eq!(seeded.temperature, 0.3);
        let mut reference = StdRng::seed_from_u64(194);
        assert_eq!(seeded.next_seed(), reference.next_u64());
        // Back to greedy for the visible segment: the stream stays (and continues).
        seeded.set_temperature(0.);
        assert_eq!((seeded.temperature, seeded.next_seed()), (0., reference.next_u64()));
        // A sampled session at T = 1 switched to a cooler thinking value keeps its stream.
        let mut sampled = sequence(8);
        sampled.rng = Some(StdRng::seed_from_u64(7));
        sampled.temperature = 1.;
        sampled.set_temperature(0.6);
        let mut reference = StdRng::seed_from_u64(7);
        assert_eq!(sampled.next_seed(), reference.next_u64());
    }

    #[test]
    fn pin_targets_take_last_compute_and_the_final_checkpoint() {
        use crate::prefix::PinKind::{Compute, Final};
        let points = checkpoints(404_000, 12288);
        assert_eq!(&points[points.len() - 2..], [393_216, 403_968]);
        assert_eq!(pin_targets(&points, 404_000, 12288, false), [(393_216, Compute), (403_968, Final)]);
        // A prompt ending on a chunk + 1: last_compute is the final checkpoint.
        let points = checkpoints(24_577, 12288);
        assert_eq!(pin_targets(&points, 24_577, 12288, false), [(24_576, Compute)]);
        // Restored past last_compute (not in the passed list): final only.
        assert_eq!(pin_targets(&[403_968], 404_000, 12288, false), [(403_968, Final)]);
        // A short prompt with no full chunk.
        assert_eq!(pin_targets(&checkpoints(4793, 12288), 4793, 12288, false), [(4736, Final)]);
        assert!(pin_targets(&[], 100, 12288, false).is_empty());
    }

    /// Review 2026-12-08: an agent's next turn (history + 1.8k-10k tokens)
    /// restores at a point of its own `checkpoints()` list, which holds the
    /// previous turn's `last_compute` while the prompt stays in the same
    /// chunk, almost never its final checkpoint. Six sessions finish one after
    /// another (arrival order) while two cold 404k prompts keep storing; the
    /// RAM tier is scaled 1/1000 (6 GiB, 1790 B per token). With pins on
    /// `last_compute` + final, every next turn whose list contains the old
    /// `last_compute` restores it from a pinned RAM entry; pinning only the
    /// final checkpoint (d35beef) loses most of them.
    #[test]
    fn pending_pins_serve_an_agents_growing_next_turn() -> Result<()> {
        use crate::prefix::{PinKind, PrefixCache};
        const CHUNK: usize = 12288;
        let bytes = |pos: usize| pos * 1790 / 1000;
        let ram = (6144usize << 20) / 1000;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rand = |lo: usize, hi: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + (state % (hi - lo + 1) as u64) as usize
        };
        let ids = |seed: usize, len: usize| -> Vec<u32> {
            (0..len).map(|t| (t as u32).wrapping_mul(2_654_435_761) ^ (seed as u32).wrapping_mul(40_503)).collect()
        };
        let (mut same_chunk, mut turns) = (0, 0);
        let (mut pinned_hits, mut final_only_hits) = (0, 0);
        for round in 0..6 {
            let sessions: Vec<(usize, usize)> =
                (0..6).map(|_| (rand(120_000, 400_000), rand(1_800, 10_000))).collect();
            for pin_compute in [true, false] {
                let mut tier = PrefixCache::ram_only_for_tests(ram);
                let store = |tier: &mut PrefixCache, prompt: &[u32]| -> Result<()> {
                    for p in checkpoints(prompt.len(), CHUNK) {
                        tier.insert_for_tests(prompt, p, bytes(p), 0)?;
                    }
                    Ok(())
                };
                for (i, &(history, _)) in sessions.iter().enumerate() {
                    let prompt = ids(round * 10 + i, history);
                    store(&mut tier, &prompt)?;
                    let points = checkpoints(history, CHUNK);
                    let targets = if pin_compute {
                        pin_targets(&points, history, CHUNK, false)
                    } else {
                        vec![(*points.last().unwrap(), PinKind::Final)]
                    };
                    for (point, kind) in targets {
                        tier.pin_pending(&prompt, point, 128, kind)?;
                    }
                }
                // Two cold 404k prompts still prefilling (the burst goes on).
                for cold in 0..2 {
                    store(&mut tier, &ids(1000 + round * 10 + cold, 404_000))?;
                }
                for (i, &(history, growth)) in sessions.iter().enumerate() {
                    let mut next = ids(round * 10 + i, history);
                    next.extend((0..growth as u32).map(|t| t ^ 0x5a5a_0000));
                    let points = checkpoints(next.len(), CHUNK);
                    let old_compute = (history - 1) / CHUNK * CHUNK;
                    let restored = tier.best_present(&next, &points, 128)?;
                    let pins_before = tier.pending_pins().0;
                    if restored > 0 {
                        assert!(tier.consume_for_tests(&next, restored)?);
                    }
                    let hit_pin = tier.pending_pins().0 < pins_before;
                    if pin_compute {
                        turns += 1;
                        if points.contains(&old_compute) {
                            same_chunk += 1;
                            assert_eq!(restored, old_compute, "round {round} session {i}: history {history} + {growth}");
                            assert!(hit_pin, "round {round} session {i}: the restore did not hit a pinned entry");
                            pinned_hits += 1;
                        }
                    } else if points.contains(&old_compute) && restored == old_compute {
                        final_only_hits += 1;
                    }
                }
            }
        }
        // ~57 % of growing turns stay in their chunk (review sample: 2,000 turns).
        assert!(same_chunk * 4 >= turns && same_chunk < turns, "{same_chunk} of {turns}");
        assert_eq!(pinned_hits, same_chunk);
        assert!(final_only_hits * 2 < pinned_hits, "final-only pins: {final_only_hits} of {pinned_hits}");
        eprintln!("growing turns: {turns}, same chunk {same_chunk}, pinned RAM hits {pinned_hits}, final-only pins {final_only_hits}");
        Ok(())
    }

    #[test]
    fn prefix_boundaries_and_draft_observations_cover_each_live_window() {
        assert_eq!(checkpoints(1025, 64), [256, 512, 1024]);
        assert_eq!(checkpoints(1050, 48), [384, 768, 1024]);
        assert!(checkpoints(33, 32).is_empty());
        assert!(checkpoints(32, 32).is_empty());
        assert_eq!(checkpoints(25_625, 8192), [8192, 16384, 24576, 25600]);
        assert_eq!(checkpoints(505_082, 8192).last(), Some(&505_024));
        assert_eq!(prefill_rows(24576, 25625, 8192, Some(25600)), 1024);
        assert_eq!(prefill_rows(25600, 25625, 8192, Some(25600)), 25);
        assert_eq!(prefill_rows(0, 25625, 8192, Some(8192)), 8192);
        // For each saved point and the final decode, every live row lies in
        // an observed chunk even for widths that do not divide 128.
        for chunk in [1, 3, 48, 64, 127, 255, 512, 8192] {
            let prompt: usize = 1803;
            let mut observed = vec![false; prompt];
            let mut horizons = checkpoints(prompt, chunk);
            horizons.push(prompt);
            for pos in (0..prompt).step_by(chunk) {
                let end = (pos + chunk).min(prompt);
                let next = horizons.iter().copied().find(|&h| h > pos).unwrap();
                if end > next.saturating_sub(128) {
                    observed[pos..end].fill(true);
                }
            }
            for h in horizons {
                assert!(observed[h.saturating_sub(128)..h].iter().all(|&v| v));
            }
        }
    }

    /// `WW_SPEC_PROBE`: a scripted decode (fake drafter: gated rounds with a
    /// candidate row, drafted rounds with a right prefix then a wrong token,
    /// target-only rounds; fake target: a fixed token sequence) commits the
    /// same tokens with the probe on and off, and the probe's counters match
    /// an independent count of the script.
    #[test]
    fn spec_probe_keeps_committed_tokens_and_counts_the_script() -> Result<()> {
        let mut x = 0x2545f4914f6cdd1du64;
        let mut next = move |m: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % m
        };
        // Tokens 2..34 (1 ends verification early).
        let target: Vec<u32> = (0..2000).map(|_| 2 + next(32) as u32).collect();
        let mut script = Vec::new();
        for _ in 0..400 {
            let kind = next(3);
            let k = 1 + next(7) as usize;
            let good = next(k as u64 + 1) as usize;
            let rank = next(6) as usize; // 0..3 = candidate rank of the target, 4..5 = absent
            let score = next(1000) as f32 / 1000. * 0.4;
            script.push((kind, k, good, rank, score));
        }
        let run = |probe: bool| -> Result<(Vec<u32>, spec_probe::Counts, [u64; 4])> {
            let mut pos = 0;
            let mut committed = Vec::new();
            let mut counts = spec_probe::Counts::default();
            let mut expect = [0u64; 4]; // gated, top1, top2, top4
            for &(kind, k, good, rank, score) in &script {
                let t = target[pos + 1];
                let (proposed, learned, candidates) = match kind {
                    0 => {
                        // Gated: an empty proposal and a row placing `t` at `rank`.
                        let mut row = vec![f32::NEG_INFINITY; 40];
                        let others: Vec<usize> = (2..40).filter(|&i| i != t as usize).take(5).collect();
                        for (j, &id) in others.iter().enumerate() {
                            row[id] = 10. - j as f32;
                        }
                        if rank < 4 {
                            // Between the candidates around `rank` (distinct values).
                            row[t as usize] = 10.5 - rank as f32;
                        }
                        expect[0] += 1;
                        expect[1] += (rank == 0) as u64;
                        expect[2] += (rank == 1) as u64;
                        expect[3] += (rank < 4) as u64;
                        (vec![], true, spec_probe::Candidates::from_row(row, score, 0))
                    }
                    1 => {
                        let mut p: Vec<u32> = target[pos + 1..pos + 1 + k].to_vec();
                        if good < k {
                            p[good] = if p[good] == 2 { 3 } else { 2 };
                        }
                        (p, true, None)
                    }
                    _ => (vec![], false, None),
                };
                let (accepted, tok, step) =
                    verify_and_probe(&proposed, |row| Ok(target[pos + 1 + row]), learned, candidates.as_ref(), probe)?;
                ensure!(step.is_some() == probe);
                if let Some(step) = step {
                    counts.add(&step, 1_000_000);
                }
                committed.extend_from_slice(&proposed[..accepted]);
                committed.push(tok);
                pos += accepted + 1;
            }
            Ok((committed, counts, expect))
        };
        let (off, none, _) = run(false)?;
        let (on, counts, expect) = run(true)?;
        assert_eq!(off, on, "the probe changed the committed tokens");
        assert_eq!(on, target[1..=on.len()].to_vec(), "greedy verification commits the target");
        assert_eq!(none, spec_probe::Counts::default());
        assert_eq!(
            [counts.steps_gated, counts.gated_top1_hit, counts.gated_top2_hit, counts.gated_top4_hit],
            expect
        );
        assert_eq!(counts.steps(), script.len() as u64);
        assert!(counts.steps_drafted > 100 && counts.steps_other > 100 && counts.steps_gated > 100);
        assert_eq!(counts.confidence_hist.iter().sum::<u64>(), counts.steps_gated);
        assert_eq!(counts.confidence_hist[4..].iter().sum::<u64>(), 0, "scores are below 0.4");
        Ok(())
    }

    /// The `verify_chain` dispatch only (host code, fake target): with
    /// `WW_SPEC_ACCEPT=exact` it commits exactly what `verify_and_probe` (the
    /// pre-change path) commits on a scripted fake target, never calls the
    /// typical kernel and counts nothing; a typical route whose kernel rows
    /// accept only exact matches commits the same stream too (the scan
    /// agrees with `verify_proposals`), counted as typical rounds. It does
    /// not exercise the model, the logits or the kernels: the real exact
    /// identity gate is the GPU exact bracket (all greedy hashes unchanged,
    /// benchmarks/harness/plans/lenient-accept-bracket.md section 0).
    #[test]
    fn spec_accept_verify_chain_dispatch_exact_matches_before() -> Result<()> {
        let target: Vec<u32> = (0..4000u32).map(|i| 2 + (i.wrapping_mul(2_654_435_761) >> 7) % 60).collect();
        // 0 = before (verify_and_probe), 1 = exact via verify_chain, 2 = typical rows == exact matches
        let run = |arm: u8| -> Result<(Vec<u32>, spec_accept::Counts)> {
            let (mut pos, mut committed, mut round) = (0usize, Vec::new(), 0usize);
            let mut total = spec_accept::Counts::default();
            while pos + 10 < target.len() {
                let k = 1 + round % 6;
                let mut p: Vec<u32> = target[pos + 1..pos + 1 + k].to_vec();
                let bad = round % 4;
                if bad < k {
                    p[bad] = if p[bad] == 2 { 3 } else { 2 };
                }
                if round % 7 == 0 {
                    p.clear(); // a target-only round
                }
                let own: Vec<u32> = target[pos + 1..pos + 2 + p.len()].to_vec();
                let (accepted, tok) = match arm {
                    0 => {
                        let (a, t, _) = verify_and_probe(&p, |row| Ok(own[row]), true, None, false)?;
                        (a, t)
                    }
                    _ => {
                        let mode = if arm == 1 {
                            spec_accept::Mode::Exact
                        } else {
                            spec_accept::Mode::Typical(0.09, 0.3)
                        };
                        let route = spec_accept::route(mode, p.len(), false);
                        let rows: Vec<(bool, u32)> =
                            (0..=p.len()).map(|i| (i < p.len() && p[i] == own[i], own[i])).collect();
                        let (a, t, step, lenient) = verify_chain(
                            route,
                            &p,
                            true,
                            None,
                            false,
                            &mut (),
                            |_| Ok(Scores(own.clone())),
                            |_, _, _| {
                                ensure!(arm == 2, "typical kernel in exact mode");
                                Ok(rows)
                            },
                        )?;
                        ensure!(step.is_none());
                        let counts = spec_accept::counts(route, p.len(), a, false, &lenient);
                        if arm == 1 {
                            ensure!(counts == spec_accept::Counts::default());
                        }
                        total.merge(&counts);
                        (a, t)
                    }
                };
                committed.extend_from_slice(&p[..accepted]);
                committed.push(tok);
                pos += accepted + 1;
                round += 1;
            }
            Ok((committed, total))
        };
        let (before, _) = run(0)?;
        let (exact, none) = run(1)?;
        let (typical, counts) = run(2)?;
        assert_eq!(before, exact, "exact mode changed the committed tokens");
        assert_eq!(before, typical, "the typical scan disagrees with verify_proposals on exact rows");
        assert_eq!(exact, target[1..=exact.len()].to_vec());
        assert_eq!(none, spec_accept::Counts::default());
        assert!(counts.typical_steps > 100 && counts.typical_accepted == 0 && counts.exact_fallbacks == 0);
        Ok(())
    }

    /// `WW_TREE_LOWCONF` end to end on the checkpoint. Two greedy reasoning
    /// requests on one model: a ~2k-token prompt (arms control / 2x1 / 2x2 /
    /// 3x1 / control) and a ~34k-token prompt (control / 2x1 / 2x2 /
    /// control: past 32,768 positions the ratio-2 selections run the multi-row
    /// score mode 5 at widths >= 16,384, and layers 24-36 select over layer
    /// 20's candidate blocks), flipping the runtime cells between requests as
    /// the warm bracket does. Per arm: the committed tokens, and the target
    /// attention snapshot (`encode_snapshot`: window rows, compressed sources,
    /// the pending pair rows) and the drafter's rotation snapshot after the
    /// last committed token, must equal the control's; every tree arm must
    /// fire with a later branch winning (`root_hit_c2 + root_hit_later > 0`:
    /// the compaction, `move_row`, the pending-row remap and the key swap ran)
    /// and the 2x2 arm with child hits. Needs the production decode path
    /// exported: tools/test_gpu.sh lists the command.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production decode flags (tools/test_gpu.sh, tree section)"]
    fn cuda_e2e_tree_lowconf_identity() -> Result<()> {
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        ensure!(
            short.len() > 1200 && (33_500..40_000).contains(&long.len()),
            "prompts {} / {} tokens (want > 1,200 and 33,500..40,000)",
            short.len(),
            long.len()
        );
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        ensure!(
            crate::attention::tree_decode_eligible(&model.rt, 2049, 2, 1).is_ok(),
            "the tree needs the production decode path: export the flags listed in tools/test_gpu.sh (tree section)"
        );
        type Arm = Option<(u64, u64)>;
        let run = |model: &mut Model, ids: &[u32], arm: Arm| -> Result<(Vec<u32>, Vec<u8>, Vec<u8>, spec_tree::Counts)> {
            rf::TREE_LOWCONF.set(Some(u64::from(arm.is_some())));
            rf::TREE_LOWCONF_WIDTH.set(arm.map(|a| a.0));
            rf::TREE_LOWCONF_DEPTH.set(arm.map(|a| a.1));
            spec_tree::reset();
            let mut s = model.start_request(ids.to_vec(), 384, 0.)?;
            let mut out = Vec::new();
            while !s.finished {
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
            }
            let pos = s.pos;
            let target = s.cache.encode_snapshot(pos)?;
            let draft = match s.draft.as_ref() {
                Some(d) => d.rotation_snapshot(&mut model.rt, pos)?,
                None => Vec::new(),
            };
            let stats = spec_tree::stats().unwrap_or_default();
            eprintln!("tree arm {arm:?} ({} prompt tokens): {} tokens, pos {pos},{}", ids.len(), out.len(), stats.suffix());
            Ok((out, target, draft, stats))
        };
        let plan: [(&[u32], Vec<Arm>); 2] = [
            (&short, vec![None, Some((2, 1)), Some((2, 2)), Some((3, 1)), None]),
            (&long, vec![None, Some((2, 1)), Some((2, 2)), None]),
        ];
        let result = (|| -> Result<()> {
            for (ids, arms) in &plan {
                let mut control = None;
                for &arm in arms {
                    let (out, target, draft, stats) = run(&mut model, ids, arm)?;
                    let (c_out, c_target, c_draft) = control.get_or_insert_with(|| (out.clone(), target.clone(), draft.clone()));
                    ensure!(out == *c_out, "{} tokens, arm {arm:?}: committed tokens differ (first at {:?})",
                        ids.len(), out.iter().zip(c_out.iter()).position(|(a, b)| a != b));
                    ensure!(target == *c_target, "{} tokens, arm {arm:?}: target attention snapshot differs", ids.len());
                    ensure!(draft == *c_draft, "{} tokens, arm {arm:?}: drafter snapshot differs", ids.len());
                    if let Some((_, depth)) = arm {
                        ensure!(stats.fired > 0, "arm {arm:?} never fired");
                        ensure!(stats.root_hit_c2 + stats.root_hit_later > 0,
                            "arm {arm:?}: no later branch won, the commit move was not exercised");
                        ensure!(depth < 2 || stats.child_hit > 0, "arm {arm:?}: no child hit");
                    }
                }
            }
            Ok(())
        })();
        for cell in [&rf::TREE_LOWCONF, &rf::TREE_LOWCONF_WIDTH, &rf::TREE_LOWCONF_DEPTH] {
            cell.set(None);
        }
        result
    }

    /// `WW_SPEC_VERIFY_SPLIT` and `WW_SPEC_SAMPLING_DEVICE` end to end on the
    /// checkpoint: seeded temperature-1 reasoning requests with
    /// `WW_SPEC_SAMPLING=1`, arms control (single-block verification, ids
    /// read back), split (32 and 7 blocks per row), device feed, split + feed,
    /// the normaliser levers on the 64-block split (`WW_SPEC_VERIFY_HOIST_Q`,
    /// `WW_SPEC_VERIFY_PREFETCH` 8 / 16, with and without the feed; the hoist
    /// without the split, inert), and control again, flipping the runtime cells between requests as the
    /// warm bracket does; first one session (>= 200 decode steps), then two
    /// concurrent sessions with different seeds (one draw call and one forward
    /// for both). Per arm: every step's committed tokens (hence every step's
    /// accept count and residual token) equal the control's, and the
    /// `spec_sampling` counters (steps, proposed, accepted, residual draws)
    /// are equal; split arms ran the split kernel on every sampled round, fed
    /// arms took no blocking id read-back and never resolved eagerly. Needs
    /// the production decode path exported (the device embedding gather in
    /// particular): tools/test_gpu.sh lists the command.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production decode flags (tools/test_gpu.sh, spec sampling section)"]
    fn cuda_spec_sampling_verify_split_matches() -> Result<()> {
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(
            residual::gpu_embed() && crate::env::var("WW_DECODE_PIPELINE").as_deref() != Ok("1"),
            "the device feed needs WW_GPU_EMBED=1 (and no WW_DECODE_PIPELINE): export the flags listed in tools/test_gpu.sh"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let req = serde_json::json!({
            "messages": [{"role": "user", "content":
                "Plan a small web dashboard for a bakery: the pages, the data each page shows, the API endpoints \
                 and the order to build them in. Think it through step by step, then give the plan."}],
            "reasoning_effort": "high"
        });
        let (chat, _, _) = crate::chat::render(&req)?;
        let ids = chat.encode(&tok, &plain, None)?;
        let mut model = Model::open(&pack, &tok, [0, 1], 16_384, 2048)?;
        // (split blocks per row, device feed, hoisted q normaliser, prefetch depth).
        type Arm = (Option<u64>, bool, bool, u64);
        type Run = (Vec<Vec<Vec<u32>>>, spec_sampling::Counts);
        let run = |model: &mut Model, (split, device, hoist, prefetch): Arm, seeds: &[u64]| -> Result<Run> {
            rf::SPEC_SAMPLING.set(Some(1));
            rf::SPEC_VERIFY_SPLIT.set(Some(split.unwrap_or(0)));
            rf::SPEC_SAMPLING_DEVICE.set(Some(u64::from(device)));
            rf::SPEC_VERIFY_HOIST_Q.set(Some(u64::from(hoist)));
            rf::SPEC_VERIFY_PREFETCH.set(Some(prefetch));
            spec_sampling::reset();
            let mut sessions = seeds
                .iter()
                .map(|&seed| model.start_request_seeded(ids.clone(), 900, 1., Some(seed)))
                .collect::<Result<Vec<_>>>()?;
            let mut steps = vec![Vec::new(); sessions.len()];
            loop {
                let mut index = Vec::new();
                let mut live: Vec<&mut Session> = Vec::new();
                for (k, s) in sessions.iter_mut().enumerate() {
                    if !s.finished {
                        index.push(k);
                        live.push(s);
                    }
                }
                if live.is_empty() {
                    break;
                }
                for (k, step) in index.into_iter().zip(model.step_batch(&mut live)) {
                    let tokens = step?.tokens;
                    // Prompt steps (empty) can differ in number when the
                    // prefix tier restores the prompt; decode steps cannot.
                    if !tokens.is_empty() {
                        steps[k].push(tokens);
                    }
                }
            }
            let counts = spec_sampling::stats().unwrap_or_default();
            eprintln!(
                "spec sampling split={split:?} device={device} hoist={hoist} prefetch={prefetch} seeds {seeds:?}: \
                 steps per session {:?}, {counts:?}",
                steps.iter().map(Vec::len).collect::<Vec<_>>()
            );
            Ok((steps, counts))
        };
        let result = (|| -> Result<()> {
            for seeds in [&[1000u64][..], &[1000, 20_261_210][..]] {
                // Prime first, so every compared arm runs in one regime (the
                // prompt restored from the prefix tier, the same step layout).
                run(&mut model, (None, false, false, 0), seeds)?;
                let (control, c) = run(&mut model, (None, false, false, 0), seeds)?;
                ensure!(
                    seeds.len() > 1 || control[0].len() >= 200,
                    "only {} decode steps (want >= 200)",
                    control[0].len()
                );
                ensure!(
                    c.steps > 0 && c.residual_resamples > 0 && c.fallback_resamples == 0,
                    "the control must verify sampled rounds with residual draws: {c:?}"
                );
                ensure!(
                    c.host_roundtrips > 0 && c.device_feed_steps == 0 && c.verify_split_rounds == 0,
                    "control counters {c:?}"
                );
                for arm in [
                    (Some(32), false, false, 0),
                    (Some(7), false, false, 0),
                    (None, true, false, 0),
                    (Some(32), true, false, 0),
                    // `WW_SPEC_VERIFY_HOIST_Q` / `WW_SPEC_VERIFY_PREFETCH`.
                    (Some(64), false, true, 0),
                    (Some(64), false, false, 16),
                    (Some(64), false, true, 8),
                    (Some(64), true, true, 16),
                    // The hoist without the split is inert.
                    (None, false, true, 8),
                    (None, false, false, 0),
                ] {
                    let (steps, d) = run(&mut model, arm, seeds)?;
                    for (k, (got, want)) in steps.iter().zip(&control).enumerate() {
                        ensure!(
                            got == want,
                            "seeds {seeds:?} arm {arm:?}: session {k} differs (first step {:?} of {})",
                            got.iter().zip(want.iter()).position(|(a, b)| a != b),
                            want.len()
                        );
                    }
                    let same = |x: &spec_sampling::Counts| {
                        (x.steps, x.proposed, x.accepted, x.residual_resamples, x.fallback_resamples)
                    };
                    ensure!(same(&d) == same(&c), "seeds {seeds:?} arm {arm:?}: counters {d:?} vs {c:?}");
                    ensure!(
                        d.verify_split_rounds == if arm.0.is_some() { d.steps } else { 0 },
                        "arm {arm:?}: split rounds {d:?}"
                    );
                    let split = arm.0.is_some();
                    ensure!(
                        d.verify_hoisted_rounds == if split && arm.2 { d.steps } else { 0 }
                            && d.verify_hoist_declined == 0
                            && d.verify_prefetch_rounds == if split && arm.3 > 0 { d.steps } else { 0 },
                        "arm {arm:?}: normaliser counters {d:?}"
                    );
                    if arm.1 {
                        ensure!(
                            d.host_roundtrips == 0 && d.device_feed_steps > 0 && d.device_feed_eager == 0,
                            "fed arm counters {d:?}"
                        );
                    }
                }
            }
            Ok(())
        })();
        rf::SPEC_SAMPLING.set(None);
        rf::SPEC_VERIFY_SPLIT.set(None);
        rf::SPEC_SAMPLING_DEVICE.set(None);
        rf::SPEC_VERIFY_HOIST_Q.set(None);
        rf::SPEC_VERIFY_PREFETCH.set(None);
        result
    }

    /// `WW_EXPERT_BALANCE` end to end on the checkpoint
    /// (docs/notes/expert-balance-2026-12-12.md): greedy requests on one
    /// model, a ~2k-token and a ~34k-token prompt, each run with the switch
    /// off, on (default bias), on with bias -2 and off again, flipping the
    /// runtime cells between requests as the warm bracket does. Every arm must
    /// commit the control's tokens over at least 200 decode steps and leave
    /// the same target attention and drafter snapshots; every "on" arm must
    /// have moved jobs off their parity device, the control arms none. Needs a
    /// balance plan and the production decode path exported: tools/test_gpu.sh
    /// lists the command.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs, WW_HOT_PIN=1 + WW_COLD_PLAN + WW_BALANCE_PLAN and the production decode flags (tools/test_gpu.sh, balance section)"]
    fn cuda_expert_balance_identity() -> Result<()> {
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        ensure!(
            short.len() > 1200 && (33_500..40_000).contains(&long.len()),
            "prompts {} / {} tokens (want > 1,200 and 33,500..40,000)",
            short.len(),
            long.len()
        );
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        ensure!(
            crate::moe::balance_counters().3,
            "no balance plan loaded: export WW_HOT_PIN=1, WW_COLD_PLAN and WW_BALANCE_PLAN"
        );
        // The bias of an "on" arm; None = control (switch off).
        type Arm = Option<i64>;
        let run = |model: &mut Model, ids: &[u32], arm: Arm| -> Result<(Vec<u32>, usize, Vec<u8>, Vec<u8>, u64)> {
            rf::EXPERT_BALANCE.set(Some(u64::from(arm.is_some())));
            rf::EXPERT_BALANCE_BIAS.set(arm.map(|b| crate::moe::encode_balance_bias(Some(&b.to_string()))));
            let (_, _, moved_before, _) = crate::moe::balance_counters();
            let mut s = model.start_request(ids.to_vec(), 768, 0.)?;
            let (mut out, mut steps) = (Vec::new(), 0usize);
            while !s.finished {
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
                steps += 1;
            }
            let pos = s.pos;
            let target = s.cache.encode_snapshot(pos)?;
            let draft = match s.draft.as_ref() {
                Some(d) => d.rotation_snapshot(&mut model.rt, pos)?,
                None => Vec::new(),
            };
            let (passes, movable, moved, _) = crate::moe::balance_counters();
            eprintln!(
                "balance arm {arm:?} ({} prompt tokens): {} tokens in {steps} steps, pos {pos}; since boot: {passes} passes, \
                 {movable} movable / {moved} moved jobs",
                ids.len(),
                out.len()
            );
            Ok((out, steps, target, draft, moved - moved_before))
        };
        let result = (|| -> Result<()> {
            for ids in [&short, &long] {
                // One discarded control pass first (see cuda_e2e_decode_graph_identity).
                run(&mut model, ids, None)?;
                let mut control = None;
                for arm in [None, Some(crate::moe::BALANCE_BIAS_DEFAULT), Some(-2), None] {
                    let (out, steps, target, draft, moved) = run(&mut model, ids, arm)?;
                    ensure!(steps >= 200, "{} tokens, arm {arm:?}: only {steps} decode steps", ids.len());
                    let (c_out, c_target, c_draft) =
                        control.get_or_insert_with(|| (out.clone(), target.clone(), draft.clone()));
                    ensure!(
                        out == *c_out,
                        "{} tokens, arm {arm:?}: committed tokens differ (first at {:?})",
                        ids.len(),
                        out.iter().zip(c_out.iter()).position(|(a, b)| a != b)
                    );
                    ensure!(target == *c_target, "{} tokens, arm {arm:?}: target attention snapshot differs", ids.len());
                    ensure!(draft == *c_draft, "{} tokens, arm {arm:?}: drafter snapshot differs", ids.len());
                    ensure!(arm.is_none() || moved > 0, "{} tokens, arm {arm:?}: no job was moved", ids.len());
                    ensure!(arm.is_some() || moved == 0, "{} tokens, control arm moved {moved} jobs", ids.len());
                }
            }
            Ok(())
        })();
        for cell in [&rf::EXPERT_BALANCE, &rf::EXPERT_BALANCE_BIAS] {
            cell.set(None);
        }
        result
    }

    /// `WW_DECODE_GRAPH=2` end to end on the checkpoint
    /// (docs/notes/decode-graph-50k-2026-12-12.md §8): greedy reasoning
    /// requests of ~2k and ~34k prompt tokens on one model, arms eager
    /// (runtime `WW_DECODE_GRAPH=0`) / graphs / graphs again (replays from
    /// the held graphs) / eager, flipping the runtime cell between requests as
    /// the warm bracket does. Every arm must commit the control's tokens over
    /// at least 200 decode steps and leave the same target attention
    /// snapshot; the graph arms must replay (`graph_replays` grows) with no
    /// host sync inside a recording (`capture_host_syncs` stays 0) and no
    /// failed or mismatched recording. A runtime flag change before the
    /// second graph arm (`WW_STEP_TIMING=1`, reset after it) must drop and
    /// recapture the graphs without changing the tokens. Needs the boot
    /// environment `WW_DECODE_GRAPH=2` and the production decode path:
    /// tools/test_gpu.sh lists the command.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs, WW_DECODE_GRAPH=2 and the production decode flags (tools/test_gpu.sh, decode graph section)"]
    fn cuda_e2e_decode_graph_identity() -> Result<()> {
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        ensure!(crate::decode_graph::mode() == 2, "boot the test with WW_DECODE_GRAPH=2");
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        // (tokens, decode steps, attention snapshot, counter deltas)
        let run = |model: &mut Model, ids: &[u32], mode: u64| -> Result<(Vec<u32>, usize, Vec<u8>, [u64; 5])> {
            rf::DECODE_GRAPH.set(Some(mode));
            let before = crate::decode_graph::identity_counters();
            let mut s = model.start_request(ids.to_vec(), 2048, 0.)?;
            let (mut out, mut steps) = (Vec::new(), 0);
            while !s.finished {
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
                steps += 1;
            }
            let snapshot = s.cache.encode_snapshot(s.pos)?;
            let after = crate::decode_graph::identity_counters();
            let delta = [0, 1, 2, 3, 4].map(|i| after[i] - before[i]);
            eprintln!(
                "decode graph arm {mode} ({} prompt tokens): {} tokens in {steps} steps, replays {} captures {} capture host syncs {} failures {}",
                ids.len(), out.len(), delta[0], delta[1], delta[2], delta[3]
            );
            Ok((out, steps, snapshot, delta))
        };
        let flip = |set: Option<serde_json::Value>| -> Result<()> {
            let store = rf::global();
            let change = match set {
                Some(body) => store.parse(&body).map_err(|e| anyhow::anyhow!(e))?,
                None => rf::Change::Reset,
            };
            let _reply = store.submit(change);
            ensure!(store.service(false) == 1, "runtime flag change not adopted");
            Ok(())
        };
        let result = (|| -> Result<()> {
            for ids in [&short, &long] {
                // One discarded eager pass first: the first request after
                // `Model::open` runs without the server's boot warm-up (cold
                // caches and first-use paths) and its greedy text can differ
                // from every later pass (session Q, 2026-12-12: arm 0 drifted
                // between boots while the later arms repeated exactly).
                run(&mut model, ids.as_slice(), 0)?;
                let mut control = None;
                for (arm, mode) in [0u64, 2, 2, 0].into_iter().enumerate() {
                    if arm == 2 {
                        // A runtime flag change between the graph arms (an
                        // observability flag: no kernel changes, but every
                        // held graph must be dropped and recaptured).
                        flip(Some(serde_json::json!({"set": {"WW_STEP_TIMING": "1"}})))?;
                    }
                    let (out, steps, snapshot, delta) = run(&mut model, ids.as_slice(), mode)?;
                    let (c_out, c_snapshot) = control.get_or_insert_with(|| (out.clone(), snapshot.clone()));
                    ensure!(out == *c_out, "{} tokens, arm {arm} (mode {mode}): committed tokens differ (first at {:?})",
                        ids.len(), out.iter().zip(c_out.iter()).position(|(a, b)| a != b));
                    ensure!(snapshot == *c_snapshot, "{} tokens, arm {arm}: attention snapshot differs", ids.len());
                    ensure!(steps >= 200, "{} tokens, arm {arm}: only {steps} decode steps (want >= 200)", ids.len());
                    ensure!(delta[2] == 0, "arm {arm}: {} host syncs inside recordings", delta[2]);
                    ensure!(delta[3] == 0, "arm {arm}: {} failed or mismatched recordings", delta[3]);
                    if arm == 2 {
                        ensure!(delta[4] > 0, "arm {arm}: the flag change did not drop the graphs");
                        flip(None)?;
                    }
                    if mode == 2 {
                        ensure!(delta[0] > 0, "arm {arm}: no graph replayed");
                    } else {
                        ensure!(delta[0] == 0 && delta[1] == 0, "arm {arm}: graphs used while switched off");
                    }
                }
            }
            Ok(())
        })();
        let reset = flip(None);
        rf::DECODE_GRAPH.set(None);
        result.and(reset)
    }

    /// `WW_PDL` end to end on the checkpoint (docs/notes/pdl-decode-2026-12-12.md
    /// §5): two greedy reasoning requests on one model, a ~2k-token and a
    /// ~34k-token prompt, arms off / on / check / off flipped through the
    /// runtime cell between requests as the warm bracket does. Every arm must
    /// commit the control's tokens over at least 200 decode steps and leave
    /// the control's target attention snapshot; the PDL arms must have
    /// launched kernels with the attribute (non-vacuity: `pdl_launches` grew)
    /// and the off arms none. The check arm is the race amplifier: converted
    /// kernels trigger at entry and spin before their bodies, so a missing or
    /// late `ww_pdl_wait()` would change the tokens. Needs the production
    /// decode path exported (tools/test_gpu.sh, PDL section).
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production decode flags (tools/test_gpu.sh, PDL section)"]
    fn cuda_pdl_decode_identity() -> Result<()> {
        use crate::pdl::Mode;
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        ensure!(
            short.len() > 1200 && (33_500..40_000).contains(&long.len()),
            "prompts {} / {} tokens (want > 1,200 and 33,500..40,000)",
            short.len(),
            long.len()
        );
        // `WW_TEST_PDL_RACECHECK=1`: the compute-sanitizer recipe (tools/test_gpu.sh, PDL section): the
        // short prompt only, one check arm, a few decode steps.
        let racecheck = crate::env::var("WW_TEST_PDL_RACECHECK").as_deref() == Ok("1");
        ensure!(
            !racecheck || crate::pdl::CHECK_BUILT,
            "WW_TEST_PDL_RACECHECK=1 runs the check arm: build with the cargo feature pdl-check"
        );
        let max_tokens = crate::env::int_or("WW_TEST_PDL_TOKENS", if racecheck { 4 } else { 1200 }) as usize;
        let min_steps = if racecheck { 1 } else { 200 };
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        let launches = || crate::pdl::stats().map_or(0, |s| s.pdl_launches);
        let run = |model: &mut Model, ids: &[u32], arm: Mode| -> Result<(Vec<u32>, Vec<u8>, usize, u64)> {
            rf::PDL.set(Some(arm.code()));
            let before = launches();
            let mut s = model.start_request(ids.to_vec(), max_tokens, 0.)?;
            let (mut out, mut steps) = (Vec::new(), 0usize);
            while !s.finished {
                steps += usize::from(!s.is_prefill());
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
            }
            let pos = s.pos;
            let target = s.cache.encode_snapshot(pos)?;
            let pdl = launches() - before;
            eprintln!("pdl arm {arm:?} ({} prompt tokens): {} tokens, {steps} steps, pos {pos}, {pdl} PDL launches",
                ids.len(), out.len());
            Ok((out, target, steps, pdl))
        };
        // The check arm exists only in `pdl-check` builds (src/pdl.rs `CHECK_BUILT`).
        let full: &[Mode] = if crate::pdl::CHECK_BUILT {
            &[Mode::Off, Mode::On, Mode::Check, Mode::Off]
        } else {
            &[Mode::Off, Mode::On, Mode::Off]
        };
        let arms: &[Mode] = if racecheck { &[Mode::Check] } else { full };
        let both = [&short, &long];
        let prompts = if racecheck { &both[..1] } else { &both[..] };
        let result = (|| -> Result<()> {
            for &ids in prompts {
                // One discarded control pass first (as cuda_e2e_decode_graph_identity
                // on main, session Q): the first request after `Model::open` computes
                // the prompt cold without the server's boot warm-up and its greedy
                // text can differ from every later, restored pass (session R: arm On
                // differed at token 64 from that first Off pass, 259 vs 217 steps).
                if !racecheck {
                    run(&mut model, ids, Mode::Off)?;
                }
                let mut control = None;
                for &arm in arms {
                    let (out, target, steps, pdl) = run(&mut model, ids, arm)?;
                    ensure!(steps >= min_steps, "{} tokens, arm {arm:?}: {steps} decode steps (want >= {min_steps}; \
                        raise WW_TEST_PDL_TOKENS)", ids.len());
                    ensure!(arm.on() == (pdl > 0), "{} tokens, arm {arm:?}: {pdl} PDL launches", ids.len());
                    let (c_out, c_target) = control.get_or_insert_with(|| (out.clone(), target.clone()));
                    ensure!(out == *c_out, "{} tokens, arm {arm:?}: committed tokens differ (first at {:?})",
                        ids.len(), out.iter().zip(c_out.iter()).position(|(a, b)| a != b));
                    ensure!(target == *c_target, "{} tokens, arm {arm:?}: target attention snapshot differs", ids.len());
                }
            }
            Ok(())
        })();
        rf::PDL.set(None);
        result
    }

    /// `WW_DECODE_FUSE` end to end on the checkpoint
    /// (docs/notes/planning-gap-round2-2026-12-13.md §8): the PDL test's two
    /// greedy reasoning requests (~2k and ~34k prompt tokens) on one model,
    /// arms flipped through the runtime cells between requests as the warm
    /// bracket does: off / prep / hop / entry / prep,hop,entry with `WW_PDL`
    /// on, then prep,hop,entry and off with `WW_PDL` off. Every arm must
    /// commit the control's tokens over at least 200 decode steps and leave
    /// the control's target attention snapshot; each armed group must have
    /// saved launches (non-vacuity: its `/metrics` counter grew) and every
    /// unarmed one none. Needs the production decode path exported (hop
    /// fusion with the direct TP return, the HC side stream, the resident
    /// MoE, `WW_QKV_PREP_FUSE=1`; tools/test_gpu.sh, decode-fuse section).
    /// `WW_TEST_PDL_TOKENS` sets the output budget here too (default 1200).
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production decode flags (tools/test_gpu.sh, decode-fuse section)"]
    fn cuda_decode_fuse_identity() -> Result<()> {
        use crate::decode_fuse::{ENTRY, HOP, PREP};
        use crate::pdl::Mode;
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        ensure!(
            short.len() > 1200 && (33_500..40_000).contains(&long.len()),
            "prompts {} / {} tokens (want > 1,200 and 33,500..40,000)",
            short.len(),
            long.len()
        );
        let max_tokens =
            crate::env::int_or("WW_TEST_PDL_TOKENS", 1200) as usize;
        let min_steps = 200;
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        let saved = || {
            crate::decode_fuse::stats().map_or([0; 3], |s| {
                [s.decode_fuse_prep_launches, s.decode_fuse_hop_launches, s.decode_fuse_entry_launches]
            })
        };
        let run = |model: &mut Model, ids: &[u32], mask: u32, pdl: Mode| -> Result<(Vec<u32>, Vec<u8>, usize, [u64; 3])> {
            rf::DECODE_FUSE.set(Some(u64::from(mask)));
            rf::PDL.set(Some(pdl.code()));
            let before = saved();
            let mut s = model.start_request(ids.to_vec(), max_tokens, 0.)?;
            let (mut out, mut steps) = (Vec::new(), 0usize);
            while !s.finished {
                steps += usize::from(!s.is_prefill());
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
            }
            let pos = s.pos;
            let target = s.cache.encode_snapshot(pos)?;
            let after = saved();
            let delta = [after[0] - before[0], after[1] - before[1], after[2] - before[2]];
            eprintln!(
                "decode fuse arm {} pdl {pdl:?} ({} prompt tokens): {} tokens, {steps} steps, pos {pos}, saved prep {} \
                 hop {} entry {} ({:.1} / {:.1} / {:.1} per step)",
                crate::decode_fuse::names(mask), ids.len(), out.len(), delta[0], delta[1], delta[2],
                delta[0] as f64 / steps.max(1) as f64, delta[1] as f64 / steps.max(1) as f64,
                delta[2] as f64 / steps.max(1) as f64
            );
            Ok((out, target, steps, delta))
        };
        let all = PREP | HOP | ENTRY;
        let arms = [
            (0, Mode::On),
            (PREP, Mode::On),
            (HOP, Mode::On),
            (ENTRY, Mode::On),
            (all, Mode::On),
            (all, Mode::Off),
            (0, Mode::Off),
        ];
        let result = (|| -> Result<()> {
            for ids in [&short, &long] {
                // One discarded control pass first (see cuda_pdl_decode_identity).
                run(&mut model, ids, 0, Mode::On)?;
                let mut control = None;
                for &(mask, pdl) in &arms {
                    let (out, target, steps, delta) = run(&mut model, ids, mask, pdl)?;
                    let arm = format!("{} tokens, arm {} pdl {pdl:?}", ids.len(), crate::decode_fuse::names(mask));
                    ensure!(steps >= min_steps, "{arm}: {steps} decode steps (want >= {min_steps}; raise WW_TEST_PDL_TOKENS)");
                    for (bit, n, name) in [(PREP, delta[0], "prep"), (HOP, delta[1], "hop"), (ENTRY, delta[2], "entry")] {
                        ensure!((mask & bit != 0) == (n > 0), "{arm}: {name} saved {n} launches");
                    }
                    let (c_out, c_target) = control.get_or_insert_with(|| (out.clone(), target.clone()));
                    ensure!(out == *c_out, "{arm}: committed tokens differ (first at {:?})",
                        out.iter().zip(c_out.iter()).position(|(a, b)| a != b));
                    ensure!(target == *c_target, "{arm}: target attention snapshot differs");
                }
            }
            Ok(())
        })();
        rf::DECODE_FUSE.set(None);
        rf::PDL.set(None);
        result
    }

    /// Review R1 (docs/notes/code-review-runtime-2026-12-13.md) on the
    /// checkpoint with the production decode path (hop fusion with the
    /// collect channel in flag mode, `WW_DECODE_FUSE=hop`): the last MoE
    /// collect wait of one decode step is forced to spin to its bound
    /// (`ds_hop_test_stall_wait`, as if its signal were lost). That step must
    /// fail with no tokens, through the late check when the stalled wait was
    /// the step's last; the next request on the same model must complete on
    /// the fallback path (the timeout used to fail the next healthy step
    /// instead). Run with a short bound, `WW_HOP_FUSION_TIMEOUT_MS=200`
    /// (tools/test_gpu.sh, decode-fuse section).
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs and the production decode flags (tools/test_gpu.sh, decode-fuse section)"]
    fn cuda_hop_late_timeout_fails_its_own_step() -> Result<()> {
        use crate::hop::test_ffi::{ds_hop_test_seq, ds_hop_test_stall_wait, ds_hop_test_stalled_waits};
        use crate::hop::KIND_COLLECT;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let req = serde_json::json!({
            "messages": [{"role": "user", "content":
                "List the platforms of a small railway station and say which trains stop at each. Think it through first."}],
            "reasoning_effort": "high"
        });
        let (chat, _, _) = crate::chat::render(&req)?;
        let ids = chat.encode(&tok, &plain, None)?;
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        ensure!(
            crate::hop::channel_enabled(crate::hop::Channel::Collect),
            "needs WW_HOP_FUSION with collect (export the production decode flags)"
        );
        let collects = || ds_hop_test_seq(0, KIND_COLLECT) + ds_hop_test_seq(1, KIND_COLLECT);
        let timeouts = || crate::hop::stats().map_or(0, |s| s.hop_fusion_timeouts);
        let mut s = model.start_request(ids.clone(), 256, 0.)?;
        while s.is_prefill() {
            model.step_batch(&mut [&mut s]).pop().context("missing step")??;
        }
        let mut failed = None;
        for _ in 0..16 {
            ensure!(!s.finished, "the request finished before a stalled step");
            // An unarmed step: how many collect waits one decode step issues.
            let before = collects();
            model.step_batch(&mut [&mut s]).pop().context("missing step")??;
            let per_step = collects() - before;
            if per_step == 0 {
                continue;
            }
            // The armed step: its last collect wait spins to the bound.
            let (stalled, before, timed_out) = (ds_hop_test_stalled_waits(), collects(), timeouts());
            ds_hop_test_stall_wait(KIND_COLLECT, per_step - 1);
            let result = model.step_batch(&mut [&mut s]).pop().context("missing step")?;
            ds_hop_test_stall_wait(-1, 0);
            if ds_hop_test_stalled_waits() == stalled {
                // The step issued fewer waits (a fallback width): unarmed, try again.
                ensure!(result.is_ok(), "an unarmed step failed: {:#}", result.err().unwrap());
                continue;
            }
            failed = Some((result, collects() - before == per_step, timeouts() - timed_out));
            break;
        }
        let (result, last, counted) = failed.context("no decode step issued collect waits (is hop fusion on?)")?;
        let err = match result {
            Ok(step) => anyhow::bail!("the stalled step returned {} tokens instead of failing", step.tokens.len()),
            Err(e) => format!("{e:#}"),
        };
        eprintln!("stalled step: {err} (last wait of the step: {last}, timeouts counted {counted})");
        // A spin folded into a consumer counts once per timed-out CTA
        // (docs/notes/decode-fuse-2026-12-13-review.md, F5).
        ensure!(counted >= 1, "no poller timeout counted");
        ensure!(err.contains("poller timeout"), "unexpected error: {err}");
        ensure!(!last || err.contains("found after the read-back"), "the last wait's timeout was not found late: {err}");
        drop(s);
        // Fusion is off now; the next request runs on the fallback path and completes.
        let mut s = model.start_request(ids, 64, 0.)?;
        let mut out = Vec::new();
        while !s.finished {
            out.extend(model.step_batch(&mut [&mut s]).pop().context("missing step")??.tokens);
        }
        ensure!(!out.is_empty(), "the request after the timeout returned no tokens");
        Ok(())
    }

    /// `WW_RESIDENT_DISPATCH` end to end on the checkpoint
    /// (docs/notes/resident-dispatch-2026-12-13.md): the PDL test's two greedy
    /// reasoning requests (~2k and ~34k prompt tokens) on one model, arms
    /// flipped through the runtime cells between requests as the warm bracket
    /// does: off / on / on with forced misses / off with forced misses / on
    /// with forced misses and `WW_DECODE_FUSE=hop` (production) / on with every
    /// `WW_DECODE_FUSE` group / off. A forced-miss arm evicts every
    /// unpinned backbone expert slot on both devices before the request and
    /// every 8 decode steps, so the dispatched layers read those experts from
    /// pinned host memory (and the waiting path uploads them). Every arm must
    /// commit the control's tokens over at least 200 decode steps and leave
    /// the control's target attention snapshot; the "on" arms must have
    /// dispatched layers (non-vacuity) and the "off" arms none; the forced-miss
    /// "on" arm must have served routes from host memory and started
    /// promotions; no arm may leave a route unserved. Needs the pinned hot set,
    /// the cold plan and the production decode path exported (tools/test_gpu.sh,
    /// resident dispatch section). `WW_TEST_PDL_TOKENS` sets the output budget.
    #[test]
    #[ignore = "requires WW_TEST_PACK, both inference GPUs, WW_HOT_PIN=1 + WW_COLD_PLAN and the production decode flags (tools/test_gpu.sh, resident dispatch section)"]
    fn cuda_resident_dispatch_identity() -> Result<()> {
        use crate::decode_fuse::{ENTRY, HOP, PREP};
        use crate::pdl::Mode;
        use crate::runtime_flags as rf;
        ensure!(
            crate::env::var("CUDA_VISIBLE_DEVICES")?.split(',').count() == 2,
            "mask both inference GPUs"
        );
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let tok = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut plain = tok.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let prompt = |notes: usize| -> Result<Vec<u32>> {
            let mut text = String::new();
            for i in 0..notes {
                text.push_str(&format!(
                    "Note {i}: the {} train leaves platform {} at {}:{:02} and stops {} times. ",
                    ["red", "blue", "green", "grey"][i % 4],
                    i % 9 + 1,
                    6 + i % 14,
                    (i * 7) % 60,
                    i % 5 + 2
                ));
            }
            let req = serde_json::json!({
                "messages": [{"role": "user", "content": format!(
                    "{text}\nWhich trains stop more than four times, and which platform is busiest? Think it through step by step, then answer."
                )}],
                "reasoning_effort": "high"
            });
            let (chat, _, _) = crate::chat::render(&req)?;
            chat.encode(&tok, &plain, None)
        };
        let short = prompt(160)?;
        let long = prompt(1_550)?;
        ensure!(
            short.len() > 1200 && (33_500..40_000).contains(&long.len()),
            "prompts {} / {} tokens (want > 1,200 and 33,500..40,000)",
            short.len(),
            long.len()
        );
        let max_tokens =
            crate::env::int_or("WW_TEST_PDL_TOKENS", 1200) as usize;
        let min_steps = 200;
        let mut model = Model::open(&pack, &tok, [0, 1], 40_960, 2048)?;
        // (dispatch on, forced misses, decode fuse mask)
        type Arm = (bool, bool, u32);
        let evict = |model: &mut Model| -> Result<usize> {
            let mut n = 0;
            for device in [0, 1] {
                n += crate::moe::evict_unpinned_for_test(&mut model.rt, device, usize::MAX)?;
            }
            Ok(n)
        };
        let run = |model: &mut Model, ids: &[u32], (on, misses, fuse): Arm| -> Result<(Vec<u32>, Vec<u8>, usize, [u64; 4])> {
            rf::RESIDENT_DISPATCH.set(Some(u64::from(on)));
            rf::DECODE_FUSE.set(Some(u64::from(fuse)));
            rf::PDL.set(Some(Mode::On.code()));
            let before = crate::moe::resident_dispatch_counters();
            let mut evicted = if misses { evict(model)? } else { 0 };
            let mut s = model.start_request(ids.to_vec(), max_tokens, 0.)?;
            let (mut out, mut steps) = (Vec::new(), 0usize);
            while !s.finished {
                let decoding = !s.is_prefill();
                steps += usize::from(decoding);
                if misses && decoding && steps % 8 == 0 {
                    evicted += evict(model)?;
                }
                let step = model.step_batch(&mut [&mut s]).pop().context("missing step")??;
                out.extend(step.tokens);
            }
            let pos = s.pos;
            let target = s.cache.encode_snapshot(pos)?;
            let after = crate::moe::resident_dispatch_counters();
            let delta = [after.0 - before.0, after.1 - before.1, after.2 - before.2, after.3 - before.3];
            eprintln!(
                "resident dispatch arm on {on} misses {misses} fuse {} ({} prompt tokens): {} tokens, {steps} steps, \
                 pos {pos}, {evicted} slots evicted; dispatched layers {} ({:.1} per step), host-served routes {}, \
                 promotions {}, unserved {}",
                crate::decode_fuse::names(fuse), ids.len(), out.len(), delta[0],
                delta[0] as f64 / steps.max(1) as f64, delta[1], delta[2], delta[3]
            );
            Ok((out, target, steps, delta))
        };
        let all = PREP | HOP | ENTRY;
        // Review: production runs `WW_DECODE_FUSE=hop`; its arm (with forced
        // misses) comes before the all-groups arm.
        let arms: [Arm; 7] = [
            (false, false, 0),
            (true, false, 0),
            (true, true, 0),
            (false, true, 0),
            (true, true, HOP),
            (true, false, all),
            (false, false, 0),
        ];
        let result = (|| -> Result<()> {
            for ids in [&short, &long] {
                // One discarded control pass first (see cuda_pdl_decode_identity).
                run(&mut model, ids, (false, false, 0))?;
                let mut control = None;
                for &arm in &arms {
                    let (on, misses, fuse) = arm;
                    let (out, target, steps, delta) = run(&mut model, ids, arm)?;
                    // Review: arms flip the flag with promotions still in
                    // flight; the waiting path must land them, not upload a
                    // second slot for the same key.
                    for device in [0, 1] {
                        crate::moe::residency_consistent_for_test(&mut model.rt, device)?;
                    }
                    let name = format!(
                        "{} tokens, arm on {on} misses {misses} fuse {}",
                        ids.len(),
                        crate::decode_fuse::names(fuse)
                    );
                    ensure!(steps >= min_steps, "{name}: {steps} decode steps (want >= {min_steps}; raise WW_TEST_PDL_TOKENS)");
                    ensure!(on == (delta[0] > 0), "{name}: {} dispatched layers", delta[0]);
                    ensure!(delta[3] == 0, "{name}: {} unserved routes", delta[3]);
                    if on && misses {
                        ensure!(delta[1] > 0 && delta[2] > 0, "{name}: forced misses not served from host memory \
                            ({} routes, {} promotions)", delta[1], delta[2]);
                    }
                    let (c_out, c_target) = control.get_or_insert_with(|| (out.clone(), target.clone()));
                    ensure!(out == *c_out, "{name}: committed tokens differ (first at {:?})",
                        out.iter().zip(c_out.iter()).position(|(a, b)| a != b));
                    ensure!(target == *c_target, "{name}: target attention snapshot differs");
                }
            }
            Ok(())
        })();
        rf::RESIDENT_DISPATCH.set(None);
        rf::DECODE_FUSE.set(None);
        rf::PDL.set(None);
        result
    }

    #[test]
    fn speculative_line_is_unchanged_without_the_solo_width() {
        let mut stats = DraftStats::default();
        stats.record(ProposalSource::Learned, 9, 6);
        stats.record_solo(ProposalSource::Learned, 9, 6);
        stats.record(ProposalSource::Learned, 7, 4);
        stats.record_solo(ProposalSource::Lookup, 30, 20);
        assert_eq!(
            DraftStats::line("learned", &stats.learned, None),
            "speculative source=learned rounds=2 proposed=16 accepted=10"
        );
        assert_eq!(
            DraftStats::line("learned", &stats.learned, Some((9, &stats.learned_solo))),
            "speculative source=learned rounds=2 proposed=16 accepted=10 \
             solo_width=9 solo_rounds=1 solo_proposed=9 solo_accepted=6"
        );
    }

    /// The tree suffix appears on the learned line only once a tree was
    /// attempted (fired or skipped); the line is unchanged otherwise.
    #[test]
    fn speculative_line_gets_the_tree_suffix_only_when_used() -> Result<()> {
        let mut stats = DraftStats::default();
        stats.record(ProposalSource::Learned, 0, 0);
        assert!(stats.tree.is_empty());
        let tree = spec_tree::Layout::new(1, vec![vec![5], vec![7]])?;
        stats.tree.add(&spec_tree::Walk { root: 7, branch: Some(1), accepted: 1, next: 9 }, &tree);
        stats.tree.skip(spec_tree::Skip::Parity);
        let line = DraftStats::line("learned", &stats.learned, None) + &stats.tree.suffix();
        assert_eq!(
            line,
            "speculative source=learned rounds=1 proposed=0 accepted=0 tree fired=1 c1=0 c2=1 child=0 later=0 extra=1 rows=2 skipped=1"
        );
        Ok(())
    }

    #[test]
    fn learned_attempt_with_zero_confident_rows_counts_as_a_draft_round() {
        let mut stats = DraftStats::default();
        stats.record(ProposalSource::Learned, 0, 0);
        stats.record(ProposalSource::Learned, 5, 3);
        stats.record(ProposalSource::Lookup, 8, 4);
        stats.record(ProposalSource::Target, 0, 0);
        assert_eq!(
            (
                stats.learned.rounds,
                stats.learned.proposed,
                stats.learned.accepted
            ),
            (2, 5, 3)
        );
        assert_eq!(
            (
                stats.lookup.rounds,
                stats.lookup.proposed,
                stats.lookup.accepted
            ),
            (1, 8, 4)
        );
    }

    #[test]
    fn speculative_acceptance_draws_once_per_position_until_mismatch_or_eos() -> Result<()> {
        let proposed = [3, 5, 7];
        for (draws, expected) in [
            (vec![2], (0, 2)),
            (vec![3, 2], (1, 2)),
            (vec![3, 5, 8], (2, 8)),
            (vec![3, 5, 7, 9], (3, 9)),
            (vec![3, 1], (1, 1)),
        ] {
            let mut seen = Vec::new();
            assert_eq!(
                verify_proposals(&proposed, |row| {
                    seen.push(row);
                    Ok(draws[row])
                })?,
                expected
            );
            assert_eq!(seen, (0..draws.len()).collect::<Vec<_>>());
        }
        assert_eq!(verify_proposals(&[3, 1], |row| Ok([3, 1][row]))?, (1, 1));
        assert_eq!(verify_proposals(&[], |_| Ok(0))?, (0, 0));
        Ok(())
    }
}
