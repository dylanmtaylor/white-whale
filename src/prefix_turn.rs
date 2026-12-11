//! `WW_PREFIX_TURN_STEPS=1` (default off): turn-boundary tail steps
//! (docs/notes/turn-ttft-sub-grid-2026-12-11.md, option 1, and its review).
//!
//! Cold prefill of a prompt ends a step at every chunk multiple up to its
//! last full chunk (`last_compute`), then runs `[last_compute, last_prefix)`
//! as one step. An agent's next, longer prompt P_k+1 therefore can not restore
//! the snapshot its previous request P_k stored at P_k's `last_prefix` (=
//! P_k's generation prompt, `<｜Assistant｜><think>`): that position lies
//! inside P_k+1's single tail step, and a restore is identical to cold only
//! at a cold step end (round 55).
//!
//! With this flag cold prefill also ends a step ("clip") at assistant starts
//! inside the last chunk: B = floor64(index of the token after
//! `<｜Assistant｜>`), chosen greedily from `last_compute` with a minimum gap
//! (`WW_PREFIX_TURN_MIN_GAP`, default 1,024 rows), strictly between
//! `last_compute` and `last_prefix`. P_k's `last_prefix` is exactly its last
//! assistant start, so in P_k+1 it is a clip (when the gap allows), the
//! steps below it are the same greedy clips over the same tokens, and P_k+1
//! restores it and recomputes only P_k's output plus the new message.
//!
//! - Clips are **horizons** (step ends, decoder tail kept, DSpark observed)
//!   but **not store points**: they live in `Session::clips`, apart from
//!   `Session::points`, which every store, share extent and pin decision
//!   reads. The snapshot restored at a clip is the one P_k stored at its own
//!   `last_prefix` (already stored today).
//! - Prefix-stable: whether B is a clip depends only on the tokens before B
//!   and the chunk multiple below it, so every prompt sharing a prefix runs the
//!   same steps up to its last clip.
//! - Namespace: a turn-step state differs from a one-step tail wherever clips
//!   exist, so the snapshot keys gain a component (`namespace`, with the
//!   gap); a value flip never restores across schedules.
//! - Needs an active `WW_PREFIX_GRID` (the grid's identity conditions).
//! - Runtime-switchable through `/admin/flags`, idle engine only (no resident
//!   or waiting session): the model adopts the new value at its next
//!   admission (`Model::sync_turn_steps`), so every session runs, stores and
//!   restores under one schedule and namespace.
use anyhow::{bail, ensure, Context, Result};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};

use crate::prefix::PREFIX_BLOCK_TOKENS;

/// `WW_PREFIX_TURN_MIN_GAP` default (rows between consecutive clips, and from
/// `last_compute` to the first one).
pub(crate) const MIN_GAP_DEFAULT: usize = 1024;
/// At least 128: every clip step then has >= 128 rows (the DSpark window is
/// fully observed in the step ending at a clip).
pub(crate) const MIN_GAP_MIN: usize = 128;
/// The largest prefill chunk (`Model::open`).
pub(crate) const MIN_GAP_MAX: usize = 16384;
/// The chat template's assistant-turn control token (src/chat.rs `ASSISTANT`).
pub(crate) const ASSISTANT: &str = "<｜Assistant｜>";

pub(crate) fn parse_on(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_TURN_STEPS must be 0 or 1, got {other:?}"),
    }
}

pub(crate) fn parse_gap(v: Option<&str>) -> Result<usize> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(MIN_GAP_DEFAULT),
        Some(v) => {
            ensure!(!v.starts_with('+'), "WW_PREFIX_TURN_MIN_GAP must be an integer, got {v:?}");
            let n: usize = v.parse().with_context(|| format!("WW_PREFIX_TURN_MIN_GAP must be an integer, got {v:?}"))?;
            ensure!(
                (MIN_GAP_MIN..=MIN_GAP_MAX).contains(&n),
                "WW_PREFIX_TURN_MIN_GAP must be between {MIN_GAP_MIN} and {MIN_GAP_MAX}, got {n}"
            );
            Ok(n)
        }
    }
}

/// `/admin/flags` validators and cell codes (src/runtime_flags.rs).
pub(crate) fn valid_on(v: &str) -> bool {
    matches!(v, "0" | "1")
}
pub(crate) fn valid_gap(v: &str) -> bool {
    parse_gap(Some(v)).is_ok()
}
pub(crate) fn encode_gap(v: Option<&str>) -> u64 {
    parse_gap(v).unwrap_or(MIN_GAP_DEFAULT) as u64
}

/// The boot values (environment), parsed once.
fn boot() -> (bool, usize) {
    static BOOT: OnceLock<(bool, usize)> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        (
            parse_on(var("WW_PREFIX_TURN_STEPS").as_deref()).unwrap_or(false),
            parse_gap(var("WW_PREFIX_TURN_MIN_GAP").as_deref()).unwrap_or(MIN_GAP_DEFAULT),
        )
    })
}

/// Fail the boot on a bad value (`Model::open`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_on(var("WW_PREFIX_TURN_STEPS").as_deref())?;
    parse_gap(var("WW_PREFIX_TURN_MIN_GAP").as_deref())?;
    Ok(())
}

/// The requested setting now: `None` = off, else the minimum gap. A runtime
/// change (`/admin/flags`) wins over the environment.
pub(crate) fn requested() -> Option<usize> {
    let (on, gap) = boot();
    let on = crate::runtime_flags::PREFIX_TURN_STEPS.flag().unwrap_or(on);
    let gap = crate::runtime_flags::PREFIX_TURN_MIN_GAP.get().map_or(gap, |v| v as usize);
    on.then_some(gap)
}

/// The snapshot-key component of a turn-step schedule with gap `min_gap`
/// (`PrefixCache::keys_at`). Absent when the flag is off: keys unchanged.
pub(crate) fn namespace(min_gap: usize) -> Vec<u8> {
    let mut out = b"turn-boundary tail steps v1, min gap ".to_vec();
    out.extend_from_slice(&(min_gap as u64).to_le_bytes());
    out
}

/// `WW_IDLE_OWN_OUTPUT` (src/own_output.rs): the extra key component of a
/// turn-step schedule that also clips at assistant ends (`clips_with` with
/// an end token). Appended after `namespace(gap)`; absent without end clips,
/// so turn-step keys are unchanged while the flag is off.
pub(crate) const ENDS_NAMESPACE: &[u8] = b", assistant-end clips v1";

/// The clips of a prompt (`ids` = the whole prompt): ascending positions
/// strictly between `last_compute` and `last_prefix`, each the 64-token block
/// of an assistant start (`floor64(j + 1)` for `ids[j] == assistant`), the
/// first at least `min_gap` above `last_compute` and each next at least
/// `min_gap` above the previous clip. Empty for prompts without an assistant
/// start in their last chunk (single-turn prompts: their only one is their
/// own generation prompt at `last_prefix`).
#[cfg_attr(not(test), allow(dead_code))] // the engine calls `clips_with`
pub(crate) fn clips(ids: &[u32], chunk: usize, min_gap: usize, assistant: u32) -> Vec<usize> {
    clips_with(ids, chunk, min_gap, assistant, None)
}

/// `clips` with assistant **ends** as candidates too (`WW_IDLE_OWN_OUTPUT`,
/// src/own_output.rs): with `end = Some(eos)` a token `ids[j] == eos`
/// (`<｜end▁of▁sentence｜>`, which the chat template writes after every
/// assistant message of the history) proposes the same position
/// `floor64(j + 1)` an assistant start does. Starts and ends form one
/// ascending candidate list and the greedy gap rule runs over their union,
/// so the selection stays prefix-stable (each candidate depends only on the
/// tokens before it). `end = None`: exactly `clips`.
pub(crate) fn clips_with(ids: &[u32], chunk: usize, min_gap: usize, assistant: u32, end: Option<u32>) -> Vec<usize> {
    let len = ids.len();
    if len == 0 || chunk == 0 {
        return Vec::new();
    }
    let last_compute = (len - 1) / chunk * chunk;
    let last_prefix = (len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
    let mut previous = last_compute;
    let mut out = Vec::new();
    // B > last_compute needs j + 1 >= last_compute + 64 > last_compute.
    for (j, &id) in ids.iter().enumerate().skip(last_compute) {
        if id != assistant && Some(id) != end {
            continue;
        }
        let at = (j + 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        if at >= last_prefix {
            break;
        }
        if at > last_compute && at >= previous + min_gap {
            out.push(at);
            previous = at;
        }
    }
    out
}

/// `/metrics` `prefix_grid.turn_*` (src/prefix.rs `grid::stats`): the gap in
/// effect (0 = off) and the clip steps cold prefill ran.
static ACTIVE_GAP: AtomicU64 = AtomicU64::new(0);
static CLIPS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn publish(gap: Option<usize>) {
    ACTIVE_GAP.store(gap.unwrap_or(0) as u64, Relaxed);
}
pub(crate) fn active_gap() -> u64 {
    ACTIVE_GAP.load(Relaxed)
}
/// A prompt admitted with `n` clips above its restore point (the clip steps
/// it will run).
pub(crate) fn record_clips(n: usize) {
    CLIPS.fetch_add(n as u64, Relaxed);
}
pub(crate) fn clips_run() -> u64 {
    CLIPS.load(Relaxed)
}

#[cfg(test)]
#[path = "prefix_turn_tests.rs"]
mod planner_tests;

#[cfg(test)]
mod tests {
    use super::*;

    const A: u32 = 7;

    /// A prompt of `len` filler tokens with an assistant start (the token
    /// after `<｜Assistant｜>`) at each of `starts`.
    pub(crate) fn prompt(len: usize, starts: &[usize]) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..len as u32).map(|i| 1000 + i % 5000).collect();
        for &s in starts {
            ids[s - 1] = A;
        }
        ids
    }

    #[test]
    fn parse_values() {
        assert!(!parse_on(None).unwrap());
        assert!(!parse_on(Some("0")).unwrap());
        assert!(!parse_on(Some("")).unwrap());
        assert!(parse_on(Some("1")).unwrap());
        assert!(parse_on(Some("yes")).is_err());
        assert!(parse_on(Some("2")).is_err());
        assert_eq!(parse_gap(None).unwrap(), 1024);
        assert_eq!(parse_gap(Some("")).unwrap(), 1024);
        assert_eq!(parse_gap(Some("512")).unwrap(), 512);
        assert_eq!(parse_gap(Some("128")).unwrap(), 128);
        assert_eq!(parse_gap(Some("16384")).unwrap(), 16384);
        for bad in ["127", "16385", "0", "-1", "+512", "1k", "1.5"] {
            assert!(parse_gap(Some(bad)).is_err(), "{bad}");
            assert!(!valid_gap(bad), "{bad}");
        }
        assert!(valid_on("0") && valid_on("1") && !valid_on("") && !valid_on("true"));
        assert_eq!(encode_gap(None), 1024);
        assert_eq!(encode_gap(Some("2048")), 2048);
    }

    #[test]
    fn namespace_includes_the_gap() {
        assert_ne!(namespace(1024), namespace(512));
        assert_eq!(namespace(1024), namespace(1024));
    }

    #[test]
    fn clips_are_assistant_starts_between_last_compute_and_last_prefix() {
        let chunk = 12288;
        // 40k prompt: last_compute 36,864, last_prefix 39,936.
        let ids = prompt(40_000, &[1000, 30_000, 37_000, 37_500, 38_100, 39_990]);
        // 37,000 -> 36,992 (only 128 above last_compute: below the gap),
        // 38,100 -> 38,080 (1,216 above: a clip), 39,990 -> 39,936 = last_prefix (excluded).
        assert_eq!(clips(&ids, chunk, 1024, A), [38_080]);
        assert_eq!(clips(&ids, chunk, 128, A), [36_992, 37_440, 38_080]);
        // Below last_compute: never (the chunk grid covers those).
        assert!(clips(&prompt(40_000, &[30_000]), chunk, 128, A).is_empty());
        // A single-turn prompt: its only assistant start is its own generation prompt.
        let single = prompt(40_000, &[39_999]);
        assert!(clips(&single, chunk, 128, A).is_empty());
        // Under one chunk: last_compute = 0.
        assert_eq!(clips(&prompt(9000, &[2000, 2100, 5000, 8999]), chunk, 1024, A), [1984, 4992]);
        // Empty / degenerate.
        assert!(clips(&[], chunk, 1024, A).is_empty());
        assert!(clips(&ids, 0, 1024, A).is_empty());
    }

    /// Prefix stability: the clips of a longer prompt below any position X
    /// are the clips of every prompt sharing its first X tokens that also
    /// has X below its own `last_prefix` and the same `last_compute`.
    #[test]
    fn clips_are_prefix_stable() {
        let chunk = 12288;
        let long = prompt(48_000, &[37_100, 37_300, 38_500, 40_000, 41_234, 43_000, 47_000]);
        for gap in [128, 512, 1024, 2048] {
            let full = clips(&long, chunk, gap, A);
            for cut in (36_865..48_000).step_by(97) {
                let short = clips(&long[..cut], chunk, gap, A);
                let last_prefix = (cut - 1) / 64 * 64;
                let expect: Vec<usize> = full.iter().copied().filter(|&c| c < last_prefix).collect();
                assert_eq!(short, expect, "gap {gap} cut {cut}");
            }
        }
    }

    /// The chain the design relies on: P_k's `last_prefix` (its own last
    /// assistant start) is a clip of the next, longer prompt whenever it is
    /// at least the gap above the previous clip (or `last_compute`).
    #[test]
    fn previous_last_prefix_is_a_clip_of_the_next_prompt() {
        let chunk = 12288;
        // Turn k ends with `<｜Assistant｜><think>` at 38,500..38,502.
        let p_k = prompt(38_502, &[38_501]);
        let last_prefix_k = (p_k.len() - 1) / 64 * 64;
        assert_eq!(last_prefix_k, 38_464);
        // The next prompt: P_k + output + tool result + a new generation prompt.
        let mut next = p_k.clone();
        next.extend((0..700).map(|i| 2000 + i));
        next.extend([A, 9]);
        assert_eq!(clips(&next, chunk, 1024, A), [last_prefix_k]);
        assert!(clips(&p_k, chunk, 1024, A).is_empty());
    }
}
