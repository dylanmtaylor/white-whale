//! Own-output reuse: the next turn of an agent conversation restores past
//! the response the engine just generated instead of recomputing it as
//! prompt (docs/notes/turn-ttft-floor-and-own-output-2026-12-11.md, section
//! 2). Two independent options, both default off:
//!
//! - **(b) `WW_IDLE_OWN_OUTPUT` = `0` | `1` | `solo`: exact re-prefill at
//!   idle.** Needs `WW_PREFIX_TURN_STEPS` in effect. The turn-step schedule
//!   also clips at assistant **ends** (`prefix_turn::clips_with`: the block
//!   of the token after `<｜end▁of▁sentence｜>`), and a foreground prompt
//!   stores a snapshot at every end clip it passes. When a response
//!   finishes, its token ids are rendered as the chat template re-sends them
//!   (`virtual_next`: prompt + output, `</think>` when the output stopped
//!   inside the thinking segment, `<｜end▁of▁sentence｜>`, `<｜User｜>`), and
//!   the engine prefills that at idle on the cold prompt schedule
//!   (`Model::idle_tool_step`, foreground step rule) up to the end block E,
//!   where it stores. The next prompt (same tokens up to E, a clip of its
//!   own cold schedule) restores at E: bit-exact with a cold prefill by the
//!   turn-step identity argument (the replay's steps are the next prompt's
//!   cold steps). `1` queues every finished response (run whenever no session
//!   is resident or waiting); `solo` only a response that finished alone
//!   (no other session resident or waiting) and drops pending replays at any
//!   admission (other clients never wait for a replay they did not cause).
//!   Idle-only flag: end clips change the cold schedule and the key
//!   namespace (`prefix_turn::ENDS_NAMESPACE`).
//!
//!   Round 3 (`Conversations`, `eligible`, `step_allowed`, `Budget`): every
//!   finish records its prediction under its conversation (identity: the
//!   prefix tier's key chain); the next admission compares the real prompt
//!   with it by key, replay or not, and moves the conversation to
//!   `matches` or `mismatches(n)`. A replay is queued only for a proven
//!   conversation (`WW_IDLE_OWN_OUTPUT_FIRST=1`: also before any re-send).
//!   A replay whose largest cold step exceeds `WW_IDLE_OWN_OUTPUT_STEP_ROWS`
//!   starts only while its conversation is alone (cold steps are never
//!   split: a split is another schedule), and one that would push the
//!   unconsumed replay snapshots above `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`
//!   percent of the RAM tier is skipped. With the flag on, a
//!   whitespace-only reasoning in a re-sent assistant turn renders as an
//!   empty one (src/chat.rs `blank_reasoning_as_empty`).
//!
//!   Round 4: a conversation whose first finished prompt already shows a
//!   re-sent reasoning in a tool-call turn of its history
//!   (`resent_reasoning_in_tool_turn`) is credited before any re-send was
//!   checked (`Standing::hinted`): its first finish replays, long steps
//!   included while alone, and its first checked re-send decides from there
//!   on. `WW_IDLE_OWN_OUTPUT_MAX_ROWS` defaults to 24,576.
//!
//!   Round 5: an exact re-send proves a conversation only when the predicted
//!   assistant turn carried a non-empty reasoning (`reasoned`): a turn
//!   generated with an empty reasoning is re-sent identically by a client
//!   that drops the reasoning (Codex), so its match is neutral (neither
//!   proof nor miss; `resends_neutral`). The scheduler starts no idle replay
//!   step while a generation request is between its arrival and the
//!   scheduler queue (src/api.rs `Preparing`, src/api/scheduler.rs).
//! - **(a) `WW_PREFIX_OWN_OUTPUT_KV` = `0` | `1`: decode-KV snapshot, a new
//!   output class.** When a response finishes, the decode-written state at
//!   its last fed position N (the KV rows above the request's last stored
//!   snapshot, all windows, the DSpark window) is stored in the RAM tier
//!   under its own key namespace (`OWN_NAMESPACE`; `PrefixCache::store_own`).
//!   A later prompt whose first N tokens are the same restores it
//!   (`PrefixCache::restore_own`) unless an exact restore reaches N's 64-token
//!   block (an exact (b) or clip snapshot wins). Decode kernels are not the
//!   prompt kernels, so the restored state is not what a cold prefill of the
//!   same tokens computes: the next turn's text can differ from a cold
//!   re-send. Quality-gated, not identity-gated. Every snapshot such a
//!   session stores later lives in a separate derived domain
//!   (`DERIVED_NAMESPACE`), so no exact lookup ever restores it. Read at
//!   admission (lookup, and whether the finish stores), so it switches at
//!   runtime without an idle engine.
use anyhow::{bail, ensure, Context, Result};
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};

use crate::prefix::{Key, PREFIX_BLOCK_TOKENS};

/// `WW_IDLE_OWN_OUTPUT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Replay {
    Off,
    /// Every finished response is replayed at idle.
    Any,
    /// Only a response that finished with no other session resident or
    /// waiting; pending replays are dropped at any admission.
    Solo,
}

pub(crate) fn parse_replay(v: Option<&str>) -> Result<Replay> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(Replay::Off),
        Some("1") => Ok(Replay::Any),
        Some("solo") => Ok(Replay::Solo),
        Some(other) => bail!("WW_IDLE_OWN_OUTPUT must be 0, 1 or solo, got {other:?}"),
    }
}
/// `/admin/flags` validator and cell code (0 off, 1 any, 2 solo).
pub(crate) fn valid_replay(v: &str) -> bool {
    matches!(v, "0" | "1" | "solo")
}
pub(crate) fn encode_replay(v: Option<&str>) -> u64 {
    match parse_replay(v).unwrap_or(Replay::Off) {
        Replay::Off => 0,
        Replay::Any => 1,
        Replay::Solo => 2,
    }
}
fn decode_replay(code: u64) -> Replay {
    match code {
        1 => Replay::Any,
        2 => Replay::Solo,
        _ => Replay::Off,
    }
}

/// `WW_IDLE_OWN_OUTPUT_MAX_ROWS` default: the most rows one replay may
/// prefill (from where its admission restored to its end block). Round 4:
/// 24,576 (was 16,384). An 8,192-token length stop whose next prompt crosses
/// a chunk multiple restores at the chunk multiple below the previous prompt
/// (session P: ~17.6k rows from 36,864), which 16,384 capped; two chunks hold
/// every such replay of a 12,288-row chunk. `WW_IDLE_OWN_OUTPUT_STEP_ROWS`
/// still decides, per cold step, whether a replay within the cap starts.
pub(crate) const MAX_ROWS_DEFAULT: usize = 24576;
pub(crate) const MAX_ROWS_MAX: usize = 524_288;

/// An unsigned integer setting `0..=max` (empty or unset = `default`).
fn parse_bounded(name: &str, v: Option<&str>, default: usize, max: usize) -> Result<usize> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(default),
        Some(v) => {
            ensure!(v.bytes().all(|b| b.is_ascii_digit()), "{name} must be an integer, got {v:?}");
            let n: usize = v.parse().with_context(|| format!("{name} must be an integer, got {v:?}"))?;
            ensure!(n <= max, "{name} must be between 0 and {max}, got {n}");
            Ok(n)
        }
    }
}

pub(crate) fn parse_max_rows(v: Option<&str>) -> Result<usize> {
    parse_bounded("WW_IDLE_OWN_OUTPUT_MAX_ROWS", v, MAX_ROWS_DEFAULT, MAX_ROWS_MAX)
}
pub(crate) fn valid_max_rows(v: &str) -> bool {
    parse_max_rows(Some(v)).is_ok() && !v.trim().is_empty() && v.trim() == v
}
pub(crate) fn encode_max_rows(v: Option<&str>) -> u64 {
    parse_max_rows(v).unwrap_or(MAX_ROWS_DEFAULT) as u64
}

/// `WW_IDLE_OWN_OUTPUT_FIRST` = `0` | `1`: replay a conversation's response
/// before a re-send of that conversation proved that its client re-sends
/// what the engine renders (`Conversations`). `0` (default): wait for proof.
pub(crate) fn parse_first(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_IDLE_OWN_OUTPUT_FIRST must be 0 or 1, got {other:?}"),
    }
}

/// `WW_IDLE_OWN_OUTPUT_STEP_ROWS` default: the largest replay step (rows)
/// that runs while another client may arrive during it (session N: 135-195
/// ms up to 896 rows, 1,243 ms at 12,288).
pub(crate) const STEP_ROWS_DEFAULT: usize = 1024;

pub(crate) fn parse_step_rows(v: Option<&str>) -> Result<usize> {
    parse_bounded("WW_IDLE_OWN_OUTPUT_STEP_ROWS", v, STEP_ROWS_DEFAULT, MAX_ROWS_MAX)
}
pub(crate) fn valid_step_rows(v: &str) -> bool {
    parse_step_rows(Some(v)).is_ok() && !v.trim().is_empty() && v.trim() == v
}
pub(crate) fn encode_step_rows(v: Option<&str>) -> u64 {
    parse_step_rows(v).unwrap_or(STEP_ROWS_DEFAULT) as u64
}

/// `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK` default: the percentage of the RAM
/// prefix tier that replay snapshots not yet used by their next turn, the
/// new replay's included, may occupy (`Budget`).
pub(crate) const RAM_WATERMARK_DEFAULT: usize = 50;

pub(crate) fn parse_watermark(v: Option<&str>) -> Result<usize> {
    parse_bounded("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", v, RAM_WATERMARK_DEFAULT, 100)
}
pub(crate) fn valid_watermark(v: &str) -> bool {
    parse_watermark(Some(v)).is_ok() && !v.trim().is_empty() && v.trim() == v
}
pub(crate) fn encode_watermark(v: Option<&str>) -> u64 {
    parse_watermark(v).unwrap_or(RAM_WATERMARK_DEFAULT) as u64
}

pub(crate) fn parse_kv(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_OWN_OUTPUT_KV must be 0 or 1, got {other:?}"),
    }
}

struct Boot {
    replay: Replay,
    max_rows: usize,
    first: bool,
    step_rows: usize,
    watermark: usize,
    kv: bool,
}

fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        Boot {
            replay: parse_replay(var("WW_IDLE_OWN_OUTPUT").as_deref()).unwrap_or(Replay::Off),
            max_rows: parse_max_rows(var("WW_IDLE_OWN_OUTPUT_MAX_ROWS").as_deref()).unwrap_or(MAX_ROWS_DEFAULT),
            first: parse_first(var("WW_IDLE_OWN_OUTPUT_FIRST").as_deref()).unwrap_or(false),
            step_rows: parse_step_rows(var("WW_IDLE_OWN_OUTPUT_STEP_ROWS").as_deref()).unwrap_or(STEP_ROWS_DEFAULT),
            watermark: parse_watermark(var("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK").as_deref())
                .unwrap_or(RAM_WATERMARK_DEFAULT),
            kv: parse_kv(var("WW_PREFIX_OWN_OUTPUT_KV").as_deref()).unwrap_or(false),
        }
    })
}

/// Fail the boot on a bad value (`Model::open`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_replay(var("WW_IDLE_OWN_OUTPUT").as_deref())?;
    parse_max_rows(var("WW_IDLE_OWN_OUTPUT_MAX_ROWS").as_deref())?;
    parse_first(var("WW_IDLE_OWN_OUTPUT_FIRST").as_deref())?;
    parse_step_rows(var("WW_IDLE_OWN_OUTPUT_STEP_ROWS").as_deref())?;
    parse_watermark(var("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK").as_deref())?;
    parse_kv(var("WW_PREFIX_OWN_OUTPUT_KV").as_deref())?;
    Ok(())
}

/// `WW_IDLE_OWN_OUTPUT` in effect: a runtime change (`/admin/flags`) wins.
pub(crate) fn replay_mode() -> Replay {
    crate::runtime_flags::IDLE_OWN_OUTPUT.get().map_or(boot().replay, decode_replay)
}
/// `WW_IDLE_OWN_OUTPUT_MAX_ROWS` in effect (0 = no cap).
pub(crate) fn max_rows() -> usize {
    crate::runtime_flags::IDLE_OWN_OUTPUT_MAX_ROWS.get().map_or(boot().max_rows, |v| v as usize)
}
/// `WW_IDLE_OWN_OUTPUT_FIRST` in effect.
pub(crate) fn first_on() -> bool {
    crate::runtime_flags::IDLE_OWN_OUTPUT_FIRST.flag().unwrap_or(boot().first)
}
/// `WW_IDLE_OWN_OUTPUT_STEP_ROWS` in effect (0 = no bound).
pub(crate) fn step_rows() -> usize {
    crate::runtime_flags::IDLE_OWN_OUTPUT_STEP_ROWS.get().map_or(boot().step_rows, |v| v as usize)
}
/// `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK` in effect (percent; 0 = no check).
pub(crate) fn ram_watermark() -> usize {
    crate::runtime_flags::IDLE_OWN_OUTPUT_RAM_WATERMARK.get().map_or(boot().watermark, |v| v as usize)
}
/// `WW_PREFIX_OWN_OUTPUT_KV` in effect.
pub(crate) fn kv_on() -> bool {
    crate::runtime_flags::PREFIX_OWN_OUTPUT_KV.flag().unwrap_or(boot().kv)
}

/// The chat-template control tokens the rendering of a finished response
/// needs (src/chat.rs). Any missing: (b) is inert.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tokens {
    pub assistant: Option<u32>,
    pub eos: Option<u32>,
    pub user: Option<u32>,
    pub open: Option<u32>,
    pub close: Option<u32>,
    /// `｜DSML｜`, the control token of every tool-call block (src/chat.rs
    /// `DSML`). Only the round 4 prompt proof reads it
    /// (`resent_reasoning_in_tool_turn`); missing: that proof is inert.
    pub dsml: Option<u32>,
}
impl Tokens {
    pub(crate) fn of(tok: &tokenizers::Tokenizer) -> Self {
        Self {
            assistant: tok.token_to_id("<｜Assistant｜>"),
            eos: tok.token_to_id("<｜end▁of▁sentence｜>"),
            user: tok.token_to_id("<｜User｜>"),
            open: tok.token_to_id("<think>"),
            close: tok.token_to_id("</think>"),
            dsml: tok.token_to_id("｜DSML｜"),
        }
    }
    pub(crate) fn complete(&self) -> bool {
        self.assistant.is_some() && self.eos.is_some() && self.user.is_some() && self.open.is_some() && self.close.is_some()
    }
}

/// The next prompt's tokens up to and including its `<｜User｜>`, as the
/// chat template re-renders a finished response (src/chat.rs: an assistant
/// message of the history is `reasoning </think> text [calls]
/// <｜end▁of▁sentence｜>` after the generation prompt it answered, and with
/// tools every reasoning is kept): `prompt` (ending in `<｜Assistant｜>`
/// + `<think>` or `</think>`), the generated tokens `output` (every sampled
/// token, the final one included, the end-of-sentence token excluded),
/// `</think>` when the prompt opened the thinking segment and no `</think>`
/// was generated (a length stop while thinking: the template closes the
/// reasoning), `<｜end▁of▁sentence｜>`, and the `<｜User｜>` that opens the
/// next message (tool results and user text alike). `None` when the prompt
/// does not end in a generation prompt (no template rule applies) or a token
/// is missing. A client that re-renders differently (a reasoning it drops,
/// a re-serialised tool call) misses at the first differing token; the
/// replay then only cost idle time.
pub(crate) fn virtual_next(prompt: &[u32], output: &[u32], t: Tokens) -> Option<Vec<u32>> {
    let (assistant, eos, user, open, close) = (t.assistant?, t.eos?, t.user?, t.open?, t.close?);
    let n = prompt.len();
    if n < 2 || prompt[n - 2] != assistant || !(prompt[n - 1] == open || prompt[n - 1] == close) {
        return None;
    }
    let mut out = Vec::with_capacity(n + output.len() + 3);
    out.extend_from_slice(prompt);
    out.extend_from_slice(output);
    if prompt[n - 1] == open && !output.contains(&close) {
        out.push(close);
    }
    out.push(eos);
    out.push(user);
    Some(out)
}

/// Whether the chat template re-sends a response to `prompt` with its
/// reasoning (src/chat.rs `render_with`, `keep_all`): always when the
/// request offered tools, or when thinking was off (the generation prompt
/// ends in `</think>`); otherwise the reasoning of every assistant message
/// before the last user text is dropped and its generation prompt is
/// re-rendered as `<｜Assistant｜></think>`, so the history differs from
/// `prompt` + output at the prompt's last token and neither option can hit.
/// (`chat_template_kwargs.drop_thinking=false` without tools also keeps it;
/// such requests are skipped, which only forgoes the reuse.)
pub(crate) fn history_keeps_output(prompt: &[u32], tools: bool, t: Tokens) -> bool {
    tools || t.open.is_none() || prompt.last().copied() != t.open
}

/// Round 5: whether the rendered next prompt `rendering` (`virtual_next`
/// of a prompt of `prompt_len` tokens) re-sends an assistant turn with a
/// **non-empty reasoning**: the prompt opened the thinking segment
/// (`<｜Assistant｜><think>`) and the first generated token is not
/// `</think>` (`virtual_next` appends `</think>` first for an empty output
/// that stopped inside the segment, so that case is empty too). Only such a
/// turn tells an exact client from one that drops the reasoning (Codex
/// re-renders `<think></think>`): an exact re-send of an empty-reasoning
/// turn (or of a thinking-off turn) is what both send, so it is neutral
/// (`Conversations::admit`). Token level: a whitespace-only reasoning counts
/// as non-empty here, but no client's re-send matches it while the flag is
/// on (src/chat.rs `blank_reasoning_as_empty` renders it empty), so it can
/// only miss, never prove.
pub(crate) fn reasoned(rendering: &[u32], prompt_len: usize, t: Tokens) -> bool {
    let (Some(open), Some(close)) = (t.open, t.close) else {
        return false;
    };
    prompt_len > 0
        && rendering.get(prompt_len - 1) == Some(&open)
        && rendering.get(prompt_len).is_some_and(|&first| first != close)
}

/// Round 4, the prompt proof: whether `prompt` (a whole prompt) already
/// holds an assistant **tool-call turn of its history rendered with its
/// reasoning**, i.e. the structure the engine generates and the chat template
/// re-renders token for token when a client returns the reasoning:
///
/// `<｜Assistant｜><think>` R `</think>` [text] … `｜DSML｜` (the tool-call
/// block) … `<｜end▁of▁sentence｜>`, with R at least one token.
///
/// Read from the token ids alone (no prediction needed), so a conversation's
/// first finished request can be credited before any re-send was checked.
/// Each part rules a client class out:
///
/// - R non-empty: Codex (and any client that drops the reasoning) renders
///   `<think></think>` (tools offered) or `</think>` (thinking off); a
///   whitespace-only reasoning is rendered empty while `WW_IDLE_OWN_OUTPUT`
///   is on (src/chat.rs `blank_reasoning_as_empty`).
/// - `<｜Assistant｜>` then `<think>` then `</think>` then `<｜end▁of▁sentence｜>`
///   with no `<｜User｜>` or `<｜Assistant｜>` between: an assistant message
///   of the history (the generation prompt at the end has no end token).
/// - A tool-call block before the end: only with tools offered, where the
///   template keeps every reasoning (`keep_all`); without tools a
///   reasoning before the last user text is dropped by the template, so no
///   prompt shows one there.
///
/// False positives (the client shows a re-sent reasoning, its next re-send
/// still misses): a client that re-serialises something else (tool-call
/// arguments, trimmed reasoning, Claude Code's dropped `cd <cwd> && `), a
/// recorded or foreign history replayed as the conversation (another
/// engine's reasoning, a scripted chain), a reasoning summary in place of
/// the reasoning (Responses `summary` items). Each costs one replay: the
/// credit holds only while the conversation is `Proof::Unknown`, and its
/// first checked re-send decides (`eligible`). `dsml` missing: false.
pub(crate) fn resent_reasoning_in_tool_turn(prompt: &[u32], t: Tokens) -> bool {
    let (Some(assistant), Some(eos), Some(user), Some(open), Some(close), Some(dsml)) =
        (t.assistant, t.eos, t.user, t.open, t.close, t.dsml)
    else {
        return false;
    };
    // States: 0 outside an assistant turn; 1 in its reasoning (since
    // `reason_from`); 2 after a non-empty reasoning's `</think>`; 3 after a
    // tool-call block began there.
    let (mut state, mut reason_from) = (0u8, 0usize);
    for (i, &id) in prompt.iter().enumerate() {
        if id == assistant {
            state = 0;
            if prompt.get(i + 1) == Some(&open) {
                (state, reason_from) = (1, i + 2);
            }
            continue;
        }
        if id == user {
            state = 0;
            continue;
        }
        match state {
            1 if id == close => state = if i > reason_from { 2 } else { 0 },
            1 if id == eos => state = 0,
            2 | 3 if id == eos => {
                if state == 3 {
                    return true;
                }
                state = 0;
            }
            2 if id == dsml => state = 3,
            _ => {}
        }
    }
    false
}

/// `WW_IDLE_OWN_OUTPUT`: whether a replay that ingests `new_tokens` rows
/// runs the expert path (`MoeCache::set_prompt_full_path`: full-format slots
/// below `WW_FULL_TAIL_ROWS` new tokens) of every next prompt that would
/// accept its end block. A next prompt restores at E only when
/// `full_path(len - E) == full_path(len)` (`turn_candidates`), and
/// `len - E` < one chunk; with `tail >= chunk` that path is the replay's
/// whenever the restore is accepted. With `tail < chunk` a next prompt with
/// `tail <= len - E` runs cold on the TP2 path while a short replay ran on
/// full-format slots: not bit-exact, so such replays are skipped. Production
/// sets `WW_FULL_TAIL_ROWS=524288`.
pub(crate) fn replay_path_exact(new_tokens: usize, chunk: usize, tail: usize) -> bool {
    new_tokens >= tail || chunk <= tail
}

/// Whether a store at `pos` is an end-clip store (`end_clip_stores`): an
/// end clip of `ids` while end clips are in effect (`ends` = the
/// end-of-sentence token). A power-of-two checkpoint that coincides with a
/// start clip (flags off, or on) is not one.
pub(crate) fn end_clip_store_at(ids: &[u32], clips: &[usize], pos: usize, ends: Option<u32>) -> bool {
    ends.is_some() && clips.binary_search(&pos).is_ok() && is_end_clip(ids, pos, ends)
}

/// Whether a queued rendered next prompt `old` is superseded by `ids` (a
/// newer rendering, or a foreground prompt): `ids` holds every token of `old`
/// but its final `<｜User｜>` (the next message may open otherwise), so its
/// own steps reach `old`'s end block.
pub(crate) fn superseded(old: &[u32], ids: &[u32]) -> bool {
    !old.is_empty() && old.len() <= ids.len() + 1 && ids.len() >= old.len() - 1 && ids[..old.len() - 1] == old[..old.len() - 1]
}

/// The replay's end and store point: the 64-token block of the token after
/// the end-of-sentence token, i.e. `virtual_next`'s last 64-token block
/// (`floor64(len - 1)`, the `last_prefix` of the rendered ids).
pub(crate) fn replay_end(virtual_next: &[u32]) -> usize {
    virtual_next.len().saturating_sub(1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS
}

/// Whether `end` (the replay's end, all of whose clips below are `clips`)
/// is also a clip of a next prompt that continues past its block in the same
/// chunk: the gap rule over the union of starts and ends selects it.
/// Otherwise the replay still serves a next prompt that ends in `end`'s
/// block (whose `last_prefix` it is).
pub(crate) fn end_is_clip(end: usize, chunk: usize, clips: &[usize], gap: usize) -> bool {
    if chunk == 0 || end.is_multiple_of(chunk) {
        return false;
    }
    let last_compute = end / chunk * chunk;
    let previous = clips.iter().copied().filter(|&c| c > last_compute && c < end).max().unwrap_or(last_compute);
    end >= previous + gap
}

/// Whether the clip at `at` of `ids` is an assistant end (an
/// end-of-sentence token whose following block starts at `at`).
pub(crate) fn is_end_clip(ids: &[u32], at: usize, eos: Option<u32>) -> bool {
    let Some(eos) = eos else { return false };
    let lo = at.saturating_sub(1);
    let hi = (at + PREFIX_BLOCK_TOKENS - 1).min(ids.len());
    (lo..hi).any(|j| ids[j] == eos && (j + 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS == at)
}

// ---- The idle replay slot ----------------------------------------------------

/// What an idle replay is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Work {
    /// `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` (`Model::finished_tool`): today's
    /// replay of a tool turn up to its last 64-token block, 200 ms after the
    /// finish, interruptible step rule.
    Tool,
    /// `WW_IDLE_OWN_OUTPUT` (`Model::finished_response`): a rendered next
    /// prompt up to its end block, at once, on the foreground (cold) step
    /// rule, each store made right after the step that reaches it.
    Own,
}

/// What an own-output replay knows about its finish (`Model::queue_own_replay`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Meta {
    /// The conversation (`Conversations`), when its prediction was recorded.
    pub conv: Option<u64>,
    /// The response finished with no other session resident or waiting, and
    /// its conversation was proven (`alone_at_finish`).
    pub alone: bool,
    /// `Model::foreground_admissions` at the finish: an admission since then
    /// means another client (or the same one) is active.
    pub arrivals: u64,
}

/// One idle replay: waiting (token ids only) or admitted (a session).
pub(crate) enum Idle<S> {
    Pending(Vec<u32>, std::time::Instant, Work, Meta),
    Running(S, Work),
}

/// `WW_IDLE_OWN_OUTPUT=1`: rendered next prompts queued behind the current
/// replay, at most.
pub(crate) const QUEUE: usize = 8;

/// What a foreground admission did to the idle replays (`IdleSlot::admission`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Admitted {
    /// A running own-output replay was dropped after its current step.
    pub interrupted: usize,
    /// Waiting own-output replays dropped (`solo`).
    pub dropped: usize,
    /// Of `interrupted`: the arriving prompt does not extend the replay's
    /// rendering (another conversation, or a re-send that differs), so the
    /// step it waited for was of no use to it.
    pub preempted: usize,
    /// Of `interrupted`: the arriving prompt is the replay's next prompt; it
    /// restores at the replay's stores and runs the remaining steps itself
    /// (the same cold steps: equal work).
    pub handoff: usize,
}

/// The idle replay slot (`Model::idle`): the current replay and, for
/// `WW_IDLE_OWN_OUTPUT=1`, the own-output replays queued behind it (other
/// conversations that finished while one waited). GPU-free, so the
/// scheduling rules are unit-tested with `S = ()`. Functions return what
/// they dropped (`replay_dropped` / `replay_interrupted` counts).
pub(crate) struct IdleSlot<S> {
    current: Option<Idle<S>>,
    queue: std::collections::VecDeque<(Vec<u32>, Meta)>,
}
impl<S> Default for IdleSlot<S> {
    fn default() -> Self {
        Self { current: None, queue: Default::default() }
    }
}
impl<S> IdleSlot<S> {
    /// Today's tool replay of a finished tool turn: it takes the slot (a
    /// pending or running tool replay is replaced, as before) unless an
    /// own-output replay waits, which covers more of the same work.
    pub(crate) fn queue_tool(&mut self, ids: Vec<u32>, now: std::time::Instant) -> bool {
        if matches!(self.current, Some(Idle::Pending(_, _, Work::Own, _))) || !self.queue.is_empty() {
            return false;
        }
        self.current = Some(Idle::Pending(ids, now, Work::Tool, Meta::default()));
        true
    }
    /// An own-output replay of a finished response: replaces a pending tool
    /// replay, else waits in the queue (the oldest falls out past `QUEUE`).
    /// Replays it supersedes (`superseded`) are dropped first. Returns the
    /// replays dropped.
    pub(crate) fn queue_own(&mut self, ids: Vec<u32>, meta: Meta, now: std::time::Instant) -> usize {
        let mut dropped = self.drop_superseded(&ids);
        if matches!(self.current, None | Some(Idle::Pending(_, _, Work::Tool, _))) {
            self.current = Some(Idle::Pending(ids, now, Work::Own, meta));
        } else {
            self.queue.push_back((ids, meta));
            while self.queue.len() > QUEUE {
                self.queue.pop_front();
                dropped += 1;
            }
        }
        dropped
    }
    /// Drop the waiting own-output replays `ids` supersedes (a newer
    /// rendering or a foreground prompt of the same conversation, whose own
    /// steps reach their end block). Returns how many.
    pub(crate) fn drop_superseded(&mut self, ids: &[u32]) -> usize {
        let mut dropped = 0;
        if matches!(&self.current, Some(Idle::Pending(old, _, Work::Own, _)) if superseded(old, ids)) {
            self.current = None;
            dropped += 1;
        }
        let before = self.queue.len();
        self.queue.retain(|(old, _)| !superseded(old, ids));
        dropped + before - self.queue.len()
    }
    /// A foreground admission (`Model::interrupt_tool_prefill`): the running
    /// replay is dropped (an own-output replay's stores so far stay: it
    /// stores right after each step); a pending tool replay is dropped as
    /// before. Waiting own-output replays (token ids only) wait for the next
    /// idle under `Replay::Any`, and are dropped under `Replay::Solo`, so
    /// that no other client waits for them. `extends`: whether the arriving
    /// prompt is the running replay's next prompt (`superseded` over the
    /// replay's rendering), which classifies an interruption as a handoff or
    /// a preemption. The arrival is never made to wait for more than the
    /// step in flight: the remaining replay steps are that prompt's own cold
    /// steps, so admitting it at once costs no rows.
    pub(crate) fn admission(&mut self, mode: Replay, extends: impl Fn(&S) -> bool) -> Admitted {
        let keep = mode == Replay::Any;
        let mut out = Admitted::default();
        match self.current.take() {
            Some(Idle::Running(session, Work::Own)) => {
                out.interrupted = 1;
                if extends(&session) {
                    out.handoff = 1;
                } else {
                    out.preempted = 1;
                }
            }
            Some(Idle::Pending(ids, since, Work::Own, meta)) if keep => {
                self.current = Some(Idle::Pending(ids, since, Work::Own, meta));
            }
            Some(Idle::Pending(_, _, Work::Own, _)) => out.dropped = 1,
            _ => {}
        }
        if !keep {
            out.dropped += self.queue.len();
            self.queue.clear();
        }
        out
    }
    /// The turn-step schedule changed (`Model::sync_turn_steps`): a running
    /// replay was admitted under the old one and is dropped; without end
    /// clips (`ends` false) no own-output replay is kept. Returns
    /// (interrupted, dropped) own-output replays.
    pub(crate) fn schedule_changed(&mut self, ends: bool) -> (usize, usize) {
        let (mut interrupted, mut dropped) = (0, 0);
        if let Some(Idle::Running(_, work)) = &self.current {
            interrupted = usize::from(*work == Work::Own);
            self.current = None;
        }
        if !ends {
            if matches!(self.current, Some(Idle::Pending(_, _, Work::Own, _))) {
                self.current = None;
                dropped += 1;
            }
            dropped += self.queue.len();
            self.queue.clear();
        }
        (interrupted, dropped)
    }
    /// The wait before the pending tool replay starts (`None`: nothing waits
    /// for a delay). An own-output replay starts at once: its steps are steps
    /// the next prompt of the same conversation would run itself.
    pub(crate) fn delay(&self, now: std::time::Instant) -> Option<std::time::Duration> {
        let Some(Idle::Pending(_, since, Work::Tool, _)) = &self.current else {
            return None;
        };
        // Most local reads and edits submit the next request immediately.
        std::time::Duration::from_millis(200).checked_sub(now.saturating_duration_since(*since))
    }
    /// The next work: the current replay, else the oldest queued one.
    pub(crate) fn take(&mut self, now: std::time::Instant) -> Option<Idle<S>> {
        self.current.take().or_else(|| self.queue.pop_front().map(|(ids, meta)| Idle::Pending(ids, now, Work::Own, meta)))
    }
    /// Some replay waits or runs (the scheduler's round 5 arrival check
    /// applies only then).
    pub(crate) fn pending(&self) -> bool {
        self.current.is_some() || !self.queue.is_empty()
    }
    /// Put an admitted replay back for its next step.
    pub(crate) fn resume(&mut self, session: S, work: Work) {
        self.current = Some(Idle::Running(session, work));
    }
    /// Tests: (current kind, running, queued).
    #[cfg(test)]
    pub(crate) fn state(&self) -> (Option<Work>, bool, usize) {
        let (work, running) = match &self.current {
            None => (None, false),
            Some(Idle::Pending(_, _, w, _)) => (Some(*w), false),
            Some(Idle::Running(_, w)) => (Some(*w), true),
        };
        (work, running, self.queue.len())
    }
}

// ---- Round 3: proof per conversation, wait avoidance, RAM budget -------------

/// Conversations tracked at a time (oldest finish falls out).
pub(crate) const CONVERSATIONS: usize = 64;
/// Consecutive mismatching re-sends after which a proven conversation stops
/// replaying (until a later re-send matches again).
pub(crate) const MISS_LIMIT: u32 = 2;
/// The span the conversation keys use (`PrefixCache::chunk_keys`): fixed, so
/// a conversation keeps its identity while its prompts grow past 128 tokens.
pub(crate) const CONV_SPAN: usize = 128;

/// What the re-sends of a conversation showed so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Proof {
    /// No re-send checked yet (a first turn).
    Unknown,
    /// The last re-send matched the prediction up to its end block E.
    Matches,
    /// The last `n` re-sends did not.
    Mismatches(u32),
}

/// One conversation: the prefix keys (the prefix tier's own key chain,
/// `PrefixCache::chunk_keys` at `CONV_SPAN`) of its last finished prompt and
/// of the prediction rendered from that prompt's response.
#[derive(Clone, Debug)]
struct Conversation {
    id: u64,
    /// The last finished prompt's length.
    prompt_len: usize,
    /// Identity: that prompt's last 64-token block below its final token and
    /// the key of the tokens before it. Every later prompt of the
    /// conversation starts with those tokens (a client that drops the
    /// reasoning changes the generation prompt's last token only, which the
    /// anchor excludes).
    anchor: (usize, Key),
    /// The prediction: the rendering's end block E and the key of its first
    /// E tokens. `None` once a re-send was checked against it.
    end: Option<(usize, Key)>,
    /// Round 5: the prediction re-sends a non-empty reasoning (`reasoned`):
    /// only then does a match prove the conversation.
    reasoned: bool,
    proof: Proof,
    /// A re-send of this conversation matched at least once.
    proven: bool,
    /// Round 4: a finished prompt of the conversation already showed a
    /// re-sent reasoning in a tool-call turn (`resent_reasoning_in_tool_turn`).
    /// Credits the conversation only while it is `Proof::Unknown`.
    hinted: bool,
}

/// A conversation's standing at a finish (`Conversations::finish`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Standing {
    pub id: u64,
    pub proof: Proof,
    /// A re-send matched at least once.
    pub proven: bool,
    /// Round 4: no re-send checked yet, but the prompt proof holds.
    pub hinted: bool,
}
impl Standing {
    /// Proven, or credited by the prompt proof: the long-step exception
    /// (`alone_at_finish`) applies.
    pub(crate) fn credited(&self) -> bool {
        self.proven || self.hinted
    }
}

/// The admission-time check of one prompt (`Conversations::admit`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Check {
    /// The conversation the prompt continues, if any.
    pub id: Option<u64>,
    /// The prompt re-sent a response with a stored prediction: whether its
    /// first E tokens are the prediction's (it could restore at E).
    pub matched: Option<bool>,
    /// Round 5: a match of a prediction without a non-empty reasoning
    /// (`reasoned`): the state did not move.
    pub neutral: bool,
}

/// The per-conversation state `unknown | matches | mismatches(n)`
/// (`WW_IDLE_OWN_OUTPUT` round 3). A finish records the prediction (whether
/// or not a replay runs); the next prompt of the conversation is compared
/// with it at admission, by key: a re-send that would restore at an
/// own-output end clip is exactly one whose first E tokens hash the same. GPU
/// free: keys come from the caller.
#[derive(Default)]
pub(crate) struct Conversations {
    entries: std::collections::VecDeque<Conversation>,
    next_id: u64,
}

impl Conversations {
    /// The positions whose keys `admit` needs for a prompt of `len` tokens:
    /// every anchor and pending end below `len`, ascending, without repeats.
    pub(crate) fn positions(&self, len: usize) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .entries
            .iter()
            .flat_map(|c| std::iter::once(c.anchor.0).chain(c.end.map(|(at, _)| at)))
            .filter(|&at| at > 0 && at < len)
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The admission of a prompt of `len` tokens whose keys at `positions()`
    /// are `keys`: the conversation it continues (the longest anchor it
    /// holds) and, when it is longer than that conversation's last prompt
    /// (a re-send, not a retry), the comparison with the stored prediction,
    /// which moves the conversation's state.
    pub(crate) fn admit(&mut self, len: usize, keys: &[(usize, Key)]) -> Check {
        let has = |(at, key): (usize, Key)| keys.iter().any(|&(p, k)| p == at && k == key);
        let Some(i) = (0..self.entries.len())
            .filter(|&i| has(self.entries[i].anchor))
            // Two conversations whose last prompts agree up to the anchor
            // (identical prompts that differ in at most the final block, e.g.
            // the same task sent by two clients) share it: prefer the one
            // whose pending prediction this prompt re-sends, so an exact
            // re-send is never checked against the other's prediction.
            .max_by_key(|&i| {
                let c = &self.entries[i];
                (c.anchor.0, c.end.is_some_and(|end| end.0 < len && has(end)), i)
            })
        else {
            return Check::default();
        };
        let c = &mut self.entries[i];
        let mut check = Check { id: Some(c.id), matched: None, neutral: false };
        if len > c.prompt_len {
            if let Some(end) = c.end.take() {
                let matched = end.0 < len && has(end);
                check.matched = Some(matched);
                // Round 5: an exact re-send of a turn without a reasoning is
                // what a dropping client sends too: neither proof nor miss
                // (a hinted conversation keeps its credit; the next
                // prediction is checked as if this one never was).
                if matched && !c.reasoned {
                    check.neutral = true;
                    return check;
                }
                c.proof = match (matched, c.proof) {
                    (true, _) => Proof::Matches,
                    (false, Proof::Mismatches(n)) => Proof::Mismatches(n.saturating_add(1)),
                    (false, _) => Proof::Mismatches(1),
                };
                c.proven |= matched;
            }
        }
        check
    }

    /// A response of conversation `id` (`None`: a new one) finished: record
    /// its prompt and prediction (`reasoned`: the prediction re-sends a
    /// non-empty reasoning, round 5). Returns the conversation's standing.
    /// `hint` (the round 4 prompt proof over the finished prompt) is called
    /// only while the conversation is unknown and not yet hinted, and only
    /// when no other hinted conversation is still waiting for its first
    /// checked re-send (review r4 F1: a client whose re-sends never link to
    /// their conversation, e.g. one that prunes old tool results, opens a new
    /// unknown conversation at every request; without this cap each would be
    /// credited and replayed. With it, one unresolved hint at a time engine
    /// wide: such a client gets one wasted replay until that entry leaves the
    /// table). The scan runs at every finish that passes these conditions
    /// (O(prompt) id compares, < 0.5 ms at 400k tokens).
    pub(crate) fn finish(
        &mut self,
        id: Option<u64>,
        prompt_len: usize,
        anchor: (usize, Key),
        end: (usize, Key),
        reasoned: bool,
        hint: impl FnOnce() -> bool,
    ) -> Standing {
        let found = id.and_then(|id| self.entries.iter().position(|c| c.id == id));
        let mut c = match found.and_then(|i| self.entries.remove(i)) {
            Some(c) => c,
            None => {
                self.next_id += 1;
                Conversation {
                    id: self.next_id,
                    prompt_len,
                    anchor,
                    end: None,
                    reasoned: false,
                    proof: Proof::Unknown,
                    proven: false,
                    hinted: false,
                }
            }
        };
        c.prompt_len = prompt_len;
        c.anchor = anchor;
        c.end = Some(end);
        c.reasoned = reasoned;
        let outstanding = self.entries.iter().any(|e| e.hinted && e.proof == Proof::Unknown && e.end.is_some());
        if c.proof == Proof::Unknown && !c.hinted && !outstanding && hint() {
            c.hinted = true;
            add(PROMPT_PROOFS, 1);
        }
        let out = Standing { id: c.id, proof: c.proof, proven: c.proven, hinted: c.hinted && c.proof == Proof::Unknown };
        self.entries.push_back(c);
        while self.entries.len() > CONVERSATIONS {
            self.entries.pop_front();
        }
        out
    }

    /// The key schedule changed (`Model::sync_turn_steps`): every key is stale.
    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    /// Tests: the state of conversation `id`.
    #[cfg(test)]
    pub(crate) fn proof(&self, id: u64) -> Option<(Proof, bool)> {
        self.entries.iter().find(|c| c.id == id).map(|c| (c.proof, c.proven))
    }
}

/// Why a finished response was not replayed, or a queued replay never ran
/// (`/metrics` `own_output.skipped_by_reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Skip {
    /// No re-send of the conversation proved its client yet
    /// (`WW_IDLE_OWN_OUTPUT_FIRST=0`).
    Unproven,
    /// The conversation's re-sends stopped matching (never proven, or
    /// `MISS_LIMIT` misses in a row).
    Mismatch,
    /// The RAM budget (`WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`).
    Watermark,
    /// A step above `WW_IDLE_OWN_OUTPUT_STEP_ROWS` while the conversation
    /// was not alone.
    StepRows,
    /// Queued but dropped before it ran: the next prompt of the conversation
    /// (or, under `solo`, any prompt) arrived first, or the queue was full.
    Busy,
}

/// Whether a conversation in state `proof` gets its replay: after a
/// matching re-send (and through fewer than `MISS_LIMIT` misses after one),
/// and before any re-send with `first` (`WW_IDLE_OWN_OUTPUT_FIRST=1`) or,
/// round 4, when its prompt already showed a re-sent reasoning in a
/// tool-call turn (`hinted`, `resent_reasoning_in_tool_turn`). A client
/// whose re-sends never match (Codex drops the reasoning, so its prompts
/// never hint) pays for at most its first turn's replay with `first`, and
/// for none without; a hinted client whose re-send then misses paid for one.
pub(crate) fn eligible(proof: Proof, proven: bool, hinted: bool, first: bool) -> std::result::Result<(), Skip> {
    match proof {
        Proof::Matches => Ok(()),
        Proof::Unknown if first || hinted => Ok(()),
        Proof::Unknown => Err(Skip::Unproven),
        Proof::Mismatches(n) if proven && n < MISS_LIMIT => Ok(()),
        Proof::Mismatches(_) => Err(Skip::Mismatch),
    }
}

/// `WW_IDLE_OWN_OUTPUT_STEP_ROWS`: whether a replay whose largest step is
/// `max_step` rows may start. A cold step cannot be split (its rows, horizon
/// and decoder/observe decisions are part of the next prompt's cold
/// schedule; a split is another schedule and other numerics), and a step in
/// flight cannot be abandoned, so the bound picks which replays run: above
/// it only for a conversation that is `alone` (finished with no other
/// session resident or waiting and no admission since), whose next prompt
/// is the only likely arrival and uses the step. 0 = no bound.
pub(crate) fn step_allowed(max_step: usize, bound: usize, alone: bool) -> bool {
    bound == 0 || max_step <= bound || alone
}

/// `Meta::alone` of a finish: no other session resident or waiting, and the
/// conversation credited (`Standing::credited`: a re-send matched at least
/// once, or round 4's prompt proof holds while no re-send was checked). An
/// uncredited conversation (`WW_IDLE_OWN_OUTPUT_FIRST=1`, a Codex-like
/// client's first turn) never gets a step above the bound: its replay may be
/// of no use, and any client arriving during the step would wait for all of
/// it (review r3).
pub(crate) fn alone_at_finish(others: bool, credited: bool) -> bool {
    !others && credited
}

/// `WW_IDLE_OWN_OUTPUT_RAM_WATERMARK`: the RAM-tier bytes held by replay
/// snapshots whose next turn has not come yet (`(conversation, key,
/// bytes)`). A replay stores full snapshots in the RAM tier only; under six
/// sessions the queue alone exceeds the tier (review M1), so each store would
/// evict another session's copies. The budget skips a replay that would
/// raise the held bytes above the watermark.
#[derive(Default)]
pub(crate) struct Budget {
    held: Vec<(Option<u64>, Key, usize)>,
}
impl Budget {
    /// Forget stores the tier no longer holds (`present`: RAM or in flight).
    pub(crate) fn prune(&mut self, present: impl Fn(&Key) -> bool) {
        self.held.retain(|(_, key, _)| present(key));
    }
    /// The next prompt of conversation `id` arrived: its replay's stores
    /// served (or missed) it and are ordinary LRU entries from now on.
    pub(crate) fn release(&mut self, id: u64) {
        self.held.retain(|(conv, _, _)| *conv != Some(id));
    }
    pub(crate) fn held(&self) -> usize {
        self.held.iter().fold(0, |sum, (_, _, bytes)| sum.saturating_add(*bytes))
    }
    /// Admit a replay of `conv` that will store `stores` (key, estimated
    /// bytes) into a RAM tier of `limit` bytes under `watermark` percent (0 =
    /// no check). False: skipped, nothing recorded.
    pub(crate) fn admit(&mut self, conv: Option<u64>, stores: &[(Key, usize)], limit: usize, watermark: usize) -> bool {
        let want = stores.iter().fold(0usize, |sum, (_, bytes)| sum.saturating_add(*bytes));
        if watermark > 0 && self.held().saturating_add(want) > limit.saturating_mul(watermark) / 100 {
            return false;
        }
        self.held.extend(stores.iter().map(|&(key, bytes)| (conv, key, bytes)));
        true
    }
    pub(crate) fn clear(&mut self) {
        self.held.clear();
    }
}

/// How long a request that arrived at `arrival` waited for the idle replay
/// step that ran from `step.0` to `step.1` (the model thread admits it only
/// after the step): `None` when it arrived after the step.
pub(crate) fn replay_wait(
    arrival: std::time::Instant,
    step: (std::time::Instant, std::time::Instant),
) -> Option<std::time::Duration> {
    let (start, end) = step;
    (arrival < end).then(|| end.saturating_duration_since(arrival.max(start)))
}

// ---- (a): decode-KV snapshots ----------------------------------------------

/// Key component of an own-output (decode-KV) snapshot: a separate key space
/// from every prefill snapshot (`PrefixCache::own_key`).
pub(crate) const OWN_NAMESPACE: &[u8] = b"own-output decode-written KV v1";
/// Key component of the snapshots a session stores after it restored an
/// own-output snapshot (`PrefixCache::set_derived`).
pub(crate) const DERIVED_NAMESPACE: &[u8] = b"own-output derived state v1";
/// Own-output snapshots indexed at a time (the bytes leave with the RAM LRU).
pub(crate) const ENTRIES: usize = 64;

const IMAGE_MAGIC: &[u8; 8] = b"WWOWNKV1";

/// One indexed own-output snapshot (`PrefixCache::own`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub key: Key,
    /// The last fed position of the finished response (tokens covered).
    pub n: usize,
    pub span: usize,
    /// `fingerprint` of the tokens before `n`: a cheap pre-filter before the
    /// key hash over all `n` tokens.
    pub tail: u64,
    /// The prefill snapshot the delta extends: its position and full key
    /// (exact or derived domain). `None`: the delta starts at 0.
    pub parent: Option<(usize, Key)>,
}

/// FNV-1a over the (up to) 64 tokens before `n`.
pub(crate) fn fingerprint(tokens: &[u32], n: usize) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in &tokens[n.saturating_sub(PREFIX_BLOCK_TOKENS)..n] {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// The stored image: header, the `encode_snapshot_from(n, parent)` delta and
/// the DSpark window at `n` (sidecar layout, may be empty).
pub(crate) fn encode_image(n: usize, parent: usize, delta: &[u8], draft: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(40 + delta.len() + draft.len());
    out.extend_from_slice(IMAGE_MAGIC);
    for x in [n as u64, parent as u64, delta.len() as u64, draft.len() as u64] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.extend_from_slice(delta);
    out.extend_from_slice(draft);
    out
}

/// `(n, parent, delta, draft)` of an `encode_image` image.
pub(crate) fn decode_image(bytes: &[u8]) -> Result<(usize, usize, &[u8], &[u8])> {
    ensure!(bytes.len() >= 40 && &bytes[..8] == IMAGE_MAGIC, "not an own-output snapshot");
    let word = |i: usize| -> Result<usize> {
        Ok(usize::try_from(u64::from_le_bytes(bytes[8 + 8 * i..16 + 8 * i].try_into()?))?)
    };
    let (n, parent, delta, draft) = (word(0)?, word(1)?, word(2)?, word(3)?);
    ensure!(
        delta.checked_add(draft).and_then(|x| x.checked_add(40)) == Some(bytes.len()) && parent <= n,
        "invalid own-output snapshot layout"
    );
    Ok((n, parent, &bytes[40..40 + delta], &bytes[40 + delta..]))
}

// ---- Counters (`/metrics` `own_output`, the `prefill-timing` line) -----------

const REPLAYS_QUEUED: usize = 0;
const REPLAYS_STARTED: usize = 1;
const REPLAYS_COMPLETED: usize = 2;
const REPLAYS_INTERRUPTED: usize = 3;
const REPLAYS_DROPPED: usize = 4;
const REPLAYS_SKIPPED: usize = 5;
const REPLAYS_CAPPED: usize = 6;
const REPLAY_ROWS: usize = 7;
const REPLAY_US: usize = 8;
const REPLAY_END_CLIPS: usize = 9;
const RESTORES_EXACT: usize = 10;
const RESTORE_EXACT_ROWS: usize = 11;
const KV_STORES: usize = 12;
const KV_STORE_BYTES: usize = 13;
const KV_STORE_US: usize = 14;
const KV_RESTORES: usize = 15;
const KV_RESTORE_ROWS: usize = 16;
const KV_PREFER_EXACT: usize = 17;
const KV_PARENT_MISSING: usize = 18;
const END_CLIP_STORES: usize = 19;
const RESENDS_MATCHED: usize = 20;
const RESENDS_MISMATCHED: usize = 21;
const SKIP_UNPROVEN: usize = 22;
const SKIP_MISMATCH: usize = 23;
const SKIP_WATERMARK: usize = 24;
const SKIP_STEP_ROWS: usize = 25;
const SKIP_BUSY: usize = 26;
const PREEMPTED: usize = 27;
const HANDOFFS: usize = 28;
const WAITS: usize = 29;
const WAIT_US: usize = 30;
const WAIT_MAX_US: usize = 31;
const PROMPT_PROOFS: usize = 32;
const RESENDS_NEUTRAL: usize = 33;
const YIELDS: usize = 34;
const COUNTERS: usize = 35;
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}
/// An admission compared its prompt with its conversation's prediction.
pub(crate) fn resend_checked(check: Check) {
    match check.matched {
        Some(true) if check.neutral => add(RESENDS_NEUTRAL, 1),
        Some(true) => add(RESENDS_MATCHED, 1),
        Some(false) => add(RESENDS_MISMATCHED, 1),
        None => {}
    }
}
/// Round 5: the scheduler deferred an idle replay step because a generation
/// request was being prepared (src/api/scheduler.rs). Counted only while
/// own-output reuse is on (`yield_counted`).
pub(crate) fn replay_yielded() {
    if yield_counted(replay_mode()) {
        add(YIELDS, 1)
    }
}
/// With `WW_IDLE_OWN_OUTPUT=0` the deferral still applies to tool replays
/// (they share the idle slot), but is not counted: a nonzero counter makes
/// `stats` publish the `own_output` block, which the flag-off `/metrics`
/// must not grow (production's tool replays would otherwise add it).
fn yield_counted(mode: Replay) -> bool {
    mode != Replay::Off
}
/// A finished response not replayed, or a queued replay dropped before it
/// ran, for `why` (`dropped_busy` also counts as `replays_dropped`).
pub(crate) fn skipped(why: Skip, n: usize) {
    let i = match why {
        Skip::Unproven => SKIP_UNPROVEN,
        Skip::Mismatch => SKIP_MISMATCH,
        Skip::Watermark => SKIP_WATERMARK,
        Skip::StepRows => SKIP_STEP_ROWS,
        Skip::Busy => SKIP_BUSY,
    };
    add(i, n as u64);
}
/// Queued replays dropped before they ran because the engine was busy.
pub(crate) fn dropped_busy(n: usize) {
    replay_dropped(n);
    skipped(Skip::Busy, n);
}
/// A foreground admission's effect on a running replay (`Admitted`).
pub(crate) fn admitted(a: Admitted) {
    replay_interrupted(a.interrupted);
    add(PREEMPTED, a.preempted as u64);
    add(HANDOFFS, a.handoff as u64);
}
/// A request waited `d` for an own-output replay step in flight.
pub(crate) fn record_wait(d: std::time::Duration) {
    let us = d.as_micros() as u64;
    add(WAITS, 1);
    add(WAIT_US, us);
    COUNTS[WAIT_MAX_US].fetch_max(us, Relaxed);
}
pub(crate) fn replay_queued() {
    add(REPLAYS_QUEUED, 1)
}
pub(crate) fn replay_started(end_clip: bool) {
    add(REPLAYS_STARTED, 1);
    add(REPLAY_END_CLIPS, u64::from(end_clip));
}
pub(crate) fn replay_completed() {
    add(REPLAYS_COMPLETED, 1)
}
pub(crate) fn replay_interrupted(n: usize) {
    add(REPLAYS_INTERRUPTED, n as u64)
}
pub(crate) fn replay_dropped(n: usize) {
    add(REPLAYS_DROPPED, n as u64)
}
pub(crate) fn replay_skipped() {
    add(REPLAYS_SKIPPED, 1)
}
pub(crate) fn replay_capped() {
    add(REPLAYS_CAPPED, 1)
}
pub(crate) fn replay_step(rows: usize, elapsed: std::time::Duration) {
    add(REPLAY_ROWS, rows as u64);
    add(REPLAY_US, elapsed.as_micros() as u64);
}
pub(crate) fn restore_exact(rows_saved: usize) {
    add(RESTORES_EXACT, 1);
    add(RESTORE_EXACT_ROWS, rows_saved as u64);
}
pub(crate) fn end_clip_store() {
    add(END_CLIP_STORES, 1)
}
pub(crate) fn kv_stored(bytes: usize, elapsed: std::time::Duration) {
    add(KV_STORES, 1);
    add(KV_STORE_BYTES, bytes as u64);
    add(KV_STORE_US, elapsed.as_micros() as u64);
}
pub(crate) fn kv_restored(rows_saved: usize) {
    add(KV_RESTORES, 1);
    add(KV_RESTORE_ROWS, rows_saved as u64);
}
pub(crate) fn kv_prefer_exact() {
    add(KV_PREFER_EXACT, 1)
}
pub(crate) fn kv_parent_missing() {
    add(KV_PARENT_MISSING, 1)
}

/// `/metrics` `own_output` (API.md): counters since boot.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct Stats {
    /// `WW_IDLE_OWN_OUTPUT` in effect (`0`, `1`, `solo`) and whether the
    /// turn-step schedule clips at assistant ends now (needs turn steps).
    pub replay: &'static str,
    pub end_clips: bool,
    /// Replays queued at a finish, admitted (started), finished at their end
    /// block (completed), dropped while running by an admission or a schedule
    /// change (interrupted), dropped before they started (dropped: `solo`
    /// admissions, schedule changes, the queue cap), admitted with nothing to
    /// do (skipped) or over `WW_IDLE_OWN_OUTPUT_MAX_ROWS` (capped).
    pub replays_queued: u64,
    pub replays_started: u64,
    pub replays_completed: u64,
    pub replays_interrupted: u64,
    pub replays_dropped: u64,
    pub replays_skipped: u64,
    pub replays_capped: u64,
    /// Rows the replays prefilled and their host wall time.
    pub replay_rows: u64,
    pub replay_ms: f64,
    /// Started replays whose end is an end clip of a longer next prompt (the
    /// rest serve a next prompt that ends in the end's block).
    pub replay_end_clips: u64,
    /// Foreground snapshots stored at an end clip the prompt passed.
    pub end_clip_stores: u64,
    /// Foreground admissions restored at an end clip (`prefix grid
    /// restore=own-output-exact`) and the rows they skipped.
    pub restores_exact: u64,
    pub restore_exact_rows_saved: u64,
    /// Round 3. `WW_IDLE_OWN_OUTPUT_FIRST` in effect; admissions whose prompt
    /// re-sent a response with a stored prediction, by outcome (first E
    /// tokens equal: it could restore at E, whether or not a replay ran).
    pub first: bool,
    pub resends_matched: u64,
    pub resends_mismatched: u64,
    /// Round 5: exact re-sends of a prediction without a non-empty reasoning
    /// (`reasoned`): neither proof nor miss, counted in neither of the two
    /// above.
    pub resends_neutral: u64,
    /// Round 5: idle replay steps deferred because a generation request had
    /// arrived and was being prepared (parsed, tokenized) at that instant.
    pub yields: u64,
    /// Round 4: conversations credited at their first finish by the prompt
    /// proof (a re-sent reasoning in a tool-call turn of the history).
    pub prompt_proofs: u64,
    /// Finished responses not replayed and queued replays that never ran, by
    /// reason (`busy` is part of `replays_dropped`).
    pub skipped_by_reason: SkippedByReason,
    /// Running replays interrupted by an arrival that does not extend their
    /// rendering (preempted: the step it waited for was of no use to it) or
    /// by their own next prompt (handoffs).
    pub preempted: u64,
    pub handoffs: u64,
    /// Requests that waited for an own-output replay step in flight: count,
    /// total and longest wait (also per request: `requests[].own_output_wait_ms`).
    pub waits: u64,
    pub wait_ms: f64,
    pub wait_max_ms: f64,
    /// `WW_PREFIX_OWN_OUTPUT_KV`: in effect now; decode-KV snapshots stored,
    /// their bytes and host time; restores (`prefix grid
    /// restore=own-output-kv`) and the rows they skipped beyond the exact
    /// restore; matches not used because an exact restore reached the same
    /// block (prefer_exact) or the parent snapshot was gone.
    pub kv: bool,
    pub kv_stores: u64,
    pub kv_store_bytes: u64,
    pub kv_store_ms: f64,
    pub kv_restores: u64,
    pub kv_restore_rows_saved: u64,
    pub kv_prefer_exact: u64,
    pub kv_parent_missing: u64,
}

/// `/metrics` `own_output.skipped_by_reason` (`Skip`).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub(crate) struct SkippedByReason {
    pub unproven: u64,
    pub mismatch: u64,
    pub watermark: u64,
    pub step_rows: u64,
    pub busy: u64,
}

static ENDS_ACTIVE: AtomicU64 = AtomicU64::new(0);
/// The model's adopted end-clip state (`Model::sync_turn_steps`).
pub(crate) fn publish_ends(on: bool) {
    ENDS_ACTIVE.store(u64::from(on), Relaxed);
}

/// Present when either flag is set in the environment or at runtime, or a
/// counter moved.
pub(crate) fn stats() -> Option<Stats> {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    let set = crate::env::var_os("WW_IDLE_OWN_OUTPUT").is_some()
        || crate::env::var_os("WW_PREFIX_OWN_OUTPUT_KV").is_some()
        || crate::runtime_flags::IDLE_OWN_OUTPUT.get().is_some()
        || crate::runtime_flags::PREFIX_OWN_OUTPUT_KV.get().is_some()
        || COUNTS.iter().any(|v| v.load(Relaxed) != 0);
    set.then(|| Stats {
        replay: match replay_mode() {
            Replay::Off => "0",
            Replay::Any => "1",
            Replay::Solo => "solo",
        },
        end_clips: ENDS_ACTIVE.load(Relaxed) != 0,
        replays_queued: c(REPLAYS_QUEUED),
        replays_started: c(REPLAYS_STARTED),
        replays_completed: c(REPLAYS_COMPLETED),
        replays_interrupted: c(REPLAYS_INTERRUPTED),
        replays_dropped: c(REPLAYS_DROPPED),
        replays_skipped: c(REPLAYS_SKIPPED),
        replays_capped: c(REPLAYS_CAPPED),
        replay_rows: c(REPLAY_ROWS),
        replay_ms: c(REPLAY_US) as f64 / 1e3,
        replay_end_clips: c(REPLAY_END_CLIPS),
        end_clip_stores: c(END_CLIP_STORES),
        restores_exact: c(RESTORES_EXACT),
        restore_exact_rows_saved: c(RESTORE_EXACT_ROWS),
        first: first_on(),
        resends_matched: c(RESENDS_MATCHED),
        resends_mismatched: c(RESENDS_MISMATCHED),
        resends_neutral: c(RESENDS_NEUTRAL),
        yields: c(YIELDS),
        prompt_proofs: c(PROMPT_PROOFS),
        skipped_by_reason: SkippedByReason {
            unproven: c(SKIP_UNPROVEN),
            mismatch: c(SKIP_MISMATCH),
            watermark: c(SKIP_WATERMARK),
            step_rows: c(SKIP_STEP_ROWS),
            busy: c(SKIP_BUSY),
        },
        preempted: c(PREEMPTED),
        handoffs: c(HANDOFFS),
        waits: c(WAITS),
        wait_ms: c(WAIT_US) as f64 / 1e3,
        wait_max_ms: c(WAIT_MAX_US) as f64 / 1e3,
        kv: kv_on(),
        kv_stores: c(KV_STORES),
        kv_store_bytes: c(KV_STORE_BYTES),
        kv_store_ms: c(KV_STORE_US) as f64 / 1e3,
        kv_restores: c(KV_RESTORES),
        kv_restore_rows_saved: c(KV_RESTORE_ROWS),
        kv_prefer_exact: c(KV_PREFER_EXACT),
        kv_parent_missing: c(KV_PARENT_MISSING),
    })
}

#[cfg(test)]
#[path = "own_output_tests.rs"]
mod tests;
