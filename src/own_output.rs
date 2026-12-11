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
/// prefill (from where its admission restored to its end block).
pub(crate) const MAX_ROWS_DEFAULT: usize = 16384;
pub(crate) const MAX_ROWS_MAX: usize = 524_288;

pub(crate) fn parse_max_rows(v: Option<&str>) -> Result<usize> {
    match v.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(MAX_ROWS_DEFAULT),
        Some(v) => {
            ensure!(v.bytes().all(|b| b.is_ascii_digit()), "WW_IDLE_OWN_OUTPUT_MAX_ROWS must be an integer, got {v:?}");
            let n: usize =
                v.parse().with_context(|| format!("WW_IDLE_OWN_OUTPUT_MAX_ROWS must be an integer, got {v:?}"))?;
            ensure!(n <= MAX_ROWS_MAX, "WW_IDLE_OWN_OUTPUT_MAX_ROWS must be between 0 and {MAX_ROWS_MAX}, got {n}");
            Ok(n)
        }
    }
}
pub(crate) fn valid_max_rows(v: &str) -> bool {
    parse_max_rows(Some(v)).is_ok() && !v.trim().is_empty() && v.trim() == v
}
pub(crate) fn encode_max_rows(v: Option<&str>) -> u64 {
    parse_max_rows(v).unwrap_or(MAX_ROWS_DEFAULT) as u64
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
    kv: bool,
}

fn boot() -> &'static Boot {
    static BOOT: OnceLock<Boot> = OnceLock::new();
    BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        Boot {
            replay: parse_replay(var("WW_IDLE_OWN_OUTPUT").as_deref()).unwrap_or(Replay::Off),
            max_rows: parse_max_rows(var("WW_IDLE_OWN_OUTPUT_MAX_ROWS").as_deref()).unwrap_or(MAX_ROWS_DEFAULT),
            kv: parse_kv(var("WW_PREFIX_OWN_OUTPUT_KV").as_deref()).unwrap_or(false),
        }
    })
}

/// Fail the boot on a bad value (`Model::open`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_replay(var("WW_IDLE_OWN_OUTPUT").as_deref())?;
    parse_max_rows(var("WW_IDLE_OWN_OUTPUT_MAX_ROWS").as_deref())?;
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
}
impl Tokens {
    pub(crate) fn of(tok: &tokenizers::Tokenizer) -> Self {
        Self {
            assistant: tok.token_to_id("<｜Assistant｜>"),
            eos: tok.token_to_id("<｜end▁of▁sentence｜>"),
            user: tok.token_to_id("<｜User｜>"),
            open: tok.token_to_id("<think>"),
            close: tok.token_to_id("</think>"),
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

/// One idle replay: waiting (token ids only) or admitted (a session).
pub(crate) enum Idle<S> {
    Pending(Vec<u32>, std::time::Instant, Work),
    Running(S, Work),
}

/// `WW_IDLE_OWN_OUTPUT=1`: rendered next prompts queued behind the current
/// replay, at most.
pub(crate) const QUEUE: usize = 8;

/// The idle replay slot (`Model::idle`): the current replay and, for
/// `WW_IDLE_OWN_OUTPUT=1`, the own-output replays queued behind it (other
/// conversations that finished while one waited). GPU-free, so the
/// scheduling rules are unit-tested with `S = ()`. Functions return what
/// they dropped (`replay_dropped` / `replay_interrupted` counts).
pub(crate) struct IdleSlot<S> {
    current: Option<Idle<S>>,
    queue: std::collections::VecDeque<Vec<u32>>,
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
        if matches!(self.current, Some(Idle::Pending(_, _, Work::Own))) || !self.queue.is_empty() {
            return false;
        }
        self.current = Some(Idle::Pending(ids, now, Work::Tool));
        true
    }
    /// An own-output replay of a finished response: replaces a pending tool
    /// replay, else waits in the queue (the oldest falls out past `QUEUE`).
    /// Replays it supersedes (`superseded`) are dropped first. Returns the
    /// replays dropped.
    pub(crate) fn queue_own(&mut self, ids: Vec<u32>, now: std::time::Instant) -> usize {
        let mut dropped = self.drop_superseded(&ids);
        if matches!(self.current, None | Some(Idle::Pending(_, _, Work::Tool))) {
            self.current = Some(Idle::Pending(ids, now, Work::Own));
        } else {
            self.queue.push_back(ids);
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
        if matches!(&self.current, Some(Idle::Pending(old, _, Work::Own)) if superseded(old, ids)) {
            self.current = None;
            dropped += 1;
        }
        let before = self.queue.len();
        self.queue.retain(|old| !superseded(old, ids));
        dropped + before - self.queue.len()
    }
    /// A foreground admission (`Model::interrupt_tool_prefill`): the running
    /// replay is dropped (an own-output replay's stores so far stay: it
    /// stores right after each step); a pending tool replay is dropped as
    /// before. Waiting own-output replays (token ids only) wait for the next
    /// idle under `Replay::Any`, and are dropped under `Replay::Solo`, so
    /// that no other client waits for them. Returns (interrupted, dropped)
    /// own-output replays.
    pub(crate) fn admission(&mut self, mode: Replay) -> (usize, usize) {
        let keep = mode == Replay::Any;
        let (mut interrupted, mut dropped) = (0, 0);
        match self.current.take() {
            Some(Idle::Running(_, Work::Own)) => interrupted = 1,
            Some(Idle::Pending(ids, since, Work::Own)) if keep => {
                self.current = Some(Idle::Pending(ids, since, Work::Own));
            }
            Some(Idle::Pending(_, _, Work::Own)) => dropped = 1,
            _ => {}
        }
        if !keep {
            dropped += self.queue.len();
            self.queue.clear();
        }
        (interrupted, dropped)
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
            if matches!(self.current, Some(Idle::Pending(_, _, Work::Own))) {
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
        let Some(Idle::Pending(_, since, Work::Tool)) = &self.current else {
            return None;
        };
        // Most local reads and edits submit the next request immediately.
        std::time::Duration::from_millis(200).checked_sub(now.saturating_duration_since(*since))
    }
    /// The next work: the current replay, else the oldest queued one.
    pub(crate) fn take(&mut self, now: std::time::Instant) -> Option<Idle<S>> {
        self.current.take().or_else(|| self.queue.pop_front().map(|ids| Idle::Pending(ids, now, Work::Own)))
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
            Some(Idle::Pending(_, _, w)) => (Some(*w), false),
            Some(Idle::Running(_, w)) => (Some(*w), true),
        };
        (work, running, self.queue.len())
    }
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
static COUNTS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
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
