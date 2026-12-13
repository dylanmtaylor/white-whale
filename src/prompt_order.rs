//! `WW_PROMPT_ORDER=rr|arrival|arrival:N`: which prefilling sessions run a
//! prompt chunk in a scheduler step (docs/notes/prompt-arrival-order-2026-12-08.md).
//!
//! `rr` (default, also when unset): every prefilling session runs one chunk
//! per step, in slot order, as before (`Model::step_batch`). Nothing here is
//! consulted on that path, so its scheduling is unchanged byte for byte.
//!
//! `arrival`: each step runs the chunk of the earliest-admitted session that
//! still has prompt tokens (FIFO by `Session::arrival`, a per-boot admission
//! counter); every other prefilling session gets an empty step. Decoding
//! sessions decode in every step as before, so a session whose prompt is done
//! decodes while later arrivals prefill. `arrival:N` adds a fairness guard:
//! after `N` consecutive chunks of one session, the next session in arrival
//! order runs one chunk.
//!
//! Runtime-switchable (`POST /admin/flags`, docs/notes/burst-ttft-and-share-extents-2026-12-13.md
//! §2.5): the scheduler reads the order once per step (`current`), so a flip
//! applies from the next step boundary to every prompt still prefilling and
//! resets the `arrival:N` streak and the short-burst count. Outputs do not
//! depend on the order (the r81/r82 identity gate), so a flip in the middle of
//! a burst is safe; it is refused only where it would change the meaning of
//! another flag whose default follows the boot order
//! (`runtime_flags::condition_refusal`).
//!
//! `WW_HEAD_PARALLEL_MIXED=0|1` (unset = on with `arrival`, off with `rr`):
//! keep head-parallel prompt attention on for a prompt chunk whose step also
//! decodes (`attention.rs`, the head-parallel gate). Outputs are unchanged
//! either way: head-parallel attention is bit-exact with the gathered path.
use anyhow::{bail, ensure, Context, Result};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    OnceLock,
};

/// `short=` without a value: one 16k chunk's worth of remaining tokens.
pub(crate) const SHORT_TOKENS_DEFAULT: usize = 16384;
/// `burst=` default: short chunks in a row that may pass over an earlier
/// arrival (two covers a short prompt's chunk plus its checkpoint tail).
pub(crate) const SHORT_BURST_DEFAULT: usize = 2;

/// `arrival:short=T[:burst=K]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Short {
    /// Remaining prompt tokens at or below which a prompt is short.
    pub tokens: usize,
    /// Short picks in a row that may pass over an earlier arrival.
    pub burst: usize,
}

/// How prompt chunks are assigned to scheduler steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// One chunk per prefilling session per step (today's rule).
    RoundRobin,
    /// One chunk per step, earliest arrival first; `guard` = `N` of `arrival:N`;
    /// `short` = the short-prompt bypass of `arrival:short=T[:burst=K]`.
    Arrival { guard: Option<usize>, short: Option<Short> },
}

impl Order {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self> {
        let Some(text) = value.map(str::trim) else {
            return Ok(Self::RoundRobin);
        };
        if matches!(text, "" | "rr") {
            return Ok(Self::RoundRobin);
        }
        let mut parts = text.split(':');
        ensure!(
            parts.next() == Some("arrival"),
            "WW_PROMPT_ORDER must be rr, arrival, arrival:N or arrival[:N]:short=T[:burst=K] (got {text:?})"
        );
        let (mut guard, mut tokens, mut burst) = (None, None, None);
        let positive = |what: &str, v: &str| -> Result<usize> {
            let n: usize = v
                .parse()
                .with_context(|| format!("invalid WW_PROMPT_ORDER {what} {v:?} in {text:?}"))?;
            ensure!(n >= 1, "WW_PROMPT_ORDER {what} must be >= 1 (got {text:?})");
            Ok(n)
        };
        for part in parts {
            if let Some(v) = part.strip_prefix("short=") {
                ensure!(tokens.is_none(), "WW_PROMPT_ORDER: short given twice in {text:?}");
                tokens = Some(positive("short", v)?);
            } else if part == "short" {
                ensure!(tokens.is_none(), "WW_PROMPT_ORDER: short given twice in {text:?}");
                tokens = Some(SHORT_TOKENS_DEFAULT);
            } else if let Some(v) = part.strip_prefix("burst=") {
                ensure!(burst.is_none(), "WW_PROMPT_ORDER: burst given twice in {text:?}");
                burst = Some(positive("burst", v)?);
            } else {
                ensure!(guard.is_none(), "WW_PROMPT_ORDER: guard given twice in {text:?}");
                ensure!(
                    !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()),
                    "invalid WW_PROMPT_ORDER component {part:?} in {text:?} (use N, short=T or burst=K)"
                );
                let n = positive("guard", part)
                    .context("WW_PROMPT_ORDER=arrival:N needs N >= 1 (use arrival for no guard)")?;
                guard = Some(n);
            }
        }
        ensure!(
            burst.is_none() || tokens.is_some(),
            "WW_PROMPT_ORDER: burst=K needs short=T (got {text:?})"
        );
        let short = tokens.map(|tokens| Short {
            tokens,
            burst: burst.unwrap_or(SHORT_BURST_DEFAULT),
        });
        Ok(Self::Arrival { guard, short })
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Self::RoundRobin => "rr".into(),
            Self::Arrival { guard, short } => {
                let mut label = String::from("arrival");
                if let Some(n) = guard {
                    label += &format!(":{n}");
                }
                if let Some(Short { tokens, burst }) = short {
                    label += &format!(":short={tokens}:burst={burst}");
                }
                label
            }
        }
    }

    /// `arrival` or `arrival:N` with no short bypass (the r80 policy).
    #[cfg(test)]
    pub(crate) const fn arrival(guard: Option<usize>) -> Self {
        Self::Arrival { guard, short: None }
    }
}

fn env(name: &str) -> Result<Option<String>> {
    match crate::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error).with_context(|| format!("invalid {name}")),
    }
}

/// `WW_HEAD_PARALLEL_MIXED` against the resolved order.
pub(crate) fn parse_mixed(value: Option<&str>, order: Order) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") => Ok(matches!(order, Order::Arrival { .. })),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_HEAD_PARALLEL_MIXED must be 0 or 1 (got {other:?})"),
    }
}

/// `WW_PREFIX_PENDING_PIN` against the resolved order: unset = on with a
/// short bypass (`arrival:short=...`), off otherwise (`rr`, and `arrival` /
/// `arrival:N` stay as measured in r80).
pub(crate) fn parse_pending_pin(value: Option<&str>, order: Order) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") => Ok(matches!(order, Order::Arrival { short: Some(_), .. })),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_PENDING_PIN must be 0 or 1 (got {other:?})"),
    }
}

/// The boot configuration: parsed once, a bad value fails `Model::open`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub order: Order,
    pub head_parallel_mixed: bool,
    /// `WW_PREFIX_PENDING_PIN`: keep a finished prompt's last checkpoint in
    /// the RAM prefix tier while other prompts are still prefilling
    /// (`PrefixCache::pin_pending`).
    pub pending_pin: bool,
    /// `WW_PROMPT_ORDER` was set (any value): `/metrics` reports `prompt_order`.
    pub reported: bool,
}

static CONFIG: OnceLock<std::result::Result<Config, String>> = OnceLock::new();

/// The process configuration from the environment.
pub(crate) fn configured() -> Result<Config> {
    CONFIG
        .get_or_init(|| {
            (|| {
                let raw = env("WW_PROMPT_ORDER")?;
                let order = Order::parse(raw.as_deref())?;
                let head_parallel_mixed =
                    parse_mixed(env("WW_HEAD_PARALLEL_MIXED")?.as_deref(), order)?;
                let pending_pin =
                    parse_pending_pin(env("WW_PREFIX_PENDING_PIN")?.as_deref(), order)?;
                Ok::<_, anyhow::Error>(Config {
                    order,
                    head_parallel_mixed,
                    pending_pin,
                    reported: raw.is_some(),
                })
            })()
            .map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// `/admin/flags` validator for `WW_PROMPT_ORDER`: exactly the boot grammar
/// (`Order::parse`), without surrounding whitespace.
pub(crate) fn valid_order(v: &str) -> bool {
    v == v.trim() && Order::parse(Some(v)).is_ok()
}

/// The order a runtime value names (`None` = unset = rr, as at boot).
pub(crate) fn order_of(value: Option<&str>) -> Option<Order> {
    Order::parse(value).ok()
}

/// The prompt order in effect now: a runtime override of `WW_PROMPT_ORDER`
/// (an interned text, `runtime_flags::PROMPT_ORDER`; unset = rr) wins over the
/// boot configuration. Read once per step by `Model::step_batch`.
pub(crate) fn current() -> Order {
    match crate::runtime_flags::PROMPT_ORDER.get() {
        Some(code) => order_of(crate::runtime_flags::text(code).as_deref()).unwrap_or(Order::RoundRobin),
        None => configured().map_or(Order::RoundRobin, |c| c.order),
    }
}

/// Whether head-parallel prompt attention may run in a step that also
/// decodes. Read by the attention gate on every prompt layer: one cached load.
///
/// A runtime override (`POST /admin/flags`) wins: 0 off, 1 on, 2 = unset,
/// i.e. the prompt order's default as at boot (`parse_mixed(None, order)`).
pub(crate) fn head_parallel_mixed() -> bool {
    match crate::runtime_flags::HEAD_PARALLEL_MIXED.get() {
        Some(2) => return configured().is_ok_and(|c| parse_mixed(None, c.order).unwrap_or(false)),
        Some(v) => return v == 1,
        None => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    // An invalid configuration never serves (`Model::open` fails on it).
    *ON.get_or_init(|| configured().is_ok_and(|c| c.head_parallel_mixed))
}

/// A session that would run a prompt chunk under round robin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate {
    /// `Session::arrival` (admission order).
    pub arrival: u64,
    /// Prompt tokens still to prefill (`prompt_len - pos`), as of this step.
    pub remaining: usize,
}

/// Picks the prefilling sessions that run a chunk in one step.
#[derive(Debug)]
pub(crate) struct Scheduler {
    order: Order,
    /// The arrival key of the session that ran the previous chunk.
    last: Option<u64>,
    /// Consecutive chunks `last` has run.
    streak: usize,
    /// `short`: short picks in a row that passed over an earlier arrival.
    short_run: usize,
}

impl Scheduler {
    pub(crate) fn new(order: Order) -> Self {
        Self {
            order,
            last: None,
            streak: 0,
            short_run: 0,
        }
    }

    /// The order in effect (`select_candidates` follows it).
    #[cfg(test)]
    pub(crate) fn order(&self) -> Order {
        self.order
    }

    /// Adopt the order in effect at a step boundary (`current`). A change
    /// starts the new order fresh: no streak (`arrival:N`), no short burst
    /// (`short=`), as at boot. Returns whether it changed.
    pub(crate) fn sync(&mut self, order: Order) -> bool {
        if order == self.order {
            return false;
        }
        eprintln!("prompt order: {} -> {} (runtime)", self.order.label(), order.label());
        *self = Self::new(order);
        stats::FLIPS.fetch_add(1, Relaxed);
        if matches!(order, Order::Arrival { .. }) {
            stats::enable();
        }
        true
    }

    fn note(&mut self, key: u64) {
        if self.last == Some(key) {
            self.streak += 1;
        } else {
            self.last = Some(key);
            self.streak = 1;
        }
    }

    #[cfg(test)]
    /// `select_candidates` with every candidate long (no remaining counts).
    pub(crate) fn select(&mut self, prefilling: &[Option<u64>]) -> Option<Vec<bool>> {
        self.select_candidates(&long_candidates(prefilling))
    }

    /// `prefilling[i]` is the step's `i`-th session if it would run a prompt
    /// chunk under round robin, `None` otherwise (decoding, finished or
    /// suspended). Returns `None` for round robin (every prefilling session
    /// runs; the caller keeps its unchanged loop), else a mask over the same
    /// indices with exactly one `true` when any session is prefilling. Equal
    /// keys never occur (`Model::start_request` numbers admissions); on a tie
    /// the earlier slot wins.
    pub(crate) fn select_candidates(&mut self, prefilling: &[Option<Candidate>]) -> Option<Vec<bool>> {
        let Order::Arrival { guard, short } = self.order else {
            return None;
        };
        let mut mask = vec![false; prefilling.len()];
        if let Some(short) = short {
            // The short candidate with the fewest remaining tokens (then the
            // earliest arrival), and the earliest arrival of all.
            let mut best: Option<(usize, u64, usize)> = None;
            let mut earliest: Option<u64> = None;
            for (slot, c) in prefilling.iter().enumerate() {
                let Some(c) = *c else { continue };
                if earliest.is_none_or(|e| c.arrival < e) {
                    earliest = Some(c.arrival);
                }
                if c.remaining <= short.tokens
                    && best.is_none_or(|(r, a, _)| (c.remaining, c.arrival) < (r, a))
                {
                    best = Some((c.remaining, c.arrival, slot));
                }
            }
            if let Some((_, key, slot)) = best {
                let passes_over = earliest != Some(key);
                if !passes_over || self.short_run < short.burst {
                    if passes_over {
                        self.short_run += 1;
                        stats::SHORT_FIRST.fetch_add(1, Relaxed);
                    } else {
                        self.short_run = 0;
                    }
                    self.note(key);
                    mask[slot] = true;
                    return Some(mask);
                }
                stats::BURST_YIELDS.fetch_add(1, Relaxed);
            }
            self.short_run = 0;
        }
        // The two earliest arrivals, as (key, slot).
        let mut first: Option<(u64, usize)> = None;
        let mut second: Option<(u64, usize)> = None;
        for (slot, c) in prefilling.iter().enumerate() {
            let Some(Candidate { arrival: key, .. }) = *c else { continue };
            if first.is_none_or(|(k, _)| key < k) {
                second = first;
                first = Some((key, slot));
            } else if second.is_none_or(|(k, _)| key < k) {
                second = Some((key, slot));
            }
        }
        let Some(first) = first else {
            return Some(mask);
        };
        let yield_once = guard.is_some_and(|n| self.last == Some(first.0) && self.streak >= n);
        let pick = match second {
            Some(second) if yield_once => {
                stats::GUARD_YIELDS.fetch_add(1, Relaxed);
                second
            }
            _ => first,
        };
        self.note(pick.0);
        mask[pick.1] = true;
        Some(mask)
    }
}

#[cfg(test)]
fn long_candidates(prefilling: &[Option<u64>]) -> Vec<Option<Candidate>> {
    prefilling
        .iter()
        .map(|k| k.map(|arrival| Candidate { arrival, remaining: usize::MAX }))
        .collect()
}

impl Scheduler {
    #[cfg(test)]
    /// `select_lanes_candidates` with every candidate long.
    pub(crate) fn select_lanes(&mut self, prefilling: &[Option<u64>], lanes: usize) -> Option<Vec<bool>> {
        self.select_lanes_candidates(&long_candidates(prefilling), lanes)
    }

    /// `WW_PROMPT_LANES`: `select_candidates` for `lanes` prompt lanes. One
    /// lane is exactly `select_candidates`. Two lanes under `arrival` run the
    /// two earliest arrivals (one session if only one is prefilling); the
    /// `arrival:N` guard has nothing to yield then (the second-earliest runs
    /// every step anyway) and is not consulted. With `short`, the two lanes
    /// take the two first candidates in short-first order (short ones by
    /// fewest remaining tokens, then the rest by arrival); the burst bound is
    /// not applied (the earliest long prompt keeps a lane whenever fewer than
    /// two short prompts wait). Round robin returns `None` as before.
    pub(crate) fn select_lanes_candidates(&mut self, prefilling: &[Option<Candidate>], lanes: usize) -> Option<Vec<bool>> {
        if lanes < 2 {
            return self.select_candidates(prefilling);
        }
        let Order::Arrival { short, .. } = self.order else {
            return None;
        };
        // (class, primary, arrival, slot): short = (0, remaining), long = (1, arrival).
        let mut keyed: Vec<(u8, u64, u64, usize)> = prefilling
            .iter()
            .enumerate()
            .filter_map(|(slot, c)| {
                c.map(|c| match short {
                    Some(s) if c.remaining <= s.tokens => (0, c.remaining as u64, c.arrival, slot),
                    Some(_) => (1, c.arrival, c.arrival, slot),
                    None => (0, c.arrival, c.arrival, slot),
                })
            })
            .collect();
        keyed.sort_unstable();
        let mut mask = vec![false; prefilling.len()];
        for &(_, _, _, slot) in keyed.iter().take(lanes) {
            mask[slot] = true;
        }
        if let Some(&(_, _, first, _)) = keyed.first() {
            self.note(first);
        }
        Some(mask)
    }
}

/// `WW_PROMPT_LANES=2` with a `short=` order is refused at boot: the
/// two-lane selection (`select_lanes_candidates`) has no burst bound, so a
/// stream of short prompts could hold both lanes.
pub(crate) fn check_lanes(order: Order, lanes: usize) -> Result<()> {
    if lanes >= 2 {
        if let Order::Arrival { short: Some(_), .. } = order {
            bail!(
                "WW_PROMPT_LANES={lanes} is not supported with WW_PROMPT_ORDER={} (the two-lane selection has no \
                 burst bound)",
                order.label()
            );
        }
    }
    Ok(())
}

/// One session's view at the end of a scheduler step, for
/// `WW_PREFIX_PENDING_PIN` (`pin_events`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PinView {
    /// Prefilling when the step began.
    pub was_prefill: bool,
    /// `Session::is_prefill` now.
    pub is_prefill: bool,
    /// Prefilling now and a candidate for later steps (not suspended, not
    /// finished): keeps the burst open.
    pub live_prefill: bool,
    /// The step's result for this session was `Ok`.
    pub ok: bool,
}

/// `WW_PREFIX_PENDING_PIN` at the end of a step: the indices whose prompt
/// ended in this step with an `Ok` result (pin their last checkpoint), and
/// whether no prompt is left prefilling among the step's sessions (release
/// every pin). A session that errored is not pinned; a session that left the
/// batch (finished, cancelled, errored, swapped out) no longer holds the
/// burst open, so its pins and everybody's end at the first step in which
/// no prompt prefills.
pub(crate) fn pin_events(views: &[PinView]) -> (Vec<usize>, bool) {
    let ended = views
        .iter()
        .enumerate()
        .filter(|(_, v)| v.was_prefill && !v.is_prefill && v.ok)
        .map(|(i, _)| i)
        .collect();
    (ended, !views.iter().any(|v| v.live_prefill))
}

/// `/metrics` `prompt_order` (present whenever `WW_PROMPT_ORDER` is set).
pub(crate) mod stats {
    use super::*;

    pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);
    pub(super) static CHUNKS: AtomicU64 = AtomicU64::new(0);
    pub(super) static MIXED_CHUNKS: AtomicU64 = AtomicU64::new(0);
    pub(super) static DEFERRED: AtomicU64 = AtomicU64::new(0);
    pub(super) static GUARD_YIELDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static SHORT_FIRST: AtomicU64 = AtomicU64::new(0);
    pub(super) static BURST_YIELDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKENS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKEN_MS_SUM: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKEN_MS_MAX: AtomicU64 = AtomicU64::new(0);
    pub(super) static FLIPS: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, serde::Serialize)]
    pub(crate) struct Stats {
        /// `rr`, `arrival` or `arrival:N` (the order in effect, a runtime
        /// change included).
        pub mode: String,
        /// Runtime order changes adopted at a step boundary.
        pub order_flips: u64,
        /// Head-parallel prompt attention allowed in steps that also decode.
        pub head_parallel_mixed: bool,
        /// Prompt chunks run by scheduler steps.
        pub chunks: u64,
        /// Of those, chunks whose step also decoded.
        pub mixed_chunks: u64,
        /// Prefilling sessions passed over by `arrival` (one per session per step).
        pub deferred: u64,
        /// `arrival:N` turns given to the second-earliest session.
        pub guard_yields: u64,
        /// `short`: short chunks run ahead of an earlier arrival.
        pub short_first: u64,
        /// `short`: steps where the burst bound gave the chunk back to the
        /// arrival rule although a short prompt was waiting.
        pub burst_yields: u64,
        /// `WW_PREFIX_PENDING_PIN` in effect.
        pub prefix_pending_pin: bool,
        /// RAM prefix tier counters (`prefix::tier_stats`, whole boot).
        #[serde(flatten)]
        pub prefix: crate::prefix::tier_stats::Stats,
        /// Requests whose first token left a scheduler step, and the server
        /// time from admission to the end of that step (ms).
        pub first_tokens: u64,
        pub first_token_ms_sum: u64,
        pub first_token_ms_max: u64,
    }

    pub(crate) fn enable() {
        ENABLED.store(true, Relaxed);
    }

    pub(crate) fn enabled() -> bool {
        ENABLED.load(Relaxed)
    }

    pub(crate) fn chunk(mixed: bool) {
        if enabled() {
            CHUNKS.fetch_add(1, Relaxed);
            MIXED_CHUNKS.fetch_add(u64::from(mixed), Relaxed);
        }
    }

    pub(crate) fn deferred() {
        DEFERRED.fetch_add(1, Relaxed);
    }

    pub(crate) fn first_token(elapsed: std::time::Duration) {
        let ms = elapsed.as_millis() as u64;
        FIRST_TOKENS.fetch_add(1, Relaxed);
        FIRST_TOKEN_MS_SUM.fetch_add(ms, Relaxed);
        FIRST_TOKEN_MS_MAX.fetch_max(ms, Relaxed);
    }

    pub(crate) fn stats() -> Option<Stats> {
        if !enabled() {
            return None;
        }
        let config = configured().ok()?;
        Some(Stats {
            mode: current().label(),
            order_flips: FLIPS.load(Relaxed),
            // The value in effect (a runtime override included).
            head_parallel_mixed: crate::model::prompt_order::head_parallel_mixed(),
            chunks: CHUNKS.load(Relaxed),
            mixed_chunks: MIXED_CHUNKS.load(Relaxed),
            deferred: DEFERRED.load(Relaxed),
            guard_yields: GUARD_YIELDS.load(Relaxed),
            short_first: SHORT_FIRST.load(Relaxed),
            burst_yields: BURST_YIELDS.load(Relaxed),
            prefix_pending_pin: config.pending_pin,
            prefix: crate::prefix::tier_stats::stats(),
            first_tokens: FIRST_TOKENS.load(Relaxed),
            first_token_ms_sum: FIRST_TOKEN_MS_SUM.load(Relaxed),
            first_token_ms_max: FIRST_TOKEN_MS_MAX.load(Relaxed),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn parses_orders_and_the_mixed_gate() -> Result<()> {
        assert_eq!(Order::parse(None)?, Order::RoundRobin);
        assert_eq!(Order::parse(Some(""))?, Order::RoundRobin);
        assert_eq!(Order::parse(Some("rr"))?, Order::RoundRobin);
        assert_eq!(Order::parse(Some("arrival"))?, Order::arrival(None));
        assert_eq!(Order::parse(Some(" arrival:3 "))?, Order::arrival(Some(3)));
        for bad in ["fifo", "arrival:", "arrival:0", "arrival:-1", "arrival:x", "RR", "round-robin"] {
            assert!(Order::parse(Some(bad)).is_err(), "{bad} accepted");
        }
        assert_eq!(Order::parse(Some("arrival:4"))?.label(), "arrival:4");
        let arrival = Order::arrival(None);
        assert!(!parse_mixed(None, Order::RoundRobin)?);
        assert!(parse_mixed(None, arrival)?);
        assert!(parse_mixed(Some("1"), Order::RoundRobin)?);
        assert!(!parse_mixed(Some("0"), arrival)?);
        assert!(parse_mixed(Some("yes"), arrival).is_err());
        Ok(())
    }

    #[test]
    fn round_robin_selects_nothing_and_keeps_no_state() {
        let mut s = Scheduler::new(Order::RoundRobin);
        assert_eq!(s.select(&[Some(3), None, Some(1)]), None);
        assert_eq!((s.last, s.streak), (None, 0));
    }

    #[test]
    fn arrival_runs_the_earliest_prefilling_session_whatever_its_slot() {
        let mut s = Scheduler::new(Order::arrival(None));
        // Slots out of arrival order; slot 1 decodes.
        assert_eq!(s.select(&[Some(7), None, Some(2), Some(5)]), Some(vec![false, false, true, false]));
        assert_eq!(s.select(&[Some(7), None, Some(2), Some(5)]), Some(vec![false, false, true, false]));
        // Session 2 finished its prompt: next in arrival order.
        assert_eq!(s.select(&[Some(7), None, None, Some(5)]), Some(vec![false, false, false, true]));
        // A later arrival does not pre-empt an earlier one ...
        assert_eq!(s.select(&[Some(7), Some(9), None, Some(5)]), Some(vec![false, false, false, true]));
        // ... and nothing prefilling selects nothing.
        assert_eq!(s.select(&[None, None]), Some(vec![false, false]));
        assert_eq!(s.select(&[]), Some(vec![]));
    }

    #[test]
    fn guard_yields_one_chunk_after_n_consecutive() {
        let mut s = Scheduler::new(Order::arrival(Some(2)));
        let step = [Some(1), Some(2), Some(3)];
        let picks: Vec<usize> = (0..9)
            .map(|_| s.select(&step).unwrap().iter().position(|&b| b).unwrap())
            .collect();
        // Two of the earliest, then one of the next earliest, repeating.
        assert_eq!(picks, [0, 0, 1, 0, 0, 1, 0, 0, 1]);
        // Alone, the earliest session keeps running past the guard.
        let mut s = Scheduler::new(Order::arrival(Some(1)));
        for _ in 0..4 {
            assert_eq!(s.select(&[None, Some(4)]), Some(vec![false, true]));
        }
        // `arrival:1` alternates the two earliest.
        let picks: Vec<usize> = (0..4)
            .map(|_| s.select(&[Some(4), Some(6), Some(5)]).unwrap().iter().position(|&b| b).unwrap())
            .collect();
        assert_eq!(picks, [2, 0, 2, 0]);
    }

    /// A CPU model of `Model::step_batch` over a mocked engine. Per-session
    /// state is a hash chain over (position, token) the way a session's KV
    /// depends only on its own tokens; a shared "expert cache" mutates with
    /// every chunk and decode row in step order and feeds only a speed counter,
    /// like the engine's cross-session state (expert cache, pools, staging).
    /// Outputs must not depend on the order, the slot layout or the guard.
    struct Mock {
        chunk: usize,
        cache: HashMap<u64, u64>,
        uploads: u64,
    }

    #[derive(Clone)]
    struct MockSession {
        arrival: u64,
        prompt: Vec<u32>,
        pos: usize,
        state: u64,
        limit: usize,
        out: Vec<u32>,
        first_step: Option<usize>,
        /// Prompt chunks run by the whole engine when the step that emitted
        /// this session's first token ended (the clock the simulator uses).
        first_time: Option<usize>,
    }

    fn mix(a: u64, b: u64) -> u64 {
        (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(23).wrapping_mul(0xbf58_476d_1ce4_e5b9)
    }

    impl Mock {
        fn touch(&mut self, key: u64) {
            let slot = key % 8;
            if self.cache.insert(slot, key) != Some(key) {
                self.uploads += 1;
            }
        }
        fn chunk(&mut self, s: &mut MockSession) {
            let end = (s.pos + self.chunk).min(s.prompt.len());
            for (i, &t) in s.prompt[s.pos..end].iter().enumerate() {
                s.state = mix(s.state, ((s.pos + i) as u64) << 32 | t as u64);
                self.touch(t as u64);
            }
            s.pos = end;
            if s.pos == s.prompt.len() {
                s.out.push((s.state % 1000) as u32);
            }
        }
        fn decode(&mut self, s: &mut MockSession) {
            let last = *s.out.last().unwrap();
            s.state = mix(s.state, last as u64);
            self.touch(last as u64 + 7);
            s.out.push((s.state % 1000) as u32);
        }
    }

    /// Run `arrivals` (step at which each request arrives, its prompt length
    /// and output limit) to completion; slots are filled in `slot_order`.
    fn run(order: Order, arrivals: &[(usize, usize, usize)], slot_order: &[usize]) -> (Vec<MockSession>, Vec<(usize, bool, Vec<u64>)>) {
        run_with(order, None, arrivals, slot_order)
    }

    /// `run` with a runtime order change adopted at the start of step `flip.0`
    /// (`Scheduler::sync`, as `Model::step_batch` does at a step boundary).
    fn run_with(
        order: Order,
        flip: Option<(usize, Order)>,
        arrivals: &[(usize, usize, usize)],
        slot_order: &[usize],
    ) -> (Vec<MockSession>, Vec<(usize, bool, Vec<u64>)>) {
        let mut sched = Scheduler::new(order);
        let mut mock = Mock { chunk: 4, cache: HashMap::new(), uploads: 0 };
        let mut all: Vec<MockSession> = arrivals
            .iter()
            .enumerate()
            .map(|(i, &(_, len, limit))| MockSession {
                arrival: i as u64,
                prompt: (0..len).map(|t| (t * 31 + i * 7) as u32 % 97).collect(),
                pos: 0,
                state: 17,
                limit,
                out: vec![],
                first_step: None,
                first_time: None,
            })
            .collect();
        let mut slots: Vec<usize> = Vec::new();
        // Per step: prompt chunks run (session arrival keys), whether any
        // session decoded, decoding keys.
        let mut trace = Vec::new();
        let mut clock = 0;
        for step in 0..10_000 {
            for &i in slot_order {
                if arrivals[i].0 == step {
                    slots.push(i);
                }
            }
            let done = |s: &MockSession| s.out.len() >= s.limit;
            if all.iter().all(done) {
                break;
            }
            if let Some((at, to)) = flip.filter(|(at, _)| *at == step) {
                let _ = at;
                sched.sync(to);
            }
            let live: Vec<usize> = slots.iter().copied().filter(|&i| !done(&all[i])).collect();
            let prefilling: Vec<Option<Candidate>> = live
                .iter()
                .map(|&i| {
                    (all[i].pos < all[i].prompt.len()).then_some(Candidate {
                        arrival: all[i].arrival,
                        remaining: all[i].prompt.len() - all[i].pos,
                    })
                })
                .collect();
            let mask = sched.select_candidates(&prefilling);
            let decoding = prefilling.iter().any(Option::is_none);
            let mut ran = Vec::new();
            let mut decoders = Vec::new();
            let mut work = Vec::new();
            for (n, &i) in live.iter().enumerate() {
                if prefilling[n].is_some() {
                    if mask.as_ref().is_none_or(|m| m[n]) {
                        ran.push(all[i].arrival);
                        clock += 1;
                        mock.chunk(&mut all[i]);
                        if all[i].pos == all[i].prompt.len() {
                            all[i].first_step = Some(step);
                        }
                    }
                } else {
                    work.push(i);
                }
            }
            for i in work {
                decoders.push(all[i].arrival);
                mock.decode(&mut all[i]);
            }
            let _ = decoders;
            for s in all.iter_mut().filter(|s| s.first_step == Some(step)) {
                s.first_time = Some(clock);
            }
            trace.push((step, decoding, ran));
        }
        assert!(mock.uploads > 0);
        (all, trace)
    }

    fn outputs(sessions: &[MockSession]) -> Vec<Vec<u32>> {
        sessions.iter().map(|s| s.out.clone()).collect()
    }

    #[test]
    fn arrival_order_serves_fifo_decodes_early_and_keeps_every_output() {
        // Six equal prompts arriving together (the 404k prime in miniature:
        // 34 chunks each) plus a short request admitted last.
        let mut arrivals = vec![(0, 34 * 4, 8); 6];
        arrivals.push((0, 6, 3));
        let identity: Vec<usize> = (0..arrivals.len()).collect();
        let (rr, rr_trace) = run(Order::RoundRobin, &arrivals, &identity);
        let (fifo, fifo_trace) = run(Order::arrival(None), &arrivals, &identity);
        assert_eq!(outputs(&rr), outputs(&fifo));
        // Round robin: the six prompts finish in the same step, after all
        // 206 chunks (the short request finished early and decodes).
        let rr_first: Vec<usize> = rr[..6].iter().map(|s| s.first_time.unwrap()).collect();
        assert_eq!(rr_first, [206; 6]);
        assert_eq!(rr[6].first_time, Some(14));
        assert!(rr_trace.iter().any(|(_, _, ran)| ran.len() == 7));
        // Arrival: one chunk per step, sessions in arrival order, the first
        // done after its own 34 chunks; the short request waits its turn.
        assert!(fifo_trace.iter().all(|(_, _, ran)| ran.len() <= 1));
        let served: Vec<u64> = fifo_trace.iter().flat_map(|(_, _, ran)| ran.iter().copied()).collect();
        let mut sorted = served.clone();
        sorted.sort();
        assert_eq!(served, sorted, "chunks not served in arrival order");
        let fifo_first: Vec<usize> = fifo.iter().map(|s| s.first_time.unwrap()).collect();
        assert_eq!(fifo_first, [34, 68, 102, 136, 170, 204, 206]);
        // Same total prompt work: the last prompt ends where round robin's do.
        assert_eq!(fifo_first.iter().max(), rr_first.iter().max());
        let mean = |v: &[usize]| v.iter().sum::<usize>() as f64 / v.len() as f64;
        assert!(mean(&fifo_first[..6]) < 0.6 * mean(&rr_first));
        // A finished session decodes in the same steps as later prompt chunks.
        assert!(fifo_trace.iter().any(|(_, decoding, ran)| *decoding && ran.len() == 1));
    }

    #[test]
    fn outputs_do_not_depend_on_order_slots_or_guard() {
        // Staggered arrivals, unequal prompts and outputs.
        let arrivals = [(0, 37, 5), (0, 9, 12), (3, 50, 2), (5, 1, 4), (5, 22, 9), (30, 13, 6)];
        let identity: Vec<usize> = (0..arrivals.len()).collect();
        let reference = outputs(&run(Order::RoundRobin, &arrivals, &identity).0);
        let orders = [
            Order::RoundRobin,
            Order::arrival(None),
            Order::arrival(Some(1)),
            Order::arrival(Some(3)),
            Order::parse(Some("arrival:short=8")).unwrap(),
            Order::parse(Some("arrival:2:short=12:burst=1")).unwrap(),
            Order::parse(Some("arrival:short=1000")).unwrap(),
        ];
        for order in orders {
            for slot_order in [identity.clone(), identity.iter().rev().copied().collect(), vec![3, 1, 5, 0, 4, 2]] {
                let (sessions, trace) = run(order, &arrivals, &slot_order);
                assert_eq!(outputs(&sessions), reference, "{order:?} {slot_order:?}");
                if let Order::Arrival { guard, short } = order {
                    assert!(trace.iter().all(|(_, _, ran)| ran.len() <= 1));
                    // With no guard, chunks follow arrival among the sessions present.
                    if guard.is_none() && short.is_none() {
                        let mut admitted: Vec<u64> = Vec::new();
                        for (step, _, ran) in &trace {
                            for (i, a) in arrivals.iter().enumerate() {
                                if a.0 == *step {
                                    admitted.push(i as u64);
                                }
                            }
                            if let Some(&key) = ran.first() {
                                let waiting = sessions
                                    .iter()
                                    .filter(|s| admitted.contains(&s.arrival))
                                    .filter(|s| s.first_step.is_none_or(|f| f >= *step))
                                    .map(|s| s.arrival)
                                    .min();
                                assert_eq!(Some(key), waiting, "step {step}");
                            }
                        }
                    }
                }
            }
        }
    }

    fn c(arrival: u64, remaining: usize) -> Option<Candidate> {
        Some(Candidate { arrival, remaining })
    }

    fn picked(mask: Option<Vec<bool>>) -> Option<usize> {
        let mask = mask.expect("arrival orders return a mask");
        assert!(mask.iter().filter(|&&b| b).count() <= 1);
        mask.iter().position(|&b| b)
    }

    #[test]
    fn parses_short_orders_labels_and_the_pin_default() -> Result<()> {
        let short = |tokens, burst| Some(Short { tokens, burst });
        assert_eq!(
            Order::parse(Some("arrival:short=16384"))?,
            Order::Arrival { guard: None, short: short(16384, 2) }
        );
        assert_eq!(Order::parse(Some("arrival:short"))?, Order::Arrival { guard: None, short: short(16384, 2) });
        assert_eq!(
            Order::parse(Some("arrival:3:short=8192:burst=4"))?,
            Order::Arrival { guard: Some(3), short: short(8192, 4) }
        );
        assert_eq!(
            Order::parse(Some(" arrival:burst=1:short=100:2 "))?,
            Order::Arrival { guard: Some(2), short: short(100, 1) }
        );
        for bad in [
            "arrival:short=0",
            "arrival:short=x",
            "arrival:short=",
            "arrival:burst=2",
            "arrival:burst=0:short=5",
            "arrival:short=1:short=2",
            "arrival:short:short=3",
            "arrival:2:3",
            "arrival:short=5:",
            "arrival::short=5",
            "rr:short=5",
            "short=5",
            "arrival:SHORT=5",
        ] {
            assert!(Order::parse(Some(bad)).is_err(), "{bad} accepted");
        }
        assert_eq!(Order::parse(Some("arrival:short=16384"))?.label(), "arrival:short=16384:burst=2");
        assert_eq!(Order::parse(Some("arrival:burst=3:4:short=7"))?.label(), "arrival:4:short=7:burst=3");
        // Labels parse back to the same order.
        for text in ["rr", "arrival", "arrival:5", "arrival:short=9:burst=1", "arrival:2:short=9:burst=7"] {
            let order = Order::parse(Some(text))?;
            assert_eq!(Order::parse(Some(&order.label()))?, order);
        }
        // Pending pins: on by default only with a short bypass.
        let short_order = Order::parse(Some("arrival:short=16384"))?;
        assert!(!parse_pending_pin(None, Order::RoundRobin)?);
        assert!(!parse_pending_pin(None, Order::arrival(None))?);
        assert!(!parse_pending_pin(None, Order::arrival(Some(4)))?);
        assert!(parse_pending_pin(None, short_order)?);
        assert!(parse_pending_pin(Some(""), short_order)?);
        assert!(!parse_pending_pin(Some("0"), short_order)?);
        assert!(parse_pending_pin(Some("1"), Order::RoundRobin)?);
        assert!(parse_pending_pin(Some("on"), short_order).is_err());
        // The short order keeps head-parallel in mixed steps like `arrival`.
        assert!(parse_mixed(None, short_order)?);
        Ok(())
    }

    #[test]
    fn short_prompts_run_first_fewest_remaining_then_arrival() {
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100")).unwrap());
        // A long earliest arrival (slot 0), three short ones: the fewest
        // remaining wins whatever its slot or arrival.
        assert_eq!(picked(s.select_candidates(&[c(0, 5000), c(3, 90), c(1, 40), c(2, 100)])), Some(2));
        // Equal remaining: the earlier arrival.
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100")).unwrap());
        assert_eq!(picked(s.select_candidates(&[c(0, 5000), c(5, 60), c(4, 60)])), Some(2));
        // Only long prompts: arrival order, as `arrival`.
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100")).unwrap());
        assert_eq!(picked(s.select_candidates(&[c(7, 500), None, c(2, 101), c(5, 300)])), Some(2));
        assert_eq!(picked(s.select_candidates(&[c(7, 500), None, None, c(5, 300)])), Some(3));
        // Nothing prefilling: an empty mask.
        assert_eq!(s.select_candidates(&[None, None]), Some(vec![false, false]));
        assert_eq!(s.select_candidates(&[]), Some(vec![]));
        // Round robin ignores everything.
        let mut rr = Scheduler::new(Order::RoundRobin);
        assert_eq!(rr.select_candidates(&[c(0, 1), c(1, 1)]), None);
        assert_eq!((rr.last, rr.streak, rr.short_run), (None, 0, 0));
    }

    #[test]
    fn burst_bound_gives_the_oldest_prompt_one_chunk_in_k_plus_one() {
        for burst in [1, 2, 3] {
            let mut s = Scheduler::new(Order::parse(Some(&format!("arrival:short=100:burst={burst}"))).unwrap());
            // A stream of short prompts behind a long one that never ends.
            let mut picks = Vec::new();
            for step in 0..12u64 {
                let cands = [c(0, 100_000), c(1 + step, 50)];
                picks.push(picked(s.select_candidates(&cands)).unwrap());
            }
            let expected: Vec<usize> = (0..12).map(|i| usize::from(i % (burst + 1) != burst)).collect();
            assert_eq!(picks, expected, "burst={burst}");
        }
        // A short prompt that is itself the oldest is not bounded.
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100:burst=1")).unwrap());
        for _ in 0..5 {
            assert_eq!(picked(s.select_candidates(&[c(9, 5000), c(3, 80)])), Some(1));
        }
        assert_eq!(s.short_run, 0);
        // After the bound, the arrival rule runs. Its `N` guard counts
        // consecutive chunks of one session, so a short chunk in between
        // restarts the oldest prompt's streak: with shorts interleaved the
        // guard does not yield.
        let mut s = Scheduler::new(Order::parse(Some("arrival:1:short=100:burst=1")).unwrap());
        let cands = [c(0, 9000), c(1, 9000), c(2, 10)];
        let picks: Vec<usize> = (0..6).map(|_| picked(s.select_candidates(&cands)).unwrap()).collect();
        assert_eq!(picks, [2, 0, 2, 0, 2, 0]);
        // Without shorts it yields as in `arrival:1`.
        let cands = [c(0, 9000), c(1, 9000)];
        let picks: Vec<usize> = (0..4).map(|_| picked(s.select_candidates(&cands)).unwrap()).collect();
        assert_eq!(picks, [1, 0, 1, 0]);
    }

    #[test]
    fn remaining_counts_drive_the_class_and_the_bound_follows_the_oldest() {
        // The r80 probe in miniature: a long prompt, then a short one whose
        // first chunk leaves a short tail, then the long prompt's own tail
        // becomes short. Chunks of 1000, threshold 1500.
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=1500")).unwrap());
        let (mut long, mut short) = (4500usize, 1200usize);
        let mut picks = Vec::new();
        while long > 0 || short > 0 {
            let cands = [(long > 0).then_some(Candidate { arrival: 0, remaining: long }),
                         (short > 0).then_some(Candidate { arrival: 1, remaining: short })];
            let slot = picked(s.select_candidates(&cands)).unwrap();
            let r = if slot == 0 { &mut long } else { &mut short };
            *r -= (*r).min(1000);
            picks.push(slot);
        }
        // Short first (1200 -> 200 -> done) although the long arrived first;
        // the long prompt then runs alone, its last 500 as a short tail.
        assert_eq!(picks, [1, 1, 0, 0, 0, 0, 0]);
        // A long prompt whose tail became short keeps the bound's protection:
        // it is the oldest, so newer short prompts cannot starve it.
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=1500:burst=2")).unwrap());
        let mut tail = 1400usize;
        let mut picks = Vec::new();
        let mut next_key = 1;
        while tail > 0 {
            next_key += 1;
            let cands = [c(0, tail), c(next_key, 300)];
            let slot = picked(s.select_candidates(&cands)).unwrap();
            if slot == 0 {
                tail -= tail.min(1000);
            }
            picks.push(slot);
        }
        assert_eq!(picks, [1, 1, 0, 1, 1, 0]);
    }

    #[test]
    fn a_session_finishing_mid_step_leaves_the_candidates() {
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100:burst=1")).unwrap());
        // Step 1: the short prompt runs (passes over the long one: run = 1).
        assert_eq!(picked(s.select_candidates(&[c(0, 9000), c(1, 30), None])), Some(1));
        assert_eq!(s.short_run, 1);
        // It finished in that step (now decoding: `None`); a new short one
        // arrived. The bound is spent: the long prompt runs, which resets it.
        assert_eq!(picked(s.select_candidates(&[c(0, 9000), None, c(2, 50)])), Some(0));
        assert_eq!(s.short_run, 0);
        assert_eq!(picked(s.select_candidates(&[c(0, 8000), None, c(2, 50)])), Some(2));
        // The long prompt finishes (an error or a cancel removes it the same
        // way): the short one is the oldest left and is not bounded.
        assert_eq!(picked(s.select_candidates(&[None, None, c(2, 50)])), Some(2));
        assert_eq!(s.short_run, 0);
        assert_eq!(picked(s.select_candidates(&[None, None, None])), None);
    }

    #[test]
    fn lanes_take_short_first_then_arrival() {
        let mut s = Scheduler::new(Order::parse(Some("arrival:short=100")).unwrap());
        assert_eq!(
            s.select_lanes_candidates(&[c(0, 9000), c(3, 90), c(1, 5000), c(2, 40)], 2),
            Some(vec![false, true, false, true])
        );
        assert_eq!(
            s.select_lanes_candidates(&[c(0, 9000), c(3, 90), c(1, 5000), None], 2),
            Some(vec![true, true, false, false])
        );
        // Without `short` the lanes path is r80's: the two earliest.
        let mut s = Scheduler::new(Order::arrival(None));
        assert_eq!(
            s.select_lanes_candidates(&[c(0, 9000), c(3, 90), c(1, 5000), c(2, 40)], 2),
            Some(vec![true, false, true, false])
        );
        assert_eq!(Scheduler::new(Order::RoundRobin).select_lanes_candidates(&[c(0, 1)], 2), None);
    }

    /// `tests/prompt_order_fixture.json`: pick sequences of the simulator's
    /// `Picker` (benchmarks/harness/analysis/prefill_pipeline_sim.py) over
    /// the probe, stream and agents workloads; the Rust scheduler must make
    /// the same picks.
    #[test]
    fn scheduler_matches_the_simulator_fixture() -> Result<()> {
        #[derive(serde::Deserialize)]
        struct Step {
            cands: Vec<Option<(u64, usize)>>,
            pick: Option<i64>,
        }
        #[derive(serde::Deserialize)]
        struct Case {
            order: String,
            workload: String,
            steps: Vec<Step>,
        }
        #[derive(serde::Deserialize)]
        struct Fixture {
            cases: Vec<Case>,
        }
        let fixture: Fixture = serde_json::from_str(include_str!("../tests/prompt_order_fixture.json"))?;
        assert!(fixture.cases.len() >= 20);
        let mut short_picks = 0;
        for case in fixture.cases {
            let mut s = Scheduler::new(Order::parse(Some(&case.order))?);
            for (n, step) in case.steps.iter().enumerate() {
                let cands: Vec<Option<Candidate>> = step
                    .cands
                    .iter()
                    .map(|c| c.map(|(arrival, remaining)| Candidate { arrival, remaining }))
                    .collect();
                let got = s.select_candidates(&cands);
                let want = step.pick.map(|p| {
                    let mut mask = vec![false; cands.len()];
                    if p >= 0 {
                        mask[p as usize] = true;
                    }
                    mask
                });
                assert_eq!(got, want, "{} {} step {n}", case.order, case.workload);
                if case.order.contains("short") && step.pick.is_some_and(|p| p >= 0) {
                    short_picks += usize::from(cands[step.pick.unwrap() as usize].unwrap().remaining <= 8192);
                }
            }
        }
        assert!(short_picks > 50, "the fixture exercises the short path ({short_picks})");
        Ok(())
    }

    #[test]
    fn short_order_serves_a_late_short_prompt_without_waiting_for_the_long_one() {
        // The r80 probe in the mock engine (chunk 4): a 49-chunk prompt at
        // step 0, a 2-chunk prompt at step 3.
        let arrivals = [(0, 49 * 4, 4), (3, 6, 4)];
        let identity = [0, 1];
        let (rr, _) = run(Order::RoundRobin, &arrivals, &identity);
        let (fifo, _) = run(Order::arrival(None), &arrivals, &identity);
        let (short, trace) = run(Order::parse(Some("arrival:short=8")).unwrap(), &arrivals, &identity);
        assert_eq!(outputs(&rr), outputs(&short));
        assert_eq!(outputs(&fifo), outputs(&short));
        let wait = |s: &[MockSession]| s[1].first_time.unwrap();
        // Chunks run by the engine when the short prompt's first token left
        // (it arrived after 3): round robin interleaves (long + short in each
        // of two steps), arrival makes it wait for all 49 long chunks, the
        // short order for none.
        assert_eq!(wait(&rr), 7);
        assert_eq!(wait(&fifo), 51);
        assert_eq!(wait(&short), 5);
        // The long prompt loses only the short prompt's two chunks.
        assert_eq!(short[0].first_time, Some(51));
        assert!(trace.iter().all(|(_, _, ran)| ran.len() <= 1));
    }

    #[test]
    fn pin_events_pin_ended_prompts_and_release_when_no_prompt_is_left() {
        let v = |was_prefill, is_prefill, live_prefill, ok| PinView { was_prefill, is_prefill, live_prefill, ok };
        // One prompt ended, another still prefills (deferred this step): pin, no release.
        assert_eq!(pin_events(&[v(true, false, false, true), v(true, true, true, true)]), (vec![0], false));
        // An error at the prompt's last chunk: no pin.
        assert_eq!(pin_events(&[v(true, false, false, false), v(true, true, true, true)]), (vec![], false));
        // Decoding sessions only: release.
        assert_eq!(pin_events(&[v(false, false, false, true), v(false, false, false, true)]), (vec![], true));
        // The last prompt ends: pin it and release in the same step.
        assert_eq!(pin_events(&[v(true, false, false, true), v(false, false, false, true)]), (vec![0], true));
        // A suspended prompt does not hold the burst open.
        assert_eq!(pin_events(&[v(false, true, false, true)]), (vec![], true));
        // No sessions in the step (all dropped): release.
        assert_eq!(pin_events(&[]), (vec![], true));
    }

    /// The pin lifecycle over the mock engine with a real RAM prefix tier:
    /// sessions store checkpoints as they prefill, pins follow `pin_events`
    /// at the end of each step, sessions error or are dropped mid-prompt and
    /// mid-decode, and a later turn consumes a pin. No pin outlives the
    /// burst, and pinned entries are never evicted while it lasts.
    #[test]
    fn pin_lifecycle_has_no_leak_across_errors_drops_and_restores() -> Result<()> {
        use crate::prefix::PrefixCache;
        const U: usize = 1000;
        // Six sessions; prompt chunks of 4 tokens; a checkpoint at every
        // chunk start, U bytes per chunk of history (so later checkpoints
        // are larger). RAM tier: 60 U.
        let mut tier = PrefixCache::ram_only_for_tests(60 * U);
        let mut sched = Scheduler::new(Order::parse(Some("arrival:short=8")).unwrap());
        struct S {
            ids: Vec<u32>,
            pos: usize,
            decode: usize,
            last_point: Option<usize>,
            gone: bool,
        }
        let mut sessions: Vec<S> = (0..6u32)
            .map(|i| S {
                ids: (0..40).map(|t| t * 7 + i).collect(),
                pos: 0,
                decode: 3,
                last_point: None,
                gone: false,
            })
            .collect();
        // Session 4 errors at its 3rd chunk; session 5 is dropped (client
        // gone) while decoding.
        let mut chunks_run = [0usize; 6];
        let mut max_pinned = 0;
        let mut first_pinned_at = None;
        for step in 0..200 {
            let live: Vec<usize> = (0..6).filter(|&i| !sessions[i].gone).collect();
            if live.is_empty() {
                break;
            }
            let was: Vec<bool> = live.iter().map(|&i| sessions[i].pos < 40).collect();
            let cands: Vec<Option<Candidate>> = live
                .iter()
                .map(|&i| (sessions[i].pos < 40).then_some(Candidate { arrival: i as u64, remaining: 40 - sessions[i].pos }))
                .collect();
            let mask = sched.select_candidates(&cands).unwrap();
            let mut ok = vec![true; live.len()];
            for (n, &i) in live.iter().enumerate() {
                let s = &mut sessions[i];
                if was[n] && mask[n] {
                    chunks_run[i] += 1;
                    if i == 4 && chunks_run[i] == 3 {
                        ok[n] = false;
                        continue;
                    }
                    if s.pos > 0 {
                        tier.insert_for_tests(&s.ids, s.pos, s.pos / 4 * U, 0)?;
                        s.last_point = Some(s.pos);
                    }
                    s.pos += 4;
                } else if !was[n] {
                    s.decode -= 1;
                }
            }
            let views: Vec<PinView> = live
                .iter()
                .zip(&was)
                .zip(&ok)
                .map(|((&i, &was), &ok)| PinView {
                    was_prefill: was,
                    is_prefill: sessions[i].pos < 40,
                    live_prefill: ok && sessions[i].pos < 40,
                    ok,
                })
                .collect();
            let (ended, burst_over) = pin_events(&views);
            for n in ended {
                let s = &sessions[live[n]];
                if let Some(point) = s.last_point {
                    tier.pin_pending(&s.ids, point, s.ids.len().min(128), crate::prefix::PinKind::Final)?;
                    first_pinned_at.get_or_insert(step);
                }
            }
            // While other prompts prefill, every finished prompt's last
            // checkpoint is still in RAM (the errored session has none).
            for (i, s) in sessions.iter().enumerate() {
                if i != 4 && s.pos >= 40 {
                    assert!(
                        tier.in_ram_for_tests(&s.ids, s.last_point.unwrap())?,
                        "step {step}: session {i}'s pinned checkpoint was evicted"
                    );
                }
            }
            max_pinned = max_pinned.max(tier.pending_pins().0);
            if burst_over {
                tier.release_pending();
            }
            for (n, &i) in live.iter().enumerate() {
                let s = &mut sessions[i];
                if !ok[n] || (i == 5 && s.pos >= 40 && s.decode == 1) || (s.pos >= 40 && s.decode == 0) {
                    s.gone = true;
                }
            }
        }
        assert!(first_pinned_at.is_some() && max_pinned >= 3, "pins were taken ({max_pinned})");
        assert_eq!(tier.pending_pins(), (0, 0), "a pin outlived its burst");
        // Every session that finished its prompt still has its last
        // checkpoint in RAM (the pins held while the others prefilled), the
        // errored one has nothing pinned.
        for (i, s) in sessions.iter().enumerate() {
            if i != 4 {
                assert!(tier.in_ram_for_tests(&s.ids, s.last_point.unwrap())?, "session {i} lost its checkpoint");
            }
        }
        // Without pins, the same run loses the early finishers' checkpoints.
        let mut plain = PrefixCache::ram_only_for_tests(60 * U);
        for i in 0..6u32 {
            let ids: Vec<u32> = (0..40).map(|t| t * 7 + i).collect();
            for pos in (4..40).step_by(4) {
                plain.insert_for_tests(&ids, pos, pos / 4 * U, 0)?;
            }
        }
        let ids0: Vec<u32> = (0..40).map(|t| t * 7).collect();
        assert!(!plain.in_ram_for_tests(&ids0, 36)?);
        // A new burst: a pin consumed by the next turn's restore ends there.
        let a = &sessions[0];
        tier.pin_pending(&a.ids, a.last_point.unwrap(), a.ids.len(), crate::prefix::PinKind::Final)?;
        assert_eq!(tier.pending_pins().0, 1);
        assert!(tier.consume_for_tests(&a.ids, a.last_point.unwrap())?);
        assert_eq!(tier.pending_pins(), (0, 0));
        Ok(())
    }

    #[test]
    fn two_lanes_are_refused_with_a_short_order() -> Result<()> {
        let short = Order::parse(Some("arrival:short=16384"))?;
        assert!(check_lanes(short, 2).is_err());
        assert!(check_lanes(Order::parse(Some("arrival:3:short"))?, 2).is_err());
        assert!(check_lanes(short, 1).is_ok());
        assert!(check_lanes(Order::arrival(None), 2).is_ok());
        assert!(check_lanes(Order::arrival(Some(2)), 2).is_ok());
        assert!(check_lanes(Order::RoundRobin, 2).is_ok());
        Ok(())
    }

    /// Runtime `WW_PROMPT_ORDER` (docs/notes/burst-ttft-and-share-extents-2026-12-13.md §2.5):
    /// a flip is adopted at a step boundary, starts the new order fresh
    /// (no `arrival:N` streak, no short burst carried over) and applies to
    /// every prompt still prefilling; outputs are those of either order.
    #[test]
    fn a_runtime_order_flip_applies_at_the_next_step_and_keeps_every_output() {
        let short = Order::parse(Some("arrival:short=8")).unwrap();
        // Six equal prompts and a short one, as in the identity test above.
        let mut arrivals = vec![(0, 34 * 4, 8); 6];
        arrivals.push((2, 6, 3));
        let identity: Vec<usize> = (0..arrivals.len()).collect();
        let (rr, rr_trace) = run(Order::RoundRobin, &arrivals, &identity);
        // rr -> arrival in the middle of the burst, and back.
        let (to_fifo, to_fifo_trace) = run_with(Order::RoundRobin, Some((10, short)), &arrivals, &identity);
        let (to_rr, to_rr_trace) = run_with(short, Some((10, Order::RoundRobin)), &arrivals, &identity);
        assert_eq!(outputs(&to_fifo), outputs(&rr), "rr -> arrival changes no output");
        assert_eq!(outputs(&to_rr), outputs(&rr), "arrival -> rr changes no output");
        // Before the flip each run follows its boot order, from the flip on the new one.
        for (step, _, ran) in &to_fifo_trace {
            if *step < 10 {
                assert_eq!(ran, &rr_trace[*step].2, "step {step}: rr before the flip");
            } else {
                assert!(ran.len() <= 1, "step {step}: one chunk per step after the flip ({ran:?})");
            }
        }
        assert!(to_rr_trace.iter().any(|(step, _, ran)| *step >= 10 && ran.len() > 1), "rr runs several chunks after the flip");
        assert!(to_rr_trace.iter().all(|(step, _, ran)| *step >= 10 || ran.len() <= 1));
        // The flip starts the new order fresh and is idempotent.
        let mut s = Scheduler::new(Order::arrival(Some(2)));
        let step = [Some(1), Some(2)];
        s.select(&step);
        s.select(&step);
        assert_eq!((s.last, s.streak), (Some(1), 2));
        assert!(!s.sync(Order::arrival(Some(2))), "the same order is no change");
        assert_eq!(s.streak, 2);
        assert!(s.sync(Order::arrival(Some(3))));
        assert_eq!((s.order(), s.last, s.streak, s.short_run), (Order::arrival(Some(3)), None, 0, 0));
        // Without the reset `arrival:3` would yield after one more chunk of 1;
        // fresh, session 1 runs three in a row.
        let picks: Vec<usize> = (0..4).map(|_| s.select(&step).unwrap().iter().position(|&b| b).unwrap()).collect();
        assert_eq!(picks, [0, 0, 0, 1]);
        assert!(s.sync(Order::RoundRobin));
        assert_eq!(s.select(&step), None, "rr: every prefilling session runs");
    }

    #[test]
    fn runtime_order_values_use_the_boot_grammar() {
        for good in ["rr", "arrival", "arrival:3", "arrival:short", "arrival:short=32768", "arrival:2:short=32768:burst=3"] {
            assert!(valid_order(good), "{good}");
            assert_eq!(order_of(Some(good)), Order::parse(Some(good)).ok());
        }
        for bad in [" rr", "arrival ", "fifo", "arrival:0", "arrival:burst=2", "1", "0", "RR"] {
            assert!(!valid_order(bad), "{bad} accepted");
        }
        assert_eq!(order_of(None), Some(Order::RoundRobin), "unset = rr, as at boot");
    }
}
