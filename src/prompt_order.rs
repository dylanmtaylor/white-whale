//! `DS4_PROMPT_ORDER=rr|arrival|arrival:N`: which prefilling sessions run a
//! prompt chunk in a scheduler step (docs/prompt-arrival-order-2026-12-08.md).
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
//! `DS4_HEAD_PARALLEL_MIXED=0|1` (unset = on with `arrival`, off with `rr`):
//! keep head-parallel prompt attention on for a prompt chunk whose step also
//! decodes (`attention.rs`, the head-parallel gate). Outputs are unchanged
//! either way: head-parallel attention is bit-exact with the gathered path.
use anyhow::{bail, ensure, Context, Result};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    OnceLock,
};

/// How prompt chunks are assigned to scheduler steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// One chunk per prefilling session per step (today's rule).
    RoundRobin,
    /// One chunk per step, earliest arrival first; `guard` = `N` of `arrival:N`.
    Arrival { guard: Option<usize> },
}

impl Order {
    pub(crate) fn parse(value: Option<&str>) -> Result<Self> {
        let Some(text) = value.map(str::trim) else {
            return Ok(Self::RoundRobin);
        };
        match text {
            "" | "rr" => Ok(Self::RoundRobin),
            "arrival" => Ok(Self::Arrival { guard: None }),
            _ => {
                let Some(n) = text.strip_prefix("arrival:") else {
                    bail!("DS4_PROMPT_ORDER must be rr, arrival or arrival:N (got {text:?})");
                };
                let n: usize = n
                    .trim()
                    .parse()
                    .with_context(|| format!("invalid DS4_PROMPT_ORDER guard {n:?}"))?;
                ensure!(n >= 1, "DS4_PROMPT_ORDER=arrival:N needs N >= 1 (use arrival for no guard)");
                Ok(Self::Arrival { guard: Some(n) })
            }
        }
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Self::RoundRobin => "rr".into(),
            Self::Arrival { guard: None } => "arrival".into(),
            Self::Arrival { guard: Some(n) } => format!("arrival:{n}"),
        }
    }
}

fn env(name: &str) -> Result<Option<String>> {
    match std::env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(error) => Err(error).with_context(|| format!("invalid {name}")),
    }
}

/// `DS4_HEAD_PARALLEL_MIXED` against the resolved order.
pub(crate) fn parse_mixed(value: Option<&str>, order: Order) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") => Ok(matches!(order, Order::Arrival { .. })),
        Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("DS4_HEAD_PARALLEL_MIXED must be 0 or 1 (got {other:?})"),
    }
}

/// The boot configuration: parsed once, a bad value fails `Model::open`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub order: Order,
    pub head_parallel_mixed: bool,
    /// `DS4_PROMPT_ORDER` was set (any value): `/metrics` reports `prompt_order`.
    pub reported: bool,
}

static CONFIG: OnceLock<std::result::Result<Config, String>> = OnceLock::new();

/// The process configuration from the environment.
pub(crate) fn configured() -> Result<Config> {
    CONFIG
        .get_or_init(|| {
            (|| {
                let raw = env("DS4_PROMPT_ORDER")?;
                let order = Order::parse(raw.as_deref())?;
                let head_parallel_mixed =
                    parse_mixed(env("DS4_HEAD_PARALLEL_MIXED")?.as_deref(), order)?;
                Ok::<_, anyhow::Error>(Config {
                    order,
                    head_parallel_mixed,
                    reported: raw.is_some(),
                })
            })()
            .map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// Whether head-parallel prompt attention may run in a step that also
/// decodes. Read by the attention gate on every prompt layer: one cached load.
pub(crate) fn head_parallel_mixed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // An invalid configuration never serves (`Model::open` fails on it).
    *ON.get_or_init(|| configured().is_ok_and(|c| c.head_parallel_mixed))
}

/// Picks the prefilling sessions that run a chunk in one step.
#[derive(Debug)]
pub(crate) struct Scheduler {
    order: Order,
    /// The arrival key of the session that ran the previous chunk.
    last: Option<u64>,
    /// Consecutive chunks `last` has run.
    streak: usize,
}

impl Scheduler {
    pub(crate) fn new(order: Order) -> Self {
        Self {
            order,
            last: None,
            streak: 0,
        }
    }

    /// `prefilling[i]` is the arrival key of the step's `i`-th session if it
    /// would run a prompt chunk under round robin, `None` otherwise (decoding,
    /// finished or suspended). Returns `None` for round robin (every
    /// prefilling session runs; the caller keeps its unchanged loop), else a
    /// mask over the same indices with exactly one `true` when any session is
    /// prefilling. Equal keys never occur (`Model::start_request` numbers
    /// admissions); on a tie the earlier slot wins.
    pub(crate) fn select(&mut self, prefilling: &[Option<u64>]) -> Option<Vec<bool>> {
        let Order::Arrival { guard } = self.order else {
            return None;
        };
        let mut mask = vec![false; prefilling.len()];
        // The two earliest arrivals, as (key, slot).
        let mut first: Option<(u64, usize)> = None;
        let mut second: Option<(u64, usize)> = None;
        for (slot, key) in prefilling.iter().enumerate() {
            let Some(key) = *key else { continue };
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
        if self.last == Some(pick.0) {
            self.streak += 1;
        } else {
            self.last = Some(pick.0);
            self.streak = 1;
        }
        mask[pick.1] = true;
        Some(mask)
    }
}

impl Scheduler {
    /// `DS4_PROMPT_LANES`: `select` for `lanes` prompt lanes. One lane is
    /// exactly `select`. Two lanes under `arrival` run the two earliest
    /// arrivals (one session if only one is prefilling); the `arrival:N`
    /// guard has nothing to yield then (the second-earliest runs every step
    /// anyway) and is not consulted. Round robin returns `None` as before.
    pub(crate) fn select_lanes(&mut self, prefilling: &[Option<u64>], lanes: usize) -> Option<Vec<bool>> {
        if lanes < 2 {
            return self.select(prefilling);
        }
        if !matches!(self.order, Order::Arrival { .. }) {
            return None;
        }
        let mut keyed: Vec<(u64, usize)> = prefilling
            .iter()
            .enumerate()
            .filter_map(|(slot, key)| key.map(|k| (k, slot)))
            .collect();
        keyed.sort_unstable();
        let mut mask = vec![false; prefilling.len()];
        for &(_, slot) in keyed.iter().take(lanes) {
            mask[slot] = true;
        }
        if let Some(&(first, _)) = keyed.first() {
            if self.last == Some(first) {
                self.streak += 1;
            } else {
                self.last = Some(first);
                self.streak = 1;
            }
        }
        Some(mask)
    }
}

/// `/metrics` `prompt_order` (present whenever `DS4_PROMPT_ORDER` is set).
pub(crate) mod stats {
    use super::*;

    pub(super) static ENABLED: AtomicBool = AtomicBool::new(false);
    pub(super) static CHUNKS: AtomicU64 = AtomicU64::new(0);
    pub(super) static MIXED_CHUNKS: AtomicU64 = AtomicU64::new(0);
    pub(super) static DEFERRED: AtomicU64 = AtomicU64::new(0);
    pub(super) static GUARD_YIELDS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKENS: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKEN_MS_SUM: AtomicU64 = AtomicU64::new(0);
    pub(super) static FIRST_TOKEN_MS_MAX: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, serde::Serialize)]
    pub(crate) struct Stats {
        /// `rr`, `arrival` or `arrival:N`.
        pub mode: String,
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
            mode: config.order.label(),
            head_parallel_mixed: config.head_parallel_mixed,
            chunks: CHUNKS.load(Relaxed),
            mixed_chunks: MIXED_CHUNKS.load(Relaxed),
            deferred: DEFERRED.load(Relaxed),
            guard_yields: GUARD_YIELDS.load(Relaxed),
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
        assert_eq!(Order::parse(Some("arrival"))?, Order::Arrival { guard: None });
        assert_eq!(Order::parse(Some(" arrival:3 "))?, Order::Arrival { guard: Some(3) });
        for bad in ["fifo", "arrival:", "arrival:0", "arrival:-1", "arrival:x", "RR", "round-robin"] {
            assert!(Order::parse(Some(bad)).is_err(), "{bad} accepted");
        }
        assert_eq!(Order::parse(Some("arrival:4"))?.label(), "arrival:4");
        let arrival = Order::Arrival { guard: None };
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
        let mut s = Scheduler::new(Order::Arrival { guard: None });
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
        let mut s = Scheduler::new(Order::Arrival { guard: Some(2) });
        let step = [Some(1), Some(2), Some(3)];
        let picks: Vec<usize> = (0..9)
            .map(|_| s.select(&step).unwrap().iter().position(|&b| b).unwrap())
            .collect();
        // Two of the earliest, then one of the next earliest, repeating.
        assert_eq!(picks, [0, 0, 1, 0, 0, 1, 0, 0, 1]);
        // Alone, the earliest session keeps running past the guard.
        let mut s = Scheduler::new(Order::Arrival { guard: Some(1) });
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
            let live: Vec<usize> = slots.iter().copied().filter(|&i| !done(&all[i])).collect();
            let prefilling: Vec<Option<u64>> = live
                .iter()
                .map(|&i| (all[i].pos < all[i].prompt.len()).then_some(all[i].arrival))
                .collect();
            let mask = sched.select(&prefilling);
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
        let (fifo, fifo_trace) = run(Order::Arrival { guard: None }, &arrivals, &identity);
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
            Order::Arrival { guard: None },
            Order::Arrival { guard: Some(1) },
            Order::Arrival { guard: Some(3) },
        ];
        for order in orders {
            for slot_order in [identity.clone(), identity.iter().rev().copied().collect(), vec![3, 1, 5, 0, 4, 2]] {
                let (sessions, trace) = run(order, &arrivals, &slot_order);
                assert_eq!(outputs(&sessions), reference, "{order:?} {slot_order:?}");
                if let Order::Arrival { guard } = order {
                    assert!(trace.iter().all(|(_, _, ran)| ran.len() <= 1));
                    // With no guard, chunks follow arrival among the sessions present.
                    if guard.is_none() {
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
}
