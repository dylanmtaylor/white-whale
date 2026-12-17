use super::*;
use crate::model::{PendingPrefix, PREFIX_WAIT_MIN_ROWS};

/// Admission-time opportunities, before any change to scheduling or KV reuse.
#[derive(Clone, Default, serde::Serialize)]
pub(super) struct PrefixOverlap {
    requests: u64,
    unrestored_rows: u64,
    target_matches: u64,
    target_rows: u64,
    // A draft-enabled peer may still lack a complete sidecar at a future boundary.
    draft_mode_matches: u64,
    draft_mode_rows: u64,
}

impl PrefixOverlap {
    fn record(&mut self, unrestored: usize, target: usize, compatible: usize) {
        self.requests += 1;
        self.unrestored_rows += unrestored as u64;
        self.target_matches += u64::from(target > 0);
        self.target_rows += target as u64;
        self.draft_mode_matches += u64::from(compatible > 0);
        self.draft_mode_rows += compatible as u64;
    }
}

fn overlapping_rows<'a>(
    entrant: PendingPrefix<'_>,
    restored: usize,
    peers: impl Iterator<Item = PendingPrefix<'a>>,
) -> (usize, usize) {
    let mut target = 0;
    let mut compatible = 0;
    for peer in peers {
        let extra = entrant.shared_boundary(&peer).saturating_sub(restored);
        target = target.max(extra);
        if !entrant.needs_draft || peer.needs_draft {
            compatible = compatible.max(extra);
        }
    }
    (target, compatible)
}

/// Own-output round 5: generation requests that have arrived but are not in
/// the scheduler queue yet (body parse, chat template, tokenizer). Shared by
/// the HTTP handlers (`enter` at handler entry; the guard is dropped right
/// after the job is in the queue, or with the handler on any early return)
/// and the scheduler, which starts no idle replay step while it is nonzero
/// (`schedule_with_flags`).
///
/// **Ordering (why no arrival is missed).** Handler: increment (I), then
/// `send` of the job (S), then decrement (D), in program order, I and D
/// `SeqCst`. Scheduler, before each idle step: load (L, `SeqCst`), and only
/// when it reads 0, `try_recv` (R); then the step. For a request whose I
/// precedes L in the total order of the counter's operations:
/// - D after L: L reads >= 1 and the scheduler yields (no step).
/// - D before L: L reads D's value (or a later one), so D synchronizes with
///   L, and S (sequenced before D) happens-before R: R finds the job, which
///   is admitted before any step.
///
/// So a step starts only when every request that arrived (reached its
/// handler) before L is neither being prepared nor queued. A request whose
/// I follows L arrived after the decision; it waits for at most the one
/// step in flight (the bounded-step rule, `WW_IDLE_OWN_OUTPUT_STEP_ROWS`).
/// Not covered: the time between the request's headers (its `/metrics`
/// arrival) and its handler (the body read; local clients, sub-millisecond).
#[derive(Clone, Default)]
pub(super) struct Preparing(Arc<std::sync::atomic::AtomicUsize>);
/// A request counted in `Preparing` (dropped: no longer counted).
pub(super) struct PreparingGuard(Arc<std::sync::atomic::AtomicUsize>);
impl Preparing {
    pub(super) fn enter(&self) -> PreparingGuard {
        self.0.fetch_add(1, Ordering::SeqCst);
        PreparingGuard(self.0.clone())
    }
    /// Some request is between arrival and the queue (load L above).
    pub(super) fn busy(&self) -> bool {
        self.0.load(Ordering::SeqCst) != 0
    }
}
impl Drop for PreparingGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Default, serde::Serialize)]
pub(super) struct PrefixWait {
    pub(super) max_ms: u64,
    pub(super) waiting: usize,
    pub(super) deferred: u64,
    pub(super) completed: u64,
    pub(super) interrupted: u64,
    pub(super) timed_out: u64,
    pub(super) cancelled: u64,
    pub(super) bypassed: u64,
    pub(super) matched_rows: u64,
    pub(super) wait_us: u64,
}
impl PrefixWait {
    pub(super) fn configured() -> Result<Option<Self>> {
        Self::parse(crate::env::var("WW_PREFIX_WAIT_MS").ok().as_deref())
    }
    /// `WW_PREFIX_WAIT_MS`: unset or empty = 0 (off), else 0..=10000. The boot check runs it before
    /// the model loads (`api::boot_env`, review pass 2 N2).
    pub(super) fn parse(value: Option<&str>) -> Result<Option<Self>> {
        let ms: u64 = match value.filter(|v| !v.is_empty()) {
            Some(value) => value.parse().context("WW_PREFIX_WAIT_MS must be an integer")?,
            None => 0,
        };
        ensure!(ms <= 10_000, "WW_PREFIX_WAIT_MS must be between 0 and 10000");
        Ok((ms != 0).then(|| Self { max_ms: ms, ..Self::default() }))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub resident: usize,
    pub live: usize,
    pub quantum: usize,
}
impl Limits {
    pub(super) fn configured() -> Result<Self> {
        Self::from_lookup(&|name| crate::env::var(name).ok())
    }
    /// `WW_MAX_SEQS`, `WW_MAX_LIVE_SEQS`, `WW_SWAP_QUANTUM_STEPS` from `var` (unset or empty = the
    /// default). The boot check runs it before the model loads (`api::boot_env`, review pass 2 N2).
    pub(super) fn from_lookup(var: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        let setting = |name: &str, default: usize| -> Result<usize> {
            match var(name).filter(|s| !s.is_empty()) {
                Some(s) => s.parse().with_context(|| format!("{name} must be an integer, got {s:?}")),
                None => Ok(default),
            }
        };
        let resident = setting("WW_MAX_SEQS", MAX_SEQS)?;
        let live = setting("WW_MAX_LIVE_SEQS", 32)?;
        let quantum = setting("WW_SWAP_QUANTUM_STEPS", 32)?;
        ensure!(
            (1..=MAX_SEQS).contains(&resident),
            "WW_MAX_SEQS must be between 1 and {MAX_SEQS}"
        );
        ensure!(
            (resident..=64).contains(&live),
            "WW_MAX_LIVE_SEQS must be between WW_MAX_SEQS and 64"
        );
        ensure!(quantum > 0, "WW_SWAP_QUANTUM_STEPS must be positive");
        Ok(Self {
            resident,
            live,
            quantum,
        })
    }
}

pub(super) trait BatchEngine {
    type Session;
    fn start(&mut self, ids: Vec<u32>, limit: usize, temperature: f32, seed: Option<u64>) -> Result<Self::Session>;
    /// `WW_PREFIX_RESTORE_ASYNC`: start reading the disk restore `start`
    /// would make for this job, when it is queued (`Model::prefetch_restore`).
    fn prefetch(&mut self, _ids: &[u32], _limit: usize) -> crate::prefix::restore_pool::Prefetch {
        crate::prefix::restore_pool::Prefetch::NotNeeded
    }
    /// A reader slot is free (`retry_restores`).
    fn restore_room(&self) -> bool {
        false
    }
    fn finished_tool(&mut self, _session: Self::Session) {}
    /// Every request that ended without an error (`Model::finished_response`):
    /// by default only tool turns reach `finished_tool`, as before.
    fn finished(&mut self, session: Self::Session, finish: crate::model::Finished) {
        if finish.tool {
            self.finished_tool(session);
        }
    }
    fn idle_tool_delay(&self) -> Option<std::time::Duration> {
        None
    }
    fn idle_tool_step(&mut self) -> Result<usize> {
        Ok(0)
    }
    /// Review N2 (docs/notes/code-review-prefix-pass2-2026-12-13.md): the
    /// prefix tier has work that needs no request (stores to publish, parked
    /// or failed disk writes). The idle scheduler then wakes every
    /// `PREFIX_IDLE_TICK` for `prefix_idle_tick` instead of waiting for the
    /// next request.
    fn prefix_idle_work(&self) -> bool {
        false
    }
    fn prefix_idle_tick(&mut self) {}
    /// The last `idle_tool_step` ran an own-output replay step (`WW_IDLE_OWN_OUTPUT`):
    /// a request that arrived during it waited for it (`requests[].own_output_wait_ms`).
    fn idle_step_own(&self) -> bool {
        false
    }
    /// An idle replay is waiting or running (`idle_tool_step` has work):
    /// only then does a request being prepared defer it (`Preparing`).
    fn idle_pending(&self) -> bool {
        false
    }
    fn prefill(session: &Self::Session) -> bool;
    fn processed(session: &Self::Session) -> usize;
    /// Draft rounds, proposals and acceptances of this session so far by source
    /// (`/metrics` `requests[]` draft totals, `spec`).
    fn draft_split(_session: &Self::Session) -> crate::model::DraftSplit {
        crate::model::DraftSplit::default()
    }
    /// The session's last prefix restore (`/metrics` `requests[].restore_*`).
    fn restore(_session: &Self::Session) -> crate::model::Restore {
        crate::model::Restore::default()
    }
    fn pending_prefix(_session: &Self::Session) -> Option<PendingPrefix<'_>> {
        None
    }
    fn pending_shared_rows(&self, _ids: &[u32], _limit: usize, _donor: &Self::Session) -> usize { 0 }
    /// `WW_PREFIX_SHARE`: prompt rows the session skipped by share restores
    /// since admission (restored, not prefilled).
    fn share_restored(_session: &Self::Session) -> usize {
        0
    }
    /// The sampling of the session's next step (`thinking_temperature`:
    /// temperature and boundary cut), set between steps.
    fn set_sampling(_session: &mut Self::Session, _step: crate::thinking_temperature::Step) {}
    /// The request's reasoning style (`think_style`, not none), for its log lines; set at admission.
    fn set_think_style(_session: &mut Self::Session, _style: &'static str) {}
    fn step(&mut self, sessions: &mut [&mut Self::Session]) -> Vec<Result<Step>>;
    fn suspend(&mut self, session: &mut Self::Session) -> Result<()>;
    fn resume(&mut self, session: &mut Self::Session) -> Result<()>;
    /// A lasting fault that fails every later admission and step (`Model::gpu_fault`): the
    /// scheduler marks the engine down (`liveness`, review H1).
    fn fault(&self) -> Option<&str> {
        None
    }
    /// After a failed step: a sticky CUDA error on the engine's devices (`crate::cuda_fault`,
    /// runtime review R3), which also marks the engine down.
    fn probe_fault(&mut self) -> Option<String> {
        None
    }
}
pub(super) struct ServingModel {
    pub model: Model,
    pub swap: SwapStore,
}
impl BatchEngine for ServingModel {
    type Session = Session;
    fn start(&mut self, ids: Vec<u32>, limit: usize, temperature: f32, seed: Option<u64>) -> Result<Session> {
        self.model.interrupt_tool_prefill(&ids);
        self.model.start_request_seeded(ids, limit, temperature, seed)
    }
    fn prefetch(&mut self, ids: &[u32], limit: usize) -> crate::prefix::restore_pool::Prefetch {
        self.model.prefetch_restore(ids, limit)
    }
    fn restore_room(&self) -> bool {
        self.model.restore_room()
    }
    fn finished_tool(&mut self, session: Session) {
        self.model.finished_tool(session)
    }
    fn finished(&mut self, session: Session, finish: crate::model::Finished) {
        self.model.finished_response(session, finish)
    }
    fn idle_tool_delay(&self) -> Option<std::time::Duration> {
        self.model.idle_tool_delay()
    }
    fn idle_tool_step(&mut self) -> Result<usize> {
        self.model.idle_tool_step()
    }
    fn prefix_idle_work(&self) -> bool {
        self.model.prefix_idle_work()
    }
    fn prefix_idle_tick(&mut self) {
        self.model.prefix_idle_tick()
    }
    fn idle_step_own(&self) -> bool {
        self.model.last_idle_step_own()
    }
    fn idle_pending(&self) -> bool {
        self.model.idle_pending()
    }
    fn prefill(session: &Session) -> bool {
        session.is_prefill()
    }
    fn processed(session: &Session) -> usize {
        session.processed_tokens()
    }
    fn draft_split(session: &Session) -> crate::model::DraftSplit {
        session.draft_split()
    }
    fn restore(session: &Session) -> crate::model::Restore {
        session.restore()
    }
    fn pending_prefix(session: &Session) -> Option<PendingPrefix<'_>> {
        Some(session.pending_prefix())
    }
    fn pending_shared_rows(&self, ids: &[u32], limit: usize, donor: &Session) -> usize {
        self.model.pending_shared_rows(ids, limit, donor)
    }
    fn share_restored(session: &Session) -> usize {
        session.share_restored()
    }
    fn set_sampling(session: &mut Session, step: crate::thinking_temperature::Step) {
        session.set_sampling(step)
    }
    fn set_think_style(session: &mut Session, style: &'static str) {
        session.set_think_style(style)
    }
    fn step(&mut self, sessions: &mut [&mut Session]) -> Vec<Result<Step>> {
        self.model.step_batch(sessions)
    }
    fn suspend(&mut self, s: &mut Session) -> Result<()> {
        self.model.suspend(s, &self.swap)
    }
    fn resume(&mut self, s: &mut Session) -> Result<()> {
        self.model.resume(s)
    }
    fn fault(&self) -> Option<&str> {
        self.model.gpu_fault()
    }
    fn probe_fault(&mut self) -> Option<String> {
        crate::cuda_fault::probe()
    }
}
fn admit<'t, E: BatchEngine>(
    engine: &mut E,
    tokenizer: &'t Tokenizer,
    job: Job,
    runtime: &tokio::runtime::Handle,
    metrics: &Mutex<Metrics>,
    failed: &mut bool,
) -> Option<Box<Active<'t, E::Session>>> {
    let Job { input, wire, reply, mut track, restore } = job;
    if reply.closed() {
        cancel_job(metrics, &mut track, "-", ClientGone::Disconnected);
        return None;
    }
    // `WW_PREFIX_RESTORE_ASYNC`: how long the job waited for its read (it was
    // not runnable before the read landed). The hold lives until `start`
    // returned: its staged bytes are what `restore_at` takes.
    if let RestoreHold::Reading(ticket) = &restore {
        let waited = ticket.waited();
        crate::prefix::restore_pool::stats::waited(waited);
        track.restore_wait = Some(waited);
    }
    let mut output = Output::new(wire, &input);
    let sampling = crate::thinking_temperature::Sampling::new(
        input.temperature,
        input.thinking_temperature,
        input.thinking,
        crate::thinking_temperature::configured(),
    );
    let prefix_donor = input.tools || input.requested.unwrap_or(DEFAULT_MAX_TOKENS) <= 512;
    // Start the session first: the first event (Anthropic `message_start`)
    // reports the prefix tokens restored at admission.
    let session = engine
        .start(input.ids, input.max_tokens, input.temperature, input.seed)
        .and_then(|session| {
            output.cached = E::processed(&session);
            output.start(reply.stream()).map(|_| session)
        });
    match session {
        Ok(mut session) => {
            // `think_style`: named on the request's `speculative` log lines (only a style other than none).
            if let Some(style) = input.think_style.filter(|s| *s != crate::think_style::Style::None) {
                E::set_think_style(&mut session, style.name());
            }
            Some(Box::new(Active {
                session,
                decoder: tokenizer.decode_stream(false),
                parser: Parser::new(input.thinking, input.tools, input.stops)
                    .single_call(input.tool_rules.single_call)
                    .seeded(&input.tool_rules.seed),
                output,
                reply,
                count: 0,
                ready: true,
                prefix_donor,
                slice_steps: 0,
                suspend_retry: None,
                track,
                sampling,
                share_restored: 0,
            }))
        }
        Err(err) => {
            if let Some(why) = err.downcast_ref::<ClientGone>() {
                cancel_job(metrics, &mut track, &output.id, *why);
                return None;
            }
            *failed = true;
            request_errors::record_error(&output.id, ErrorPhase::Admit, &err);
            respond(reply, &output, Err(err), runtime);
            None
        }
    }
}
enum Admission {
    New,
    Held { donor: String, since: Instant },
    Eligible,
}
enum Waiting<'t, S> {
    New(Job, Admission),
    Suspended(Box<Active<'t, S>>),
}
impl<S> Waiting<'_, S> {
    fn runnable(&self) -> bool {
        match self {
            // `WW_PREFIX_RESTORE_ASYNC`: never admitted before its read lands.
            Self::New(job, admission) => !matches!(admission, Admission::Held { .. }) && !job.restore.blocks(),
            Self::Suspended(a) => a.ready,
        }
    }
}

/// `WW_PREFIX_RESTORE_ASYNC` (src/prefix_restore.rs): a queued job's disk
/// restore read, started when the job entered the waiting list.
#[derive(Default)]
pub(super) enum RestoreHold {
    /// No read: off, nothing on disk, or the deepest candidate is in RAM.
    #[default]
    None,
    /// A read in flight or landed: the job is not runnable until it lands
    /// (bytes or an error); dropping the hold frees the slot.
    Reading(crate::prefix::restore_pool::Ticket),
    /// Every reader slot was busy: retried while one is free
    /// (`retry_restores`). Runnable meanwhile; if admitted first it reads
    /// synchronously at admission, as without the flag.
    Retry,
    /// `WW_PREFIX_QUEUE_PIN`: the admission's snapshot is in RAM and pinned
    /// there until this hold drops (after `start`, or with the job).
    /// Runnable at once.
    Pinned(#[allow(dead_code)] crate::prefix::restore_pool::QueuePin),
}
impl RestoreHold {
    fn blocks(&self) -> bool {
        matches!(self, Self::Reading(ticket) if !ticket.ready())
    }
    fn of(prefetch: crate::prefix::restore_pool::Prefetch) -> Self {
        use crate::prefix::restore_pool::Prefetch;
        match prefetch {
            Prefetch::NotNeeded => Self::None,
            Prefetch::Started(ticket) => Self::Reading(ticket),
            Prefetch::Full => Self::Retry,
            Prefetch::Pinned(pin) => Self::Pinned(pin),
        }
    }
}

/// Append a job to the waiting list, starting its disk restore read
/// (`BatchEngine::prefetch`; nothing unless `WW_PREFIX_RESTORE_ASYNC=1`).
fn enqueue<'t, E: BatchEngine>(engine: &mut E, waiting: &mut VecDeque<Waiting<'t, E::Session>>, mut job: Job) {
    job.restore = RestoreHold::of(engine.prefetch(&job.input.ids, job.input.max_tokens));
    waiting.push_back(Waiting::New(job, Admission::New));
}

/// Jobs refused with `Prefetch::Full` try again in queue order while a
/// reader slot is free.
fn retry_restores<E: BatchEngine>(engine: &mut E, waiting: &mut VecDeque<Waiting<'_, E::Session>>) {
    for item in waiting.iter_mut() {
        let Waiting::New(job, _) = item else { continue };
        if !matches!(job.restore, RestoreHold::Retry) {
            continue;
        }
        if !engine.restore_room() {
            return;
        }
        job.restore = RestoreHold::of(engine.prefetch(&job.input.ids, job.input.max_tokens));
    }
}

enum Release { Completed, Interrupted, Cancelled, TimedOut }

fn release(admission: &mut Admission, reason: Release, metrics: &Mutex<Metrics>) {
    let Admission::Held { since, .. } = admission else { return };
    let mut m = lock_metrics(metrics);
    let wait = m.prefix_wait.as_mut().unwrap();
    let elapsed = since.elapsed();
    wait.waiting -= 1;
    wait.wait_us = wait.wait_us.saturating_add(elapsed.as_micros() as u64);
    match reason {
        Release::Cancelled => wait.cancelled += 1,
        Release::TimedOut => wait.timed_out += 1,
        _ if elapsed >= Duration::from_millis(wait.max_ms) => wait.timed_out += 1,
        Release::Completed => wait.completed += 1,
        Release::Interrupted => wait.interrupted += 1,
    }
    *admission = Admission::Eligible;
}

fn refresh_holds<E: BatchEngine>(
    waiting: &mut VecDeque<Waiting<'_, E::Session>>,
    slots: &[Option<Box<Active<'_, E::Session>>>],
    bound: Duration,
    metrics: &Mutex<Metrics>,
) {
    for item in waiting {
        let Waiting::New(_, admission @ Admission::Held { .. }) = item else { continue };
        let Admission::Held { donor, since } = admission else { unreachable!() };
        if since.elapsed() >= bound {
            release(admission, Release::TimedOut, metrics);
        } else if !slots.iter().flatten().any(|a| a.output.id == *donor && a.ready)
            || slots.iter().flatten().any(|a| a.output.id != *donor && !E::prefill(&a.session)) {
            release(admission, Release::Interrupted, metrics);
        }
    }
}

fn next_runnable<E: BatchEngine>(
    waiting: &mut VecDeque<Waiting<'_, E::Session>>,
    slots: &[Option<Box<Active<'_, E::Session>>>],
    engine: &E,
    max_held: Option<usize>,
    metrics: &Mutex<Metrics>,
) -> Option<usize> {
    let Some(max_held) = max_held else { return waiting.iter().position(Waiting::runnable) };
    let decoding = slots.iter().flatten().any(|a| !E::prefill(&a.session));
    let mut held = waiting.iter().filter(|item| matches!(item, Waiting::New(_, Admission::Held { .. }))).count();
    for (index, item) in waiting.iter_mut().enumerate() {
        if let Waiting::New(job, admission @ Admission::New) = item {
            let donor = if !decoding && held < max_held && job.input.ids.len() > PREFIX_WAIT_MIN_ROWS {
                // Even a long prose request is a competing producer. A short
                // follower must not become an alternative donor for its peers.
                let mut matches = slots.iter().flatten().filter(|a| a.ready).filter_map(|a| {
                    let rows = engine.pending_shared_rows(&job.input.ids, job.input.max_tokens, &a.session);
                    (rows >= PREFIX_WAIT_MIN_ROWS).then_some((a, rows))
                });
                matches.next().filter(|(a, _)| a.prefix_donor && matches.next().is_none())
            } else { None };
            let mut m = lock_metrics(metrics);
            let wait = m.prefix_wait.as_mut().unwrap();
            if let Some((d, rows)) = donor {
                *admission = Admission::Held { donor: d.output.id.clone(), since: Instant::now() };
                held += 1;
                wait.waiting += 1;
                wait.deferred += 1;
                wait.matched_rows += rows as u64;
            } else {
                *admission = Admission::Eligible;
                wait.bypassed += 1;
            }
        }
        if item.runnable() { return Some(index); }
    }
    None
}

// Expired/closed streams release their slot or swap ticket immediately. A
// backed-up stream can drain its buffered events even while it is off the GPU.
fn refresh<S>(a: &mut Active<'_, S>) -> Result<(), ClientGone> {
    if a.reply.closed() {
        return Err(ClientGone::Disconnected);
    }
    if let Some(tx) = a.reply.stream() {
        a.ready = tx.ready()?;
    }
    Ok(())
}

/// A request whose client went away (review M6): counted under `requests_cancelled` (not an
/// error, not a completion), one log line, and its row ends `cancelled`. `m` = `metrics` locked.
fn cancelled(m: &mut Metrics, metrics: &Mutex<Metrics>, track: &mut live::Track, id: &str, why: ClientGone) {
    m.requests_cancelled += 1;
    let row = track.row.as_mut().filter(|g| g.owned_by(metrics));
    let request = row.as_ref().and_then(|g| m.live.table.get_mut(g.slot())).map(|r| r.id.clone());
    eprintln!("request cancelled id={id} request-id={}: {why}", request.as_deref().unwrap_or("-"));
    if let Some(guard) = row {
        guard.cancel_in(m, live::unix_ms());
    }
}
/// `cancelled` for a job that was never admitted (or failed while being admitted).
fn cancel_job(metrics: &Mutex<Metrics>, track: &mut live::Track, id: &str, why: ClientGone) {
    let mut m = lock_metrics(metrics);
    cancelled(&mut m, metrics, track, id, why);
}
/// `cancelled` for an admitted request: its last progress is folded first (`finish_tracked`).
fn cancel_active<E: BatchEngine>(metrics: &Mutex<Metrics>, a: &mut Active<'_, E::Session>, why: ClientGone) {
    let mut m = lock_metrics(metrics);
    let now_s = m.live.seconds(Instant::now());
    fold::<E>(&mut m, metrics, a, now_s);
    cancelled(&mut m, metrics, &mut a.track, &a.output.id, why);
}

struct Rotation {
    cursor: usize,
    cooldown: usize,
}
impl Rotation {
    fn rotate<'t, E: BatchEngine>(
        &mut self,
        engine: &mut E,
        slots: &mut [Option<Box<Active<'t, E::Session>>>],
        waiting: &mut VecDeque<Waiting<'t, E::Session>>,
        limits: Limits,
        metrics: &Mutex<Metrics>,
    ) {
        if slots.iter().any(Option::is_none) || !waiting.iter().any(Waiting::runnable) {
            return;
        }
        if self.cooldown > 0 && slots.iter().flatten().any(|a| a.ready) {
            return;
        }
        // Evict at most one row this turn. Prefer a stalled reader, then scan
        // expired quanta in round-robin order. A fresh GPU slot gets useful work.
        let eligible = |a: &Active<'_, E::Session>| {
            a.suspend_retry
                .is_none_or(|(retry, _)| Instant::now() >= retry)
        };
        let order = (0..slots.len()).map(|n| (self.cursor + n) % slots.len());
        let victim = order
            .clone()
            .find(|&i| {
                let a = slots[i].as_ref().unwrap();
                !a.ready && eligible(a)
            })
            .or_else(|| {
                order.into_iter().find(|&i| {
                    let a = slots[i].as_ref().unwrap();
                    a.slice_steps >= limits.quantum && eligible(a)
                })
            });
        let Some(i) = victim else { return };
        self.cursor = (i + 1) % slots.len();
        self.cooldown = limits.quantum.div_ceil(slots.len());
        let a = slots[i].as_mut().unwrap();
        match engine.suspend(&mut a.session) {
            Ok(()) => {
                a.suspend_retry = None;
                let mut a = slots[i].take().unwrap();
                a.track.pause_decode(Instant::now());
                let mut m = lock_metrics(metrics);
                m.rotations += 1;
                set_phase(&mut m, metrics, &a.track, live::Phase::Swapped);
                drop(m);
                waiting.push_back(Waiting::Suspended(a));
            }
            Err(err) => {
                // Model::suspend preserves the live KV on failure. Let this
                // request run to completion if neither tier can hold it.
                // Small sessions can keep releasing tickets which are still
                // too small for this row. Rate-limit per row independently.
                let delay = a.suspend_retry.map_or(Duration::from_secs(1), |(_, last)| {
                    (last * 2).min(Duration::from_secs(60))
                });
                a.suspend_retry = Some((Instant::now() + delay, delay));
                lock_metrics(metrics).suspend_failures += 1;
                eprintln!("could not suspend {}: {err:#}", a.output.id);
            }
        }
    }
}

/// A request row's phase, when the row lives in `metrics` (held as `m`).
fn set_phase(m: &mut Metrics, metrics: &Mutex<Metrics>, track: &live::Track, phase: live::Phase) {
    if let Some(row) = track.row.as_ref().filter(|g| g.owned_by(metrics)) {
        if let Some(r) = m.live.table.get_mut(row.slot()) {
            r.phase = phase;
        }
    }
}

/// Fold one resident request's progress into the totals and its row (`m` = `metrics` locked):
/// a few integer deltas, one slab lookup and one EWMA update; no allocation.
fn fold<E: BatchEngine>(m: &mut Metrics, metrics: &Mutex<Metrics>, a: &mut Active<'_, E::Session>, now_s: f64) {
    share_restores::<E>(m, a);
    let split = E::draft_split(&a.session);
    let (proposed, accepted) = (split.proposed(), split.accepted());
    let prompt = a.output.prompt as u64;
    let prefill = E::prefill(&a.session);
    let c = live::Current {
        phase: Some(if !a.ready {
            live::Phase::Draining
        } else if prefill {
            live::Phase::Prefill
        } else {
            live::Phase::Decode
        }),
        generated: a.count as u64,
        reasoning: a.output.reasoning_tokens as u64,
        // Out of prefill the whole prompt is processed.
        prompt_done: if prefill { (E::processed(&a.session) as u64).min(prompt) } else { prompt },
        proposed,
        accepted,
        restored: a.output.cached as u64,
        split,
    };
    let t = &mut a.track;
    let r = &mut t.reported;
    let generated = c.generated.saturating_sub(r.generated);
    m.generated_tokens += generated;
    m.reasoning_tokens += c.reasoning.saturating_sub(r.reasoning);
    m.prompt_tokens += c.prompt_done.saturating_sub(r.prompt_done);
    m.draft_proposed += c.proposed.saturating_sub(r.proposed);
    m.draft_accepted += c.accepted.saturating_sub(r.accepted);
    let new = c.split.since(r.split);
    m.spec.learned.add(new.learned);
    m.spec.lookup.add(new.lookup);
    m.spec.step.add(new);
    *r = live::Reported {
        generated: r.generated.max(c.generated),
        reasoning: r.reasoning.max(c.reasoning),
        prompt_done: r.prompt_done.max(c.prompt_done),
        proposed: r.proposed.max(c.proposed),
        accepted: r.accepted.max(c.accepted),
        split: r.split.max(c.split),
    };
    let ttft_ms = t.first_token.map(|f| f.saturating_duration_since(t.arrival).as_secs_f64() * 1e3);
    if let (false, Some(ms)) = (t.ttft_reported, ttft_ms) {
        m.ttft_ms_sum += ms;
        m.ttft_count += 1;
        t.ttft_reported = true;
    }
    let Some(guard) = t.row.as_ref().filter(|g| g.owned_by(metrics)) else { return };
    let Some(row) = m.live.table.get_mut(guard.slot()) else { return };
    row.phase = c.phase.unwrap_or(row.phase);
    row.prompt_tokens_done = c.prompt_done;
    row.generated_tokens = c.generated;
    row.reasoning_tokens = c.reasoning;
    row.ttft_ms = ttft_ms;
    row.steps = t.steps;
    row.proposed_draft_tokens = c.proposed;
    row.accepted_draft_tokens = c.accepted;
    row.restored_prefix_tokens = c.restored;
    row.decode_ms = t.decode_ms(Instant::now());
    row.own_output_wait_ms = t.own_output_wait.map(|d| d.as_secs_f64() * 1e3);
    let restore = E::restore(&a.session);
    (row.restore_kind, row.restore_label, row.restore_rows) = (restore.kind, restore.label, restore.rows);
    row.restore_disk_ms = restore.disk_us.map(|us| us as f64 / 1e3);
    row.restore_wait_ms = t.restore_wait.map(|d| d.as_secs_f64() * 1e3);
    row.thinking_temperature = a.sampling.resolved;
    row.rate.update(now_s, generated);
}

/// `WW_PREFIX_SHARE`: rows a follower restored from its leader after
/// admission are restored rows, as at admission: move the reported prefill
/// baseline past them (so `prompt_tokens`, the row's `prompt_tokens_done`
/// and prefill tok/s count only computed rows) and add them to
/// `prefix_reused_tokens` and the response's cached tokens.
fn share_restores<E: BatchEngine>(m: &mut Metrics, a: &mut Active<'_, E::Session>) {
    let shared = E::share_restored(&a.session);
    if shared <= a.share_restored {
        return;
    }
    let rows = shared - a.share_restored;
    a.share_restored = shared;
    a.track.reported.prompt_done += rows as u64;
    m.prefix_reused_tokens += rows as u64;
    a.output.cached = (a.output.cached + rows).min(a.output.prompt);
}

/// A request leaves the scheduler (answered or failed): last fold, the completion count, and its
/// row moves to the finished list under the same lock.
fn finish_tracked<E: BatchEngine>(metrics: &Mutex<Metrics>, a: &mut Active<'_, E::Session>, ok: bool) {
    let mut m = lock_metrics(metrics);
    let now_s = m.live.seconds(Instant::now());
    fold::<E>(&mut m, metrics, a, now_s);
    m.requests_completed += u64::from(ok);
    if let Some(guard) = a.track.row.as_mut().filter(|g| g.owned_by(metrics)) {
        guard.finish_in(&mut m, live::unix_ms());
    }
}

/// Scheduler gauges and, per resident request, `fold`. `step_ms`: the wall clock of the step that
/// just ran (after `engine.step`), recorded in the step-time ring and histogram.
fn record<E: BatchEngine>(
    metrics: &Mutex<Metrics>,
    slots: &mut [Option<Box<Active<'_, E::Session>>>],
    waiting: &VecDeque<Waiting<'_, E::Session>>,
    batch: bool,
    step_ms: Option<f64>,
) {
    let mut sample = lock_metrics(metrics);
    if let Some(ms) = step_ms {
        // `spec.step`: the proposals this step's folds add (below).
        sample.spec.step = Default::default();
        sample.live.steps.push(ms as f32);
        sample.live.histogram.add(ms);
        if let Some(forward) = crate::model::step_timing::take_last_forward_ms() {
            sample.live.forward.push(forward as f32);
        }
    }
    if slots.iter().any(Option::is_some) {
        let now_s = sample.live.seconds(Instant::now());
        for a in slots.iter_mut().flatten() {
            fold::<E>(&mut sample, metrics, a, now_s);
        }
    }
    let mut runnable = 0;
    let mut decode_rows = 0;
    sample.active = 0;
    sample.prefilling = 0;
    sample.processed_tokens = 0;
    for a in slots.iter().flatten() {
        sample.active += 1;
        let prefill = E::prefill(&a.session);
        sample.prefilling += usize::from(prefill);
        sample.processed_tokens += E::processed(&a.session);
        if a.ready {
            runnable += 1;
            decode_rows += usize::from(!prefill);
        }
    }
    sample.resident = sample.active;
    sample.swapped = waiting
        .iter()
        .filter(|v| matches!(v, Waiting::Suspended(_)))
        .count();
    sample.waiting = waiting.len() - sample.swapped;
    sample.logical_active = sample.resident + waiting.len();
    sample.peak_logical_active = sample.peak_logical_active.max(sample.logical_active);
    sample.peak_swapped = sample.peak_swapped.max(sample.swapped);
    sample.decoding = sample.active - sample.prefilling;
    sample.peak_active = sample.peak_active.max(sample.active);
    sample.peak_processed_tokens = sample.peak_processed_tokens.max(sample.processed_tokens);
    if batch && runnable > 0 {
        sample.batch_steps += 1;
        sample.multi_sequence_steps += u64::from(runnable > 1);
        sample.multi_decode_steps += u64::from(decode_rows > 1);
        sample.peak_batch_size = sample.peak_batch_size.max(runnable);
        sample.peak_decode_batch = sample.peak_decode_batch.max(decode_rows);
    }
}
pub(super) fn schedule<E: BatchEngine>(
    engine: &mut E,
    tokenizer: &Tokenizer,
    jobs: mpsc::Receiver<Job>,
    limits: Limits,
    metrics: &Mutex<Metrics>,
    runtime: &tokio::runtime::Handle,
) {
    schedule_with_flags(engine, tokenizer, jobs, limits, metrics, runtime, crate::runtime_flags::global())
}

/// Review N2: how often the idle scheduler publishes the prefix tier's
/// pending work (`BatchEngine::prefix_idle_tick`) while it has any.
pub(super) const PREFIX_IDLE_TICK: Duration = Duration::from_secs(1);

/// What the idle scheduler woke for.
enum Idle {
    Job(Job),
    /// A runtime flag change is queued (`POST /admin/flags`).
    Flags,
    Closed,
    TimedOut,
}

/// `schedule` with an explicit runtime-flag store. The store's `service`
/// runs only here, at the top of the loop: between engine calls, so a flag
/// change never lands inside a step, a prompt chunk, an admission or a swap.
pub(super) fn schedule_with_flags<E: BatchEngine>(
    engine: &mut E,
    tokenizer: &Tokenizer,
    mut jobs: mpsc::Receiver<Job>,
    limits: Limits,
    metrics: &Mutex<Metrics>,
    runtime: &tokio::runtime::Handle,
    flags: &crate::runtime_flags::Store,
) {
    // Answer queued and later flag requests once nothing adopts them any
    // more: on every exit, including a panic inside an engine call (the
    // handler would otherwise wait for an adoption that never comes).
    struct CloseOnExit<'a>(&'a crate::runtime_flags::Store);
    impl Drop for CloseOnExit<'_> {
        fn drop(&mut self) {
            self.0.close();
        }
    }
    let _close = CloseOnExit(flags);
    let liveness = lock_metrics(metrics).liveness.clone();
    // Pass 3, Q2: the progress clock of the step watchdog (`crate::step_watch`).
    let watch = lock_metrics(metrics).step_watch.clone();
    let mut slots: Vec<Option<Box<Active<'_, E::Session>>>> =
        (0..limits.resident).map(|_| None).collect();
    let mut waiting: VecDeque<Waiting<'_, E::Session>> = VecDeque::new();
    // Review H1: a panic inside the loop marks the engine down and answers every request the
    // thread holds (resident, waiting, queued) with an error before the panic continues.
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    // The token that ends the thinking segment (the boundary cut).
    let think_close = tokenizer.token_to_id("</think>");
    let (observe_prefixes, wait_bound) = {
        let m = lock_metrics(metrics);
        (m.prefix_overlap.is_some(), m.prefix_wait.as_ref().map(|w| Duration::from_millis(w.max_ms)))
    };
    // Leave enough logical capacity to fill all GPU slots with unrelated work.
    let max_held = wait_bound.map(|_| limits.live - limits.resident);
    let mut rotation = Rotation {
        cursor: 0,
        cooldown: 0,
    };
    // `WW_IDLE_OWN_OUTPUT`: the last own-output replay step (start, end); a
    // request that arrived before its end waited for it.
    let mut own_step: Option<(Instant, Instant)> = None;
    // Own-output round 5: requests between arrival and the queue
    // (`Preparing`); `yielding`: the current deferral was counted.
    let preparing = lock_metrics(metrics).preparing.clone();
    let mut yielding = false;
    loop {
        // Review H1: a lasting GPU fault fails every later request: report the engine down.
        if liveness.is_up() {
            if let Some(fault) = engine.fault() {
                liveness.mark_down(format!("GPU fault: {fault}"));
            }
        }
        // Down (GPU fault, sticky CUDA error): every request the thread holds or receives gets a
        // clean 503 / error event at once; nothing is admitted or stepped any more. The listener
        // exits after WW_FAULT_EXIT_SECONDS (`liveness`).
        if let Some(reason) = liveness.reason() {
            refuse_all(&mut slots, &mut waiting, &mut jobs, &|| anyhow::Error::new(EngineDown(reason.clone())), runtime);
            flags.service(false);
            // No idle work on a broken engine: wait for the next arrival (refused at the loop top).
            let woke = runtime.block_on(async {
                tokio::select! {
                    job = jobs.recv() => job.map_or(Idle::Closed, Idle::Job),
                    () = flags.woken() => Idle::Flags,
                }
            });
            match woke {
                Idle::Job(job) => waiting.push_back(Waiting::New(job, Admission::New)),
                Idle::Closed => break,
                Idle::Flags | Idle::TimedOut => (),
            }
            continue;
        }
        for slot in &mut slots {
            if let Some(why) = slot.as_mut().and_then(|a| refresh(a).err()) {
                cancel_active::<E>(metrics, slot.as_mut().unwrap(), why);
                *slot = None;
            }
        }
        waiting.retain_mut(|item| match item {
            Waiting::New(job, admission) => {
                if job.reply.closed() {
                    release(admission, Release::Cancelled, metrics);
                    cancel_job(metrics, &mut job.track, "-", ClientGone::Disconnected);
                    false
                } else { true }
            }
            Waiting::Suspended(a) => match refresh(a) {
                Ok(()) => true,
                Err(why) => {
                    cancel_active::<E>(metrics, a, why);
                    false
                }
            },
        });
        let active = slots.iter().flatten().count();
        // Step boundary: adopt queued runtime flag changes.
        flags.service(active != 0 || !waiting.is_empty());
        if active == 0 && waiting.is_empty() {
            // Nothing held: no pending work for the step watchdog. Cleared before the queue is
            // read, so a job queued from here on (the handler marks it) stays pending.
            watch.idle();
            record::<E>(metrics, &mut slots, &waiting, false, None);
            let job = match jobs.try_recv() {
                Ok(job) => job,
                Err(mpsc::error::TryRecvError::Disconnected) => break,
                Err(mpsc::error::TryRecvError::Empty) => {
                    if let Some(delay) = engine.idle_tool_delay() {
                        let woke = runtime.block_on(async {
                            tokio::select! {
                                job = jobs.recv() => job.map_or(Idle::Closed, Idle::Job),
                                () = flags.woken() => Idle::Flags,
                                () = tokio::time::sleep(delay) => Idle::TimedOut,
                            }
                        });
                        match woke {
                            Idle::Job(job) => {
                                enqueue(engine, &mut waiting, job);
                                continue;
                            }
                            Idle::Closed => break,
                            Idle::Flags => continue,
                            Idle::TimedOut => (),
                        }
                    }
                    if flags.has_pending() {
                        continue;
                    }
                    // Round 5: no idle step while a request is being
                    // prepared, checked before every step (L, then R:
                    // `Preparing`). The request is admitted as soon as it
                    // is queued; a step never starts in front of it.
                    if engine.idle_pending() {
                        if preparing.busy() {
                            if !yielding {
                                yielding = true;
                                crate::model::own_output::replay_yielded();
                            }
                            let woke = runtime.block_on(async {
                                tokio::select! {
                                    job = jobs.recv() => job.map_or(Idle::Closed, Idle::Job),
                                    () = flags.woken() => Idle::Flags,
                                    () = tokio::time::sleep(Duration::from_millis(1)) => Idle::TimedOut,
                                }
                            });
                            match woke {
                                Idle::Job(job) => {
                                    yielding = false;
                                    enqueue(engine, &mut waiting, job);
                                }
                                Idle::Closed => break,
                                Idle::Flags | Idle::TimedOut => (),
                            }
                            continue;
                        }
                        yielding = false;
                        match jobs.try_recv() {
                            Ok(job) => {
                                enqueue(engine, &mut waiting, job);
                                continue;
                            }
                            Err(mpsc::error::TryRecvError::Disconnected) => break,
                            Err(mpsc::error::TryRecvError::Empty) => (),
                        }
                    }
                    let step_started = Instant::now();
                    match engine.idle_tool_step() {
                        Ok(0) => (),
                        Ok(rows) => {
                            if engine.idle_step_own() {
                                own_step = Some((step_started, Instant::now()));
                            }
                            lock_metrics(metrics).idle_tool_prefill_tokens += rows as u64;
                            continue;
                        }
                        Err(e) => eprintln!("idle tool prefill skipped: {e:#}"),
                    }
                    // Review N2: deferred disk writes and stores that became
                    // ready after the last step are published on a timer,
                    // not at the next request.
                    let tier_work = engine.prefix_idle_work();
                    let woke = runtime.block_on(async {
                        tokio::select! {
                            job = jobs.recv() => job.map_or(Idle::Closed, Idle::Job),
                            () = flags.woken() => Idle::Flags,
                            () = tokio::time::sleep(PREFIX_IDLE_TICK), if tier_work => Idle::TimedOut,
                        }
                    });
                    match woke {
                        Idle::Job(job) => job,
                        Idle::TimedOut => {
                            engine.prefix_idle_tick();
                            continue;
                        }
                        Idle::Flags => continue,
                        Idle::Closed => break,
                    }
                }
            };
            enqueue(engine, &mut waiting, job);
        }
        watch.pending();
        // A fixed intake budget prevents a stream of disconnected arrivals
        // from consuming the model thread. FIFO includes both new and saved work.
        for _ in active + waiting.len()..limits.live {
            let Ok(mut job) = jobs.try_recv() else { break };
            if !job.reply.closed() {
                enqueue(engine, &mut waiting, job);
            } else {
                cancel_job(metrics, &mut job.track, "-", ClientGone::Disconnected);
            }
        }
        // `WW_PREFIX_RESTORE_ASYNC`: jobs that found every reader busy try
        // again, in queue order, while a slot is free.
        retry_restores(engine, &mut waiting);
        if let Some(bound) = wait_bound {
            refresh_holds::<E>(&mut waiting, &slots, bound, metrics);
            if slots.iter().all(Option::is_some) {
                // A matching arrival by itself must not suspend its donor.
                next_runnable(&mut waiting, &slots, engine, max_held, metrics);
            }
        }
        rotation.rotate(engine, &mut slots, &mut waiting, limits, metrics);
        if let Some(bound) = wait_bound {
            refresh_holds::<E>(&mut waiting, &slots, bound, metrics);
        }
        for index in 0..slots.len() {
            if slots[index].is_some() {
                continue;
            }
            // A probe in this pass found a sticky error: admit nothing more (the loop top refuses).
            if !liveness.is_up() {
                break;
            }
            let Some(i) = next_runnable(&mut waiting, &slots, engine, max_held, metrics) else {
                break;
            };
            slots[index] = match waiting.remove(i).unwrap() {
                Waiting::New(mut job, _) => {
                    job.track.own_output_wait =
                        own_step.and_then(|step| crate::model::own_output::replay_wait(job.track.arrival, step));
                    if let Some(wait) = job.track.own_output_wait {
                        crate::model::own_output::record_wait(wait);
                    }
                    let mut admit_failed = false;
                    let mut admitted = admit(engine, tokenizer, job, runtime, metrics, &mut admit_failed);
                    watch.stepped();
                    if admit_failed {
                        probe_after_failure(engine, &liveness, "admission");
                    }
                    if let Some(a) = &mut admitted {
                        // At admission the committed position is exactly the prefix
                        // restored for this prompt. Live swap restores are separate.
                        let restored = E::processed(&a.session);
                        let overlap = if observe_prefixes {
                            E::pending_prefix(&a.session).map(|entrant| {
                                let unrestored = entrant.tokens.len() - restored;
                                let peers = slots
                                    .iter()
                                    .flatten()
                                    .filter(|p| p.ready && E::prefill(&p.session))
                                    .filter_map(|p| E::pending_prefix(&p.session));
                                let (target, compatible) =
                                    overlapping_rows(entrant, restored, peers);
                                (unrestored, target, compatible)
                            })
                        } else {
                            None
                        };
                        let mut m = lock_metrics(metrics);
                        m.requests_started += 1;
                        m.prefix_reused_tokens += restored as u64;
                        // Restored rows are not prefilled: `prompt_tokens` counts from here.
                        a.track.reported.prompt_done = (restored as u64).min(a.output.prompt as u64);
                        let wait = a.track.arrival.elapsed().as_secs_f64() * 1e3;
                        m.live.queue_wait.push(wait as f32);
                        let now_s = m.live.seconds(Instant::now());
                        fold::<E>(&mut m, metrics, a, now_s);
                        if let (Some(counts), Some((unrestored, target, compatible))) =
                            (&mut m.prefix_overlap, overlap)
                        {
                            counts.record(unrestored, target, compatible);
                        }
                    }
                    admitted
                }
                Waiting::Suspended(mut a) => match {
                    let resumed = engine.resume(&mut a.session);
                    watch.stepped();
                    resumed
                } {
                    Ok(()) => {
                        a.slice_steps = 0;
                        a.track.resume_decode(Instant::now());
                        lock_metrics(metrics).resumes += 1;
                        Some(a)
                    }
                    Err(err) => {
                        lock_metrics(metrics).resume_failures += 1;
                        request_errors::record_error(&a.output.id, ErrorPhase::Resume, &err);
                        respond(
                            a.reply,
                            &a.output,
                            Err(err.context("restoring live session")),
                            runtime,
                        );
                        probe_after_failure(engine, &liveness, "resume");
                        None
                    }
                },
            };
            if let Some(bound) = wait_bound {
                if slots[index].as_ref().is_some_and(|a| !E::prefill(&a.session)) {
                    // A resumed decoder changes eligibility for later slots in this pass.
                    refresh_holds::<E>(&mut waiting, &slots, bound, metrics);
                }
            }
        }
        // Down since the probe above: no step on a broken context; the loop top answers everyone.
        if !liveness.is_up() {
            continue;
        }
        // `thinking_temperature`: each runnable session's temperature for this
        // step, from its parser's state after the tokens committed so far
        // (inside the thinking segment: the thinking value, else the
        // request's). Flags were adopted above, so one value per step.
        // While the thinking value differs from the request's, the step also
        // cuts an accepted chain right after `</think>` (`Step::boundary`).
        let thinking_flag = crate::thinking_temperature::configured();
        for a in slots.iter_mut().flatten().filter(|a| a.ready) {
            let step = a.sampling.step(a.parser.reasoning(), thinking_flag, think_close);
            E::set_sampling(&mut a.session, step);
        }
        record::<E>(metrics, &mut slots, &waiting, true, None);
        // Each runnable slot's phase going into the step (for error lines).
        let prefilling: Vec<bool> = slots
            .iter()
            .map(|s| s.as_ref().is_some_and(|a| a.ready && E::prefill(&a.session)))
            .collect();
        let mut states: Vec<_> = slots
            .iter_mut()
            .flatten()
            .filter(|a| a.ready)
            .map(|a| &mut a.session)
            .collect();
        if states.is_empty() {
            if slots.iter().any(Option::is_some) || !waiting.is_empty() {
                std::thread::sleep(Duration::from_millis(2));
            }
            continue;
        }
        let step_started = Instant::now();
        let outcomes = engine.step(&mut states);
        watch.stepped();
        let step_ms = step_started.elapsed().as_secs_f64() * 1e3;
        let expected = states.len();
        // Include the newly committed target KV before removing any finished row.
        record::<E>(metrics, &mut slots, &waiting, false, Some(step_ms));
        rotation.cooldown = rotation.cooldown.saturating_sub(1);
        let cardinality_ok = outcomes.len() == expected;
        let mut outcomes = outcomes.into_iter();
        // Requests that ended without an error in this step: handed to the
        // engine after the pass, when it is known who else is resident.
        let mut ended: Vec<(E::Session, bool, bool, bool)> = Vec::new();
        // Runtime review R3: a failed step is followed by one sticky-error probe.
        let mut step_failed = false;
        for (index, slot) in slots.iter_mut().enumerate() {
            let Some(a) = slot else { continue };
            if !a.ready {
                continue;
            }
            a.slice_steps = a.slice_steps.saturating_add(1);
            a.track.steps += 1;
            let result = if cardinality_ok {
                outcomes.next().unwrap().and_then(|step| a.consume(step))
            } else {
                Err(anyhow!(
                    "inference returned a different number of results than sessions"
                ))
            };
            // Review M6: a client that went away inside the step is a cancellation, not an error.
            let mut gone = None;
            let terminal = match result {
                Ok(None) => continue,
                Ok(Some(v)) => Ok(v),
                Err(e) => {
                    if let Some(why) = e.downcast_ref::<ClientGone>() {
                        gone = Some(*why);
                    } else {
                        step_failed = true;
                        let phase = if prefilling[index] { ErrorPhase::Prefill } else { ErrorPhase::Decode };
                        request_errors::record_error(&a.output.id, phase, &e);
                    }
                    Err(e)
                }
            };
            let mut a = slot.take().unwrap();
            match gone {
                Some(why) => cancel_active::<E>(metrics, &mut a, why),
                None => finish_tracked::<E>(metrics, &mut a, terminal.is_ok()),
            }
            if wait_bound.is_some() {
                for item in &mut waiting {
                    if let Waiting::New(job, admission @ Admission::Held { .. }) = item {
                        if matches!(admission, Admission::Held { donor, .. } if donor == &a.output.id) {
                            let reason = if job.reply.closed() { Release::Cancelled }
                                else if terminal.is_ok() && !a.reply.closed() { Release::Completed }
                                else { Release::Interrupted };
                            release(admission, reason, metrics);
                        }
                    }
                }
            }
            if gone.is_some() {
                // Nobody reads an answer: drop the reply (a stalled stream just ends).
                continue;
            }
            let tool = terminal.is_ok() && a.output.n_calls > 0 && a.parser.stop.is_none();
            let clean = terminal.is_ok() && a.parser.stop.is_none();
            respond(a.reply, &a.output, terminal, runtime);
            if clean {
                ended.push((a.session, tool, clean, a.parser.tools()));
            }
        }
        if step_failed {
            probe_after_failure(engine, &liveness, "step");
        }
        // `others`: any session still resident or waiting, or another one
        // that ended in this step (`WW_IDLE_OWN_OUTPUT=solo`).
        let staying = slots.iter().flatten().count() + waiting.len();
        let count = ended.len();
        for (session, tool, clean, tools) in ended {
            let others = staying + count > 1;
            engine.finished(session, crate::model::Finished { tool, clean, others, tools });
        }
    }
    }));
    match run {
        // The job queue closed: the server is shutting down (`serve` marks the exit itself).
        Ok(()) => (),
        Err(panic) => {
            let reason = format!("inference thread panicked: {}", super::panic_text(&*panic));
            liveness.mark_down(reason.clone());
            // Close the queue first: later arrivals then answer at intake, nothing is left behind.
            jobs.close();
            refuse_all(&mut slots, &mut waiting, &mut jobs, &|| anyhow!("inference worker stopped: {reason}"), runtime);
            std::panic::resume_unwind(panic);
        }
    }
}

/// Runtime review R3: after an engine error (a failed step, admission or resume), probe the devices
/// once for a sticky CUDA error and mark the engine down when one is found. Admission and resume
/// are probed too (review of fix/api-liveness, F2): with no session resident, a sticky error that
/// surfaces there would otherwise fail every request while `/health` stayed 200.
fn probe_after_failure<E: BatchEngine>(engine: &mut E, liveness: &super::liveness::Liveness, what: &str) {
    if liveness.is_up() {
        if let Some(fault) = engine.probe_fault() {
            liveness.mark_down(format!("sticky CUDA error after a failed {what}: {fault}"));
        }
    }
}

/// The engine is down (`liveness`): the error every request gets from now on; the handler answers
/// it with 503 (`post_request_with_id`).
#[derive(Debug)]
pub(super) struct EngineDown(pub String);
impl std::fmt::Display for EngineDown {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "engine is down: {}", self.0)
    }
}
impl std::error::Error for EngineDown {}

/// Engine down or worker panic (review H1): every request the thread holds (resident, waiting,
/// queued in the channel) gets `error()` as a JSON error or the wire's error event, instead of a
/// silently closed connection or an admission into a broken engine. Rows end through their guards.
fn refuse_all<S>(
    slots: &mut [Option<Box<Active<'_, S>>>],
    waiting: &mut VecDeque<Waiting<'_, S>>,
    jobs: &mut mpsc::Receiver<Job>,
    error: &dyn Fn() -> anyhow::Error,
    runtime: &tokio::runtime::Handle,
) {
    let fail_job = |job: Job| {
        let output = Output::new(job.wire, &job.input);
        if !job.reply.closed() {
            request_errors::record_error(&output.id, ErrorPhase::Queue, &error());
            respond(job.reply, &output, Err(error()), runtime);
        }
    };
    for a in slots.iter_mut().filter_map(Option::take) {
        request_errors::record_error(&a.output.id, ErrorPhase::Decode, &error());
        respond(a.reply, &a.output, Err(error()), runtime);
    }
    for item in waiting.drain(..) {
        match item {
            Waiting::New(job, _) => fail_job(job),
            Waiting::Suspended(a) => {
                request_errors::record_error(&a.output.id, ErrorPhase::Resume, &error());
                respond(a.reply, &a.output, Err(error()), runtime);
            }
        }
    }
    while let Ok(job) = jobs.try_recv() {
        fail_job(job);
    }
}

#[cfg(test)]
mod prefix_overlap_tests {
    use super::*;

    #[test]
    fn overlap_counts_unrestored_rows_once_and_requires_compatible_pending_points() {
        let tokens = vec![7; 512];
        let prefix = |points, needs_draft| PendingPrefix {
            tokens: &tokens,
            points,
            needs_draft,
        };
        let entrant = || prefix(&[192, 256, 384], true);
        let mut branch = tokens.clone();
        branch[270] = 8;
        let peers = [
            prefix(&[128, 256, 384], false),
            PendingPrefix {
                tokens: &branch,
                points: &[192, 256, 384],
                needs_draft: true,
            },
            prefix(&[192, 320], true),
        ];
        assert_eq!(
            overlapping_rows(entrant(), 128, peers.into_iter()),
            (256, 128)
        );
        // A producer that already passed the possible shared points has none pending.
        assert_eq!(
            overlapping_rows(entrant(), 128, [prefix(&[448], true)].into_iter()),
            (0, 0)
        );
        // The target cache key includes the prompt span below 128 tokens.
        let short = PendingPrefix {
            tokens: &tokens[..80],
            points: &[64],
            needs_draft: false,
        };
        let shorter = PendingPrefix {
            tokens: &tokens[..75],
            points: &[64],
            needs_draft: false,
        };
        assert_eq!(overlapping_rows(short, 0, [shorter].into_iter()), (0, 0));
    }
}
