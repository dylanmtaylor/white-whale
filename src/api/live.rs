//! Dashboard metrics (`/metrics` v2, docs/dashboard.md): the per-request table, the step-time and
//! queue-wait rings, the step-time histogram and the read-time views of them.
//!
//! Hot-path cost (API.md, `/metrics`): everything here is updated under the scheduler's existing
//! `Metrics` lock, inside `record()` calls the scheduler already makes. Per step about four
//! `Instant::now()` reads (two around `engine.step`, one in each of the two `record()` calls that
//! see resident requests; ~20 ns each), one ring write and one histogram increment, and per
//! resident request a handful of integer copies, one slab lookup and one `exp()` for the rate EWMA.
//! Nothing allocates per step: the rings are fixed arrays, rows are created at arrival and the
//! finished list reaches its 16 entries once. A `/metrics` read holds the lock only to copy
//! (`Live::snapshot`); sorting and the row views run after it is released.
use serde::Serialize;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

/// Steps (and admissions) the rings cover.
pub(super) const RING: usize = 256;
/// Finished requests kept in `requests[]` (with `finished_at`).
pub(super) const FINISHED: usize = 16;
/// Time constant of `tok_s_recent` (seconds).
pub(super) const RATE_TAU_S: f64 = 2.0;
/// Step-time histogram bucket upper bounds (ms); one more open bucket (`+Inf`).
pub(super) const HISTOGRAM_BOUNDS_MS: [f64; 7] = [5., 10., 20., 50., 100., 200., 500.];

pub(super) fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// The last `RING` samples (ms), overwritten in order. No allocation after construction.
#[derive(Clone)]
pub(super) struct Ring {
    values: [f32; RING],
    len: usize,
    next: usize,
}
impl Default for Ring {
    fn default() -> Self {
        Self { values: [0.; RING], len: 0, next: 0 }
    }
}
impl Ring {
    pub(super) fn push(&mut self, ms: f32) {
        self.values[self.next] = ms;
        self.next = (self.next + 1) % RING;
        self.len = (self.len + 1).min(RING);
    }
    pub(super) fn len(&self) -> usize {
        self.len
    }
    /// The held samples, ascending (read time only).
    fn sorted(&self) -> Vec<f32> {
        let mut v = self.values[..self.len].to_vec();
        v.sort_unstable_by(f32::total_cmp);
        v
    }
    /// Nearest-rank percentile `p` in [0, 100]; `None` when empty.
    #[cfg(test)]
    pub(super) fn percentile(&self, p: f64) -> Option<f64> {
        percentile_sorted(&self.sorted(), p)
    }
    #[cfg(test)]
    pub(super) fn max(&self) -> Option<f64> {
        self.values[..self.len].iter().copied().reduce(f32::max).map(f64::from)
    }
    pub(super) fn mean(&self) -> Option<f64> {
        (self.len > 0).then(|| self.values[..self.len].iter().map(|&v| f64::from(v)).sum::<f64>() / self.len as f64)
    }
}

/// Nearest-rank percentile of an ascending slice.
pub(super) fn percentile_sorted(sorted: &[f32], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    Some(f64::from(sorted[rank.clamp(1, sorted.len()) - 1]))
}

/// Time-weighted exponential moving average of a token rate (tokens/s) with time constant
/// `RATE_TAU_S`: each update folds the tokens committed since the previous one in with weight
/// `1 - exp(-dt / tau)`; a read decays the value by the time since the last update, so an idle
/// request reads ~0 after a few seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Ewma {
    rate: f64,
    /// Seconds (on the caller's clock) of the last update; `None` before the first.
    at: Option<f64>,
}
impl Ewma {
    pub(super) fn update(&mut self, now_s: f64, tokens: u64) {
        let Some(at) = self.at else {
            self.at = Some(now_s);
            return;
        };
        let dt = now_s - at;
        if dt <= 0.0 {
            // Same instant: keep the tokens for the next update by not moving `at`; the
            // contribution `alpha * tokens / dt` tends to `tokens / tau` as dt -> 0.
            self.rate += tokens as f64 / RATE_TAU_S;
            return;
        }
        let alpha = 1.0 - (-dt / RATE_TAU_S).exp();
        self.rate += alpha * (tokens as f64 / dt - self.rate);
        self.at = Some(now_s);
    }
    pub(super) fn read(&self, now_s: f64) -> f64 {
        match self.at {
            Some(at) if now_s > at => self.rate * (-(now_s - at) / RATE_TAU_S).exp(),
            _ => self.rate,
        }
    }
}

/// Cumulative step-time histogram over `HISTOGRAM_BOUNDS_MS`.
#[derive(Clone, Default)]
pub(super) struct Histogram {
    counts: [u64; HISTOGRAM_BOUNDS_MS.len() + 1],
}
impl Histogram {
    pub(super) fn add(&mut self, ms: f64) {
        let i = HISTOGRAM_BOUNDS_MS.iter().position(|&b| ms <= b).unwrap_or(HISTOGRAM_BOUNDS_MS.len());
        self.counts[i] += 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Phase {
    /// Arrived, not admitted (intake channel or the scheduler's waiting list).
    Queued,
    /// Resident, prompt not fully processed.
    Prefill,
    /// Resident, generating.
    Decode,
    /// Resident but its stream is backed up: the client has not read the buffered events.
    Draining,
    /// Suspended to the swap tier (rotation).
    Swapped,
    /// Finished (in the finished list).
    Done,
    /// Ended because its client went away (in the finished list; `requests_cancelled`).
    Cancelled,
}

/// One request's row. Strings are set once at arrival; `Arc<str>` so a `/metrics` snapshot copies
/// rows under the lock without allocating per string.
#[derive(Clone, Debug)]
pub(super) struct Row {
    pub id: Arc<str>,
    pub wire: &'static str,
    pub model_id: Arc<str>,
    pub client_tag: Option<Arc<str>>,
    /// Arrival (headers received), unix ms.
    pub started_at_ms: u64,
    /// Arrival to the row's creation: body read, JSON parse, chat template, tokenization.
    pub prepare_ms: f64,
    pub phase: Phase,
    pub prompt_tokens: u64,
    pub prompt_tokens_done: u64,
    pub generated_tokens: u64,
    pub reasoning_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub rate: Ewma,
    pub steps: u64,
    pub accepted_draft_tokens: u64,
    pub proposed_draft_tokens: u64,
    pub restored_prefix_tokens: u64,
    /// `WW_IDLE_OWN_OUTPUT`: wait for an own-output replay step in flight (ms), None when none.
    pub own_output_wait_ms: Option<f64>,
    /// Resident ms from the first token to the last fold (`Track::decode_ms`).
    pub decode_ms: Option<f64>,
    /// The last prefix restore (`crate::model::Restore`): kind, log label, rows saved.
    pub restore_kind: &'static str,
    pub restore_label: &'static str,
    pub restore_rows: u64,
    /// `WW_PREFIX_RESTORE_ASYNC`: the admission restore's disk read (read + SHA-256, ms) and
    /// the wait for an asynchronous read before admission (ms); None without one.
    pub restore_disk_ms: Option<f64>,
    pub restore_wait_ms: Option<f64>,
    /// The thinking temperature in effect (`thinking_temperature`), None when off.
    pub thinking_temperature: Option<f32>,
    /// The reasoning style in effect (`think_style`), set at arrival; None when the request does not think.
    pub think_style: Option<&'static str>,
    pub finished_at_ms: Option<u64>,
}
impl Row {
    pub(super) fn new(id: &str, wire: &'static str, model_id: &str, client_tag: Option<&str>, prompt: usize) -> Self {
        Self {
            id: id.into(),
            wire,
            model_id: model_id.into(),
            client_tag: client_tag.map(Into::into),
            started_at_ms: unix_ms(),
            prepare_ms: 0.0,
            phase: Phase::Queued,
            prompt_tokens: prompt as u64,
            prompt_tokens_done: 0,
            generated_tokens: 0,
            reasoning_tokens: 0,
            ttft_ms: None,
            rate: Ewma::default(),
            steps: 0,
            accepted_draft_tokens: 0,
            proposed_draft_tokens: 0,
            restored_prefix_tokens: 0,
            own_output_wait_ms: None,
            decode_ms: None,
            restore_kind: "none",
            restore_label: "none",
            restore_rows: 0,
            restore_disk_ms: None,
            restore_wait_ms: None,
            thinking_temperature: None,
            think_style: None,
            finished_at_ms: None,
        }
    }
    fn view(&self, now_s: f64) -> RequestView {
        RequestView {
            id: self.id.to_string(),
            wire: self.wire,
            model_id: self.model_id.to_string(),
            phase: self.phase,
            started_at: self.started_at_ms,
            prepare_ms: self.prepare_ms,
            context_tokens: self.prompt_tokens + self.generated_tokens,
            prompt_tokens: self.prompt_tokens,
            prompt_tokens_done: self.prompt_tokens_done,
            generated_tokens: self.generated_tokens,
            reasoning_tokens: self.reasoning_tokens,
            ttft_ms: self.ttft_ms,
            tok_s_recent: if matches!(self.phase, Phase::Done | Phase::Cancelled) { 0.0 } else { self.rate.read(now_s) },
            steps: self.steps,
            accepted_draft_tokens: self.accepted_draft_tokens,
            proposed_draft_tokens: self.proposed_draft_tokens,
            restored_prefix_tokens: self.restored_prefix_tokens,
            own_output_wait_ms: self.own_output_wait_ms,
            decode_ms: self.decode_ms,
            restore_kind: self.restore_kind,
            restore_label: self.restore_label,
            restore_rows: self.restore_rows,
            restore_disk_ms: self.restore_disk_ms,
            restore_wait_ms: self.restore_wait_ms,
            client_tag: self.client_tag.as_deref().map(str::to_owned),
            thinking_temperature: self.thinking_temperature,
            think_style: self.think_style,
            finished_at: self.finished_at_ms,
        }
    }
}

/// `requests[]` element (API.md, `/metrics`).
#[derive(Clone, Debug, Serialize)]
pub(super) struct RequestView {
    pub id: String,
    pub wire: &'static str,
    pub model_id: String,
    pub phase: Phase,
    /// Arrival, unix ms.
    pub started_at: u64,
    /// Arrival to admission-ready: body, JSON, template, tokenization (ms).
    pub prepare_ms: f64,
    pub context_tokens: u64,
    pub prompt_tokens: u64,
    pub prompt_tokens_done: u64,
    pub generated_tokens: u64,
    pub reasoning_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub tok_s_recent: f64,
    pub steps: u64,
    pub accepted_draft_tokens: u64,
    pub proposed_draft_tokens: u64,
    pub restored_prefix_tokens: u64,
    /// `WW_IDLE_OWN_OUTPUT`: how long the request waited for an own-output
    /// replay step in flight before its admission (ms); null when it did not.
    pub own_output_wait_ms: Option<f64>,
    /// Ms from the first generated token to the last (to the latest step while generating),
    /// resident time only (swapped-out spans excluded); null before the first token.
    pub decode_ms: Option<f64>,
    /// The request's last prefix restore: `none`, `grid`, `turn`, `own-output-exact`,
    /// `own-output-kv`, `share` or `exact` (a legacy checkpoint: `pow2`, `last_compute`,
    /// `last_prefix`, or any restore with `WW_PREFIX_GRID` off).
    pub restore_kind: &'static str,
    /// The engine log's `prefix grid restore=` label (`share`, `exact` or `none` where no
    /// such line exists).
    pub restore_label: &'static str,
    /// Rows saved by the request's restores (sum of their log lines' `rows_saved`; the
    /// `prefix_grid` / `own_output` / `prefix_share` row counters). 0 for `exact` and `none`.
    pub restore_rows: u64,
    /// The admission restore's disk read, read + SHA-256 (ms; on the scheduler thread, or in a
    /// `WW_PREFIX_RESTORE_ASYNC` reader); absent when the restore read no file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restore_disk_ms: Option<f64>,
    /// `WW_PREFIX_RESTORE_ASYNC`: queue entry to the landing of the request's disk read, the
    /// admission wait it caused (ms); absent without an asynchronous read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restore_wait_ms: Option<f64>,
    pub client_tag: Option<String>,
    /// The thinking-segment temperature in effect for this request
    /// (request field, else `WW_THINKING_TEMPERATURE`); null when off or
    /// when the request does not think.
    pub thinking_temperature: Option<f32>,
    /// The reasoning style in effect for this request ("none" or "terse":
    /// the request field, else `WW_THINK_STYLE`); null when the request does not think.
    pub think_style: Option<&'static str>,
    /// Unix ms; null while in flight.
    pub finished_at: Option<u64>,
}

/// In-flight rows in a slab (index = handle) plus the last `FINISHED` finished rows.
#[derive(Clone)]
pub(super) struct Table {
    live: Vec<Option<Row>>,
    finished: VecDeque<Row>,
}
impl Default for Table {
    fn default() -> Self {
        // Nothing allocated: `fn metrics` swaps a default in while it clones the counters.
        Self { live: Vec::new(), finished: VecDeque::new() }
    }
}
impl Table {
    /// Insert at arrival (may grow the slab: arrival time, not per step).
    pub(super) fn insert(&mut self, row: Row) -> usize {
        if let Some(i) = self.live.iter().position(Option::is_none) {
            self.live[i] = Some(row);
            i
        } else {
            self.live.push(Some(row));
            self.live.len() - 1
        }
    }
    pub(super) fn get_mut(&mut self, slot: usize) -> Option<&mut Row> {
        self.live.get_mut(slot)?.as_mut()
    }
    /// Move a row to the finished list (the oldest finished row drops at `FINISHED`; no allocation).
    pub(super) fn finish(&mut self, slot: usize, now_ms: u64) {
        self.finish_as(slot, now_ms, Phase::Done);
    }
    /// `finish` with the final phase (`Done` or `Cancelled`).
    pub(super) fn finish_as(&mut self, slot: usize, now_ms: u64, phase: Phase) {
        let Some(mut row) = self.live.get_mut(slot).and_then(Option::take) else { return };
        row.phase = phase;
        row.finished_at_ms = Some(now_ms);
        if self.finished.len() == FINISHED {
            self.finished.pop_front();
        } else if self.finished.capacity() < FINISHED {
            // Once per process: the list never grows past FINISHED.
            self.finished.reserve_exact(FINISHED - self.finished.len());
        }
        self.finished.push_back(row);
    }
    #[cfg(test)]
    pub(super) fn in_flight(&self) -> usize {
        self.live.iter().flatten().count()
    }
    /// Copies of the in-flight rows (slab order) and then the finished ones; returns the in-flight
    /// count. One allocation; the strings are shared.
    fn copy_rows(&self) -> (Vec<Row>, usize) {
        let mut rows = Vec::with_capacity(self.live.len() + self.finished.len());
        rows.extend(self.live.iter().flatten().cloned());
        let live = rows.len();
        rows.extend(self.finished.iter().cloned());
        (rows, live)
    }
    /// In-flight rows (arrival order), then the finished ones (oldest first).
    #[cfg(test)]
    pub(super) fn views(&self, now_s: f64) -> Vec<RequestView> {
        let (rows, live) = self.copy_rows();
        render_rows(rows, live, now_s)
    }
}

fn render_rows(mut rows: Vec<Row>, live: usize, now_s: f64) -> Vec<RequestView> {
    rows[..live].sort_by_key(|r| r.started_at_ms);
    rows.iter().map(|r| r.view(now_s)).collect()
}

/// What a `/metrics` read copies under the lock (`Live::snapshot`); rendered after release.
pub(super) struct Snapshot {
    rows: Option<(Vec<Row>, usize)>,
    now_s: f64,
    steps: Ring,
    forward: Ring,
    histogram: Histogram,
    queue_wait: Ring,
}
/// The rendered views of a `Snapshot`.
pub(super) struct Rendered {
    pub requests: Option<Vec<RequestView>>,
    pub step_time: StepTime,
    pub queue: Queue,
}
impl Snapshot {
    pub(super) fn render(self) -> Rendered {
        let steps = self.steps.sorted();
        let fwd = self.forward.sorted();
        let waits = self.queue_wait.sorted();
        Rendered {
            requests: self.rows.map(|(rows, live)| render_rows(rows, live, self.now_s)),
            step_time: StepTime {
                window_steps: RING as u64,
                steps_in_window: self.steps.len() as u64,
                p50: percentile_sorted(&steps, 50.),
                p95: percentile_sorted(&steps, 95.),
                max: steps.last().map(|&v| f64::from(v)),
                mean: self.steps.mean(),
                forward_ms_p50: percentile_sorted(&fwd, 50.),
                forward_ms_p95: percentile_sorted(&fwd, 95.),
                histogram: HistogramView {
                    bounds_ms: HISTOGRAM_BOUNDS_MS.to_vec(),
                    counts: self.histogram.counts.to_vec(),
                },
            },
            queue: Queue {
                depth: 0,
                wait_ms_p50: percentile_sorted(&waits, 50.),
                wait_ms_max: waits.last().map(|&v| f64::from(v)),
            },
        }
    }
}

/// The scheduler-side state behind `/metrics` v2 (not serialized itself; `fn metrics` renders the views).
#[derive(Clone)]
pub(super) struct Live {
    /// `WW_METRICS_REQUESTS` (default on): keep the per-request table.
    pub requests_enabled: bool,
    pub table: Table,
    /// Wall clock of every scheduler step (`engine.step`, prefill chunks included).
    pub steps: Ring,
    /// `WW_STEP_TIMING=1`: the target forward of each decode step.
    pub forward: Ring,
    pub histogram: Histogram,
    /// Arrival to admission of the last `RING` admitted requests.
    pub queue_wait: Ring,
    /// Clock origin of the rate EWMAs.
    pub epoch: Instant,
}
impl Default for Live {
    fn default() -> Self {
        Self {
            requests_enabled: true,
            table: Table::default(),
            steps: Ring::default(),
            forward: Ring::default(),
            histogram: Histogram::default(),
            queue_wait: Ring::default(),
            epoch: Instant::now(),
        }
    }
}
impl Live {
    pub(super) fn seconds(&self, at: Instant) -> f64 {
        at.saturating_duration_since(self.epoch).as_secs_f64()
    }
    /// The copies a `/metrics` read takes under the lock: three 1 KiB rings, the histogram and
    /// the rows (strings shared). Measured (`snapshot_cost`, 64 in-flight + 16 finished rows, full
    /// rings, release build, three runs): 2.9-3.2 us held, against 14.0-14.3 us when the whole state
    /// was cloned and the views and percentiles were built under the lock (the first version).
    pub(super) fn snapshot(&self, now: Instant) -> Snapshot {
        Snapshot {
            rows: self.requests_enabled.then(|| self.table.copy_rows()),
            now_s: self.seconds(now),
            steps: self.steps.clone(),
            forward: self.forward.clone(),
            histogram: self.histogram.clone(),
            queue_wait: self.queue_wait.clone(),
        }
    }
}

/// `spec` (docs/dashboard.md): draft rounds, proposals and acceptances by source since boot
/// (`learned`, `lookup`; their sum is `draft_proposed` / `draft_accepted`) and the same split for
/// the last engine step alone (`step`).
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub(super) struct Spec {
    pub learned: crate::model::SourceCounts,
    pub lookup: crate::model::SourceCounts,
    pub step: crate::model::DraftSplit,
}

/// `health` (docs/dashboard.md): what `GET /health` answers (an empty 200 while the engine is up,
/// 503 with a reason once it is down: `super::liveness`), so a dashboard needs only the `/metrics` poll.
#[derive(Clone, Debug, Serialize)]
pub(super) struct Health {
    pub status: u16,
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}
impl Default for Health {
    fn default() -> Self {
        Self { status: 200, ok: true, reason: None }
    }
}

/// `step_time_ms` (docs/dashboard.md proposal names).
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct StepTime {
    /// Ring size (the percentiles cover up to this many of the latest steps).
    pub window_steps: u64,
    /// Steps currently in the ring (< `window_steps` shortly after boot).
    pub steps_in_window: u64,
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    /// Target forward of decode steps; null unless `WW_STEP_TIMING=1`.
    pub forward_ms_p50: Option<f64>,
    pub forward_ms_p95: Option<f64>,
    pub histogram: HistogramView,
}
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct HistogramView {
    pub bounds_ms: Vec<f64>,
    /// Cumulative since boot; one more entry than `bounds_ms` (the last is `+Inf`).
    pub counts: Vec<u64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Queue {
    /// Requests not yet admitted: the scheduler's waiting list plus the intake channel.
    pub depth: u64,
    pub wait_ms_p50: Option<f64>,
    pub wait_ms_max: Option<f64>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Errors {
    pub http_4xx: u64,
    pub http_5xx: u64,
    /// `scratch_recoveries` (evict-and-retry of scratch growth).
    pub oom_retries: u64,
    pub context_length_exceeded: u64,
    /// `request_errors.total`.
    pub request_errors: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Build {
    pub engine: &'static str,
    /// `CARGO_PKG_VERSION`.
    pub version: &'static str,
    /// Git revision: `WW_BUILD_REVISION` (set by the images), else the build's `git rev-parse`, else "unknown".
    pub revision: String,
    /// `WW_IMAGE_TAG` at boot (null when unset).
    pub image_label: Option<String>,
}
/// `image` (docs/dashboard.md proposal; `ww-top`'s header): the same values as `build`.
#[derive(Clone, Debug, Default, Serialize)]
pub(super) struct Image {
    pub label: Option<String>,
    pub revision: String,
}

/// `gpu[]`: engine-visible devices from `cudaMemGetInfo` (no NVML).
#[derive(Clone, Debug, Serialize)]
pub(super) struct Gpu {
    pub index: u32,
    pub mem_used: u64,
    pub mem_total: u64,
}

/// Device memory per engine-visible device, sampled on a short-lived thread (the CUDA device
/// binding stays off the HTTP and inference threads). Decode-graph and MoE captures use
/// `cudaStreamCaptureModeThreadLocal`, so this thread's calls cannot invalidate them. Cached for
/// one second; empty when no device is visible (CPU tests).
pub(super) fn gpus() -> Vec<Gpu> {
    static CACHE: Mutex<Option<(Instant, Vec<Gpu>)>> = Mutex::new(None);
    if let Some((at, v)) = &*CACHE.lock().unwrap() {
        if at.elapsed().as_secs_f64() < 1.0 {
            return v.clone();
        }
    }
    let v = std::thread::Builder::new()
        .name("metrics-gpu".into())
        .spawn(|| {
            unsafe extern "C" {
                fn cudaGetDeviceCount(count: *mut i32) -> i32;
                fn cudaSetDevice(device: i32) -> i32;
                fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
            }
            let mut n = 0;
            if unsafe { cudaGetDeviceCount(&mut n) } != 0 {
                return Vec::new();
            }
            (0..n)
                .filter_map(|d| {
                    let (mut free, mut total) = (0usize, 0usize);
                    let ok = unsafe { cudaSetDevice(d) == 0 && cudaMemGetInfo(&mut free, &mut total) == 0 };
                    ok.then(|| Gpu { index: d as u32, mem_used: (total - free) as u64, mem_total: total as u64 })
                })
                .collect()
        })
        .ok()
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    *CACHE.lock().unwrap() = Some((Instant::now(), v.clone()));
    v
}

/// The handle a request carries from arrival to its end: its row in the owning `Metrics` table.
/// Dropping it (a job discarded before admission, a cancelled stream) moves the row to the
/// finished list; the scheduler's normal end does the same under its own lock (`finish_in`).
pub(super) struct RowGuard {
    owner: Arc<Mutex<super::Metrics>>,
    slot: usize,
    open: bool,
}
impl RowGuard {
    pub(super) fn new(owner: Arc<Mutex<super::Metrics>>, slot: usize) -> Self {
        Self { owner, slot, open: true }
    }
    /// The row's table is `metrics` (the scheduler's lock), i.e. updates may go through it.
    pub(super) fn owned_by(&self, metrics: &Mutex<super::Metrics>) -> bool {
        std::ptr::eq(Arc::as_ptr(&self.owner), metrics)
    }
    pub(super) fn slot(&self) -> usize {
        self.slot
    }
    /// Finish the row with the owner's lock already held (`m` is the owner's `Metrics`).
    pub(super) fn finish_in(&mut self, m: &mut super::Metrics, now_ms: u64) {
        self.end_in(m, now_ms, Phase::Done);
    }
    /// `finish_in` for a request whose client went away: the row ends `cancelled`.
    pub(super) fn cancel_in(&mut self, m: &mut super::Metrics, now_ms: u64) {
        self.end_in(m, now_ms, Phase::Cancelled);
    }
    fn end_in(&mut self, m: &mut super::Metrics, now_ms: u64, phase: Phase) {
        if self.open {
            m.live.table.finish_as(self.slot, now_ms, phase);
            self.open = false;
        }
    }
}
impl Drop for RowGuard {
    fn drop(&mut self) {
        if self.open {
            super::lock_metrics(&self.owner).live.table.finish(self.slot, unix_ms());
        }
    }
}

/// Per-request bookkeeping the scheduler owns (no lock): arrival, first token, steps, and the
/// values last folded into the global totals (deltas are added under the `record()` lock).
pub(super) struct Track {
    pub arrival: Instant,
    pub row: Option<RowGuard>,
    pub first_token: Option<Instant>,
    pub ttft_reported: bool,
    pub steps: u64,
    pub reported: Reported,
    /// `WW_IDLE_OWN_OUTPUT`: how long the request waited for an own-output
    /// replay step in flight before its admission (`own_output::replay_wait`).
    pub own_output_wait: Option<std::time::Duration>,
    /// `WW_PREFIX_RESTORE_ASYNC`: queue entry to the landing of the request's
    /// disk read (`requests[].restore_wait_ms`).
    pub restore_wait: Option<std::time::Duration>,
    /// `requests[].decode_ms`: resident time since the first token, closed spans (suspensions
    /// close one) plus the open span's start (set at the first token and at each resume).
    pub decode: std::time::Duration,
    pub decode_since: Option<Instant>,
}
impl Track {
    /// Close the open decode span (the request is suspended).
    pub(super) fn pause_decode(&mut self, now: Instant) {
        if let Some(since) = self.decode_since.take() {
            self.decode += now.saturating_duration_since(since);
        }
    }
    /// Open a decode span when the request already produced a token (it is resident again).
    pub(super) fn resume_decode(&mut self, now: Instant) {
        if self.first_token.is_some() && self.decode_since.is_none() {
            self.decode_since = Some(now);
        }
    }
    /// Resident ms from the first token to `now`; None before the first token.
    pub(super) fn decode_ms(&self, now: Instant) -> Option<f64> {
        self.first_token?;
        let open = self.decode_since.map_or(std::time::Duration::ZERO, |s| now.saturating_duration_since(s));
        Some((self.decode + open).as_secs_f64() * 1e3)
    }
}
impl Default for Track {
    fn default() -> Self {
        Self {
            arrival: Instant::now(),
            row: None,
            first_token: None,
            ttft_reported: false,
            steps: 0,
            reported: Reported::default(),
            own_output_wait: None,
            restore_wait: None,
            decode: std::time::Duration::ZERO,
            decode_since: None,
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Reported {
    pub generated: u64,
    pub reasoning: u64,
    pub prompt_done: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub split: crate::model::DraftSplit,
}

/// A request's current values (from `Active` and the engine session).
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Current {
    pub phase: Option<Phase>,
    pub generated: u64,
    pub reasoning: u64,
    pub prompt_done: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub restored: u64,
    pub split: crate::model::DraftSplit,
}

/// `requests[]` client tag: Anthropic `metadata.user_id`, else OpenAI `user`; at most 64 chars.
pub(super) fn client_tag(req: &serde_json::Value) -> Option<String> {
    let tag = req["metadata"]["user_id"].as_str().or_else(|| req["user"].as_str())?;
    (!tag.is_empty()).then(|| tag.chars().take(64).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `decode_ms`: null before the first token, counts resident time only (a suspension's
    /// span is excluded), and runs to `now` while the span is open.
    #[test]
    fn decode_ms_counts_resident_time_from_the_first_token() {
        use std::time::Duration;
        let t0 = Instant::now();
        let mut t = Track::default();
        assert_eq!(t.decode_ms(t0 + Duration::from_millis(5)), None);
        t.resume_decode(t0); // no token yet: nothing opens
        assert_eq!(t.decode_ms(t0 + Duration::from_millis(5)), None);
        t.first_token = Some(t0);
        t.decode_since = Some(t0);
        assert_eq!(t.decode_ms(t0 + Duration::from_millis(100)), Some(100.0));
        t.pause_decode(t0 + Duration::from_millis(100));
        // Swapped out for 900 ms: not counted.
        assert_eq!(t.decode_ms(t0 + Duration::from_millis(1000)), Some(100.0));
        t.resume_decode(t0 + Duration::from_millis(1000));
        assert_eq!(t.decode_ms(t0 + Duration::from_millis(1250)), Some(350.0));
    }

    #[test]
    fn ring_percentiles_nearest_rank_and_wrap() {
        let mut r = Ring::default();
        assert_eq!((r.percentile(50.), r.max(), r.mean()), (None, None, None));
        for v in 1..=100 {
            r.push(v as f32);
        }
        assert_eq!(r.percentile(50.), Some(50.));
        assert_eq!(r.percentile(95.), Some(95.));
        assert_eq!(r.percentile(100.), Some(100.));
        assert_eq!(r.percentile(0.), Some(1.));
        assert_eq!(r.max(), Some(100.));
        assert_eq!(r.mean(), Some(50.5));
        // Overwrite: only the last RING samples count.
        for _ in 0..RING {
            r.push(7.);
        }
        assert_eq!(r.len(), RING);
        assert_eq!((r.percentile(50.), r.percentile(95.), r.max()), (Some(7.), Some(7.), Some(7.)));
        r.push(1000.);
        assert_eq!(r.max(), Some(1000.));
        assert_eq!(r.percentile(95.), Some(7.), "one outlier in 256 is above p95");
        assert_eq!(percentile_sorted(&[3.], 95.), Some(3.));
    }

    #[test]
    fn ewma_tracks_a_steady_rate_and_decays_when_idle() {
        let mut e = Ewma::default();
        e.update(0.0, 0);
        // 50 tokens/s in 20 ms steps for 20 s (10 tau): converges to 50.
        let mut t = 0.0;
        for _ in 0..1000 {
            t += 0.02;
            e.update(t, 1);
        }
        assert!((e.read(t) - 50.0).abs() < 0.1, "{}", e.read(t));
        // Bursty commits (5 tokens every 100 ms) read the same rate.
        for _ in 0..200 {
            t += 0.1;
            e.update(t, 5);
        }
        assert!((e.read(t) - 50.0).abs() < 0.5);
        // Idle: one tau later the read decays to ~1/e; ten taus later ~0.
        assert!((e.read(t + RATE_TAU_S) - 50.0 / std::f64::consts::E).abs() < 0.5);
        assert!(e.read(t + 10.0 * RATE_TAU_S) < 0.01);
        // A step from 0 to 100 tok/s reads half after ln 2 * tau.
        let mut s2 = Ewma::default();
        s2.update(0.0, 0);
        let mut t2 = 0.0;
        while t2 < RATE_TAU_S * std::f64::consts::LN_2 - 1e-9 {
            t2 += 0.01;
            s2.update(t2, 1); // 100 tok/s
        }
        assert!((s2.read(t2) - 50.0).abs() < 2.0, "{}", s2.read(t2));
        // Two updates at the same instant do not divide by zero.
        let mut z = Ewma::default();
        z.update(1.0, 0);
        z.update(1.0, 4);
        assert!((z.read(1.0) - 2.0).abs() < 1e-9 && z.read(1.0).is_finite());
    }

    #[test]
    fn histogram_buckets_by_upper_bound() {
        let mut h = Histogram::default();
        for ms in [0.5, 5.0, 5.1, 20.0, 499.0, 500.0, 501.0, 1e6] {
            h.add(ms);
        }
        assert_eq!(h.counts, [2, 1, 1, 0, 0, 0, 2, 2]);
    }

    #[test]
    fn table_lifecycle_and_finished_bound() {
        let mut t = Table::default();
        let a = t.insert(Row::new("req_a".into(), "anthropic", "m".into(), Some("agent".into()), 100));
        let b = t.insert(Row::new("req_b".into(), "openai", "m".into(), None, 10));
        assert_eq!((a, b, t.in_flight()), (0, 1, 2));
        let v = t.views(0.0);
        assert_eq!(v[0].phase, Phase::Queued);
        assert_eq!(v[0].ttft_ms, None);
        // queued -> prefill -> decode -> done
        let r = t.get_mut(a).unwrap();
        r.phase = Phase::Prefill;
        r.prompt_tokens_done = 40;
        assert_eq!(t.views(0.0)[0].context_tokens, 100);
        let r = t.get_mut(a).unwrap();
        r.phase = Phase::Decode;
        r.prompt_tokens_done = 100;
        r.generated_tokens = 5;
        r.ttft_ms = Some(12.5);
        let v = &t.views(0.0)[0];
        assert_eq!((v.phase, v.context_tokens, v.ttft_ms), (Phase::Decode, 105, Some(12.5)));
        t.finish(a, 1234);
        assert!(t.get_mut(a).is_none());
        let v = t.views(0.0);
        assert_eq!(v.len(), 2);
        assert_eq!((v[1].id.as_str(), v[1].phase, v[1].finished_at), ("req_a", Phase::Done, Some(1234)));
        assert_eq!(v[0].finished_at, None);
        // A freed slab slot is reused; finishing twice is a no-op.
        t.finish(a, 99);
        assert_eq!(t.insert(Row::new("req_c".into(), "responses", "m".into(), None, 1)), a);
        // The finished list keeps the last FINISHED rows.
        for i in 0..40 {
            let s = t.insert(Row::new(&format!("req_{i}"), "openai", "m", None, 1));
            t.finish(s, i);
        }
        let v = t.views(0.0);
        let done: Vec<_> = v.iter().filter(|r| r.phase == Phase::Done).collect();
        assert_eq!(done.len(), FINISHED);
        assert_eq!(done.last().unwrap().id, "req_39");
        assert_eq!(done[0].id, format!("req_{}", 40 - FINISHED));
        assert_eq!(t.finished.capacity(), FINISHED, "no growth beyond the preallocated list");
        assert_eq!(t.in_flight(), 2);
    }

    /// The work `fn metrics` does under the scheduler's lock (`Live::snapshot`) against the
    /// previous approach (clone everything, build views and percentiles under the lock), at a
    /// full table (64 in flight + 16 finished) and full rings. Prints the figures quoted on
    /// `Live::snapshot`; asserts only a loose bound (CI noise).
    #[test]
    fn snapshot_cost() {
        let mut live = Live::default();
        for i in 0..80 {
            let mut row = Row::new(&format!("req_675abcd{i:06x}"), "anthropic", "DeepSeek V4.1 Flash", Some("agent-a"), 48_000);
            row.ttft_ms = Some(2210.5);
            let slot = live.table.insert(row);
            if i < 16 {
                live.table.finish(slot, 1);
            }
        }
        for i in 0..RING {
            live.steps.push(i as f32);
            live.forward.push(i as f32);
            live.queue_wait.push(i as f32);
            live.histogram.add(i as f64);
        }
        let now = Instant::now();
        let n = 2000;
        let t = Instant::now();
        for _ in 0..n {
            std::hint::black_box(live.snapshot(now));
        }
        let new_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        let t = Instant::now();
        for _ in 0..n {
            let copy = live.clone();
            std::hint::black_box(copy.snapshot(now).render());
        }
        let old_us = t.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!("metrics lock hold: snapshot {new_us:.2} us, clone+render {old_us:.2} us");
        assert!(new_us < 200.0, "{new_us} us");
        let r = live.snapshot(now).render();
        assert_eq!(r.requests.unwrap().len(), 80);
        assert_eq!(r.step_time.max, Some((RING - 1) as f64));
    }

    #[test]
    fn client_tag_from_metadata_or_user() {
        assert_eq!(client_tag(&json!({"metadata":{"user_id":"agent-a"}})), Some("agent-a".into()));
        assert_eq!(client_tag(&json!({"user":"u1"})), Some("u1".into()));
        assert_eq!(client_tag(&json!({"user":""})), None);
        assert_eq!(client_tag(&json!({})), None);
        assert_eq!(client_tag(&json!({"user":"x".repeat(100)})).unwrap().len(), 64);
    }
}
