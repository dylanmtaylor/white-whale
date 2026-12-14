//! Dashboard state: the last samples, the rate baseline, the time series, the event log and the page /
//! navigation state; `handle_key` maps a key to a state change or an [`Action`] for the main loop.
use crate::client::{GpuState, Health, Sample, Status};
use crate::metrics::{self, CounterRow, Derived};
use crate::theme::Theme;
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEventKind};
use serde_json::{Map, Value, json};
use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::time::Instant;

/// Samples kept per time series.
pub const HISTORY: usize = 600;
/// Window of the smoothed prompt-processing rate (`App::prompt_tok_s_recent`).
pub const PROMPT_RATE_WINDOW_S: f64 = 5.0;
/// Events kept for the errors page.
pub const EVENTS: usize = 500;
/// Rows one mouse-wheel notch scrolls.
pub const WHEEL_ROWS: isize = 3;

/// The dashboard pages, by number (`1`–`9`). The sidebar tree, the narrow footer tabs and the `?` overlay always use
/// this numeric order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Overview,
    Engine,
    Requests,
    Steps,
    Gpus,
    Memory,
    Counters,
    Flags,
    Errors,
}

impl Page {
    pub const ALL: [Page; 9] = [
        Page::Overview,
        Page::Engine,
        Page::Requests,
        Page::Steps,
        Page::Gpus,
        Page::Memory,
        Page::Counters,
        Page::Flags,
        Page::Errors,
    ];
    /// 1-based page number.
    pub fn number(self) -> usize {
        Page::ALL.iter().position(|p| *p == self).unwrap() + 1
    }
    pub fn from_number(n: usize) -> Option<Page> {
        n.checked_sub(1).and_then(|i| Page::ALL.get(i).copied())
    }
    /// The page after / before this one in numeric order (wrapping 9 -> 1 and 1 -> 9).
    pub fn next(self) -> Page {
        Page::ALL[self.number() % Page::ALL.len()]
    }
    pub fn prev(self) -> Page {
        Page::ALL[(self.number() + Page::ALL.len() - 2) % Page::ALL.len()]
    }
    /// Tab label.
    pub fn name(self) -> &'static str {
        match self {
            Page::Overview => "overview",
            Page::Engine => "engine",
            Page::Requests => "requests",
            Page::Steps => "steps",
            Page::Gpus => "GPUs",
            Page::Memory => "memory",
            Page::Counters => "counters",
            Page::Flags => "flags",
            Page::Errors => "errors",
        }
    }
    /// Subpages (`4a`, `4b`, ...): their `--page` names; empty for a page without subpages. In the navigation tree
    /// they are the page's children; the page itself opens its first child.
    pub fn subpages(self) -> &'static [&'static str] {
        match self {
            Page::Steps => &["speculation", "timing"],
            Page::Memory => &["tiers", "prefix & restores", "expert cache"],
            _ => &[],
        }
    }
    /// Sidebar and breadcrumb name of the page (`Steps`).
    pub fn label(self) -> &'static str {
        match self {
            Page::Overview => "Overview",
            Page::Engine => "Engine",
            Page::Requests => "Requests",
            Page::Steps => "Steps",
            Page::Gpus => "GPUs",
            Page::Memory => "Memory",
            Page::Counters => "Counters",
            Page::Flags => "Flags",
            Page::Errors => "Errors",
        }
    }
    /// Sidebar and breadcrumb names of the subpages (`Timing`), in `subpages` order.
    pub fn sub_labels(self) -> &'static [&'static str] {
        match self {
            Page::Steps => &["Speculation", "Timing"],
            Page::Memory => &["Tiers", "Prefix & restores", "Expert cache"],
            _ => &[],
        }
    }
    /// Help-overlay description.
    pub fn title(self) -> &'static str {
        match self {
            Page::Overview => "Overview (user)",
            Page::Engine => "Engine (tuner summary)",
            Page::Requests => "Requests",
            Page::Steps => "Steps & speculation",
            Page::Gpus => "GPUs",
            Page::Memory => "Memory & prefix",
            Page::Counters => "Counters",
            Page::Flags => "Runtime flags",
            Page::Errors => "Errors & events",
        }
    }
}

/// Who the dashboard is for: sets the start item only. The tree, keys and footer are the same in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Starts on page 1 (overview).
    User,
    /// Starts on page 2 (engine summary).
    Tuner,
}

/// The flat sequence of stops ←/→ walk (wrapping), as `(page, subpage)`: the sidebar tree top to bottom. A page
/// without subpages is one stop; a page with subpages is its children only (its row in the tree is a heading; the
/// page opens its first child).
pub fn nav_items() -> Vec<(Page, usize)> {
    Page::ALL
        .iter()
        .flat_map(|p| {
            let n = p.subpages().len().max(1);
            (0..n).map(move |i| (*p, i))
        })
        .collect()
}

impl Mode {
    pub fn start(self) -> Page {
        match self {
            Mode::User => Page::Overview,
            Mode::Tuner => Page::Engine,
        }
    }
}

/// Requests-page sort keys, in `s` order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SortKey {
    Newest,
    Context,
    TokS,
    Ttft,
    Phase,
    Id,
}

impl SortKey {
    pub fn next(self) -> SortKey {
        match self {
            SortKey::Newest => SortKey::Context,
            SortKey::Context => SortKey::TokS,
            SortKey::TokS => SortKey::Ttft,
            SortKey::Ttft => SortKey::Phase,
            SortKey::Phase => SortKey::Id,
            SortKey::Id => SortKey::Newest,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            SortKey::Newest => "newest first",
            SortKey::Context => "context desc",
            SortKey::TokS => "tok/s desc",
            SortKey::Ttft => "TTFT desc",
            SortKey::Phase => "phase",
            SortKey::Id => "id",
        }
    }
}

/// What a key asks the main loop to do beyond the state change `handle_key` already made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    None,
    Quit,
    /// Pause state changed (the collector follows `app.paused`).
    Pause,
    /// Multiply the interval by this factor.
    Interval(f64),
    Snapshot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Warn,
    Error,
}

/// One entry of the errors page's event log (derived by comparing consecutive samples).
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub unix_ms: u128,
    pub level: Level,
    pub text: String,
}

/// One GPU's time series point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuPoint {
    pub util_pct: Option<f64>,
    pub mem_used_mib: Option<f64>,
    pub power_w: Option<f64>,
    pub temp_c: Option<f64>,
}

/// One flags-page row.
#[derive(Clone, Debug, PartialEq)]
pub struct FlagRow {
    pub name: String,
    /// `runtime_flags.boot` when the engine publishes it, else the value ww-top saw first.
    pub base: Option<String>,
    pub live: String,
    pub switchable: bool,
}

impl FlagRow {
    pub fn changed(&self) -> bool {
        self.base.as_deref().is_some_and(|b| b != self.live)
    }
}

pub struct App {
    pub base: String,
    pub key_mode: String,
    pub interval_s: f64,
    pub paused: bool,
    /// Frame of the header whale (advanced by the live view's own tick; 0 = the static first frame).
    pub anim_tick: u64,
    /// The header whale's style (`--whale`).
    pub whale: crate::whale::Style,
    /// nvidia-smi sampling is on (off with `--no-gpu` or without nvidia-smi).
    pub show_gpu: bool,
    pub theme: Theme,
    pub page: Page,
    /// The current page's subpage (index into `Page::subpages`, 0 for pages without subpages). `(page, sub)` is
    /// the open navigation item.
    pub sub: usize,
    pub help: bool,
    /// `/` filter being typed on the counters or flags page.
    pub input: bool,
    pub counter_filter: String,
    pub counter_scroll: usize,
    pub flag_filter: String,
    pub flag_scroll: usize,
    pub req_sort: SortKey,
    pub req_sel: usize,
    /// Requests page: Enter opened the selected request's details over the whole content area (Enter / Esc close).
    pub req_open: bool,
    /// Requests table: first scrollable column shown (`h`/`l`).
    pub req_hscroll: usize,
    /// Vertical scroll of the section pages (steps, GPUs, memory, errors).
    pub page_scroll: usize,
    /// Rows the last drawn scrollable list could show, and the section pages' last maximum scroll, so
    /// keys clamp to what is on screen.
    pub viewport: Cell<usize>,
    pub page_scroll_max: Cell<usize>,
    pub req_hscroll_max: Cell<usize>,
    /// Footer message (parse errors, snapshot paths) and when it was set.
    pub message: Option<(String, Instant)>,
    pub last: Option<Sample>,
    /// The last sample that carried metrics, and the one before it (rates need two).
    pub cur_ok: Option<Sample>,
    pub prev_ok: Option<Sample>,
    pub baseline: Option<Sample>,
    pub derived: Derived,
    pub history: VecDeque<Derived>,
    pub mode: Mode,
    /// Highest decode tok/s seen since start or the last baseline reset (the throughput line's trend), over
    /// steady intervals only (same number of generating requests at both ends), so it never exceeds the best
    /// per-concurrency maximum below.
    pub decode_max: f64,
    /// The highest smoothed prompt-processing (prefill) rate seen (`prompt_tok_s_recent`; since ww-top
    /// started or `r`; `/metrics` publishes no since-boot maximum).
    pub prompt_max: f64,
    /// Per-concurrency decode maxima on the same basis as `decode_max`: the highest aggregate decode tok/s per
    /// number of generating requests (index n - 1). A sample counts for n only when both ends of its interval
    /// had n requests generating and no request started or finished inside it (`requests_started` and
    /// `requests_completed` unchanged), so a rate measured across a 3 -> 1 change, or inflated by short
    /// requests that came and went between two samples, is not taken as a C1 rate.
    pub decode_max_by_n: Vec<f64>,
    /// The last non-zero `tok_s_recent` seen per request id: a finished request without timings keeps it.
    pub last_rate: HashMap<String, f64>,
    /// Per GPU index, its time series.
    pub gpu_history: Vec<(String, VecDeque<GpuPoint>)>,
    /// Runtime-flag values first seen on this engine boot (the flags page's reference column).
    pub flags_first: Option<Map<String, Value>>,
    pub events: VecDeque<Event>,
    /// First successful sample of this connection (stands in for uptime until /metrics has one).
    pub connected_since: Option<Instant>,
}

impl App {
    pub fn new(base: String, key_mode: String, interval_s: f64, show_gpu: bool) -> App {
        App {
            base,
            key_mode,
            interval_s,
            paused: false,
            anim_tick: 0,
            whale: crate::whale::Style::Braille,
            show_gpu,
            theme: Theme { color: true },
            page: Page::Overview,
            sub: 0,
            help: false,
            input: false,
            counter_filter: String::new(),
            counter_scroll: 0,
            flag_filter: String::new(),
            flag_scroll: 0,
            req_sort: SortKey::Newest,
            req_sel: 0,
            req_open: false,
            req_hscroll: 0,
            page_scroll: 0,
            viewport: Cell::new(20),
            page_scroll_max: Cell::new(0),
            req_hscroll_max: Cell::new(0),
            message: None,
            last: None,
            cur_ok: None,
            prev_ok: None,
            baseline: None,
            derived: Derived::default(),
            history: VecDeque::new(),
            mode: Mode::User,
            decode_max: 0.0,
            prompt_max: 0.0,
            decode_max_by_n: Vec::new(),
            last_rate: HashMap::new(),
            gpu_history: Vec::new(),
            flags_first: None,
            events: VecDeque::new(),
            connected_since: None,
        }
    }

    fn event(&mut self, unix_ms: u128, level: Level, text: String) {
        self.events.push_back(Event {
            unix_ms,
            level,
            text,
        });
        while self.events.len() > EVENTS {
            self.events.pop_front();
        }
    }

    pub fn push(&mut self, s: Sample) {
        if let Some(rows) = s.metrics.as_ref().and_then(metrics::requests) {
            for r in rows {
                if let (Some(id), Some(v)) = (
                    r.get("id").and_then(Value::as_str),
                    r.get("tok_s_recent").and_then(Value::as_f64),
                ) && v > 0.0
                {
                    self.last_rate.insert(id.to_string(), v);
                }
            }
            // Keep the map to the requests still listed.
            let ids: Vec<&str> = rows
                .iter()
                .filter_map(|r| r.get("id").and_then(Value::as_str))
                .collect();
            self.last_rate.retain(|k, _| ids.contains(&k.as_str()));
        }
        let was = self.last.as_ref().map(|l| l.status.clone());
        if was.as_ref() != Some(&s.status) {
            match &s.status {
                Status::Ok => {
                    if was.is_some() {
                        self.event(s.unix_ms, Level::Info, "connected".into());
                    }
                }
                st => self.event(s.unix_ms, Level::Error, st.label()),
            }
        }
        let was_health = self
            .last
            .as_ref()
            .and_then(|l| l.health.as_ref())
            .map(Health::ok);
        if let Some(h) = &s.health
            && was_health != Some(h.ok())
            && (was_health.is_some() || !h.ok())
        {
            let level = if h.ok() { Level::Info } else { Level::Error };
            self.event(s.unix_ms, level, format!("/health {}", h.label()));
        }
        if let GpuState::Ok(gpus) = &s.gpus {
            for g in gpus {
                let p = GpuPoint {
                    util_pct: g.util_pct,
                    mem_used_mib: g.mem_used_mib,
                    power_w: g.power_w,
                    temp_c: g.temp_c,
                };
                match self.gpu_history.iter_mut().find(|(i, _)| *i == g.index) {
                    Some((_, h)) => {
                        h.push_back(p);
                        while h.len() > HISTORY {
                            h.pop_front();
                        }
                    }
                    None => self
                        .gpu_history
                        .push((g.index.clone(), VecDeque::from([p]))),
                }
            }
        }
        if let Some(m) = s.metrics.clone() {
            if self.connected_since.is_none() {
                self.connected_since = Some(s.at);
            }
            if self.baseline.is_none() {
                self.baseline = Some(s.clone());
            }
            if let Some(prev) = self.cur_ok.as_ref().and_then(|p| p.metrics.clone()) {
                self.compare(&prev, &m, s.unix_ms);
            }
            self.prev_ok = self.cur_ok.take();
            self.cur_ok = Some(s.clone());
            if self.flags_first.is_none()
                && let Some(map) = self
                    .flags()
                    .and_then(|f| f.get("flags"))
                    .and_then(Value::as_object)
            {
                self.flags_first = Some(map.clone());
            }
            if let (Some(p), Some(c)) = (&self.prev_ok, &self.cur_ok) {
                let dt = c.at.duration_since(p.at).as_secs_f64();
                self.derived =
                    Derived::compute(p.metrics.as_ref().unwrap(), c.metrics.as_ref().unwrap(), dt);
                if let Some(v) = self.derived.decode_tok_s {
                    // Only steady intervals count, for the session max and the per-concurrency maxima alike: an
                    // interval across a change in the number of generating requests (a request finishing or
                    // starting inside the sample) can carry more tokens than any steady interval, and a session
                    // max above every Cn max reads as a contradiction (seen 2026-12-13: 740 session max over a
                    // 699 six-request max during a burst).
                    let gen_n = |s: &Sample| s.metrics.as_ref().map_or(0, metrics::generating);
                    // A steady interval also has no request starting or finishing inside it: the same count
                    // at both ends is not enough, because short requests that begin and end between two
                    // samples add their tokens to the interval (seen 2026-12-13: a "1 request max" of 998
                    // tok/s from a burst of smoke requests beside one generating request).
                    let total = |s: &Sample, k: &str| {
                        s.metrics.as_ref().and_then(|m| m.get(k)).and_then(Value::as_f64)
                    };
                    let quiet = ["requests_started", "requests_completed"]
                        .iter()
                        .all(|k| total(c, k) == total(p, k));
                    let n = gen_n(c);
                    if n > 0 && n == gen_n(p) && quiet && v > 0.0 {
                        self.decode_max = self.decode_max.max(v);
                        if self.decode_max_by_n.len() < n {
                            self.decode_max_by_n.resize(n, 0.0);
                        }
                        let m = &mut self.decode_max_by_n[n - 1];
                        *m = m.max(v);
                    }
                }
                self.history.push_back(self.derived.clone());
                while self.history.len() > HISTORY {
                    self.history.pop_front();
                }
                // The prompt session max is the best per-request rate (new prompt tokens over the first-token
                // time of a request that computed at least 1k new tokens), the same basis as the panel's "last
                // big prompt", so the two never contradict. It used to be the peak of the 5-second smoothed
                // rate, which cannot see a short read: seen 2026-12-14, a last big prompt of 3,418 tok/s (1.3k
                // new tokens in 0.39 s) over a session max of 2,406.
                if let Some(rows) = c.metrics.as_ref().and_then(metrics::requests) {
                    for (_, _, rate) in rows.iter().filter_map(metrics::big_prompt) {
                        self.prompt_max = self.prompt_max.max(rate);
                    }
                }
            }
        } else {
            self.connected_since = None;
            if let Status::Error(e) = &s.status {
                self.message = Some((e.clone(), s.at));
            }
        }
        self.last = Some(s);
    }

    /// Events from two consecutive `/metrics` samples: restarts, flag changes, error counters.
    fn compare(&mut self, prev: &Value, cur: &Value, at: u128) {
        let up = |v: &Value| metrics::first(v, &metrics::UPTIME);
        if let (Some(a), Some(b)) = (up(prev), up(cur))
            && b + 1.0 < a
        {
            self.event(
                at,
                Level::Warn,
                format!("engine restarted (uptime {a:.0} s -> {b:.0} s)"),
            );
            self.flags_first = None;
        }
        let generation = |v: &Value| {
            v.get("runtime_flags")
                .and_then(|f| f.get("generation"))
                .and_then(Value::as_u64)
                .or_else(|| v.get("runtime_flags_generation").and_then(Value::as_u64))
        };
        if let (Some(a), Some(b)) = (generation(prev), generation(cur))
            && a != b
        {
            let flags = |v: &Value| {
                v.get("runtime_flags")
                    .and_then(|f| f.get("flags"))
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default()
            };
            let (fa, fb) = (flags(prev), flags(cur));
            let changed: Vec<String> = fb
                .iter()
                .filter(|(k, v)| fa.get(*k) != Some(v))
                .map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or("")))
                .collect();
            let what = if changed.is_empty() {
                String::new()
            } else {
                format!(": {}", changed.join(" "))
            };
            self.event(
                at,
                Level::Info,
                format!("runtime flags generation {a} -> {b}{what}"),
            );
        }
        let before: std::collections::HashMap<String, f64> =
            metrics::flatten(prev).into_iter().collect();
        for (path, v) in metrics::flatten(cur) {
            let Some(level) = event_level(&path) else {
                continue;
            };
            if let Some(p) = before.get(&path)
                && v > *p
            {
                self.event(
                    at,
                    level,
                    format!("{path} +{} (total {})", fmt_count(v - p), fmt_count(v)),
                );
            }
        }
    }

    /// `r`: rates and averages start again from the current sample.
    pub fn reset_baseline(&mut self) {
        self.baseline = self.cur_ok.clone();
        self.prev_ok = None;
        self.history.clear();
        self.decode_max = 0.0;
        self.prompt_max = 0.0;
        self.decode_max_by_n.clear();
        self.derived = Derived::default();
    }

    /// The prompt-processing rate averaged over the last `PROMPT_RATE_WINDOW_S` seconds of samples (zeros
    /// included): prompt tokens land one prefill chunk at a time, so the raw per-sample rate flips between
    /// 0 and tens of thousands; `None` before the first sample.
    pub fn prompt_tok_s_recent(&self) -> Option<f64> {
        let n = (PROMPT_RATE_WINDOW_S / self.interval_s.max(0.1)).round().max(1.0) as usize;
        let v: Vec<f64> = self
            .history
            .iter()
            .rev()
            .take(n)
            .filter_map(|d| d.prompt_tok_s)
            .collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    }

    /// The session decode max with exactly `n` requests generating (aggregate tok/s), if one was sampled.
    pub fn decode_max_at(&self, n: usize) -> Option<f64> {
        n.checked_sub(1)
            .and_then(|i| self.decode_max_by_n.get(i))
            .copied()
            .filter(|v| *v > 0.0)
    }

    /// The highest session decode rate with more than one request generating, and that request count (the
    /// smaller count on a tie).
    pub fn decode_max_multi(&self) -> Option<(usize, f64)> {
        (2..=self.decode_max_by_n.len())
            .filter_map(|n| Some((n, self.decode_max_at(n)?)))
            .fold(None, |best: Option<(usize, f64)>, (n, v)| match best {
                Some((_, b)) if b >= v => best,
                _ => Some((n, v)),
            })
    }

    pub fn status(&self) -> Status {
        self.last
            .as_ref()
            .map(|s| s.status.clone())
            .unwrap_or(Status::Disconnected("no sample yet".into()))
    }

    pub fn metrics(&self) -> Option<&Value> {
        self.cur_ok.as_ref().and_then(|s| s.metrics.as_ref())
    }

    pub fn prev_metrics(&self) -> Option<&Value> {
        self.prev_ok.as_ref().and_then(|s| s.metrics.as_ref())
    }

    /// Seconds between the last two good samples.
    pub fn dt(&self) -> Option<f64> {
        self.prev_ok
            .as_ref()
            .zip(self.cur_ok.as_ref())
            .map(|(p, c)| c.at.duration_since(p.at).as_secs_f64())
            .filter(|d| *d > 0.0)
    }

    /// The runtime-flag snapshot: `/metrics` `runtime_flags`, else `GET /admin/flags`.
    pub fn flags(&self) -> Option<&Value> {
        let s = self.cur_ok.as_ref()?;
        s.metrics
            .as_ref()
            .and_then(|m| m.get("runtime_flags"))
            .or(s.flags.as_ref())
    }

    pub fn gpus(&self) -> &GpuState {
        static NONE: GpuState = GpuState::Disabled;
        self.last.as_ref().map(|s| &s.gpus).unwrap_or(&NONE)
    }

    pub fn health(&self) -> Option<&Health> {
        self.last.as_ref().and_then(|s| s.health.as_ref())
    }

    pub fn counter_rows(&self) -> Vec<CounterRow> {
        let Some(cur) = &self.cur_ok else {
            return Vec::new();
        };
        let m = cur.metrics.as_ref().unwrap();
        fn with_dt<'a>(s: &'a Sample, cur: &Sample) -> (&'a Value, f64) {
            (
                s.metrics.as_ref().unwrap(),
                cur.at.duration_since(s.at).as_secs_f64(),
            )
        }
        let base = self
            .baseline
            .as_ref()
            .filter(|b| b.at < cur.at)
            .map(|b| with_dt(b, cur));
        metrics::counter_rows(self.prev_ok.as_ref().map(|p| with_dt(p, cur)), base, m)
    }

    /// Counter rows matching the counters-page filter (case-insensitive substring).
    pub fn counter_rows_filtered(&self) -> Vec<CounterRow> {
        let f = self.counter_filter.to_lowercase();
        self.counter_rows()
            .into_iter()
            .filter(|r| f.is_empty() || r.path.to_lowercase().contains(&f))
            .collect()
    }

    /// Flag rows matching the flags-page filter (name or value).
    pub fn flag_rows(&self) -> Vec<FlagRow> {
        self.flag_rows_matching(&self.flag_filter)
    }

    /// The engine publishes its boot flag values (`runtime_flags.boot`, `/metrics` v3, also `GET /admin/flags`), so
    /// "switched since boot" is exact; otherwise the reference is the value ww-top saw first on this engine boot.
    pub fn flags_boot_known(&self) -> bool {
        self.flags()
            .and_then(|f| f.get("boot"))
            .is_some_and(Value::is_object)
    }

    /// `(switched, all)`: flags whose live value differs from the boot / first-seen value, of all flags
    /// (whatever the filter).
    pub fn flag_counts(&self) -> (usize, usize) {
        let all = self.flag_rows_matching("");
        (all.iter().filter(|r| r.changed()).count(), all.len())
    }

    fn flag_rows_matching(&self, filter: &str) -> Vec<FlagRow> {
        let Some(flags) = self.flags() else {
            return Vec::new();
        };
        let text = |v: &Value| {
            v.as_str()
                .map(str::to_string)
                .unwrap_or_else(|| v.to_string())
        };
        let switchable: Vec<&str> = flags
            .get("switchable")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let boot = flags.get("boot").and_then(Value::as_object);
        let f = filter.to_lowercase();
        flags
            .get("flags")
            .and_then(Value::as_object)
            .map(|m| {
                m.iter()
                    .map(|(k, v)| FlagRow {
                        name: k.clone(),
                        base: boot
                            .or(self.flags_first.as_ref())
                            .and_then(|b| b.get(k))
                            .map(text),
                        live: text(v),
                        switchable: switchable.contains(&k.as_str()),
                    })
                    .filter(|r| {
                        f.is_empty()
                            || r.name.to_lowercase().contains(&f)
                            || r.live.to_lowercase().contains(&f)
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// A request's speed for the tables: generating → the engine's recent rate (`tok_s_recent`); done → its
    /// average generation speed ([`request_avg_tok_s`]), else the last recent rate seen (`tok_s_recent` reads 0
    /// once a request finishes); other phases → the running average, if any.
    pub fn request_speed(&self, r: &Value, now_s: Option<f64>) -> Option<f64> {
        let n = |k: &str| r.get(k).and_then(Value::as_f64);
        match r.get("phase").and_then(Value::as_str) {
            Some("decode") => n("tok_s_recent"),
            // Reading its prompt: the prompt read rate (a prompt quantity, drawn in the prompt colour).
            Some("prefill") => prefill_rate(r, now_s),
            Some("done" | "cancelled") => request_avg_tok_s(r, None).or_else(|| {
                r.get("id")
                    .and_then(Value::as_str)
                    .and_then(|id| self.last_rate.get(id).copied())
                    .or(n("tok_s_recent").filter(|v| *v > 0.0))
            }),
            _ => request_avg_tok_s(r, now_s),
        }
    }

    /// `requests[]` rows in the requests-page sort order, live rows before done rows.
    pub fn request_rows(&self) -> Vec<Value> {
        let mut rows = self
            .metrics()
            .and_then(metrics::requests)
            .cloned()
            .unwrap_or_default();
        let n = |r: &Value, k: &str| r.get(k).and_then(Value::as_f64).unwrap_or(-1.0);
        let s = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let desc = |a: f64, b: f64| b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal);
        match self.req_sort {
            SortKey::Newest => rows.sort_by(|a, b| desc(n(a, "started_at"), n(b, "started_at"))),
            SortKey::Context => {
                rows.sort_by(|a, b| desc(n(a, "context_tokens"), n(b, "context_tokens")))
            }
            SortKey::TokS => rows.sort_by(|a, b| desc(n(a, "tok_s_recent"), n(b, "tok_s_recent"))),
            SortKey::Ttft => rows.sort_by(|a, b| desc(n(a, "ttft_ms"), n(b, "ttft_ms"))),
            SortKey::Phase => rows.sort_by_key(|r| phase_rank(&s(r, "phase"))),
            SortKey::Id => rows.sort_by_key(|r| s(r, "id")),
        }
        // Live rows (generating, prefilling, queued, ...) stay on top in every sort; done rows follow.
        rows.sort_by_key(|r| metrics::finished_phase(&s(r, "phase")));
        rows
    }

    /// The overview's top requests: in-flight rows first (prefill, decode, ... order), then the newest done.
    pub fn top_requests(&self, n: usize) -> Vec<Value> {
        let mut rows = self
            .metrics()
            .and_then(metrics::requests)
            .cloned()
            .unwrap_or_default();
        let started = |r: &Value| r.get("started_at").and_then(Value::as_f64).unwrap_or(0.0);
        rows.sort_by(|a, b| {
            let pa = a.get("phase").and_then(Value::as_str).is_some_and(metrics::finished_phase);
            let pb = b.get("phase").and_then(Value::as_str).is_some_and(metrics::finished_phase);
            pa.cmp(&pb).then(
                started(b)
                    .partial_cmp(&started(a))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
        });
        rows.truncate(n);
        rows
    }

    pub fn uptime_s(&self) -> Option<f64> {
        self.metrics()
            .and_then(|m| metrics::first(m, &metrics::UPTIME))
    }

    /// The newest error-level event.
    pub fn last_error(&self) -> Option<&Event> {
        self.events.iter().rev().find(|e| e.level == Level::Error)
    }

    /// Apply one key. Navigation and per-page state change here; the rest is returned as an [`Action`].
    pub fn handle_key(&mut self, k: KeyEvent) -> Action {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        if ctrl && k.code == KeyCode::Char('c') {
            return Action::Quit;
        }
        if self.input {
            let filter = match self.page {
                Page::Flags => &mut self.flag_filter,
                _ => &mut self.counter_filter,
            };
            match k.code {
                KeyCode::Enter => self.input = false,
                KeyCode::Esc => {
                    filter.clear();
                    self.input = false;
                }
                KeyCode::Backspace => {
                    filter.pop();
                }
                KeyCode::Char(c) => filter.push(c),
                _ => {}
            }
            self.counter_scroll = 0;
            self.flag_scroll = 0;
            return Action::None;
        }
        if self.help {
            match k.code {
                KeyCode::Char('q') => return Action::Quit,
                KeyCode::Esc | KeyCode::Char('?') | KeyCode::Enter => self.help = false,
                _ => {}
            }
            return Action::None;
        }
        let page_rows = self.viewport.get().max(1) as isize;
        let shift = k.modifiers.contains(KeyModifiers::SHIFT);
        let sideways = self.page == Page::Requests
            && k.modifiers
                .intersects(KeyModifiers::SHIFT | KeyModifiers::CONTROL);
        // One modeless key map (docs/dashboard.md, "Keys"). Design rule: everything works with the four arrows,
        // Enter, Tab, Esc and plain letters / digits (an iPad keyboard has no PgUp/PgDn/Home/End). ←/→ walk the
        // flat sequence of stops (pages and their sections), ↑/↓ scroll the content; PgUp/PgDn/Home/End are
        // optional extras that only duplicate `[`/`]` and `g`/`G`.
        match k.code {
            KeyCode::Char('q') => return Action::Quit,
            KeyCode::Esc => match self.page {
                Page::Counters => self.counter_filter.clear(),
                Page::Flags => self.flag_filter.clear(),
                Page::Requests => self.req_open = false,
                _ => {}
            },
            KeyCode::Char('?') => self.help = true,
            KeyCode::Char(c @ '1'..='9') => {
                let p = Page::from_number(c as usize - '0' as usize).unwrap();
                self.open(p, 0);
            }
            // Shift/Ctrl + ←/→ scroll the requests table sideways (before the plain arrows below; h/l also do).
            KeyCode::Right if sideways => {
                self.req_hscroll = (self.req_hscroll + 1).min(self.req_hscroll_max.get())
            }
            KeyCode::Left if sideways => self.req_hscroll = self.req_hscroll.saturating_sub(1),
            KeyCode::Right | KeyCode::Tab => self.step_nav(1),
            KeyCode::Left | KeyCode::BackTab => self.step_nav(-1),
            // Shift + ↑/↓ (when the terminal reports it) scroll a screenful, like `[` / `]`.
            KeyCode::Down if shift => self.scroll(page_rows),
            KeyCode::Up if shift => self.scroll(-page_rows),
            KeyCode::Down | KeyCode::Char('j') => self.scroll(1),
            KeyCode::Up | KeyCode::Char('k') => self.scroll(-1),
            KeyCode::Char(']') | KeyCode::PageDown => self.scroll(page_rows),
            KeyCode::Char('[') | KeyCode::PageUp => self.scroll(-page_rows),
            KeyCode::Char('g') | KeyCode::Home => self.scroll(isize::MIN),
            KeyCode::Char('G') | KeyCode::End => self.scroll(isize::MAX),
            KeyCode::Enter if self.page == Page::Requests => self.req_open = !self.req_open,
            KeyCode::Char('p') | KeyCode::Char(' ') => {
                self.paused = !self.paused;
                if !self.paused {
                    // The gap would read as one long, slow interval: restart the rates.
                    self.reset_baseline();
                }
                return Action::Pause;
            }
            KeyCode::Char('+') | KeyCode::Char('=') => return Action::Interval(2.0),
            KeyCode::Char('-') | KeyCode::Char('_') => return Action::Interval(0.5),
            KeyCode::Char('r') => {
                self.reset_baseline();
                self.message = Some(("rate baselines reset".into(), Instant::now()));
            }
            KeyCode::Char('s') | KeyCode::Char('S') => return Action::Snapshot,
            KeyCode::Char('o') if self.page == Page::Requests => {
                self.req_sort = self.req_sort.next();
                self.req_sel = 0;
            }
            KeyCode::Char('/') if matches!(self.page, Page::Counters | Page::Flags) => {
                self.input = true
            }
            KeyCode::Char('l') if self.page == Page::Requests => {
                self.req_hscroll = (self.req_hscroll + 1).min(self.req_hscroll_max.get())
            }
            KeyCode::Char('h') if self.page == Page::Requests => {
                self.req_hscroll = self.req_hscroll.saturating_sub(1)
            }
            _ => {}
        }
        Action::None
    }

    /// Mouse events: the wheel scrolls the content (`WHEEL_ROWS` a notch), like ↑/↓.
    pub fn handle_mouse(&mut self, kind: MouseEventKind) {
        if self.help || self.input {
            return;
        }
        match kind {
            MouseEventKind::ScrollDown => self.scroll(WHEEL_ROWS),
            MouseEventKind::ScrollUp => self.scroll(-WHEEL_ROWS),
            _ => {}
        }
    }

    /// Show page `p` at subpage `sub` (clamped); a different item starts at the top.
    pub fn open(&mut self, p: Page, sub: usize) {
        let sub = sub.min(p.subpages().len().saturating_sub(1));
        if (p, sub) != (self.page, self.sub) {
            self.page_scroll = 0;
        }
        if p != self.page {
            self.req_open = false;
        }
        self.page = p;
        self.sub = sub;
    }

    /// The open item's position in [`nav_items`].
    pub fn nav_index(&self) -> usize {
        nav_items()
            .iter()
            .position(|i| *i == (self.page, self.sub))
            .unwrap_or(0)
    }

    /// Open the next (`d` = 1, →) or previous (-1, ←) stop of the flat sequence, wrapping.
    fn step_nav(&mut self, d: isize) {
        let items = nav_items();
        let i = (self.nav_index() as isize + d).rem_euclid(items.len() as isize) as usize;
        let (p, s) = items[i];
        self.open(p, s);
    }

    /// The open subpage's name (`timing`), or `None` on a page without subpages.
    pub fn sub_label(&self) -> Option<String> {
        self.page.subpages().get(self.sub).map(|s| s.to_string())
    }

    /// The open item as a breadcrumb: `Steps ▸ Timing`, or `Requests`.
    pub fn breadcrumb(&self) -> String {
        match self.page.sub_labels().get(self.sub) {
            Some(s) => format!("{} ▸ {s}", self.page.label()),
            None => self.page.label().to_string(),
        }
    }

    /// Move the current page's scroll position or selection by `d` (clamped to its list).
    fn scroll(&mut self, d: isize) {
        let view = self.viewport.get().max(1);
        let max = match self.page {
            Page::Requests => self
                .metrics()
                .and_then(metrics::requests)
                .map_or(0, |r| r.len().saturating_sub(1)),
            Page::Counters => self.counter_rows_filtered().len().saturating_sub(view),
            Page::Flags => self.flag_rows().len().saturating_sub(view),
            _ => self.page_scroll_max.get(),
        };
        let pos = match self.page {
            Page::Requests => &mut self.req_sel,
            Page::Counters => &mut self.counter_scroll,
            Page::Flags => &mut self.flag_scroll,
            _ => &mut self.page_scroll,
        };
        *pos = (*pos as isize).saturating_add(d).clamp(0, max as isize) as usize;
    }

    /// The `--json` / `s` snapshot document.
    pub fn snapshot(&self) -> Value {
        let gpus = match self.gpus() {
            GpuState::Disabled => Value::Null,
            GpuState::Ok(g) => Value::Array(g.iter().map(|g| g.to_json()).collect()),
            GpuState::Err(e) => json!({"error": e}),
        };
        let counters: Vec<Value> = self
            .counter_rows()
            .into_iter()
            .map(|r| json!({"path": r.path, "value": r.value, "per_s": r.per_s, "avg_per_s": r.avg_per_s}))
            .collect();
        let s = self.last.as_ref();
        json!({
            "base": self.base,
            "key_mode": self.key_mode,
            "unix_ms": s.map(|s| s.unix_ms as u64),
            "status": self.status().label(),
            "engine": self.metrics().and_then(|m| metrics::text(m, "engine")),
            "model": self.cur_ok.as_ref().and_then(|s| s.model.clone()),
            "interval_s": self.dt(),
            "derived": self.derived.to_json(),
            "gpus": gpus,
            "counters": counters,
            "runtime_flags": self.flags(),
            "metrics": self.metrics(),
        })
    }
}

/// Order of phases on the requests page (`s` = phase): in flight first.
pub fn phase_rank(p: &str) -> u8 {
    match p {
        "prefill" => 0,
        "decode" => 1,
        "draining" => 2,
        "queued" => 3,
        "swapped" => 4,
        "done" | "cancelled" => 6,
        _ => 5,
    }
}

/// Counters whose increase is an event: failures and errors (error level), timeouts, violations, OOM
/// retries and Xid counts (warning), captures (info).
pub fn event_level(path: &str) -> Option<Level> {
    let p = path.to_ascii_lowercase();
    if p.starts_with("peak_") || p.contains(".peak_") {
        return None;
    }
    if p.contains("xid") || p.contains("error") || p.contains("fail") {
        // `*_fallback*` are normal path choices, not failures.
        if p.contains("fallback") {
            return None;
        }
        return Some(Level::Error);
    }
    if p.contains("timeout") || p.contains("violation") || p.contains("oom") {
        return Some(Level::Warn);
    }
    if p.contains("capture") {
        return Some(Level::Info);
    }
    None
}

fn fmt_count(v: f64) -> String {
    if v.fract() == 0.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.2}")
    }
}

/// CSV header and rows for `--log`.
pub fn csv_header(app: &App) -> String {
    let mut cols = vec!["unix_ms".to_string(), "status".to_string()];
    cols.extend(app.derived.fields().iter().map(|(k, _)| k.to_string()));
    if let GpuState::Ok(g) = app.gpus() {
        for g in g {
            for f in ["util_pct", "mem_used_mib", "power_w", "sm_mhz", "temp_c"] {
                cols.push(format!("gpu{}_{f}", g.index));
            }
        }
    }
    cols.join(",")
}

pub fn csv_row(app: &App) -> String {
    let f = |v: Option<f64>| v.map(|x| format!("{x:.3}")).unwrap_or_default();
    let status = match app.status() {
        Status::Ok => "ok",
        Status::Unauthorized => "unauthorized",
        Status::Disconnected(_) => "disconnected",
        Status::Error(_) => "error",
    };
    let mut cols = vec![
        app.last
            .as_ref()
            .map(|s| s.unix_ms.to_string())
            .unwrap_or_default(),
        status.to_string(),
    ];
    cols.extend(app.derived.fields().iter().map(|(_, v)| f(*v)));
    if let GpuState::Ok(g) = app.gpus() {
        for g in g {
            cols.extend([g.util_pct, g.mem_used_mib, g.power_w, g.sm_mhz, g.temp_c].map(f));
        }
    }
    cols.join(",")
}

/// A request's average generation speed in tokens per second: `generated_tokens / (decode_ms / 1000)` when the
/// engine reports `decode_ms` (`/metrics` v3: resident time from the first token, swapped spans excluded);
/// otherwise `generated_tokens / (end - started_at - ttft_ms)` with `end` = `finished_at` (both unix ms), or
/// `now_s` (unix seconds) for a request still running. `None` without the fields, before the first token or for
/// a zero decode time.
pub fn request_avg_tok_s(r: &Value, now_s: Option<f64>) -> Option<f64> {
    let n = |k: &str| r.get(k).and_then(Value::as_f64);
    // Fewer than two generated tokens, or less than 50 ms of decode, give no rate: a one-token request (a
    // prime, a probe) has no decode time between its first token and its last, and the division exploded to
    // tens of thousands of tok/s.
    let g = n("generated_tokens").filter(|g| *g >= AVG_MIN_TOKENS)?;
    if let Some(ms) = n("decode_ms") {
        if ms >= AVG_MIN_SECONDS * 1000.0 {
            return Some(g / (ms / 1000.0));
        }
    }
    let start = n("started_at")? / 1000.0;
    let end = n("finished_at").map(|e| e / 1000.0).or(now_s)?;
    let decode_s = end - start - n("ttft_ms")? / 1000.0;
    (decode_s >= AVG_MIN_SECONDS).then(|| g / decode_s)
}

/// Below this many generated tokens, or this much decode time, a request has no average speed.
pub const AVG_MIN_TOKENS: f64 = 2.0;
pub const AVG_MIN_SECONDS: f64 = 0.05;

/// The rate a request's prompt is being read at: new prompt tokens done (restored prefix excluded) over the time
/// since it started, minus its preparation; `None` until something has been computed.
pub fn prefill_rate(r: &Value, now_s: Option<f64>) -> Option<f64> {
    let n = |k: &str| r.get(k).and_then(Value::as_f64);
    let done = n("prompt_tokens_done")? - n("restored_prefix_tokens").unwrap_or(0.0);
    let secs = now_s? - n("started_at")? / 1000.0 - n("prepare_ms").unwrap_or(0.0) / 1000.0;
    (done > 0.0 && secs > 0.0).then(|| done / secs)
}
