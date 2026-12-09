//! Dashboard state: the last samples, the rate baseline and the time series.
use crate::client::{GpuState, Sample, Status};
use crate::metrics::{self, CounterRow, Derived};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::time::Instant;

/// Samples kept per time series.
pub const HISTORY: usize = 600;

pub struct App {
    pub base: String,
    pub key_mode: String,
    pub interval_s: f64,
    pub paused: bool,
    pub show_gpu: bool,
    pub scroll: usize,
    /// Footer message (parse errors, snapshot paths) and when it was set.
    pub message: Option<(String, Instant)>,
    pub last: Option<Sample>,
    /// The last sample that carried metrics, and the one before it (rates need two).
    pub cur_ok: Option<Sample>,
    pub prev_ok: Option<Sample>,
    pub baseline: Option<Sample>,
    pub derived: Derived,
    pub history: VecDeque<Derived>,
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
            show_gpu,
            scroll: 0,
            message: None,
            last: None,
            cur_ok: None,
            prev_ok: None,
            baseline: None,
            derived: Derived::default(),
            history: VecDeque::new(),
            connected_since: None,
        }
    }

    pub fn push(&mut self, s: Sample) {
        if s.metrics.is_some() {
            if self.connected_since.is_none() {
                self.connected_since = Some(s.at);
            }
            if self.baseline.is_none() {
                self.baseline = Some(s.clone());
            }
            self.prev_ok = self.cur_ok.take();
            self.cur_ok = Some(s.clone());
            if let (Some(p), Some(c)) = (&self.prev_ok, &self.cur_ok) {
                let dt = c.at.duration_since(p.at).as_secs_f64();
                self.derived =
                    Derived::compute(p.metrics.as_ref().unwrap(), c.metrics.as_ref().unwrap(), dt);
                self.history.push_back(self.derived.clone());
                while self.history.len() > HISTORY {
                    self.history.pop_front();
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

    /// `r`: rates and averages start again from the current sample.
    pub fn reset_baseline(&mut self) {
        self.baseline = self.cur_ok.clone();
        self.prev_ok = None;
        self.history.clear();
        self.derived = Derived::default();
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

    pub fn uptime_s(&self) -> Option<f64> {
        self.metrics()
            .and_then(|m| metrics::first(m, &metrics::UPTIME))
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
            "interval_s": self.prev_ok.as_ref().zip(self.cur_ok.as_ref()).map(|(p, c)| c.at.duration_since(p.at).as_secs_f64()),
            "derived": self.derived.to_json(),
            "gpus": gpus,
            "counters": counters,
            "runtime_flags": self.flags(),
            "metrics": self.metrics(),
        })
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
