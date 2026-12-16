//! HTTP polling of the engine and one combined sample per interval.
use crate::gpu::{self, Gpu};
use serde_json::Value;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, PartialEq)]
pub enum Status {
    Ok,
    /// 401/403 from `/metrics`.
    Unauthorized,
    /// Connection refused, timeout, DNS: the engine is not reachable.
    Disconnected(String),
    /// Reachable, but an unexpected status or a body that is not JSON.
    Error(String),
}

impl Status {
    pub fn label(&self) -> String {
        match self {
            Status::Ok => "CONNECTED".into(),
            Status::Unauthorized => "unauthorized: set WW_API_KEY".into(),
            Status::Disconnected(e) => format!("DISCONNECTED ({e})"),
            Status::Error(e) => format!("ERROR ({e})"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum GpuState {
    Disabled,
    Ok(Vec<Gpu>),
    Err(String),
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub at: Instant,
    pub unix_ms: u128,
    pub status: Status,
    pub metrics: Option<Value>,
    /// `GET /admin/flags` (only fetched when `/metrics` carries no `runtime_flags` block).
    pub flags: Option<Value>,
    pub model: Option<String>,
    pub gpus: GpuState,
    /// `GET /health` of this sample (`None` when the engine was not reachable at all).
    pub health: Option<Health>,
}

/// One `GET /health` probe: the HTTP status (or the transport error) and its latency; or the `health` block of
/// `/metrics` (`/metrics` v3, `via_metrics`), then `ms` is the `/metrics` request's latency.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Health {
    pub code: Option<u16>,
    pub ms: f64,
    pub error: Option<String>,
    /// From `/metrics` `health` instead of a separate `GET /health`.
    pub via_metrics: bool,
    /// A 503 `starting` answer: the engine is booting.
    pub starting: Option<Starting>,
}

/// `GET /health` 503 `{"status":"starting",...}`: the boot's `progress` (percent) and `step`, or only the `phase`
/// for an engine without boot progress.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Starting {
    pub progress: Option<u64>,
    /// `step`, else `phase`.
    pub step: String,
}

impl Starting {
    /// From a `/health` body; `None` unless its `status` is `starting`.
    pub fn from_body(v: &Value) -> Option<Starting> {
        if v.get("status")?.as_str()? != "starting" {
            return None;
        }
        let step = v
            .get("step")
            .or_else(|| v.get("phase"))
            .and_then(Value::as_str)
            .unwrap_or("loading");
        Some(Starting {
            progress: v.get("progress").and_then(Value::as_u64),
            step: step.to_string(),
        })
    }
    /// `starting 35%`, or `starting` without progress.
    pub fn short(&self) -> String {
        match self.progress {
            Some(p) => format!("starting {p}%"),
            None => "starting".into(),
        }
    }
    /// `35% hot set`, or the step alone.
    pub fn detail(&self) -> String {
        match self.progress {
            Some(p) => format!("{p}% {}", self.step),
            None => self.step.clone(),
        }
    }
}

impl Health {
    pub fn ok(&self) -> bool {
        self.code == Some(200)
    }
    pub fn label(&self) -> String {
        let via = if self.via_metrics {
            " (in /metrics)"
        } else {
            ""
        };
        match (self.code, &self.error) {
            (Some(200), _) => format!("200 OK in {:.1} ms{via}", self.ms),
            (Some(c), _) => format!("HTTP {c} in {:.1} ms{via}", self.ms),
            (None, Some(e)) => format!("unreachable ({e})"),
            (None, None) => "unreachable".into(),
        }
    }
    /// The `health` block of a `/metrics` sample (`{status, ok}`); `None` for an engine without it, which still
    /// needs the `GET /health` probe. `ok: false` with a 200 status counts as 503.
    pub fn from_metrics(m: &Value, ms: f64) -> Option<Health> {
        let h = m.get("health")?.as_object()?;
        let status = h.get("status")?.as_u64()?;
        let ok = h
            .get("ok")
            .and_then(Value::as_bool)
            .unwrap_or(status == 200);
        let code = match u16::try_from(status) {
            Ok(200) if !ok => 503,
            Ok(c) => c,
            Err(_) => return None,
        };
        Some(Health {
            code: Some(code),
            ms,
            error: None,
            via_metrics: true,
            starting: None,
        })
    }
}

pub struct Client {
    agent: ureq::Agent,
    pub base: String,
    key: Option<String>,
    pub gpus: Option<String>,
    model: Option<String>,
    /// `/admin/flags` answered 404 (WW_ADMIN_FLAGS=0): stop asking until the engine reconnects.
    flags_absent: bool,
}

enum Fetch {
    Json(Value),
    Status(u16),
    Bad(String),
    Down(String),
}

impl Client {
    pub fn new(base: String, key: Option<String>, gpus: Option<String>) -> Client {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(3)))
            .http_status_as_error(false)
            .build()
            .into();
        Client {
            agent,
            base,
            key,
            gpus,
            model: None,
            flags_absent: false,
        }
    }

    fn get(&self, path: &str) -> Fetch {
        let mut req = self.agent.get(format!("{}{path}", self.base));
        if let Some(k) = &self.key {
            req = req.header("Authorization", format!("Bearer {k}"));
        }
        let mut resp = match req.call() {
            Ok(r) => r,
            Err(e) => return Fetch::Down(short(&e.to_string())),
        };
        let code = resp.status().as_u16();
        if code != 200 {
            return Fetch::Status(code);
        }
        match resp.body_mut().read_to_string() {
            Ok(body) => match serde_json::from_str(&body) {
                Ok(v) => Fetch::Json(v),
                Err(e) => Fetch::Bad(format!("{path}: bad JSON: {e}")),
            },
            Err(e) => Fetch::Bad(format!("{path}: {}", short(&e.to_string()))),
        }
    }

    pub fn sample(&mut self) -> Sample {
        let at = Instant::now();
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let metrics_t = Instant::now();
        let fetched = self.get("/metrics");
        let metrics_ms = metrics_t.elapsed().as_secs_f64() * 1e3;
        let (status, metrics) = match fetched {
            Fetch::Json(v) if v.is_object() => (Status::Ok, Some(v)),
            Fetch::Json(_) => (Status::Error("/metrics: not a JSON object".into()), None),
            Fetch::Status(401 | 403) => (Status::Unauthorized, None),
            Fetch::Status(c) => (Status::Error(format!("/metrics: HTTP {c}")), None),
            Fetch::Bad(e) => (Status::Error(e), None),
            Fetch::Down(e) => (Status::Disconnected(e), None),
        };
        if !matches!(status, Status::Ok) {
            // Re-learn the model and the admin endpoint after a reconnect (the engine may have restarted).
            self.model = None;
            self.flags_absent = false;
        }
        if metrics.is_some()
            && self.model.is_none()
            && let Fetch::Json(v) = self.get("/v1/models")
        {
            self.model = v["data"][0]["id"].as_str().map(str::to_string);
        }
        let mut flags = None;
        let wants_flags = metrics.as_ref().is_some_and(|m| {
            m.get("runtime_flags").is_none()
                && m.get("runtime_flags_enabled") != Some(&Value::Bool(false))
        });
        if wants_flags && !self.flags_absent {
            match self.get("/admin/flags") {
                Fetch::Json(v) => flags = Some(v),
                Fetch::Status(404) => self.flags_absent = true,
                _ => {}
            }
        }
        // `/metrics` `health` (v3) answers what `GET /health` would; otherwise probe `/health` (no auth), only once
        // the engine answered at all, so a down engine costs one timeout.
        let health = match metrics
            .as_ref()
            .and_then(|m| Health::from_metrics(m, metrics_ms))
        {
            Some(h) => Some(h),
            None => (!matches!(status, Status::Disconnected(_))).then(|| self.health()),
        };
        let gpus = match &self.gpus {
            None => GpuState::Disabled,
            Some(g) => match gpu::query(g) {
                Ok(v) => GpuState::Ok(v),
                Err(e) => GpuState::Err(e),
            },
        };
        Sample {
            at,
            unix_ms,
            status,
            metrics,
            flags,
            model: self.model.clone(),
            gpus,
            health,
        }
    }

    fn health(&self) -> Health {
        let t = Instant::now();
        match self.agent.get(format!("{}/health", self.base)).call() {
            Ok(mut r) => {
                let code = r.status().as_u16();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                // A booting engine answers 503 `starting` with its progress.
                let starting = (code == 503)
                    .then(|| r.body_mut().read_to_string().ok())
                    .flatten()
                    .and_then(|b| serde_json::from_str::<Value>(&b).ok())
                    .and_then(|v| Starting::from_body(&v));
                Health {
                    code: Some(code),
                    ms,
                    error: None,
                    via_metrics: false,
                    starting,
                }
            }
            Err(e) => Health {
                code: None,
                ms: t.elapsed().as_secs_f64() * 1e3,
                error: Some(short(&e.to_string())),
                via_metrics: false,
                starting: None,
            },
        }
    }
}

fn short(s: &str) -> String {
    let s = s.lines().next().unwrap_or("").trim();
    if s.chars().count() > 80 {
        format!("{}...", s.chars().take(77).collect::<String>())
    } else {
        s.to_string()
    }
}
