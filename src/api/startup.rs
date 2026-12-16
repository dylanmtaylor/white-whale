//! The listener is bound before the model loads (ops review M7,
//! docs/notes/code-review-ops-2026-12-13.md): a taken port fails the boot in milliseconds instead of
//! after a full load (which `restart: always` would turn into a loop of loads).
//!
//! Until `serve` installs the real router (`Startup::ready`), `GET /health` answers 503
//! `{"status":"starting","phase":"loading"|"warming","progress":0-100,"step":"..."}` (the boot
//! progress of `crate::boot_progress`) and every other route 503 in its wire's error shape, both with
//! `retry-after: 5`. No signal handler is installed before `serve`, so SIGTERM during
//! the load stops the process as before.

use super::{Wire, ENGINE_NAME};
use anyhow::{Context, Result};
use axum::{
    extract::{Request, State},
    http::{HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use serde_json::json;
use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, PoisonError, RwLock,
};
use tokio::sync::Notify;

/// What the engine is doing before it serves (`/health` `phase`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartPhase {
    /// Opening the checkpoint (weights, experts, tables).
    Loading,
    /// `warm_up`: kernels, graphs, first synthetic prompt.
    Warming,
}
impl StartPhase {
    fn name(self) -> &'static str {
        match self {
            Self::Loading => "loading",
            Self::Warming => "warming",
        }
    }
}

/// The router the listener serves: the starting answers, then the engine's router.
pub(super) struct Gate {
    phase: AtomicU8,
    app: RwLock<Option<Router>>,
}
impl Gate {
    fn phase(&self) -> StartPhase {
        if self.phase.load(Ordering::Relaxed) == 0 { StartPhase::Loading } else { StartPhase::Warming }
    }
    /// The engine's router from now on.
    pub(super) fn ready(&self, app: Router) {
        *self.app.write().unwrap_or_else(PoisonError::into_inner) = Some(app);
    }
    /// Drop the engine's router (and with it the job queue's sender) once the listener stopped.
    pub(super) fn release(&self) {
        self.app.write().unwrap_or_else(PoisonError::into_inner).take();
    }
}

async fn gated(State(gate): State<Arc<Gate>>, req: Request) -> Response {
    let app = gate.app.read().unwrap_or_else(PoisonError::into_inner).clone();
    match app {
        Some(app) => match tower::ServiceExt::oneshot(app, req).await {
            Ok(response) => response,
            Err(never) => match never {},
        },
        None => starting(gate.phase(), crate::boot_progress::snapshot(), req.uri().path()),
    }
}

/// The answer to every request before the engine serves. `progress`: the boot progress (percent,
/// step name); a listener whose boot never armed it (tests) reports 0 in the first step.
fn starting(phase: StartPhase, progress: Option<(u32, &'static str)>, path: &str) -> Response {
    let phase = phase.name();
    let (percent, step) = progress.unwrap_or((0, crate::boot_progress::Step::Weights.name()));
    let mut response = if path == "/health" {
        let body = json!({"status":"starting","phase":phase,"progress":percent,"step":step});
        (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
    } else {
        Wire::of_path(path).error(
            StatusCode::SERVICE_UNAVAILABLE,
            &format!("{ENGINE_NAME} is starting ({phase}); retry when GET /health answers 200"),
        )
    };
    response.headers_mut().insert("retry-after", HeaderValue::from_static("5"));
    response
}

/// The bound listener and its server task, from before the model load until `serve` takes over.
pub struct Startup {
    pub(super) runtime: tokio::runtime::Runtime,
    pub(super) gate: Arc<Gate>,
    pub(super) server: tokio::task::JoinHandle<std::io::Result<()>>,
    /// Starts the listener's graceful shutdown (`notify_one` keeps the permit).
    pub(super) stop: Arc<Notify>,
    /// After `stop`: closes every connection still open (the drain deadline, review pass 2 N1).
    pub(super) force: Arc<Notify>,
    /// The address as given (`--host`:`--port`) and as bound.
    pub(super) addr: String,
    pub(super) local: std::net::SocketAddr,
}
impl Startup {
    /// Bind `addr` and serve the starting answers. Fails at once when the port is taken.
    pub fn bind(addr: &str) -> Result<Self> {
        // The connection limits (review M4) apply from the bind on, to the starting answers too; a
        // bad value fails the boot before the model load.
        let limits = super::http_server::HttpLimits::configured()?;
        let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
        let listener = runtime.block_on(tokio::net::TcpListener::bind(addr)).with_context(|| {
            format!(
                "cannot bind {addr} before loading the model: is another server (a benchmark container, \
                 vLLM, a second engine) using the port? Stop it, or choose another port (WW_PORT / --port)"
            )
        })?;
        let local = listener.local_addr()?;
        let gate = Arc::new(Gate { phase: AtomicU8::new(0), app: RwLock::new(None) });
        let (stop, force) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let app = Router::new().fallback(gated).with_state(gate.clone());
        let (stopped, forced) = (stop.clone(), force.clone());
        let server = runtime.spawn(async move {
            let (shutdown, close) = (async move { stopped.notified().await }, async move { forced.notified().await });
            super::http_server::serve(listener, app, limits, shutdown, close).await
        });
        eprintln!("{}", limits.describe());
        eprintln!("listening on {local} (starting: GET /health answers 503 until the engine serves)");
        Ok(Self { runtime, gate, server, stop, force, addr: addr.into(), local })
    }
    /// The `/health` phase from now on.
    pub fn set_phase(&self, phase: StartPhase) {
        self.gate.phase.store(u8::from(phase == StartPhase::Warming), Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn get(addr: std::net::SocketAddr, path: &str) -> String {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(10))).unwrap();
        write!(s, "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n").unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    /// A taken port fails `bind` at once (before any model load in `main`).
    #[test]
    fn a_taken_port_fails_the_bind_before_loading() {
        let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = held.local_addr().unwrap().to_string();
        let t = std::time::Instant::now();
        let err = Startup::bind(&addr).err().expect("the port is taken");
        assert!(format!("{err:#}").contains("cannot bind"), "{err:#}");
        assert!(t.elapsed() < std::time::Duration::from_secs(5));
    }

    /// Before `ready`: `/health` 503 `starting` with the phase, other routes 503 in their wire's
    /// shape; after `ready` the engine's router answers; `release` + stop ends the listener.
    #[test]
    fn starting_answers_503_until_ready() {
        let startup = Startup::bind("127.0.0.1:0").unwrap();
        let addr = startup.local;
        let health = get(addr, "/health");
        assert!(health.starts_with("HTTP/1.1 503"), "{health}");
        assert!(health.contains(r#"{"status":"starting","phase":"loading","progress":"#), "{health}");
        assert!(health.contains(r#","step":""#), "{health}");
        assert!(health.to_ascii_lowercase().contains("retry-after: 5"), "{health}");
        startup.set_phase(StartPhase::Warming);
        assert!(get(addr, "/health").contains(r#""phase":"warming""#));
        let messages = get(addr, "/v1/messages");
        assert!(messages.starts_with("HTTP/1.1 503"), "{messages}");
        assert!(messages.contains(r#""type":"error""#) && messages.contains("is starting (warming)"), "{messages}");
        startup.gate.ready(Router::new().route("/health", axum::routing::get(|| async { StatusCode::OK })));
        assert!(get(addr, "/health").starts_with("HTTP/1.1 200"));
        startup.gate.release();
        startup.stop.notify_one();
        let Startup { runtime, server, .. } = startup;
        runtime.block_on(server).unwrap().unwrap();
    }

    /// `/health` while starting carries the boot progress: `progress` (0-100) and `step`.
    #[test]
    fn starting_health_carries_progress_and_step() {
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let body = |progress| {
            let response = starting(StartPhase::Loading, progress, "/health");
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let bytes = runtime.block_on(axum::body::to_bytes(response.into_body(), 1 << 16)).unwrap();
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        assert_eq!(
            body(Some((35, "hot set"))),
            json!({"status":"starting","phase":"loading","progress":35,"step":"hot set"})
        );
        assert_eq!(body(None), json!({"status":"starting","phase":"loading","progress":0,"step":"weights"}));
        let warming = starting(StartPhase::Warming, Some((81, "warm-up prompt")), "/v1/messages");
        assert_eq!(warming.status(), StatusCode::SERVICE_UNAVAILABLE);
    }
}
