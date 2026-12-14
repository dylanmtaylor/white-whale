//! Engine liveness and request accounting (docs/notes/code-review-api-2026-12-13.md H1, M1, M6;
//! docs/notes/code-review-runtime-2026-12-13.md R3): a dead or faulted engine reports itself on
//! `/health` and answers every request cleanly; a poisoned metrics lock does not take the API down;
//! client cancellations are counted as cancellations at every point they can be noticed.
use super::conformance_tests::{state_with, tokenizer as wire_tokenizer};
use super::tests::{job, tokenizer, TestEngine};
use super::*;
use axum::body::{to_bytes, Body};
use tower::ServiceExt;

fn chat_body(stream: bool) -> Value {
    json!({"model":DEFAULT_MODEL_ID,"stream":stream,"max_tokens":8,"messages":[{"role":"user","content":"x x"}]})
}
async fn send(app: &Router, method: &str, path: &str, body: Option<Value>) -> (StatusCode, String) {
    let req = axum::http::Request::builder().method(method).uri(path);
    let req = match body {
        Some(b) => req.header("content-type", "application/json").body(Body::from(serde_json::to_vec(&b).unwrap())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let response = app.clone().oneshot(req).await.unwrap();
    let status = response.status();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}
/// A router over `state` and a scheduler thread on its queue; the engine is built on that thread.
fn serve_with(
    make: impl FnOnce() -> TestEngine + Send + 'static,
) -> (Arc<ServerState>, Router, std::thread::JoinHandle<()>) {
    let tok = wire_tokenizer();
    // No `gpu[]` sampling: these tests never touch CUDA.
    let (state, jobs) = state_with(&tok, ApiConfig { metrics_gpu: false, ..ApiConfig::default() }, 4096);
    let handle = tokio::runtime::Handle::current();
    let metrics = state.metrics.clone();
    let worker = std::thread::spawn(move || {
        let mut engine = make();
        let limits = scheduler::Limits { resident: 2, live: 8, quantum: 32 };
        scheduler::schedule(&mut engine, &tok, jobs, limits, &metrics, &handle);
    });
    let app = router(state.clone());
    (state, app, worker)
}

// ---- H1: worker death and lasting faults --------------------------------------------------

/// The inference thread panics inside a step: the request it held gets a clean 500, `/health`
/// turns 503 with the reason (and `/metrics` `health` with it), and later requests get 503 at intake.
#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_worker_turns_health_503_and_answers_every_request() {
    let (state, app, worker) = serve_with(|| TestEngine {
        step_hook: Some(Box::new(|_| panic!("engine fault (liveness test)"))),
        ..Default::default()
    });
    assert_eq!(send(&app, "GET", "/health", None).await.0, StatusCode::OK);
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(body.contains("inference thread panicked: engine fault (liveness test)"), "{body}");
    let (code, body) = send(&app, "GET", "/health", None).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    let health: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(health["status"], "down");
    assert!(health["reason"].as_str().unwrap().contains("engine fault (liveness test)"), "{body}");
    let (code, body) = send(&app, "POST", "/v1/messages", Some(chat_body(true))).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("engine is down: inference thread panicked"), "{body}");
    let (code, body) = send(&app, "GET", "/metrics", None).await;
    assert_eq!(code, StatusCode::OK);
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!((m["health"]["status"].as_u64(), m["health"]["ok"].as_bool()), (Some(503), Some(false)));
    drop((app, state));
    assert!(tokio::task::spawn_blocking(move || worker.join()).await.unwrap().is_err());
}

/// Runtime review R3: a step fails with a sticky CUDA error. The streamed request gets the wire's
/// error event, the probe after the failed step marks the engine down, and later requests get 503.
#[tokio::test(flavor = "multi_thread")]
async fn a_sticky_cuda_error_marks_the_engine_down() {
    let (state, app, worker) = serve_with(|| TestEngine {
        sticky: Some("device 1: cudaErrorIllegalAddress (700): an illegal memory access was encountered".into()),
        ..Default::default()
    });
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(true))).await;
    assert_eq!(code, StatusCode::OK);
    assert!(body.contains("api_error") && body.contains("illegal memory access"), "{body}");
    let (code, body) = send(&app, "GET", "/health", None).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("sticky CUDA error after a failed step: device 1: cudaErrorIllegalAddress (700)"), "{body}");
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// Review F2 (docs/notes/api-liveness-2026-12-13-review.md): a sticky error that surfaces at
/// admission, with no session resident (so no step ever runs), is probed too: the engine goes
/// down instead of failing every request with a 500 while `/health` stays 200.
#[tokio::test(flavor = "multi_thread")]
async fn a_sticky_error_at_admission_marks_the_engine_down() {
    let (state, app, worker) = serve_with(|| TestEngine {
        sticky: Some("device 0: cudaErrorLaunchFailure (719): unspecified launch failure".into()),
        fail_start: Some("restoring the prefix: CUDA error 719".into()),
        ..Default::default()
    });
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    let (code, body) = send(&app, "GET", "/health", None).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("sticky CUDA error after a failed admission: device 0: cudaErrorLaunchFailure"), "{body}");
    let (code, _) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// The other side of F2: an admission error without a sticky code (a validation error, an OOM the
/// first `cudaGetLastError` reset) fails that request only; the engine stays up.
#[tokio::test(flavor = "multi_thread")]
async fn a_non_sticky_admission_error_fails_only_its_request() {
    let (state, app, worker) = serve_with(|| TestEngine {
        fail_start: Some("cudaMalloc: out of memory".into()),
        ..Default::default()
    });
    let (code, _) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(send(&app, "GET", "/health", None).await.0, StatusCode::OK);
    assert!(state.liveness.is_up());
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// A lasting GPU fault (`Model::gpu_fault`): the scheduler marks the engine down and refuses the
/// requests it holds with `EngineDown` (503 at the handler) instead of admitting them.
#[test]
fn a_gpu_fault_refuses_queued_requests_with_engine_down() {
    let (tok, token) = tokenizer();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = mpsc::channel(4);
    let (j, reply) = job(1, 4);
    tx.try_send(j).unwrap_or_else(|_| panic!("queue full"));
    drop(tx);
    let mut engine = TestEngine { output_token: token, gpu_fault: Some("snapshot write failed".into()), ..Default::default() };
    let metrics = Mutex::new(Metrics::default());
    let limits = scheduler::Limits { resident: 1, live: 1, quantum: 32 };
    scheduler::schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
    let err = reply.blocking_recv().unwrap().unwrap_err();
    assert!(err.downcast_ref::<scheduler::EngineDown>().is_some(), "{err:#}");
    assert!(engine.calls.is_empty(), "nothing is stepped on a faulted engine");
    let reason = metrics.lock().unwrap().liveness.reason().unwrap();
    assert_eq!(reason, "GPU fault: snapshot write failed");
}

// ---- Prefix pass 2, N2: idle ticks and the fault-exit flush --------------------------------

/// Review N2 (docs/notes/code-review-prefix-pass2-2026-12-13.md): with no request and the prefix
/// tier reporting work (parked writes, stores to publish), the idle scheduler wakes every
/// `PREFIX_IDLE_TICK` for it instead of sleeping until the next request; once the work is done it
/// sleeps again.
#[test]
fn the_idle_scheduler_ticks_the_prefix_tier_while_it_has_work() {
    let (tok, _) = tokenizer();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = mpsc::channel::<Job>(4);
    let handle = runtime.handle().clone();
    let started = Instant::now();
    let worker = std::thread::spawn(move || {
        let mut engine = TestEngine { prefix_ticks_left: 2, ..Default::default() };
        let metrics = Mutex::new(Metrics::default());
        let limits = scheduler::Limits { resident: 1, live: 1, quantum: 32 };
        scheduler::schedule(&mut engine, &tok, rx, limits, &metrics, &handle);
        engine.prefix_ticks
    });
    std::thread::sleep(scheduler::PREFIX_IDLE_TICK * 3 + Duration::from_millis(500));
    drop(tx);
    let ticks = worker.join().unwrap();
    assert_eq!(ticks.len(), 2, "two ticks while the tier had work, none after");
    let first = ticks[0].duration_since(started);
    assert!(first < scheduler::PREFIX_IDLE_TICK * 2, "the first tick came after {first:?}");
}

/// Review N2: the fault exit's log line when the inference thread stayed busy says what the
/// host-only flush of the prefix tier did.
#[test]
fn the_stuck_fault_exit_reports_the_prefix_flush() {
    use crate::prefix::persist::Drained;
    assert!(liveness::stuck_flush_line("fault exit", None).contains("no prefix tier"));
    let done = liveness::stuck_flush_line("fault exit", Some(Drained { parked: 3, left: 0 }));
    assert!(done.contains("finished (3 deferred written)"), "{done}");
    assert_eq!(done.matches("still busy").count(), 1, "{done}");
    let lost = liveness::stuck_flush_line(liveness::stuck_context(0), Some(Drained { parked: 1, left: 2 }));
    assert!(lost.starts_with("stop with a stuck inference thread: inference thread still busy after 30 s"), "{lost}");
    assert!(lost.contains("2 prefix disk writes still pending after 20 s are lost"), "{lost}");
}

// ---- M1: metrics-lock poisoning ------------------------------------------------------------

/// A panic while the metrics lock is held poisons it; the next requests (generation and
/// `/metrics`) are still answered normally.
#[tokio::test(flavor = "multi_thread")]
async fn a_poisoned_metrics_lock_does_not_break_later_requests() {
    let (state, app, worker) = serve_with(TestEngine::default);
    let m = state.metrics.clone();
    let poisoner = std::thread::spawn(move || {
        let _held = m.lock().unwrap();
        panic!("poison the metrics lock (liveness test)");
    });
    assert!(poisoner.join().is_err());
    assert!(state.metrics.is_poisoned());
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::OK, "{body}");
    assert!(serde_json::from_str::<Value>(&body).unwrap()["choices"].is_array());
    let (code, body) = send(&app, "GET", "/metrics", None).await;
    assert_eq!(code, StatusCode::OK);
    assert!(serde_json::from_str::<Value>(&body).unwrap()["requests_completed"].as_u64() >= Some(1));
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// A handler that panics answers a JSON 500 in its wire's shape, not a reset connection.
#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_handler_answers_a_json_500() {
    let app = Router::new()
        .route("/v1/chat/completions", get(|| async { panic!("handler fault (liveness test)") }))
        .route("/v1/messages", get(|| async { panic!("handler fault (liveness test)") }))
        .layer(middleware::from_fn(catch_panic));
    let (code, body) = send(&app, "GET", "/v1/chat/completions", None).await;
    assert_eq!(code, StatusCode::INTERNAL_SERVER_ERROR);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["error"]["message"].as_str().unwrap().contains("handler panicked (handler fault (liveness test))"));
    let (_, body) = send(&app, "GET", "/v1/messages", None).await;
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["type"], "error");
}

// ---- M6: cancellations ---------------------------------------------------------------------

/// A row for `job` in `metrics` (as `post_request_with_id` makes one).
fn tracked(metrics: &Arc<Mutex<Metrics>>, job: &mut Job, id: &str) {
    let index = metrics.lock().unwrap().live.table.insert(live::Row::new(id, "openai", DEFAULT_MODEL_ID, None, 1));
    job.track.row = Some(live::RowGuard::new(metrics.clone(), index));
}
/// Run `jobs` to completion and check: one cancellation, no completion, the row `cancelled`, and no
/// request-error line for a client that went away.
fn assert_cancelled(mut engine: TestEngine, metrics: Arc<Mutex<Metrics>>, jobs: Vec<Job>, id: &str) {
    let (tok, token) = tokenizer();
    engine.output_token = token;
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = mpsc::channel(4);
    for j in jobs {
        tx.try_send(j).unwrap_or_else(|_| panic!("queue full"));
    }
    drop(tx);
    let limits = scheduler::Limits { resident: 2, live: 4, quantum: 32 };
    scheduler::schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
    let m = metrics.lock().unwrap();
    assert_eq!((m.requests_cancelled, m.requests_completed), (1, 0), "{id}");
    let row = m.live.table.views(0.0).into_iter().find(|r| r.id == id).expect("row");
    assert_eq!(row.phase, live::Phase::Cancelled, "{id}");
    assert_eq!(serde_json::to_value(&*m).unwrap()["requests_cancelled"], 1);
    for text in ["client disconnected", "client stopped reading"] {
        assert!(request_errors::test_log::matching(text).is_empty(), "{text} was logged as a request error");
    }
}

/// Disconnect between steps (a JSON client goes away; noticed at the top of the loop).
#[test]
fn a_disconnect_between_steps_is_a_cancellation() {
    let metrics: Arc<Mutex<Metrics>> = Default::default();
    let (mut j, reply) = job(1, 10);
    tracked(&metrics, &mut j, "req_between");
    let engine = TestEngine { close_after_step: Some(reply), ..Default::default() };
    assert_cancelled(engine, metrics, vec![j], "req_between");
}

/// Disconnect while a step's events are sent (the stream receiver drops inside the step).
#[test]
fn a_disconnect_during_a_step_is_a_cancellation() {
    let metrics: Arc<Mutex<Metrics>> = Default::default();
    let (mut j, _) = job(1, 10);
    let (send, recv) = mpsc::channel(32);
    j.reply = Reply::Stream(EventChannel::new(send));
    tracked(&metrics, &mut j, "req_during");
    let recv = Arc::new(Mutex::new(Some(recv)));
    let engine = TestEngine {
        step_hook: Some(Box::new(move |n| {
            if n == 2 {
                recv.lock().unwrap().take();
            }
        })),
        ..Default::default()
    };
    assert_cancelled(engine, metrics, vec![j], "req_during");
}

/// A stream the client stops reading for `WRITE_TIMEOUT` (about 3 s of test time).
#[test]
fn a_stream_not_read_for_the_write_timeout_is_a_cancellation() {
    let metrics: Arc<Mutex<Metrics>> = Default::default();
    let (mut j, _) = job(1, 1000);
    let (send, recv) = mpsc::channel(1);
    j.reply = Reply::Stream(EventChannel::new(send));
    tracked(&metrics, &mut j, "req_stalled");
    let started = Instant::now();
    assert_cancelled(TestEngine::default(), metrics, vec![j], "req_stalled");
    assert!(started.elapsed() >= WRITE_TIMEOUT);
    drop(recv);
}

// ---- L4: constant-time key comparison ------------------------------------------------------

#[test]
fn key_compare_matches_only_the_exact_key() {
    assert!(key_matches(Some("secret-key"), "secret-key"));
    for wrong in ["", "secret-ke", "secret-key2", "Secret-key", "xecret-key"] {
        assert!(!key_matches(Some(wrong), "secret-key"), "{wrong:?}");
    }
    assert!(!key_matches(None, "secret-key"));
    let mut headers = HeaderMap::new();
    headers.insert("x-api-key", HeaderValue::from_static("secret-key"));
    assert!(allowed(&headers, "secret-key"));
    headers.insert("authorization", HeaderValue::from_static("Bearer wrong"));
    assert!(allowed(&headers, "secret-key"), "either header may carry the key");
    headers.remove("x-api-key");
    assert!(!allowed(&headers, "secret-key"));
}

/// A request whose client left before admission.
#[test]
fn a_disconnect_before_admission_is_a_cancellation() {
    let metrics: Arc<Mutex<Metrics>> = Default::default();
    let (mut j, reply) = job(1, 10);
    tracked(&metrics, &mut j, "req_queued");
    drop(reply);
    assert_cancelled(TestEngine::default(), metrics, vec![j], "req_queued");
}

// ---- Pass 3, Q1: a bounded stop; Q2: the step watchdog -------------------------------------

/// A scheduler whose step blocks until `release` sends (or is dropped), after `entered` reported
/// the step: the test hook that keeps the inference thread busy, as a hung kernel would.
fn stuck_engine() -> (
    impl FnOnce() -> TestEngine + Send + 'static,
    std::sync::mpsc::Sender<()>,
    std::sync::mpsc::Receiver<()>,
) {
    let (release, blocked) = std::sync::mpsc::channel::<()>();
    let (entered_tx, entered) = std::sync::mpsc::channel::<()>();
    let make = move || TestEngine {
        step_hook: Some(Box::new(move |_| {
            let _ = entered_tx.send(());
            let _ = blocked.recv();
        })),
        ..Default::default()
    };
    (make, release, entered)
}

/// The exit status `serve` derives from the engine state after the drain (0 = stop, 1 = fault).
fn exit_status(state: &ServerState) -> i32 {
    i32::from(liveness::exit_result(state.liveness.reason().as_deref(), Some(Duration::from_secs(30))).is_err())
}

/// Q1: a stop while the inference thread is stuck in a step. After the drain (the router released,
/// the queue closed) the bounded wait expires, the host-only flush runs once, and the decision is
/// the hard exit with status 0: a stop is not a fault.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_with_a_stuck_inference_thread_hard_exits_with_status_0() {
    let (make, release, entered) = stuck_engine();
    let (state, app, worker) = serve_with(make);
    let request = tokio::spawn({
        let app = app.clone();
        async move { send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await }
    });
    tokio::task::spawn_blocking(move || entered.recv_timeout(Duration::from_secs(10))).await.unwrap().unwrap();
    // The stop: the router is released; nothing marked the engine down.
    drop(app);
    assert_eq!(exit_status(&state), 0);
    let flushes = std::sync::atomic::AtomicUsize::new(0);
    let wait = Duration::from_millis(300);
    let started = Instant::now();
    let decision = shutdown::finish_worker(|| worker.is_finished(), wait, Duration::from_millis(10), exit_status(&state), || {
        flushes.fetch_add(1, Ordering::Relaxed);
    });
    let took = started.elapsed();
    assert_eq!(decision, shutdown::Finish::HardExit(0));
    assert!(took >= wait && took < wait + Duration::from_secs(2), "{took:?}");
    assert_eq!(flushes.load(Ordering::Relaxed), 1, "the host-only flush runs once");
    // Unblock: the request finishes and the worker leaves its loop.
    drop(release);
    assert_eq!(request.await.unwrap().0, StatusCode::OK);
    drop(state);
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// Q1: a stop with a healthy inference thread: it leaves its loop once the queue closes and is
/// joined within the wait; no flush runs here (the engine drop flushes) and the status is 0.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_with_a_healthy_inference_thread_joins_with_status_0() {
    let (state, app, worker) = serve_with(TestEngine::default);
    assert_eq!(send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await.0, StatusCode::OK);
    drop(app);
    let status = exit_status(&state);
    drop(state);
    let (decision, flushes) = tokio::task::spawn_blocking(move || {
        let flushes = std::sync::atomic::AtomicUsize::new(0);
        let d = shutdown::finish_worker(|| worker.is_finished(), Duration::from_secs(10), Duration::from_millis(10), status, || {
            flushes.fetch_add(1, Ordering::Relaxed);
        });
        worker.join().unwrap();
        (d, flushes.load(Ordering::Relaxed))
    })
    .await
    .unwrap();
    assert_eq!((decision, flushes, status), (shutdown::Finish::Join, 0, 0));
}

/// Q1: a fault that begins during a stop's drain (the step panics while the drain waits for the
/// request) takes the fault arm: the state read after the drain gives status 1.
#[tokio::test(flavor = "multi_thread")]
async fn a_fault_during_the_drain_takes_the_fault_exit() {
    let (state, app, worker) = serve_with(|| TestEngine {
        step_hook: Some(Box::new(|_| {
            std::thread::sleep(Duration::from_millis(200));
            panic!("engine fault during the drain (liveness test)")
        })),
        ..Default::default()
    });
    let mut listener = tokio::spawn({
        let app = app.clone();
        async move { send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await }
    });
    // The stop begins while the engine is up.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(exit_status(&state), 0, "up when the stop began");
    let (out, how) = shutdown::drain(&mut listener, Some(Duration::from_secs(10)), std::future::pending(), || ()).await;
    assert_eq!(how, shutdown::Drained::Clean);
    assert_eq!(out.unwrap().unwrap().0, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(exit_status(&state), 1, "the fault during the drain decides the exit");
    drop((app, state));
    let decision = tokio::task::spawn_blocking(move || {
        let d = shutdown::finish_worker(|| worker.is_finished(), Duration::from_secs(10), Duration::from_millis(10), 1, || ());
        assert!(worker.join().is_err(), "the worker panicked");
        d
    })
    .await
    .unwrap();
    assert_eq!(decision, shutdown::Finish::Join);
}

/// Q2: a step that never returns with a request pending trips the watchdog at the bound: `/health`
/// 503 "step hang", later requests 503, `/metrics` shows the stall, and the fault exit then chooses
/// the hard exit with status 1 (the thread is still busy).
#[tokio::test(flavor = "multi_thread")]
async fn a_stalled_step_with_pending_work_marks_the_engine_down_at_the_bound() {
    let (make, release, entered) = stuck_engine();
    let (state, app, worker) = serve_with(make);
    let bound = Duration::from_millis(300);
    let watch = lock_metrics(&state.metrics).step_watch.clone();
    lock_metrics(&state.metrics).step_hang_s = 1;
    tokio::spawn(liveness::step_watchdog(state.liveness.clone(), watch, Some(bound)));
    let request = tokio::spawn({
        let app = app.clone();
        async move { send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await }
    });
    tokio::task::spawn_blocking(move || entered.recv_timeout(Duration::from_secs(10))).await.unwrap().unwrap();
    let stalled = Instant::now();
    while state.liveness.is_up() {
        assert!(stalled.elapsed() < bound + Duration::from_secs(3), "the watchdog did not fire");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The gap counts from the admission (an engine call that returned just before the step).
    assert!(stalled.elapsed() + Duration::from_millis(50) >= bound, "{:?}", stalled.elapsed());
    let (code, body) = send(&app, "GET", "/health", None).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body.contains("\"status\":\"down\"") && body.contains("step hang: no inference step completed"), "{body}");
    let (code, body) = send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert!(body.contains("engine is down: step hang"), "{body}");
    let (_, body) = send(&app, "GET", "/metrics", None).await;
    let m: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(m["step_hang_s"], 1);
    assert!(m["last_step_age_s"].as_f64().unwrap() >= 0.2, "{}", m["last_step_age_s"]);
    assert!(m["step_stall_s"].as_f64().unwrap() >= 0.2, "{}", m["step_stall_s"]);
    assert_eq!(m["health"]["status"], 503);
    // The fault exit: the thread is still stuck, so the bounded end chooses `_exit(1)`.
    let decision =
        shutdown::finish_worker(|| worker.is_finished(), Duration::from_millis(100), Duration::from_millis(10), exit_status(&state), || ());
    assert_eq!(decision, shutdown::Finish::HardExit(1));
    drop(release);
    let _ = request.await.unwrap();
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// Q2: no false alarm. An idle engine never trips (no pending work for many bounds), and slow steps
/// that each finish within the bound never trip, however long the request runs in total.
#[tokio::test(flavor = "multi_thread")]
async fn idle_time_and_slow_steps_never_trip_the_watchdog() {
    let (state, app, worker) = serve_with(|| TestEngine {
        step_hook: Some(Box::new(|_| std::thread::sleep(Duration::from_millis(120)))),
        ..Default::default()
    });
    let bound = Duration::from_millis(250);
    let watch = lock_metrics(&state.metrics).step_watch.clone();
    tokio::spawn(liveness::step_watchdog(state.liveness.clone(), watch.clone(), Some(bound)));
    // Idle for four bounds.
    tokio::time::sleep(bound * 4).await;
    assert!(state.liveness.is_up());
    // Steps of 120 ms: the request runs for several bounds, every gap below the bound.
    let started = Instant::now();
    assert_eq!(send(&app, "POST", "/v1/chat/completions", Some(chat_body(false))).await.0, StatusCode::OK);
    assert!(started.elapsed() > bound * 2, "{:?}", started.elapsed());
    tokio::time::sleep(bound * 4).await;
    assert!(state.liveness.is_up(), "{:?}", state.liveness.reason());
    assert_eq!(watch.stall(Instant::now()), None, "idle after the request: no pending work");
    drop((app, state));
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
}

/// Q2: a pause (a decode-graph recording) suspends the count, and its end restarts the gap.
#[test]
fn a_capture_pause_suspends_the_step_watchdog() {
    let l = liveness::Liveness::default();
    let watch = crate::step_watch::StepWatch::default();
    let bound = Duration::from_millis(100);
    watch.pending();
    let pause = watch.pause();
    assert!(!liveness::check_step_hang(&l, &watch, bound, Instant::now() + Duration::from_secs(60)));
    std::thread::sleep(Duration::from_millis(150));
    drop(pause);
    // The recording took longer than the bound; the gap restarts at its end.
    assert!(!liveness::check_step_hang(&l, &watch, bound, Instant::now()));
    assert!(l.is_up());
    assert!(liveness::check_step_hang(&l, &watch, bound, Instant::now() + bound));
    assert!(l.reason().unwrap().starts_with("step hang"));
    // Idle: nothing trips.
    let idle = crate::step_watch::StepWatch::default();
    let up = liveness::Liveness::default();
    assert!(!liveness::check_step_hang(&up, &idle, bound, Instant::now() + Duration::from_secs(3600)));
    assert!(up.is_up());
}
