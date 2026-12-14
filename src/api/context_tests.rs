use super::*;
use axum::body::to_bytes;
use tokenizers::{
    models::wordlevel::WordLevel, pre_tokenizers::whitespace::WhitespaceSplit, AddedToken,
};

const WINDOW: usize = 10;

fn fixture() -> (Arc<ServerState>, mpsc::Receiver<Job>) {
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab([("x".into(), 0), ("[UNK]".into(), 1)].into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    let plain = tokenizer.clone();
    for control in [
        "<｜begin▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "</think>",
    ] {
        tokenizer.add_special_tokens(&[AddedToken::from(control, true)]);
    }
    let (queue, jobs) = mpsc::channel(1);
    (
        Arc::new(ServerState {
            tokenizer: Arc::new(tokenizer),
            plain,
            fast: None,
            text_cache: None,
            context: WINDOW,
            queue,
            metrics: Default::default(),
            config: ApiConfig { key: Some("fixture-key".into()), ..ApiConfig::default() },
            encoders: Arc::new(Semaphore::new(1)),
            swap: SwapStore::new(0, 0, None).unwrap(),
            liveness: Default::default(),
        }),
        jobs,
    )
}

fn request(input: usize, options: Value) -> Value {
    let mut body = json!({"model":DEFAULT_MODEL_ID, "reasoning_effort":"none",
        "messages":[{"role":"user","content": "x ".repeat(input - 4)}]});
    body.as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    body
}

async fn post(state: &Arc<ServerState>, wire: Wire, body: Value, count: bool) -> Response {
    post_request(
        state.clone(),
        serde_json::to_vec(&body).unwrap().into(),
        wire,
        count,
    )
    .await
}

async fn json_body(response: Response) -> Value {
    serde_json::from_slice(&to_bytes(response.into_body(), 65536).await.unwrap()).unwrap()
}

#[tokio::test]
async fn overflow_is_json_before_streaming_or_admission_and_count_still_works() {
    let (state, mut jobs) = fixture();
    for wire in [Wire::Anthropic, Wire::OpenAi] {
        for (input, param, options) in [
            (WINDOW, "messages", json!({"max_tokens":1})),
            (WINDOW + 1, "messages", json!({})),
            (5, "max_tokens", json!({"max_tokens":WINDOW + 1})),
            (
                5,
                "max_completion_tokens",
                json!({"max_tokens":1, "max_completion_tokens":u64::MAX}),
            ),
            (
                5,
                "max_tokens",
                json!({"max_completion_tokens":null, "max_tokens":u64::MAX}),
            ),
        ] {
            let mut body = request(input, options);
            body["stream"] = json!(true);
            let res = post(&state, wire, body.clone(), false).await;
            assert_eq!(res.status(), StatusCode::BAD_REQUEST);
            assert_eq!(res.headers()["content-type"], "application/json");
            let data = json_body(res).await;
            let error = &data["error"];
            assert_eq!(error["type"], "invalid_request_error");
            let message = error["message"].as_str().unwrap();
            assert!(
                message.contains(DEFAULT_MODEL_ID)
                    && message.contains("maximum context length is 10 tokens")
            );
            if param == "messages" {
                assert!(
                    message.starts_with(&format!("prompt is too long: {input} tokens > 9 maximum"))
                );
            } else {
                assert!(message.contains(&format!("{param} requests {}", body[param])));
                assert!(
                    message.contains("prompt contains 5 tokens")
                        && message.contains("At most 5 output tokens")
                );
            }
            if wire == Wire::OpenAi {
                assert_eq!(error["param"], param);
                assert_eq!(error["code"], "context_length_exceeded");
            } else {
                assert_eq!(data["type"], "error");
            }
            let count = post(&state, Wire::Anthropic, body, true).await;
            assert_eq!(count.status(), StatusCode::OK);
            assert_eq!(json_body(count).await["input_tokens"], input);
            assert!(matches!(
                jobs.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
        }
        for bad in [Value::Null, json!(0), json!(-1), json!(1.5), json!("1")] {
            let mut req = request(5, json!({"max_tokens":bad}));
            if bad.is_null() {
                req["messages"] = json!(false);
            }
            let res = post(&state, wire, req, false).await;
            assert_eq!(res.status(), StatusCode::BAD_REQUEST);
            let data = json_body(res).await;
            assert_eq!(data["error"]["type"], "invalid_request_error");
            assert!(data["error"]["code"].is_null());
            assert!(matches!(
                jobs.try_recv(),
                Err(mpsc::error::TryRecvError::Empty)
            ));
        }
    }
}

#[tokio::test]
async fn full_window_fits_and_shortened_output_limits_reach_worker_and_client() {
    let (state, mut jobs) = fixture();
    for wire in [Wire::Anthropic, Wire::OpenAi] {
        for (opts, stream, effective, shortened) in [
            (json!({"max_tokens":1}), true, 1, None),
            (
                json!({"max_tokens":2}),
                false,
                1,
                Some(("x-ww-requested-max-tokens", "2")),
            ),
            (
                json!({"max_tokens":10, "max_completion_tokens":1}),
                false,
                1,
                None,
            ),
            (
                json!({"max_tokens":1, "max_completion_tokens":10}),
                true,
                1,
                Some(("x-ww-requested-max-tokens", "10")),
            ),
            (
                json!({"max_tokens":2,"max_completion_tokens":null}),
                true,
                1,
                Some(("x-ww-requested-max-tokens", "2")),
            ),
            (
                json!({}),
                false,
                1,
                Some(("x-ww-default-max-tokens", "4096")),
            ),
            (
                json!({"max_tokens":null}),
                true,
                1,
                Some(("x-ww-default-max-tokens", "4096")),
            ),
        ] {
            let mut req = request(WINDOW - 1, opts);
            req["stream"] = json!(stream);
            let (res, ()) = tokio::join!(post(&state, wire, req, false), async {
                let job = tokio::time::timeout(Duration::from_secs(2), jobs.recv())
                    .await
                    .expect("expected a fitting request to reach the worker")
                    .unwrap();
                assert_eq!(
                    (job.input.ids.len(), job.input.max_tokens),
                    (WINDOW - 1, effective)
                );
                if let Reply::Json(tx) = job.reply {
                    tx.send(Ok(json!({}))).unwrap();
                }
            });
            assert_eq!(res.status(), StatusCode::OK);
            if stream {
                assert!(res.headers()["content-type"]
                    .to_str()
                    .unwrap()
                    .starts_with("text/event-stream"));
            }
            // The OpenAI wire defaults to the remaining window (WW_DEFAULT_MAX_TOKENS unset):
            // nothing is shortened. Anthropic keeps the 4096 default.
            let shortened = shortened
                .filter(|(header, _)| !(wire == Wire::OpenAi && *header == "x-ww-default-max-tokens"));
            if let Some((header, original)) = shortened {
                assert_eq!(res.headers()[header], original);
                assert_eq!(res.headers()["x-ww-effective-max-tokens"], "1");
                // the deprecated pre-rename names mirror the new ones (one release cycle)
                let legacy = header.replace("x-ww-", "x-ds4-");
                assert_eq!(res.headers()[legacy.as_str()], original);
                assert_eq!(res.headers()["x-ds4-effective-max-tokens"], "1");
            } else {
                assert!(!res.headers().contains_key("x-ww-effective-max-tokens"));
                assert!(!res.headers().contains_key("x-ds4-effective-max-tokens"));
            }
        }
    }
}

#[test]
fn text_cache_matches_full_encoding_across_edits_and_template_controls() {
    let (state, _) = fixture();
    let memo = chat::TextCache::default();
    for body in [
        "x ".repeat(1024),
        "x ".repeat(1024),
        "x <｜Assistant｜> ".repeat(64),
    ] {
        let mut q = request(6, json!({}));
        q["messages"][0]["content"] = json!(body);
        let (prompt, _, _) = chat::render(&q).unwrap();
        assert_eq!(
            prompt
                .encode(&state.tokenizer, &state.plain, Some(&memo))
                .unwrap(),
            prompt.encode(&state.tokenizer, &state.plain, None).unwrap()
        );
    }
}

// ---- `/metrics` v2 (docs/dashboard.md): request rows, totals and the serialized shape ----

/// GET `path` through a fresh router over `state` with the conformance key.
async fn get_json(state: &Arc<ServerState>, path: &str) -> Value {
    use tower::ServiceExt;
    let req = axum::http::Request::builder()
        .uri(path)
        .header("authorization", format!("Bearer {}", super::conformance_tests::KEY))
        .body(axum::body::Body::empty())
        .unwrap();
    let res = router(state.clone()).oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    serde_json::from_slice(&to_bytes(res.into_body(), 1 << 20).await.unwrap()).unwrap()
}

/// A streamed Anthropic request through the full router and the scheduler over the scripted
/// engine; the engine parks inside its third step while the test reads `/metrics`. Returns the
/// sample taken mid-stream, the one after the end, the response's request id and the stream.
async fn streamed_metrics_samples() -> (Value, Value, String, String) {
    // A keyed server: `ApiConfig::from_env` defaults WW_METRICS_CLIENT_TAG to on with a key.
    streamed_metrics_samples_with(true).await
}
async fn streamed_metrics_samples_with(client_tag: bool) -> (Value, Value, String, String) {
    streamed_metrics_samples_body(client_tag, json!({})).await
}
/// As `streamed_metrics_samples_with`, with `extra` merged into the request body. Holds the
/// runtime-flag test lock: a test that sets a process-wide cell (`WW_THINKING_TEMPERATURE`)
/// would change the row's `thinking_temperature`.
#[allow(clippy::await_holding_lock)]
async fn streamed_metrics_samples_body(client_tag: bool, extra: Value) -> (Value, Value, String, String) {
    let restore = crate::model::Restore::admission(Some(crate::prefix::grid::Kind::Grid), 2, 2);
    streamed_metrics_samples_engine(client_tag, extra, restore).await
}
/// As `streamed_metrics_samples_body`, with the scripted engine reporting `restore` for the
/// session and draft counts by source (`TestEngine::drafts`).
#[allow(clippy::await_holding_lock)]
async fn streamed_metrics_samples_engine(
    client_tag: bool,
    extra: Value,
    restore: crate::model::Restore,
) -> (Value, Value, String, String) {
    let _flags = crate::runtime_flags::test_lock();
    use super::conformance_tests::{state_with, tokenizer, KEY};
    use tower::ServiceExt;
    let tok = tokenizer();
    let config = ApiConfig {
        key: Some(KEY.into()),
        image_tag: Some("white-whale:test".into()),
        metrics_client_tag: client_tag,
        ..ApiConfig::default()
    };
    let (state, jobs) = state_with(&tok, config, 4096);
    let script: Vec<u32> = ["Let", " me", " think.", "</think>", "Hello", " world."]
        .iter()
        .map(|p| tok.token_to_id(p).unwrap())
        .collect();
    let (reached_tx, reached_rx) = tokio::sync::oneshot::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let metrics = state.metrics.clone();
    let handle = tokio::runtime::Handle::current();
    let worker = std::thread::spawn(move || {
        let mut reached = Some(reached_tx);
        let mut engine = super::tests::TestEngine {
            script,
            step_hook: Some(Box::new(move |n| {
                if n == 3 {
                    reached.take().unwrap().send(()).unwrap();
                    go_rx.recv().unwrap();
                }
            })),
            drafts: true,
            restore,
            ..Default::default()
        };
        let limits = scheduler::Limits { resident: 2, live: 8, quantum: 32 };
        scheduler::schedule(&mut engine, &tok, jobs, limits, &metrics, &handle);
    });
    let mut body = json!({"model":DEFAULT_MODEL_ID,"stream":true,"max_tokens":64,
        "metadata":{"user_id":"agent-7"},"thinking":{"type":"enabled"},
        "messages":[{"role":"user","content":"x x"}]});
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let req = axum::http::Request::builder()
        .method("POST")
        .uri("/v1/messages")
        .header("authorization", format!("Bearer {KEY}"))
        .header("content-type", "application/json")
        .body(axum::body::Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    let res = router(state.clone()).oneshot(req).await.unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let id = res.headers()["request-id"].to_str().unwrap().to_owned();
    tokio::time::timeout(Duration::from_secs(10), reached_rx).await.unwrap().unwrap();
    let during = get_json(&state, "/metrics").await;
    go_tx.send(()).unwrap();
    let stream = String::from_utf8(to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()).unwrap();
    // The row leaves the table when the scheduler answers; poll briefly for the finished row.
    let mut after = get_json(&state, "/metrics").await;
    for _ in 0..200 {
        if after["requests_completed"] == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        after = get_json(&state, "/metrics").await;
    }
    drop(state);
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
    (during, after, id, stream)
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_show_a_request_row_during_a_streamed_response() {
    let (during, after, id, stream) = streamed_metrics_samples().await;
    let rows = during["requests"].as_array().unwrap();
    assert_eq!(rows.len(), 1, "{during:#}");
    let row = &rows[0];
    assert_eq!(row["id"], id.as_str(), "requests[].id is the request-id header");
    assert_eq!((row["wire"].as_str(), row["model_id"].as_str()), (Some("anthropic"), Some(DEFAULT_MODEL_ID)));
    assert_eq!(row["phase"], "decode");
    assert_eq!(row["client_tag"], "agent-7");
    assert_eq!(row["steps"], 2, "two steps consumed before the parked third");
    assert_eq!(row["generated_tokens"], 2);
    assert_eq!(row["prompt_tokens_done"], row["prompt_tokens"]);
    assert_eq!(row["context_tokens"].as_u64(), Some(row["prompt_tokens"].as_u64().unwrap() + 2));
    assert!(row["ttft_ms"].as_f64().is_some_and(|t| t >= 0.0));
    // TTFT counts from arrival (headers received), so it includes the tokenization time.
    let prepare = row["prepare_ms"].as_f64().unwrap();
    assert!(prepare >= 0.0 && prepare <= row["ttft_ms"].as_f64().unwrap());
    assert!(row["tok_s_recent"].as_f64().is_some_and(|r| r >= 0.0));
    assert!(row["finished_at"].is_null());
    assert!(row["decode_ms"].as_f64().is_some_and(|d| d >= 0.0), "two tokens out: decode_ms is set");
    assert!(row["started_at"].as_u64().unwrap() > 1_700_000_000_000, "unix ms");
    assert_eq!(during["requests_completed"], 0);
    assert_eq!(during["ttft_count"], 1);
    // After the stream: the row is in the finished list and the totals match the answer.
    let usage = stream
        .split("\n\n")
        .filter_map(|f| f.lines().find_map(|l| l.strip_prefix("data: ")))
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find(|v| v["type"] == "message_delta")
        .unwrap()["usage"]["output_tokens"]
        .as_u64()
        .unwrap();
    let done = &after["requests"].as_array().unwrap()[0];
    assert_eq!((done["id"].as_str(), done["phase"].as_str()), (Some(id.as_str()), Some("done")));
    assert!(done["finished_at"].as_u64().is_some());
    assert_eq!(done["generated_tokens"].as_u64(), Some(usage));
    assert_eq!(done["reasoning_tokens"], 4, "\"Let me think.</think>\" while thinking");
    assert_eq!(after["generated_tokens"].as_u64(), Some(usage));
    assert_eq!(after["reasoning_tokens"], 4);
    assert_eq!(after["prompt_tokens"], done["prompt_tokens"], "nothing was restored");
    assert_eq!((after["requests_completed"].as_u64(), after["ttft_count"].as_u64()), (Some(1), Some(1)));
    assert_eq!(after["queue"]["depth"], 0);
    assert!(after["queue"]["wait_ms_p50"].as_f64().is_some());
    let st = &after["step_time_ms"];
    assert_eq!(st["window_steps"], 256);
    assert!(st["steps_in_window"].as_u64().unwrap() >= 6);
    assert!(st["p50"].as_f64().unwrap() <= st["p95"].as_f64().unwrap());
    // forward_ms_* is null unless WW_STEP_TIMING fed the process-global LAST_FORWARD counter; another test in
    // the same process may have done so, so accept either shape here (the flag semantics are tested elsewhere).
    assert!(st["forward_ms_p50"].is_null() || st["forward_ms_p50"].as_f64().is_some(), "forward_ms_p50 must be null or a number");
    let counts: u64 = st["histogram"]["counts"].as_array().unwrap().iter().map(|c| c.as_u64().unwrap()).sum();
    assert_eq!(counts, st["steps_in_window"].as_u64().unwrap());
    assert_eq!((after["build"]["image_label"].as_str(), after["image"]["label"].as_str()), (Some("white-whale:test"), Some("white-whale:test")));
    assert_eq!(after["build"]["revision"], after["image"]["revision"]);
}

/// JSON type name of a value (the shape contract).
fn kind(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "f64",
        Value::Number(_) => "u64",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// The dashboard fields of a `/metrics` sample with their JSON types (API.md, `/metrics`).
fn dashboard_shape(m: &Value) -> Vec<(String, &'static str)> {
    let mut out = vec![];
    for k in ["generated_tokens", "prompt_tokens", "reasoning_tokens", "requests_completed", "draft_proposed",
        "draft_accepted", "ttft_ms_sum", "ttft_count", "uptime_s", "boot_time_s"]
    {
        out.push((k.to_string(), kind(&m[k])));
    }
    for block in ["build", "image", "step_time_ms", "expert_cache", "prefix_tier", "queue", "errors"] {
        for (k, v) in m[block].as_object().unwrap_or_else(|| panic!("{block} missing")) {
            out.push((format!("{block}.{k}"), kind(v)));
        }
    }
    for (k, v) in m["step_time_ms"]["histogram"].as_object().unwrap() {
        out.push((format!("step_time_ms.histogram.{k}"), kind(v)));
    }
    // A finished row: every field non-null (`finished_at` included).
    let done = m["requests"].as_array().unwrap().iter().find(|r| r["phase"] == "done").unwrap();
    for (k, v) in done.as_object().unwrap() {
        out.push((format!("requests[].{k}"), kind(v)));
    }
    // Nested blocks, leaf by leaf.
    fn leaves(prefix: &str, v: &Value, out: &mut Vec<(String, &'static str)>) {
        match v.as_object() {
            Some(o) => o.iter().for_each(|(k, v)| leaves(&format!("{prefix}.{k}"), v, out)),
            None => out.push((prefix.to_string(), kind(v))),
        }
    }
    for block in ["spec", "health"] {
        assert!(m[block].is_object(), "{block} missing");
        leaves(block, &m[block], &mut out);
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn metrics_dashboard_fields_have_the_documented_types() {
    let (_, after, _, _) = streamed_metrics_samples().await;
    let shape: std::collections::HashMap<String, &str> = dashboard_shape(&after).into_iter().collect();
    // Totals are numbers; f64 fields serialize as floats even when integral.
    for (k, t) in [("generated_tokens", "u64"), ("prompt_tokens", "u64"), ("reasoning_tokens", "u64"),
        ("requests_completed", "u64"), ("draft_proposed", "u64"), ("draft_accepted", "u64"),
        ("ttft_ms_sum", "f64"), ("ttft_count", "u64"), ("uptime_s", "f64"), ("boot_time_s", "f64"),
        ("build.engine", "string"), ("build.version", "string"), ("build.revision", "string"),
        ("build.image_label", "string"), ("image.label", "string"), ("image.revision", "string"),
        ("step_time_ms.window_steps", "u64"), ("step_time_ms.steps_in_window", "u64"),
        ("step_time_ms.p50", "f64"), ("step_time_ms.p95", "f64"), ("step_time_ms.max", "f64"),
        ("step_time_ms.mean", "f64"), ("step_time_ms.forward_ms_p50", "null|f64"), ("step_time_ms.forward_ms_p95", "null|f64"),
        ("step_time_ms.histogram.bounds_ms", "array"), ("step_time_ms.histogram.counts", "array"),
        ("expert_cache.hits", "u64"), ("expert_cache.misses", "u64"), ("expert_cache.evictions", "u64"),
        ("expert_cache.resident_experts", "u64"), ("expert_cache.capacity", "u64"),
        ("expert_cache.cold_from_cache", "u64"), ("expert_cache.cold_from_host", "u64"),
        ("expert_cache.cold_host_resident", "u64"), ("expert_cache.above_budget", "u64"),
        ("expert_cache.capacity_free_mib", "u64"),
        ("prefix_tier.ram_bytes", "u64"), ("prefix_tier.ram_capacity", "u64"), ("prefix_tier.disk_bytes", "u64"),
        ("prefix_tier.disk_capacity", "u64"), ("prefix_tier.snapshots_legacy", "u64"),
        ("prefix_tier.snapshots_grid", "u64"), ("prefix_tier.restores", "u64"),
        ("prefix_tier.restore_tokens", "u64"), ("prefix_tier.stores", "u64"), ("prefix_tier.tmp_files_removed", "u64"),
        ("queue.depth", "u64"), ("queue.wait_ms_p50", "f64"), ("queue.wait_ms_max", "f64"),
        ("errors.http_4xx", "u64"), ("errors.http_5xx", "u64"), ("errors.oom_retries", "u64"),
        ("errors.context_length_exceeded", "u64"), ("errors.request_errors", "u64"),
        ("requests[].id", "string"), ("requests[].wire", "string"), ("requests[].model_id", "string"),
        ("requests[].phase", "string"), ("requests[].started_at", "u64"), ("requests[].prepare_ms", "f64"),
        ("requests[].context_tokens", "u64"),
        ("requests[].prompt_tokens", "u64"), ("requests[].prompt_tokens_done", "u64"),
        ("requests[].generated_tokens", "u64"), ("requests[].reasoning_tokens", "u64"),
        ("requests[].ttft_ms", "f64"), ("requests[].tok_s_recent", "f64"), ("requests[].steps", "u64"),
        ("requests[].accepted_draft_tokens", "u64"), ("requests[].proposed_draft_tokens", "u64"),
        ("requests[].restored_prefix_tokens", "u64"), ("requests[].own_output_wait_ms", "null|f64"),
        ("requests[].client_tag", "string"),
        ("requests[].thinking_temperature", "null|f64"), ("requests[].think_style", "null|string"),
        ("requests[].finished_at", "u64"),
        ("requests[].restore_kind", "string"), ("requests[].restore_label", "string"),
        ("requests[].restore_rows", "u64"), ("requests[].decode_ms", "f64"),
        ("spec.learned.proposed", "u64"), ("spec.learned.accepted", "u64"), ("spec.learned.rounds", "u64"),
        ("spec.lookup.proposed", "u64"), ("spec.lookup.accepted", "u64"), ("spec.lookup.rounds", "u64"),
        ("spec.step.learned.proposed", "u64"), ("spec.step.learned.accepted", "u64"),
        ("spec.step.learned.rounds", "u64"), ("spec.step.lookup.proposed", "u64"),
        ("spec.step.lookup.accepted", "u64"), ("spec.step.lookup.rounds", "u64"),
        ("health.status", "u64"), ("health.ok", "bool")]
    {
        let observed = shape.get(k).copied();
        assert!(t.split('|').any(|alt| observed == Some(alt)), "{k}: observed {observed:?}, expected {t}");
    }
    assert_eq!(shape.len(), 95, "a new dashboard field needs a type here and in API.md: {shape:?}");
    // The pre-existing fields are untouched (additive change).
    for k in ["engine", "requests_started", "prefix_reused_tokens", "active", "waiting", "batch_steps",
        "processed_tokens", "request_errors", "swap", "runtime_flags"]
    {
        assert!(after.get(k).is_some(), "{k}");
    }
    // ww-top's engine fixture keeps this shape (`ww-top/tests/fixtures/metrics-engine.json`,
    // rewritten by `write_ww_top_engine_fixture`); ww-top's tests parse it.
    let fixture: Value = serde_json::from_str(include_str!("../../ww-top/tests/fixtures/metrics-engine.json")).unwrap();
    let mut want = dashboard_shape(&after);
    let mut have = dashboard_shape(&fixture);
    // forward_ms_* is null or f64 depending on whether another test fed the process-global LAST_FORWARD
    // counter first (see metrics_show_a_request_row_during_a_streamed_response); compare the rest.
    let volatile = |e: &(String, &str)| !e.0.starts_with("step_time_ms.forward_ms_");
    want.retain(volatile);
    have.retain(volatile);
    want.sort();
    have.sort();
    assert_eq!(have, want, "ww-top/tests/fixtures/metrics-engine.json is stale: run write_ww_top_engine_fixture");
}

/// `requests[].restore_*`: every restore kind reaches the row as the engine reports it (kind,
/// log label, rows saved), during the stream and on the finished row.
#[tokio::test(flavor = "multi_thread")]
async fn metrics_rows_carry_each_restore_kind() {
    use crate::{model::Restore, prefix::grid::Kind};
    let mut share = Restore::admission(Some(Kind::Grid), 4096, 1024);
    share.share(2048);
    let cases = [
        (Restore::default(), "none", "none", 0),
        (Restore::admission(None, 0, 0), "none", "none", 0),
        (Restore::admission(None, 8192, 0), "exact", "exact", 0),
        (Restore::admission(Some(Kind::Grid), 6144, 2048), "grid", "grid", 2048),
        (Restore::admission(Some(Kind::Pow2), 4096, 0), "exact", "pow2", 0),
        (Restore::admission(Some(Kind::LastCompute), 8192, 0), "exact", "last_compute", 0),
        (Restore::admission(Some(Kind::LastPrefix), 8256, 0), "exact", "last_prefix", 0),
        (Restore::admission(Some(Kind::Turn), 9000, 808), "turn", "turn", 808),
        (Restore::admission(Some(Kind::OwnExact), 9100, 908), "own-output-exact", "own-output-exact", 908),
        (Restore::admission(Some(Kind::OwnKv), 9300, 200), "own-output-kv", "own-output-kv", 200),
        (share, "share", "share", 3072),
    ];
    for (restore, kind, label, rows) in cases {
        let (during, after, _, _) = streamed_metrics_samples_engine(true, json!({}), restore).await;
        for row in [&during["requests"][0], &after["requests"][0]] {
            assert_eq!(
                (row["restore_kind"].as_str(), row["restore_label"].as_str(), row["restore_rows"].as_u64()),
                (Some(kind), Some(label), Some(rows)),
                "{restore:?}: {row:#}"
            );
        }
    }
}

/// `spec`: the per-source counters add up to the draft totals, the rows' totals match the
/// split, and `spec.step` holds the last step's growth.
#[tokio::test(flavor = "multi_thread")]
async fn metrics_spec_split_adds_up_to_the_draft_totals() {
    let (during, after, _, _) = streamed_metrics_samples().await;
    for m in [&during, &after] {
        let (l, k) = (&m["spec"]["learned"], &m["spec"]["lookup"]);
        let sum = |f: &str| l[f].as_u64().unwrap() + k[f].as_u64().unwrap();
        assert_eq!(sum("proposed"), m["draft_proposed"].as_u64().unwrap(), "{m:#}");
        assert_eq!(sum("accepted"), m["draft_accepted"].as_u64().unwrap());
        let rows = m["requests"].as_array().unwrap();
        let row_sum = |f: &str| rows.iter().map(|r| r[f].as_u64().unwrap()).sum::<u64>();
        assert_eq!(row_sum("proposed_draft_tokens"), sum("proposed"));
        assert_eq!(row_sum("accepted_draft_tokens"), sum("accepted"));
    }
    // The scripted engine: per round 1 learned round (3 proposed, 2 accepted), every second
    // round 1 lookup round (2, 1). Two steps before the park, six after the stream.
    let want = |r: u64| json!({"learned": {"proposed": 3 * r, "accepted": 2 * r, "rounds": r},
        "lookup": {"proposed": 2 * (r / 2), "accepted": r / 2, "rounds": r / 2}});
    let split = |m: &Value| json!({"learned": m["spec"]["learned"], "lookup": m["spec"]["lookup"]});
    assert_eq!(split(&during), want(2));
    assert_eq!(split(&after), want(6));
    // Step 2 added a learned and a lookup round; step 6 (round 6) likewise.
    assert_eq!(during["spec"]["step"], json!({"learned": {"proposed": 3, "accepted": 2, "rounds": 1},
        "lookup": {"proposed": 2, "accepted": 1, "rounds": 1}}));
    assert_eq!(after["spec"]["step"], during["spec"]["step"]);
    assert_eq!(after["health"], json!({"status": 200, "ok": true}));
    // Runtime flags carry the boot values next to the live ones.
    assert!(after["runtime_flags"]["boot"].is_object());
    assert_eq!(
        after["runtime_flags"]["boot"].as_object().unwrap().len(),
        after["runtime_flags"]["flags"].as_object().unwrap().len()
    );
}

/// Writes `ww-top/tests/fixtures/metrics-engine.json` from the engine's serializer (a finished
/// request plus an in-flight row; volatile values zeroed so the file only changes with the shape).
#[tokio::test(flavor = "multi_thread")]
#[ignore = "fixture writer: run after a /metrics shape change"]
async fn write_ww_top_engine_fixture() {
    let (during, mut after, _, _) = streamed_metrics_samples().await;
    let mut live = during["requests"][0].clone();
    live["id"] = json!("req_live");
    let mut done = after["requests"][0].clone();
    done["id"] = json!("req_done");
    for row in [&mut live, &mut done] {
        row["started_at"] = json!(1_765_295_012_000u64);
        row["ttft_ms"] = json!(12.5);
        row["prepare_ms"] = json!(0.75);
        row["tok_s_recent"] = json!(if row["phase"] == "done" { 0.0 } else { 61.25 });
        if !row["decode_ms"].is_null() {
            // finished_at - started_at - ttft_ms for the done row; a fixed small span for the live one.
            row["decode_ms"] = json!(if row["phase"] == "done" { 987.5 } else { 0.5 });
        }
    }
    done["finished_at"] = json!(1_765_295_013_000u64);
    after["requests"] = json!([live, done]);
    for (k, v) in [("uptime_s", json!(5025.5)), ("boot_time_s", json!(212.25)), ("ttft_ms_sum", json!(12.5))] {
        after[k] = v;
    }
    after["build"]["revision"] = json!("1ba724cea040");
    after["image"]["revision"] = json!("1ba724cea040");
    for k in ["p50", "p95", "max", "mean"] {
        after["step_time_ms"][k] = json!(18.5);
    }
    after["queue"]["wait_ms_p50"] = json!(0.25);
    after["queue"]["wait_ms_max"] = json!(0.5);
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/ww-top/tests/fixtures/metrics-engine.json");
    std::fs::write(path, serde_json::to_string_pretty(&after).unwrap() + "\n").unwrap();
}

/// An open-server default (`WW_METRICS_CLIENT_TAG` off): the row has no client identifier.
#[tokio::test(flavor = "multi_thread")]
async fn metrics_client_tag_is_null_when_disabled() {
    let (during, after, _, _) = streamed_metrics_samples_with(false).await;
    assert!(during["requests"][0]["client_tag"].is_null());
    assert!(after["requests"][0]["client_tag"].is_null());
}

#[test]
fn client_tag_default_follows_the_key() {
    // `ApiConfig::from_env`: switch_value("WW_METRICS_CLIENT_TAG", raw, key.is_some()).
    for (keyed, raw, want) in [(false, None, false), (true, None, true), (false, Some("1"), true), (true, Some("0"), false)] {
        assert_eq!(switch_value("WW_METRICS_CLIENT_TAG", raw, keyed).unwrap(), want, "{keyed} {raw:?}");
    }
    assert!(switch_value("WW_METRICS_CLIENT_TAG", Some("yes"), true).is_err());
}

/// `thinking_temperature`: the request row reports the thinking value in effect (null when off,
/// as in the sample above); the request field shows up during and after the stream.
#[tokio::test(flavor = "multi_thread")]
async fn metrics_row_reports_the_thinking_temperature() {
    let extra = json!({"thinking":{"type":"enabled","temperature":0.25}});
    let (during, after, _, stream) = streamed_metrics_samples_body(true, extra).await;
    assert_eq!(during["requests"][0]["thinking_temperature"], 0.25, "{during:#}");
    assert_eq!(after["requests"][0]["thinking_temperature"], 0.25);
    assert!(stream.contains("Hello"), "{stream}");
    let (_, off, _, _) = streamed_metrics_samples().await;
    assert!(off["requests"][0]["thinking_temperature"].is_null());
}

/// Per wire: Anthropic reads `thinking.temperature`, the OpenAI wires the top-level
/// `thinking_temperature` (the other spelling is ignored there, as any unknown field); a value
/// outside [0, 2] or not a number is a 400 `invalid_request_error` in the wire's error shape,
/// before admission.
#[tokio::test]
async fn thinking_temperature_fields_are_read_per_wire_and_range_checked() {
    let (state, mut jobs) = fixture();
    let body = |wire: Wire, value: Value| match wire {
        Wire::Anthropic => request(5, json!({"max_tokens":1,"thinking":{"type":"enabled","temperature":value}})),
        Wire::OpenAi => request(5, json!({"max_tokens":1,"thinking_temperature":value})),
        Wire::Responses => json!({"model":DEFAULT_MODEL_ID,"input":"x","max_output_tokens":1,
            "reasoning":{"effort":"none"},"thinking_temperature":value}),
    };
    for wire in [Wire::Anthropic, Wire::OpenAi, Wire::Responses] {
        for (value, want) in [(json!(0), Some(0.)), (json!(0.3), Some(0.3)), (json!(2), Some(2.)), (Value::Null, None)] {
            let prepared = prepare(body(wire, value.clone()), &state, false, wire).unwrap();
            assert_eq!(prepared.thinking_temperature, want, "{wire:?} {value}");
        }
        for bad in [json!(-0.1), json!(2.5), json!("0.3"), json!(true), json!({})] {
            let res = post(&state, wire, body(wire, bad.clone()), false).await;
            assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{wire:?} {bad}");
            assert_eq!(res.headers()["content-type"], "application/json");
            let data = json_body(res).await;
            assert_eq!(data["error"]["type"], "invalid_request_error", "{data}");
            let field = if wire == Wire::Anthropic { "thinking.temperature" } else { "thinking_temperature" };
            assert!(data["error"]["message"].as_str().unwrap().contains(&format!("{field} must be between 0 and 2")), "{data}");
            if wire == Wire::Anthropic {
                assert_eq!(data["type"], "error");
            } else {
                assert!(data["error"]["code"].is_null() && data["error"]["param"].is_null(), "{data}");
            }
            assert!(matches!(jobs.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
        }
    }
    // The other wire's spelling is not read.
    let anthropic = request(5, json!({"max_tokens":1,"thinking_temperature":0.3}));
    assert_eq!(prepare(anthropic, &state, false, Wire::Anthropic).unwrap().thinking_temperature, None);
    let openai = request(5, json!({"max_tokens":1,"thinking":{"type":"enabled","temperature":0.3}}));
    assert_eq!(prepare(openai, &state, false, Wire::OpenAi).unwrap().thinking_temperature, None);
}

/// `think_style` (OpenAI chat, Responses) / `thinking.style` (Anthropic): read per wire (the other
/// spelling is ignored), validated before admission (400 `invalid_request_error` in the wire's error
/// shape, also when the request does not think), reported only for a thinking request. The engine
/// flag is unset in the tests (none). `count` mode: the fixture window is 10 tokens.
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn think_style_fields_are_read_per_wire_and_validated() {
    use crate::think_style::Style;
    // The flag tests' lock: the flag (unset here, none) is part of what these requests resolve.
    let _flags = crate::runtime_flags::test_lock();
    let tok = super::conformance_tests::tokenizer();
    let (state, mut jobs) = super::conformance_tests::state_with(&tok, ApiConfig::default(), 4096);
    let body = |wire: Wire, value: Value, think: bool| {
        let kind = if think { "enabled" } else { "disabled" };
        let effort = if think { Value::Null } else { json!("none") };
        match wire {
            Wire::Anthropic => request(5, json!({"max_tokens":1,"reasoning_effort":null,
                "thinking":{"type":kind,"style":value}})),
            Wire::OpenAi => request(5, json!({"max_tokens":1,"think_style":value,"reasoning_effort":effort})),
            Wire::Responses => json!({"model":DEFAULT_MODEL_ID,"input":"x","max_output_tokens":1,
                "reasoning":{"effort":effort},"think_style":value}),
        }
    };
    let ids = |req: Value, wire: Wire| prepare(req, &state, true, wire).unwrap().ids;
    for wire in [Wire::Anthropic, Wire::OpenAi, Wire::Responses] {
        for (value, want) in [(json!("terse"), Style::Terse), (json!("none"), Style::None), (Value::Null, Style::None)] {
            let prepared = prepare(body(wire, value.clone(), true), &state, true, wire).unwrap();
            assert!(prepared.thinking, "{wire:?}");
            assert_eq!(prepared.think_style, Some(want), "{wire:?} {value}");
            let off = prepare(body(wire, value.clone(), false), &state, true, wire).unwrap();
            assert!(!off.thinking);
            assert_eq!(off.think_style, None, "{wire:?} {value}: not reported without thinking");
        }
        // Injected only when thinking: the prompt grows by the instruction's words.
        let plain = ids(body(wire, json!("none"), true), wire);
        let styled = ids(body(wire, json!("terse"), true), wire);
        let words = Style::Terse.text().split_whitespace().count();
        assert_eq!(styled.len(), plain.len() + words, "{wire:?}");
        assert_eq!(ids(body(wire, json!("terse"), false), wire), ids(body(wire, json!("none"), false), wire));
        for bad in [json!("verbose"), json!("Terse"), json!(1), json!(true), json!({})] {
            for think in [true, false] {
                let res = post(&state, wire, body(wire, bad.clone(), think), false).await;
                assert_eq!(res.status(), StatusCode::BAD_REQUEST, "{wire:?} {bad}");
                let data = json_body(res).await;
                assert_eq!(data["error"]["type"], "invalid_request_error", "{data}");
                let field = if wire == Wire::Anthropic { "thinking.style" } else { "think_style" };
                let msg = format!("{field} must be \"none\" or \"terse\"");
                assert!(data["error"]["message"].as_str().unwrap().contains(&msg), "{data}");
                if wire == Wire::Anthropic {
                    assert_eq!(data["type"], "error");
                }
                assert!(matches!(jobs.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
            }
        }
    }
    // Anthropic also reads a top-level think_style (LiteLLM's anthropic route forwards an OpenAI-format client's
    // extra field there); thinking.style wins. The OpenAI wires do not read thinking.style.
    let anthropic = request(5, json!({"max_tokens":1,"reasoning_effort":null,"think_style":"terse"}));
    assert_eq!(prepare(anthropic, &state, true, Wire::Anthropic).unwrap().think_style, Some(Style::Terse));
    let both = request(5, json!({"max_tokens":1,"reasoning_effort":null,"think_style":"terse",
        "thinking":{"type":"enabled","style":"none"}}));
    assert_eq!(prepare(both, &state, true, Wire::Anthropic).unwrap().think_style, Some(Style::None));
    let openai = request(5, json!({"max_tokens":1,"reasoning_effort":null,"thinking":{"type":"enabled","style":"terse"}}));
    assert_eq!(prepare(openai, &state, true, Wire::OpenAi).unwrap().think_style, Some(Style::None));
}

/// The engine's injection and a client that applied the style itself give the same prompt ids
/// (no double injection), on every wire's system-prompt spelling.
#[tokio::test]
async fn think_style_matches_the_client_side_spelling() {
    let _flags = crate::runtime_flags::test_lock();
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, ApiConfig::default(), 4096);
    let text = crate::think_style::Style::Terse.text();
    let styled = format!("{text}\n\nS");
    let ids = |req: Value, wire: Wire| prepare(req, &state, true, wire).unwrap().ids;
    let openai = |system: &str, style: &str| json!({"model":DEFAULT_MODEL_ID,"think_style":style,
        "messages":[{"role":"system","content":system},{"role":"user","content":"x x"}]});
    let anthropic = |system: &str, style: &str| json!({"model":DEFAULT_MODEL_ID,"max_tokens":1,
        "thinking":{"type":"enabled","style":style},"system":system,"messages":[{"role":"user","content":"x x"}]});
    let responses = |system: &str, style: &str| json!({"model":DEFAULT_MODEL_ID,"instructions":system,
        "think_style":style,"input":"x x"});
    let makers: [(Wire, &dyn Fn(&str, &str) -> Value); 3] =
        [(Wire::OpenAi, &openai), (Wire::Anthropic, &anthropic), (Wire::Responses, &responses)];
    for (wire, make) in makers {
        let engine = ids(make("S", "terse"), wire);
        assert_eq!(engine, ids(make(&styled, "none"), wire), "{wire:?}: engine == client spelling");
        assert_eq!(ids(make(&styled, "terse"), wire), engine, "{wire:?}: not doubled");
        assert_ne!(engine, ids(make("S", "none"), wire), "{wire:?}");
    }
}

/// `/metrics` `requests[].think_style`: the style in effect, null without thinking.
#[tokio::test(flavor = "multi_thread")]
async fn metrics_row_reports_the_think_style() {
    let extra = json!({"thinking":{"type":"enabled","style":"terse"}});
    let (during, after, _, _) = streamed_metrics_samples_body(true, extra).await;
    assert_eq!(during["requests"][0]["think_style"], "terse", "{during:#}");
    assert_eq!(after["requests"][0]["think_style"], "terse");
    let (_, plain, _, _) = streamed_metrics_samples().await;
    assert_eq!(plain["requests"][0]["think_style"], "none");
    let (_, off, _, _) = streamed_metrics_samples_body(true, json!({"thinking":{"type":"disabled"}})).await;
    assert!(off["requests"][0]["think_style"].is_null(), "{off:#}");
}
