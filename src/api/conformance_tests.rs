//! Wire conformance: drive the full `router(state)` with the scripted
//! `TestEngine` (CPU only) and check the shapes clients parse.
use super::tests::TestEngine;
use super::*;
use axum::body::{to_bytes, Body};
use tokenizers::{
    decoders::fuse::Fuse, models::wordlevel::WordLevel,
    pre_tokenizers::whitespace::WhitespaceSplit, AddedToken,
};
use tower::ServiceExt;

pub(super) const KEY: &str = "conformance-key";
const WINDOW: usize = 4096;

/// Output pieces the scripted engine emits (one token each).
const PIECES: &[&str] = &[
    "Let",
    " me",
    " think.",
    "</think>",
    "Hello",
    " world.",
    "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
    // Review M3: a calls block whose JSON value does not parse, and one the
    // output leaves open (end of sequence inside it).
    BAD_CALL,
    TRUNCATED_CALL,
    // A trailing blank line (`Script::TrailingBlankLine`).
    "\n\n",
    // One calls block with three invokes, the third repeating a parameter (`Script::Parallel`).
    PARALLEL_CALLS,
    // What the model writes after a forced tool choice's seed (`Script::ForcedNamed`, `ForcedRequired`).
    FORCED_NAMED_REST,
    FORCED_REQUIRED_REST,
];
/// The model's continuation after the seed of a tool choice naming `get_weather` (the prompt ends
/// in `<｜DSML｜ invoke name="get_weather">\n`, src/chat.rs `ToolSeed`).
pub(super) const FORCED_NAMED_REST: &str = "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
/// The continuation after the seed of `required` / `any` (the prompt ends in `<｜DSML｜ calls>\n`).
pub(super) const FORCED_REQUIRED_REST: &str = "<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
/// Three invokes in one calls block (parallel tool calls); the third writes `city` twice with
/// the same value, as the 2026-12-16 production block did (src/api/tool_call_tests.rs).
pub(super) const PARALLEL_CALLS: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_time\">\n<｜DSML｜ parameter name=\"zone\" string=\"true\">UTC</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"hours\" string=\"false\">24</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Rome</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"city\" string=\"true\">Rome</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
pub(super) const BAD_CALL: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"false\">{Paris</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
pub(super) const TRUNCATED_CALL: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Par";
const SPECIAL: &[&str] = &[
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜System｜>",
    "<｜Assistant｜>",
    "<think>",
    "｜DSML｜",
];

pub(super) fn tokenizer() -> Tokenizer {
    let mut vocab: std::collections::HashMap<String, u32> =
        [("x".to_string(), 0), ("[UNK]".to_string(), 1)].into_iter().collect();
    for (i, piece) in PIECES.iter().enumerate() {
        vocab.insert((*piece).into(), 2 + i as u32);
    }
    let mut tokenizer = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab.into_iter().collect())
            .unk_token("[UNK]".into())
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(WhitespaceSplit));
    tokenizer.with_decoder(Some(Fuse::new()));
    // "</think>" is both a scripted output piece and a template control token.
    tokenizer.add_special_tokens(&[AddedToken::from("</think>", true)]);
    for control in SPECIAL {
        tokenizer.add_special_tokens(&[AddedToken::from(*control, true)]);
    }
    tokenizer
}
fn piece(t: &Tokenizer, s: &str) -> u32 {
    t.token_to_id(s).unwrap()
}

/// What the scripted engine answers.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Script {
    /// Reasoning, text and one tool call.
    Tool,
    /// Reasoning and text only.
    Text,
    /// Reasoning, text and a calls block that does not parse (`BAD_CALL`).
    BadTool,
    /// Reasoning, text and an unterminated calls block (`TRUNCATED_CALL`).
    TruncatedTool,
    /// Reasoning, text and a final blank line (the possible start of a calls
    /// marker, so a `"\n\n"` stop is held back until the output ends).
    TrailingBlankLine,
    /// Reasoning, text and one calls block with three invokes (`PARALLEL_CALLS`).
    Parallel,
    /// The rest of a call after a named tool choice's seed (`FORCED_NAMED_REST`).
    ForcedNamed,
    /// The rest of a calls block after a `required` / `any` seed (`FORCED_REQUIRED_REST`).
    ForcedRequired,
}
pub(super) struct Engine {
    pub script: Script,
    /// Restored prefix tokens reported at admission.
    pub reused: usize,
    /// Context window of the server under test.
    pub window: usize,
}
impl Default for Engine {
    fn default() -> Self {
        Self { script: Script::Tool, reused: 0, window: WINDOW }
    }
}

pub(super) fn state_with(
    tokenizer: &Tokenizer,
    config: ApiConfig,
    window: usize,
) -> (Arc<ServerState>, mpsc::Receiver<Job>) {
    let mut plain = tokenizer.clone();
    plain.with_added_vocabulary(AddedVocabulary::new());
    let (queue, jobs) = mpsc::channel(8);
    // One liveness for `/health` and the scheduler (as in `serve`).
    let metrics: Arc<Mutex<Metrics>> = Default::default();
    let liveness = metrics.lock().unwrap().liveness.clone();
    (
        Arc::new(ServerState {
            tokenizer: Arc::new(tokenizer.clone()),
            plain,
            fast: None,
            text_cache: None,
            context: window,
            queue,
            metrics,
            config,
            encoders: Arc::new(Semaphore::new(8)),
            swap: SwapStore::new(0, 0, None).unwrap(),
            liveness,
        }),
        jobs,
    )
}

/// One response, fully read.
pub(super) struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: String,
}
impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_str(&self.body).unwrap_or_else(|e| panic!("{e}: {}", self.body))
    }
    /// SSE frames as (event name, data); data is JSON or the raw string.
    pub fn events(&self) -> Vec<(Option<String>, Value)> {
        let mut out = vec![];
        for frame in self.body.split("\n\n") {
            let mut name = None;
            let mut data = vec![];
            for line in frame.lines() {
                if let Some(v) = line.strip_prefix("event: ").or(line.strip_prefix("event:")) {
                    name = Some(v.trim().to_string());
                } else if let Some(v) = line.strip_prefix("data: ").or(line.strip_prefix("data:")) {
                    data.push(v);
                }
            }
            if data.is_empty() {
                continue;
            }
            let data = data.join("\n");
            let value = serde_json::from_str(&data).unwrap_or(Value::String(data));
            out.push((name, value));
        }
        out
    }
}

/// Send one request through a fresh router + scheduler and read the reply.
pub(super) async fn call(engine: Engine, method: &str, path: &str, body: Option<Value>, auth: bool) -> Reply {
    let config = ApiConfig { key: Some(KEY.into()), ..ApiConfig::default() };
    let mut req = axum::http::Request::builder().method(method).uri(path);
    if auth {
        req = req.header("authorization", format!("Bearer {KEY}"));
    }
    call_with(engine, config, req, body).await
}

/// `call` with an explicit server config and request builder (headers).
pub(super) async fn call_with(
    engine: Engine,
    config: ApiConfig,
    req: axum::http::request::Builder,
    body: Option<Value>,
) -> Reply {
    let tok = tokenizer();
    let (state, jobs) = state_with(&tok, config, engine.window);
    let script = match engine.script {
        Script::Tool => PIECES[..7].iter().map(|p| piece(&tok, p)).collect(),
        Script::Text => PIECES[..6].iter().map(|p| piece(&tok, p)).collect(),
        Script::BadTool => PIECES[..6].iter().chain([&BAD_CALL]).map(|p| piece(&tok, p)).collect(),
        Script::TruncatedTool => PIECES[..6].iter().chain([&TRUNCATED_CALL]).map(|p| piece(&tok, p)).collect(),
        Script::TrailingBlankLine => PIECES[..6].iter().chain([&"\n\n"]).map(|p| piece(&tok, p)).collect(),
        Script::Parallel => PIECES[..6].iter().chain([&PARALLEL_CALLS]).map(|p| piece(&tok, p)).collect(),
        Script::ForcedNamed => vec![piece(&tok, FORCED_NAMED_REST)],
        Script::ForcedRequired => vec![piece(&tok, FORCED_REQUIRED_REST)],
    };
    let handle = tokio::runtime::Handle::current();
    let metrics = Arc::new(Mutex::new(Metrics::default()));
    let worker = {
        let tok = tok.clone();
        let metrics = metrics.clone();
        std::thread::spawn(move || {
            let mut engine = TestEngine { script, reused: engine.reused, ..Default::default() };
            let limits = Limits { resident: 2, live: 8, quantum: 32 };
            scheduler::schedule(&mut engine, &tok, jobs, limits, &metrics, &handle);
        })
    };
    let req = match body {
        Some(b) => req
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&b).unwrap())),
        None => req.body(Body::empty()),
    }
    .unwrap();
    let response = router(state).oneshot(req).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), 1 << 20).await.unwrap();
    tokio::task::spawn_blocking(move || worker.join().unwrap()).await.unwrap();
    Reply { status, headers, body: String::from_utf8(bytes.to_vec()).unwrap() }
}

pub(super) fn tools_openai() -> Value {
    json!([{"type":"function","function":{"name":"get_weather","description":"Weather",
        "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])
}
pub(super) fn tools_anthropic() -> Value {
    json!([{"name":"get_weather","description":"Weather",
        "input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}])
}
pub(super) fn openai_body(model: &str, stream: bool) -> Value {
    json!({"model":model,"stream":stream,"stream_options":{"include_usage":true},"max_tokens":64,
        "tools":tools_openai(),"messages":[{"role":"user","content":"x x"}]})
}
pub(super) fn anthropic_body(model: &str, stream: bool) -> Value {
    json!({"model":model,"stream":stream,"max_tokens":64,"tools":tools_anthropic(),
        "messages":[{"role":"user","content":"x x"}]})
}

/// Replace per-response values (ids, timestamps) with placeholders.
pub(super) fn normalize(v: &mut Value) {
    match v {
        Value::Object(map) => {
            for (k, val) in map.iter_mut() {
                match k.as_str() {
                    "id" | "item_id" | "call_id" | "first_id" | "last_id" if val.is_string() => {
                        *val = json!("<id>")
                    }
                    "created" | "created_at" if !val.is_null() => *val = json!(0),
                    _ => normalize(val),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(normalize),
        _ => {}
    }
}

/// The OpenAI chat and Anthropic shapes on the canonical id, as served
/// before the direct-API work (`testdata/legacy_shapes.json`).
async fn legacy_shapes() -> Value {
    let model = "DeepSeek V4.1 Flash";
    let mut out = serde_json::Map::new();
    for (name, path, body) in [
        ("openai", "/v1/chat/completions", openai_body(model, false)),
        ("openai_stream", "/v1/chat/completions", openai_body(model, true)),
        ("anthropic", "/v1/messages", anthropic_body(model, false)),
        ("anthropic_stream", "/v1/messages", anthropic_body(model, true)),
        ("count_tokens", "/v1/messages/count_tokens", anthropic_body(model, false)),
    ] {
        let reply = call(Engine::default(), "POST", path, Some(body), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{name}: {}", reply.body);
        let mut value = if name.ends_with("stream") {
            json!(reply
                .events()
                .into_iter()
                .map(|(event, data)| json!({"event":event,"data":data}))
                .collect::<Vec<_>>())
        } else {
            reply.json()
        };
        normalize(&mut value);
        out.insert(name.into(), value);
    }
    let reply = call(Engine::default(), "GET", "/v1/models", None, true).await;
    let mut models = reply.json();
    normalize(&mut models);
    out.insert("models".into(), models);
    Value::Object(out)
}

/// Writes `testdata/legacy_shapes.json`; run once on the pre-change tree.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "golden capture: run on the pre-change tree only"]
async fn capture_legacy_shapes() {
    let shapes = legacy_shapes().await;
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/api/testdata/legacy_shapes.json");
    std::fs::create_dir_all(std::path::Path::new(path).parent().unwrap()).unwrap();
    std::fs::write(path, serde_json::to_string_pretty(&shapes).unwrap() + "\n").unwrap();
}

fn post_body(path: &str) -> axum::http::request::Builder {
    axum::http::Request::builder()
        .method("POST")
        .uri(path)
        .header("authorization", format!("Bearer {KEY}"))
}
pub(super) fn responses_body(model: &str, stream: bool) -> Value {
    json!({"model":model,"stream":stream,"max_output_tokens":64,"instructions":"Be brief.",
        "tools":[{"type":"function","name":"get_weather","description":"Weather",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}}}}],
        "input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"x x"}]}]})
}
pub(super) fn names(events: &[(Option<String>, Value)]) -> Vec<String> {
    events.iter().map(|(name, data)| name.clone().unwrap_or_else(|| {
        data["type"].as_str().map(str::to_owned).unwrap_or_else(|| "data".into())
    })).collect()
}

/// `legacy` is contained in `new`: same scalars, every legacy key present.
fn contained(legacy: &Value, new: &Value, at: &str) {
    match (legacy, new) {
        (Value::Object(l), Value::Object(n)) => {
            for (k, v) in l {
                let next = n.get(k).unwrap_or_else(|| panic!("{at}.{k} missing in {new}"));
                contained(v, next, &format!("{at}.{k}"));
            }
        }
        (Value::Array(l), Value::Array(n)) => {
            assert_eq!(l.len(), n.len(), "{at}: array length");
            for (i, (l, n)) in l.iter().zip(n).enumerate() {
                contained(l, n, &format!("{at}[{i}]"));
            }
        }
        _ => assert_eq!(legacy, new, "{at}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn canonical_id_openai_and_anthropic_shapes_match_the_legacy_golden() {
    let legacy: Value = serde_json::from_str(include_str!("testdata/legacy_shapes.json")).unwrap();
    let mut now = legacy_shapes().await;
    // Additive: the Anthropic stream gains `ping` after `message_start`;
    // `/v1/models` lists the aliases after the canonical id.
    let stream = now["anthropic_stream"].as_array_mut().unwrap();
    assert_eq!(stream[1]["event"], "ping");
    stream.remove(1);
    let models = now["models"]["data"].as_array_mut().unwrap();
    assert_eq!(models.len(), 5);
    models.truncate(1);
    contained(&legacy, &now, "");
    // Canonical id still echoed and listed first.
    let reply = call(Engine::default(), "GET", "/v1/models", None, true).await;
    assert_eq!(reply.json()["data"][0]["id"], DEFAULT_MODEL_ID);
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_chat_non_stream_and_stream_carry_usage_details_and_cached_tokens() {
    let engine = || Engine { reused: 5, ..Engine::default() };
    let reply = call(engine(), "POST", "/v1/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, false)), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let v = reply.json();
    assert_eq!(v["object"], "chat.completion");
    assert!(v["id"].as_str().unwrap().starts_with("chatcmpl-"));
    let msg = &v["choices"][0]["message"];
    assert_eq!((msg["content"].as_str(), msg["reasoning_content"].as_str()), (Some("Hello world."), Some("Let me think.")));
    assert_eq!(msg["tool_calls"][0]["function"]["arguments"], "{\"city\":\"Paris\"}");
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let u = &v["usage"];
    let prompt = u["prompt_tokens"].as_u64().unwrap();
    assert_eq!(u["completion_tokens"], 8);
    assert_eq!(u["total_tokens"], prompt + 8);
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 5);
    assert_eq!(u["completion_tokens_details"]["reasoning_tokens"], 4);
    assert_eq!((u["prompt_cache_hit_tokens"].as_u64(), u["prompt_cache_miss_tokens"].as_u64()), (Some(5), Some(prompt - 5)));

    let reply = call(engine(), "POST", "/v1/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, true)), true).await;
    let events = reply.events();
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let usage = &events[events.len() - 2].1;
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 5);
    let finish = &events[events.len() - 3].1;
    assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(events[0].1["choices"][0]["delta"], json!({"role":"assistant","content":""}));
}

#[tokio::test(flavor = "multi_thread")]
async fn anthropic_stream_pings_after_message_start_and_reports_cache_reads() {
    let reply = call(Engine { reused: 7, ..Engine::default() }, "POST", "/v1/messages",
        Some(anthropic_body(DEFAULT_MODEL_ID, true)), true).await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.headers["request-id"].to_str().unwrap().starts_with("req_"));
    assert_eq!(reply.headers["request-id"], reply.headers["x-request-id"]);
    let events = reply.events();
    assert_eq!(
        names(&events),
        ["message_start", "ping", "content_block_start", "content_block_delta", "content_block_delta",
         "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta",
         "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta",
         "content_block_stop", "message_delta", "message_stop"]
    );
    let start = &events[0].1["message"]["usage"];
    let total = start["input_tokens"].as_u64().unwrap() + 7;
    assert_eq!(start["cache_read_input_tokens"], 7);
    assert_eq!(start["cache_creation_input_tokens"], 0);
    let delta = &events[14].1;
    assert_eq!(delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(delta["usage"]["output_tokens"], 8);
    assert_eq!(delta["usage"]["input_tokens"].as_u64().unwrap() + 7, total);
    assert_eq!(delta["usage"]["cache_read_input_tokens"], 7);

    let reply = call(Engine { reused: 7, ..Engine::default() }, "POST", "/v1/messages",
        Some(anthropic_body(DEFAULT_MODEL_ID, false)), true).await;
    let v = reply.json();
    assert_eq!(v["usage"]["cache_read_input_tokens"], 7);
    assert_eq!(v["usage"]["input_tokens"].as_u64().unwrap() + 7, total);
    assert_eq!(v["content"][2]["type"], "tool_use");
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_non_stream_returns_reasoning_message_and_function_call_items() {
    let reply = call(Engine { reused: 3, ..Engine::default() }, "POST", "/v1/responses",
        Some(responses_body("deepseek-flash", false)), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let v = reply.json();
    assert_eq!((v["object"].as_str(), v["status"].as_str(), v["model"].as_str()),
        (Some("response"), Some("completed"), Some("deepseek-flash")));
    assert!(v["id"].as_str().unwrap().starts_with("resp_"));
    let out = v["output"].as_array().unwrap();
    assert_eq!(out.iter().map(|i| i["type"].as_str().unwrap()).collect::<Vec<_>>(),
        ["reasoning", "message", "function_call"]);
    assert_eq!(out[0]["summary"], json!([]));
    assert!(out[0].get("encrypted_content").is_none());
    assert_eq!(out[0]["content"][0], json!({"type":"reasoning_text","text":"Let me think."}));
    assert_eq!(out[1]["content"][0]["type"], "output_text");
    assert_eq!(out[1]["content"][0]["text"], "Hello world.");
    assert_eq!((out[2]["name"].as_str(), out[2]["arguments"].as_str()), (Some("get_weather"), Some("{\"city\":\"Paris\"}")));
    assert!(out[2]["call_id"].as_str().unwrap().starts_with("call-resp_"));
    assert!(out[2]["id"].as_str().unwrap().starts_with("fc_"));
    let u = &v["usage"];
    assert_eq!(u["input_tokens_details"]["cached_tokens"], 3);
    assert_eq!(u["output_tokens"], 8);
    assert_eq!(u["output_tokens_details"]["reasoning_tokens"], 4);
    assert_eq!(u["total_tokens"], u["input_tokens"].as_u64().unwrap() + 8);
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_stream_events_follow_the_codex_order_with_sequence_numbers() {
    let reply = call(Engine::default(), "POST", "/responses", Some(responses_body(DEFAULT_MODEL_ID, true)), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let events = reply.events();
    assert_eq!(
        names(&events),
        ["response.created", "response.in_progress",
         "response.output_item.added", "response.reasoning_text.delta", "response.reasoning_text.delta",
         "response.reasoning_text.delta", "response.reasoning_text.done", "response.output_item.done",
         "response.output_item.added", "response.content_part.added", "response.output_text.delta",
         "response.output_text.delta", "response.output_text.done", "response.content_part.done",
         "response.output_item.done", "response.output_item.added", "response.function_call_arguments.delta",
         "response.function_call_arguments.done", "response.output_item.done", "response.completed"]
    );
    for (i, (name, data)) in events.iter().enumerate() {
        assert_eq!(data["sequence_number"], i as u64);
        assert_eq!(data["type"].as_str(), name.as_deref());
    }
    assert!(events.iter().all(|(_, d)| d != "[DONE]"));
    assert_eq!(events[0].1["response"]["status"], "in_progress");
    assert_eq!(events[0].1["response"]["output"], json!([]));
    let done = &events[19].1["response"];
    assert_eq!(done["status"], "completed");
    assert_eq!(done["output"].as_array().unwrap().len(), 3);
    // Item ids agree between the item events and the deltas.
    let message_id = &events[8].1["item"]["id"];
    assert_eq!(&events[10].1["item_id"], message_id);
    assert_eq!(events[14].1["item"]["content"][0]["text"], "Hello world.");
    assert_eq!(events[17].1["arguments"], "{\"city\":\"Paris\"}");
    assert_eq!(events[18].1["item"]["status"], "completed");
}

#[tokio::test(flavor = "multi_thread")]
async fn deepseek_style_paths_serve_the_same_wires() {
    for (path, body, kind) in [
        ("/chat/completions", openai_body("deepseek-v4-flash", false), "chat.completion"),
        ("/anthropic/v1/messages", anthropic_body("deepseek-v4-flash", false), "message"),
    ] {
        let reply = call(Engine::default(), "POST", path, Some(body), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        let v = reply.json();
        assert_eq!(v["model"], "deepseek-v4-flash");
        assert!(v["object"] == kind || v["type"] == kind, "{path}: {v}");
    }
    let reply = call(Engine::default(), "POST", "/anthropic/v1/messages/count_tokens",
        Some(anthropic_body("deepseek-flash", false)), true).await;
    assert!(reply.json()["input_tokens"].as_u64().unwrap() > 0);
    let reply = call(Engine::default(), "GET", "/models", None, true).await;
    assert_eq!(reply.json()["object"], "list");
}

/// Once a model is open, every `/v1/models` entry names its pack under `metadata.model_pack`;
/// the id and the SDK fields stay as they are (no pack: no `metadata`, the shape before).
#[test]
fn model_entries_carry_the_pack_without_changing_the_id() {
    let info = crate::pack::identify(
        include_bytes!("../../tests/fixtures/pack/1214/config.json"),
        include_bytes!("../../tests/fixtures/pack/1214/model.safetensors.index.json"),
    )
    .unwrap();
    let plain = model_entry_with(DEFAULT_MODEL_ID, None);
    assert!(plain.get("metadata").is_none());
    let entry = model_entry_with(DEFAULT_MODEL_ID, Some(&info));
    assert_eq!((entry["id"].as_str(), entry["display_name"].as_str()), (Some(DEFAULT_MODEL_ID), Some(DEFAULT_MODEL_ID)));
    assert_eq!(entry["metadata"]["model_pack"]["pack"], "1214");
    assert_eq!(entry["metadata"]["model_pack"]["fingerprint"], info.fingerprint.as_str());
    let mut without = entry.clone();
    without.as_object_mut().unwrap().remove("metadata");
    assert_eq!(without, plain);
}

#[tokio::test(flavor = "multi_thread")]
async fn models_list_satisfies_openai_and_anthropic_clients() {
    let v = call(Engine::default(), "GET", "/v1/models", None, true).await.json();
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, [DEFAULT_MODEL_ID, "deepseek-flash", "deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"]);
    assert_eq!((v["has_more"].as_bool(), v["first_id"].as_str(), v["last_id"].as_str()),
        (Some(false), Some(DEFAULT_MODEL_ID), Some("deepseek-reasoner")));
    for m in v["data"].as_array().unwrap() {
        for key in ["id", "object", "type", "created", "created_at", "display_name", "owned_by"] {
            assert!(m.get(key).is_some(), "{key} missing in {m}");
        }
        assert_eq!((m["object"].as_str(), m["type"].as_str()), (Some("model"), Some("model")));
    }
    let one = call(Engine::default(), "GET", "/v1/models/DeepSeek%20V4.1%20Flash", None, true).await;
    assert_eq!(one.json()["id"], DEFAULT_MODEL_ID);
    let missing = call(Engine::default(), "GET", "/v1/models/gpt-5", None, true).await;
    assert_eq!(missing.status, StatusCode::NOT_FOUND);
    assert_eq!(missing.json()["error"]["code"], "model_not_found");
    let missing = call(Engine::default(), "GET", "/anthropic/v1/models/gpt-5", None, true).await;
    assert_eq!(missing.json()["error"]["type"], "not_found_error");
    // `*` accepts any id but is never listed.
    let any = ApiConfig { key: Some(KEY.into()), any_model: true, aliases: vec![], ..ApiConfig::default() };
    let v = call_with(Engine::default(), any.clone(),
        axum::http::Request::builder().uri("/v1/models").header("x-api-key", KEY), None).await.json();
    assert_eq!(v["data"].as_array().unwrap().len(), 1);
    let one = call_with(Engine::default(), any,
        axum::http::Request::builder().uri("/models/anything").header("x-api-key", KEY), None).await;
    assert_eq!(one.json()["id"], "anything");
}

#[tokio::test(flavor = "multi_thread")]
async fn requested_alias_is_echoed_and_unknown_ids_are_404_in_each_wire_shape() {
    for (path, body) in [
        ("/v1/chat/completions", openai_body("deepseek-flash", false)),
        ("/v1/messages", anthropic_body("deepseek-flash", false)),
        ("/v1/responses", responses_body("deepseek-flash", false)),
    ] {
        let reply = call(Engine::default(), "POST", path, Some(body.clone()), true).await;
        assert_eq!(reply.json()["model"], "deepseek-flash", "{path}");
        let mut unknown = body;
        unknown["model"] = json!("claude-sonnet-4-5");
        let reply = call(Engine::default(), "POST", path, Some(unknown.clone()), true).await;
        assert_eq!(reply.status, StatusCode::NOT_FOUND, "{path}");
        let v = reply.json();
        if path == "/v1/messages" {
            assert_eq!(v["type"], "error");
            assert_eq!(v["error"]["type"], "not_found_error");
        } else {
            assert_eq!(v["error"], json!({"message":v["error"]["message"],"type":"invalid_request_error",
                "param":"model","code":"model_not_found"}));
        }
        assert!(v["error"]["message"].as_str().unwrap().contains("claude-sonnet-4-5"));
        // `*` accepts it and echoes it.
        let any = ApiConfig { key: Some(KEY.into()), any_model: true, ..ApiConfig::default() };
        let reply = call_with(Engine::default(), any, post_body(path), Some(unknown.clone())).await;
        assert_eq!(reply.json()["model"], "claude-sonnet-4-5", "{path}");
        unknown.as_object_mut().unwrap().remove("model");
        let reply = call(Engine::default(), "POST", path, Some(unknown), true).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn deepseek_chat_defaults_to_no_thinking_and_reasoner_always_thinks() {
    let mut body = openai_body("deepseek-chat", false);
    let v = call(Engine { script: Script::Text, ..Engine::default() }, "POST", "/v1/chat/completions", Some(body.clone()), true).await.json();
    // Not thinking: the scripted reasoning arrives as plain text.
    assert!(v["choices"][0]["message"].get("reasoning_content").is_none(), "{v}");
    body["thinking"] = json!({"type":"enabled"});
    let v = call(Engine { script: Script::Text, ..Engine::default() }, "POST", "/v1/chat/completions", Some(body), true).await.json();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "Let me think.");
    let mut body = openai_body("deepseek-reasoner", false);
    body["thinking"] = json!({"type":"disabled"});
    let v = call(Engine { script: Script::Text, ..Engine::default() }, "POST", "/v1/chat/completions", Some(body), true).await.json();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "Let me think.");
}

#[tokio::test(flavor = "multi_thread")]
async fn unknown_paths_and_methods_answer_json_in_the_path_wire() {
    for (method, path, status, anthropic) in [
        ("GET", "/v1/nope", StatusCode::NOT_FOUND, false),
        ("POST", "/anthropic/v1/nope", StatusCode::NOT_FOUND, true),
        ("GET", "/v1/chat/completions", StatusCode::METHOD_NOT_ALLOWED, false),
        ("GET", "/v1/messages", StatusCode::METHOD_NOT_ALLOWED, true),
        ("DELETE", "/responses", StatusCode::METHOD_NOT_ALLOWED, false),
    ] {
        let reply = call(Engine::default(), method, path, None, true).await;
        assert_eq!(reply.status, status, "{method} {path}");
        assert_eq!(reply.headers["content-type"], "application/json");
        assert!(reply.headers.contains_key("request-id"));
        let v = reply.json();
        if anthropic {
            assert_eq!(v["type"], "error", "{v}");
        } else {
            assert!(v["error"]["message"].is_string(), "{v}");
        }
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn media_blocks_become_placeholders_and_server_tool_history_is_skipped() {
    let mut body = anthropic_body(DEFAULT_MODEL_ID, false);
    body["messages"] = json!([
        {"role":"user","content":[{"type":"text","text":"x"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
            {"type":"document","source":{"type":"text","data":"x"}}]},
        {"role":"assistant","content":[{"type":"redacted_thinking","data":"opaque"},
            {"type":"server_tool_use","id":"srv","name":"web_search","input":{"query":"x"}},
            {"type":"web_search_tool_result","tool_use_id":"srv","content":[]},
            {"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"x"}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[
            {"type":"text","text":"x"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}]);
    let reply = call(Engine::default(), "POST", "/v1/messages", Some(body), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["messages"] = json!([{"role":"user","content":[{"type":"text","text":"x"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]);
    let reply = call(Engine::default(), "POST", "/v1/chat/completions", Some(body), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    body["input"][0]["content"] = json!([{"type":"input_text","text":"x"},{"type":"input_image","image_url":"data:,"}]);
    let reply = call(Engine::default(), "POST", "/v1/responses", Some(body), true).await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
}

#[tokio::test(flavor = "multi_thread")]
async fn server_tools_are_rejected_by_default_and_dropped_on_request() {
    let mut anthropic = anthropic_body(DEFAULT_MODEL_ID, false);
    anthropic["tools"].as_array_mut().unwrap().push(json!({"type":"web_search_20250305","name":"web_search","max_uses":5}));
    let mut responses = responses_body(DEFAULT_MODEL_ID, false);
    responses["tools"].as_array_mut().unwrap().push(json!({"type":"web_search"}));
    let mut openai = openai_body(DEFAULT_MODEL_ID, false);
    openai["tools"].as_array_mut().unwrap().push(json!({"type":"custom","custom":{"name":"x"}}));
    for (path, body, ty) in [
        ("/v1/messages", anthropic, "web_search_20250305"),
        ("/v1/responses", responses, "web_search"),
        ("/v1/chat/completions", openai, "custom"),
    ] {
        let reply = call(Engine::default(), "POST", path, Some(body.clone()), true).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}");
        let message = reply.json()["error"]["message"].as_str().unwrap().to_owned();
        assert!(message.contains(ty) && message.contains("WW_DROP_UNSUPPORTED_TOOLS"), "{message}");
        if path == "/v1/messages" {
            assert!(message.contains("LiteLLM"), "{message}");
        }
        let drop = ApiConfig { key: Some(KEY.into()), drop_unsupported_tools: true, ..ApiConfig::default() };
        let reply = call_with(Engine::default(), drop, post_body(path), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        assert_eq!(reply.headers["x-ww-dropped-tools"], ty);
    }
}

/// Until 2026-12-16 a forced tool choice got a 400 ("no constrained tool sampler"); it is served
/// now by seeding the assistant turn (src/api/tool_call_tests.rs). A tool choice the server cannot
/// serve still gets a 400 with an explanation.
#[tokio::test(flavor = "multi_thread")]
async fn unsupported_tool_choice_is_refused_with_an_explanation() {
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["tool_choice"] = json!({"type":"allowed_tools","mode":"auto","tools":[]});
    let reply = call(Engine::default(), "POST", "/v1/chat/completions", Some(body), true).await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let message = reply.json()["error"]["message"].as_str().unwrap().to_owned();
    assert!(message.contains("tool_choice") && message.contains("\"auto\""), "{message}");
}

#[tokio::test(flavor = "multi_thread")]
async fn context_overflow_per_wire_including_the_responses_stream_failure() {
    let long = "x ".repeat(WINDOW + 10);
    let mut openai = openai_body(DEFAULT_MODEL_ID, true);
    openai["messages"][0]["content"] = json!(long);
    let mut anthropic = anthropic_body(DEFAULT_MODEL_ID, true);
    anthropic["messages"][0]["content"] = json!(long);
    let mut responses = responses_body(DEFAULT_MODEL_ID, false);
    responses["input"] = json!(long);
    for (path, body) in [("/v1/chat/completions", &openai), ("/v1/messages", &anthropic), ("/v1/responses", &responses)] {
        let reply = call(Engine::default(), "POST", path, Some(body.clone()), true).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}");
        let v = reply.json();
        assert!(v["error"]["message"].as_str().unwrap().contains("maximum context length"));
        if path != "/v1/messages" {
            assert_eq!(v["error"]["code"], "context_length_exceeded");
        }
    }
    assert_eq!(call(Engine::default(), "POST", "/v1/responses", Some(responses.clone()), true).await
        .json()["error"]["param"], "input");
    responses["stream"] = json!(true);
    let reply = call(Engine::default(), "POST", "/v1/responses", Some(responses.clone()), true).await;
    assert_eq!(reply.status, StatusCode::OK);
    let events = reply.events();
    assert_eq!(names(&events), ["response.created", "response.failed"]);
    let failed = &events[1].1["response"];
    assert_eq!((failed["status"].as_str(), failed["error"]["code"].as_str()), (Some("failed"), Some("context_length_exceeded")));
    responses["input"] = json!("x x");
    responses["max_output_tokens"] = json!(WINDOW as u64 + 1);
    let v = call(Engine::default(), "POST", "/v1/responses", Some({ let mut b = responses.clone(); b["stream"] = json!(false); b }), true).await.json();
    assert_eq!(v["error"]["param"], "max_output_tokens");
}

#[tokio::test(flavor = "multi_thread")]
async fn openai_wires_default_to_the_window_and_honour_ww_default_max_tokens() {
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body.as_object_mut().unwrap().remove("max_tokens");
    let reply = call(Engine::default(), "POST", "/v1/chat/completions", Some(body.clone()), true).await;
    assert_eq!(reply.json()["choices"][0]["finish_reason"], "tool_calls");
    let capped = ApiConfig { key: Some(KEY.into()), default_max_tokens: Some(2), ..ApiConfig::default() };
    let reply = call_with(Engine::default(), capped.clone(), post_body("/v1/chat/completions"), Some(body)).await;
    let v = reply.json();
    assert_eq!((v["choices"][0]["finish_reason"].as_str(), v["usage"]["completion_tokens"].as_u64()), (Some("length"), Some(2)));
    let mut responses = responses_body(DEFAULT_MODEL_ID, false);
    responses.as_object_mut().unwrap().remove("max_output_tokens");
    let v = call_with(Engine::default(), capped, post_body("/v1/responses"), Some(responses)).await.json();
    assert_eq!((v["status"].as_str(), v["incomplete_details"]["reason"].as_str()), (Some("incomplete"), Some("max_output_tokens")));
}

#[tokio::test(flavor = "multi_thread")]
async fn auth_is_open_without_a_key_and_enforced_per_wire_with_one() {
    let routes: &[(&str, &str, Option<Value>, bool)] = &[
        ("GET", "/v1/models", None, false),
        ("GET", "/models", None, false),
        ("GET", "/metrics", None, false),
        ("POST", "/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, false)), true),
        ("POST", "/anthropic/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, false)), true),
        ("POST", "/v1/messages/count_tokens", Some(anthropic_body(DEFAULT_MODEL_ID, false)), true),
        ("POST", "/v1/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, false)), false),
        ("POST", "/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, false)), false),
        ("POST", "/v1/responses", Some(responses_body(DEFAULT_MODEL_ID, false)), false),
        ("POST", "/responses", Some(responses_body(DEFAULT_MODEL_ID, false)), false),
    ];
    for (method, path, body, anthropic) in routes {
        let open = ApiConfig::default();
        assert!(open.key.is_none());
        // Open: no header, and a wrong header is ignored.
        for header in [None, Some("Bearer wrong")] {
            let mut req = axum::http::Request::builder().method(*method).uri(*path);
            if let Some(h) = header {
                req = req.header("authorization", h);
            }
            let reply = call_with(Engine::default(), open.clone(), req, body.clone()).await;
            assert_eq!(reply.status, StatusCode::OK, "{method} {path} open: {}", reply.body);
        }
        // Required: missing / wrong -> 401 in the wire shape; Bearer and x-api-key work.
        let required = ApiConfig { key: Some(KEY.into()), ..ApiConfig::default() };
        let reply = call_with(Engine::default(), required.clone(),
            axum::http::Request::builder().method(*method).uri(*path).header("x-api-key", "wrong"), body.clone()).await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{method} {path}");
        let v = reply.json();
        if *anthropic {
            assert_eq!(v["error"]["type"], "authentication_error");
            assert_eq!(v["type"], "error");
        } else {
            assert_eq!(v["error"]["type"], "authentication_error");
        }
        for (name, value) in [("authorization", format!("Bearer {KEY}")), ("x-api-key", KEY.to_string())] {
            let req = axum::http::Request::builder().method(*method).uri(*path).header(name, value);
            let reply = call_with(Engine::default(), required.clone(), req, body.clone()).await;
            assert_eq!(reply.status, StatusCode::OK, "{method} {path} {name}");
        }
    }
    let reply = call_with(Engine::default(), ApiConfig { key: Some(KEY.into()), ..ApiConfig::default() },
        axum::http::Request::builder().uri("/health"), None).await;
    assert_eq!(reply.status, StatusCode::OK);
}

#[test]
fn model_aliases_parse_star_and_skip_the_canonical_id() {
    let (aliases, any) = ApiConfig::parse_aliases(" a, b ,,a,Canon", "Canon");
    assert_eq!((aliases, any), (vec!["a".to_string(), "b".into()], false));
    let (aliases, any) = ApiConfig::parse_aliases("*", "Canon");
    assert!(aliases.is_empty() && any);
    let config = ApiConfig::default();
    assert!(config.accepts("deepseek-reasoner") && config.accepts(DEFAULT_MODEL_ID) && !config.accepts("gpt-4o"));
}

/// API.md's endpoint table lists every route `router()` serves.
#[test]
fn api_md_lists_every_route() {
    let doc = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/API.md")).unwrap();
    for (method, path, _, _) in ROUTES {
        let needle = format!("| {method} | `{path}` |");
        assert!(doc.contains(&needle), "API.md lacks the endpoint row {needle}");
    }
}

/// Every `ROUTES` entry is routed (admin routes only when `WW_ADMIN_FLAGS` is on).
#[tokio::test(flavor = "multi_thread")]
async fn every_listed_route_is_served() {
    for (method, path, _, _) in ROUTES {
        if path.starts_with("/admin/") && !crate::runtime_flags::global().enabled() {
            continue;
        }
        let path = path.replace("{id}", "deepseek-flash");
        let reply = call(Engine::default(), method, &path, None, true).await;
        assert!(!reply.body.contains("no route for"), "{method} {path}: {}", reply.body);
        assert_ne!(reply.status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
    }
}

/// Requests behind `tests/fixtures/api/` (also the examples in API.md):
/// (fixture name, method, path, body, engine prefix tokens restored).
fn fixture_requests() -> Vec<(&'static str, &'static str, &'static str, Option<Value>, usize)> {
    let mut overflow = responses_body(DEFAULT_MODEL_ID, true);
    overflow["input"] = json!("x ".repeat(WINDOW + 10));
    let mut unknown_openai = openai_body("gpt-4o", false);
    unknown_openai["stream"] = json!(false);
    vec![
        ("openai_chat.json", "POST", "/v1/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, false)), 5),
        ("openai_chat.sse", "POST", "/v1/chat/completions", Some(openai_body(DEFAULT_MODEL_ID, true)), 5),
        ("responses.json", "POST", "/v1/responses", Some(responses_body(DEFAULT_MODEL_ID, false)), 3),
        ("responses.sse", "POST", "/v1/responses", Some(responses_body(DEFAULT_MODEL_ID, true)), 3),
        ("anthropic.json", "POST", "/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, false)), 7),
        ("anthropic.sse", "POST", "/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, true)), 7),
        ("count_tokens.json", "POST", "/v1/messages/count_tokens", Some(anthropic_body(DEFAULT_MODEL_ID, false)), 0),
        ("models.json", "GET", "/v1/models", None, 0),
        ("openai_model_not_found.json", "POST", "/v1/chat/completions", Some(unknown_openai), 0),
        ("anthropic_model_not_found.json", "POST", "/v1/messages", Some(anthropic_body("gpt-4o", false)), 0),
        ("responses_overflow.sse", "POST", "/v1/responses", Some(overflow), 0),
        ("fallback_404.json", "GET", "/v1/nope", None, 0),
    ]
}

async fn capture_fixtures() -> Vec<(&'static str, Value, String)> {
    let mut out = vec![];
    for (name, method, path, body, reused) in fixture_requests() {
        let reply = call(Engine { reused, ..Engine::default() }, method, path, body.clone(), true).await;
        let request = json!({"method":method,"path":path,"status":reply.status.as_u16(),"body":body});
        out.push((name, request, reply.body));
    }
    out
}

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/api");

/// Writes `tests/fixtures/api/` (the Python SDK check `tools/api_conformance.py`
/// and API.md's examples read them). Rerun after an intended shape change.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "fixture capture: writes tests/fixtures/api"]
async fn capture_api_fixtures() {
    std::fs::create_dir_all(FIXTURES).unwrap();
    let mut index = serde_json::Map::new();
    for (name, request, body) in capture_fixtures().await {
        std::fs::write(format!("{FIXTURES}/{name}"), body).unwrap();
        index.insert(name.into(), request);
    }
    std::fs::write(format!("{FIXTURES}/requests.json"), serde_json::to_string_pretty(&index).unwrap() + "\n").unwrap();
}

/// The committed fixtures still match what the server emits (ids and timestamps aside).
#[tokio::test(flavor = "multi_thread")]
async fn committed_api_fixtures_match_fresh_captures() {
    let index: Value = serde_json::from_str(&std::fs::read_to_string(format!("{FIXTURES}/requests.json")).unwrap()).unwrap();
    let shape = |name: &str, body: &str| -> Value {
        let mut v = if name.ends_with(".sse") {
            let reply = Reply { status: StatusCode::OK, headers: HeaderMap::new(), body: body.into() };
            json!(reply.events().into_iter().map(|(e, d)| json!([e, d])).collect::<Vec<_>>())
        } else {
            serde_json::from_str(body).unwrap()
        };
        normalize(&mut v);
        // Ids embedded in other strings (call ids, error text).
        let text = v.to_string();
        let ids = regex_lite_ids(&text);
        serde_json::from_str(&ids).unwrap()
    };
    for (name, request, body) in capture_fixtures().await {
        assert_eq!(index[name], request, "{name}: request/status changed; rerun capture_api_fixtures");
        let committed = std::fs::read_to_string(format!("{FIXTURES}/{name}")).unwrap();
        assert_eq!(shape(name, &committed), shape(name, &body), "{name} changed; rerun capture_api_fixtures");
    }
}

/// Replace generated id fragments (`<prefix>-<hex>-<hex>`, `<prefix>_<hex>_<hex>`) in JSON text.
fn regex_lite_ids(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let rest = &text[i..];
        let prefix = ["chatcmpl-", "msg-", "resp_", "req_"].into_iter().find(|p| rest.starts_with(p));
        if let Some(p) = prefix {
            out.push_str(p);
            out.push_str("<n>");
            i += p.len();
            while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'-' || bytes[i] == b'_') {
                i += 1;
            }
        } else {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Bodies over the 32 MiB limit are refused before parsing (axum's 413).
#[tokio::test(flavor = "multi_thread")]
async fn oversized_bodies_get_413() {
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["messages"][0]["content"] = json!("x".repeat(BODY_LIMIT + 1));
    let reply = call(Engine::default(), "POST", "/v1/chat/completions", Some(body), true).await;
    assert_eq!(reply.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(reply.headers["content-type"], "application/json");
    assert_eq!(reply.json()["error"]["type"], "request_too_large");
}

const CODEX_REQUEST: &str = include_str!("../../tests/fixtures/codex/responses-request-0.173.json");

/// Codex 0.173's real first request (namespace tool `multi_agent_v1` included)
/// is served, in both tool modes, and nothing is dropped.
#[tokio::test(flavor = "multi_thread")]
async fn codex_0_173_request_is_accepted_with_namespace_tools() {
    let body: Value = serde_json::from_str(CODEX_REQUEST).unwrap();
    assert!(body["tools"].as_array().unwrap().iter().any(|t| t["type"] == "namespace"));
    for drop in [false, true] {
        let config = ApiConfig { key: Some(KEY.into()), drop_unsupported_tools: drop, ..ApiConfig::default() };
        let engine = Engine { window: 1 << 20, ..Engine::default() };
        let reply = call_with(engine, config, post_body("/v1/responses"), Some(body.clone())).await;
        assert_eq!(reply.status, StatusCode::OK, "drop={drop}: {}", reply.body);
        assert!(!reply.headers.contains_key("x-ww-dropped-tools"), "drop={drop}");
        assert_eq!(reply.events().last().unwrap().0.as_deref(), Some("response.completed"));
    }
}

/// A call to a tool that came out of a namespace names that namespace back.
#[tokio::test(flavor = "multi_thread")]
async fn namespaced_calls_carry_their_namespace() {
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    let inner = body["tools"][0].clone();
    body["tools"] = json!([{"type":"namespace","name":"weather_ns","description":"d","tools":[inner]}]);
    let v = call(Engine::default(), "POST", "/v1/responses", Some(body), true).await.json();
    let item = &v["output"][2];
    assert_eq!((item["name"].as_str(), item["namespace"].as_str()), (Some("get_weather"), Some("weather_ns")));
    // Plain function tools get no namespace field.
    let v = call(Engine::default(), "POST", "/v1/responses", Some(responses_body(DEFAULT_MODEL_ID, false)), true).await.json();
    assert!(v["output"][2].get("namespace").is_none());
}

/// Anthropic `input_tokens` is the uncached part: with a restored prefix,
/// input_tokens + cache_read_input_tokens equals the full prompt count.
#[tokio::test(flavor = "multi_thread")]
async fn anthropic_input_plus_cache_read_is_the_whole_prompt() {
    let body = anthropic_body(DEFAULT_MODEL_ID, false);
    let total = call(Engine::default(), "POST", "/v1/messages/count_tokens", Some(body.clone()), true).await.json()
        ["input_tokens"].as_u64().unwrap();
    for reused in [0, 1, 40] {
        let u = call(Engine { reused, ..Engine::default() }, "POST", "/v1/messages", Some(body.clone()), true).await.json()
            ["usage"].clone();
        assert_eq!(u["cache_read_input_tokens"], reused as u64);
        assert_eq!(u["input_tokens"].as_u64().unwrap() + reused as u64, total, "{u}");
    }
}

/// `x-ww-dropped-tools` appears only when something was dropped.
#[tokio::test(flavor = "multi_thread")]
async fn dropped_tools_header_is_absent_when_nothing_was_dropped() {
    let drop = ApiConfig { key: Some(KEY.into()), drop_unsupported_tools: true, ..ApiConfig::default() };
    for (path, body) in [("/v1/messages", anthropic_body(DEFAULT_MODEL_ID, false)),
        ("/v1/chat/completions", openai_body(DEFAULT_MODEL_ID, false)), ("/v1/responses", responses_body(DEFAULT_MODEL_ID, false))] {
        let reply = call_with(Engine::default(), drop.clone(), post_body(path), Some(body)).await;
        assert_eq!(reply.status, StatusCode::OK);
        assert!(!reply.headers.contains_key("x-ww-dropped-tools"), "{path}");
    }
}
