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
];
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
}
pub(super) struct Engine {
    pub script: Script,
    /// Restored prefix tokens reported at admission.
    pub reused: usize,
}
impl Default for Engine {
    fn default() -> Self {
        Self { script: Script::Tool, reused: 0 }
    }
}

pub(super) fn state(tokenizer: &Tokenizer) -> (Arc<ServerState>, mpsc::Receiver<Job>) {
    let mut plain = tokenizer.clone();
    plain.with_added_vocabulary(AddedVocabulary::new());
    let (queue, jobs) = mpsc::channel(8);
    (
        Arc::new(ServerState {
            tokenizer: Arc::new(tokenizer.clone()),
            plain,
            text_cache: None,
            context: WINDOW,
            queue,
            metrics: Default::default(),
            key: KEY.into(),
            encoders: Arc::new(Semaphore::new(8)),
            swap: SwapStore::new(0, 0, None).unwrap(),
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
    let tok = tokenizer();
    let (state, jobs) = state(&tok);
    let script = match engine.script {
        Script::Tool => PIECES.iter().map(|p| piece(&tok, p)).collect(),
        Script::Text => PIECES[..6].iter().map(|p| piece(&tok, p)).collect(),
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
    let mut req = axum::http::Request::builder().method(method).uri(path);
    if auth {
        req = req.header("authorization", format!("Bearer {KEY}"));
    }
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
