//! HTTP server: Anthropic Messages, OpenAI chat completions and OpenAI
//! Responses wires, served directly to harnesses or behind LiteLLM (API.md).
use crate::{
    chat::{self, Delta, Parser},
    model::{Model, Session, Step},
};
#[cfg(test)]
mod conformance_tests;
#[cfg(test)]
mod context_tests;
mod http_server;
#[cfg(test)]
mod liveness_tests;
mod live;
mod liveness;
mod request_errors;
mod scheduler;
mod shutdown;
mod startup;
pub(crate) mod boot_env;
pub use startup::{StartPhase, Startup};
#[cfg(test)]
mod semantics_tests;
#[cfg(test)]
mod thinking_temperature_tests;
#[cfg(test)]
mod tool_call_tests;
use request_errors::{Class as ErrorClass, Phase as ErrorPhase};
use crate::swap::{SwapStats, SwapStore};
use anyhow::{anyhow, ensure, Context, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri},
    middleware::{self, Next},
    response::{
        sse::{Event, KeepAlive},
        IntoResponse, Response, Sse,
    },
    routing::{get, post},
    Json, Router,
};
#[cfg(test)]
use scheduler::BatchEngine;
use scheduler::{schedule, Limits, ServingModel};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    collections::VecDeque,
    convert::Infallible,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, MutexGuard,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokenizers::{
    AddedVocabulary, DecodeStream, DecoderWrapper, ModelWrapper, NormalizerWrapper,
    PostProcessorWrapper, PreTokenizerWrapper, Tokenizer,
};
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

/// Served model id unless `WW_MODEL_ID` / `--served-model-name` say otherwise.
pub const DEFAULT_MODEL_ID: &str = "DeepSeek V4.1 Flash";
/// Extra accepted ids unless `WW_MODEL_ALIASES` says otherwise.
pub const DEFAULT_MODEL_ALIASES: &str = "deepseek-flash,deepseek-v4-flash,deepseek-chat,deepseek-reasoner";
/// Engine name (branding only). The served model id stays
/// "DeepSeek V4.1 Flash" by default for client compatibility (LiteLLM routes, `/v1/models`).
pub const ENGINE_NAME: &str = "White Whale";

/// Request-facing settings read at boot (API.md, "Overview" and "Auth").
#[derive(Clone, Debug)]
pub struct ApiConfig {
    /// The canonical served id (`WW_MODEL_ID`, `--served-model-name`).
    pub model_id: String,
    /// Further accepted ids (`WW_MODEL_ALIASES`), canonical id excluded.
    pub aliases: Vec<String>,
    /// `WW_MODEL_ALIASES=*`: accept any model id.
    pub any_model: bool,
    /// Required bearer / x-api-key token; `None` = open server.
    pub key: Option<String>,
    /// `WW_DROP_UNSUPPORTED_TOOLS=1`: drop server/built-in tools instead of a 400.
    pub drop_unsupported_tools: bool,
    /// `WW_DEFAULT_MAX_TOKENS`: output cap for OpenAI chat / Responses requests
    /// that set none (`None` = the remaining context window).
    pub default_max_tokens: Option<u64>,
    /// `WW_IMAGE_TAG`: optional image label reported by `/metrics` (`build.image_label`, `image.label`).
    pub image_tag: Option<String>,
    /// `WW_METRICS_REQUESTS` (default 1): keep the per-request `/metrics` table (`requests[]`).
    pub metrics_requests: bool,
    /// `/metrics` `build.revision`: `WW_BUILD_REVISION` (set by the images), else the build's git revision.
    pub build_revision: String,
    /// `WW_METRICS_GPU` (default 1): sample `gpu[]` (cudaMemGetInfo) on each `/metrics` read.
    pub metrics_gpu: bool,
    /// `WW_METRICS_CLIENT_TAG`: publish `requests[].client_tag`; default on with a key, off on an
    /// open server (the tag is a client identifier).
    pub metrics_client_tag: bool,
}
impl Default for ApiConfig {
    fn default() -> Self {
        let (aliases, any_model) = Self::parse_aliases(DEFAULT_MODEL_ALIASES, DEFAULT_MODEL_ID);
        Self {
            model_id: DEFAULT_MODEL_ID.into(),
            aliases,
            any_model,
            key: None,
            drop_unsupported_tools: false,
            default_max_tokens: None,
            image_tag: None,
            metrics_requests: true,
            build_revision: GIT_REVISION.into(),
            // Unit tests never sample `gpu[]`: a `/metrics` read would open a CUDA context on every
            // visible card (docs/notes/review-transient-floor-and-draft-pinned-2026-12-15.md, C).
            // The server boots through `from_env` (`WW_METRICS_GPU`, default 1), not this default.
            metrics_gpu: !cfg!(test),
            metrics_client_tag: false,
        }
    }
}
impl ApiConfig {
    fn parse_aliases(raw: &str, canonical: &str) -> (Vec<String>, bool) {
        let mut aliases: Vec<String> = Vec::new();
        let mut any = false;
        for alias in raw.split(',').map(str::trim).filter(|a| !a.is_empty()) {
            if alias == "*" {
                any = true;
            } else if alias != canonical && !aliases.iter().any(|a| a == alias) {
                aliases.push(alias.into());
            }
        }
        (aliases, any)
    }
    /// Read the environment; `served_model_name` is the CLI flag (wins over
    /// `WW_MODEL_ID`, with a warning when both are set and differ).
    pub fn from_env(served_model_name: Option<String>) -> Result<Self> {
        fn env(name: &str) -> Result<Option<String>> {
            match crate::env::var(name) {
                Ok(v) if v.trim().is_empty() => Ok(None),
                Ok(v) => Ok(Some(v.trim().to_owned())),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(e) => Err(anyhow!("{name}: {e}")),
            }
        }
        let model_id = match (served_model_name.filter(|s| !s.trim().is_empty()), env("WW_MODEL_ID")?) {
            (Some(flag), Some(var)) if flag != var => {
                eprintln!("warning: --served-model-name {flag:?} overrides WW_MODEL_ID={var:?}");
                flag
            }
            (Some(flag), _) => flag,
            (None, Some(var)) => var,
            (None, None) => DEFAULT_MODEL_ID.into(),
        };
        let raw_aliases = match crate::env::var("WW_MODEL_ALIASES") {
            Ok(v) => v,
            Err(std::env::VarError::NotPresent) => DEFAULT_MODEL_ALIASES.into(),
            Err(e) => anyhow::bail!("WW_MODEL_ALIASES: {e}"),
        };
        let (aliases, any_model) = Self::parse_aliases(&raw_aliases, &model_id);
        let key = match env("WW_API_KEY")? {
            Some(k) => Some(k),
            None => match env("DSV41_API_KEY")? {
                Some(k) => Some(k),
                None => env("LITELLM_MASTER_KEY")?,
            },
        };
        let drop_unsupported_tools = match env("WW_DROP_UNSUPPORTED_TOOLS")?.as_deref() {
            None | Some("0") => false,
            Some("1") => true,
            Some(_) => anyhow::bail!("WW_DROP_UNSUPPORTED_TOOLS must be 0 or 1"),
        };
        let default_max_tokens = match env("WW_DEFAULT_MAX_TOKENS")? {
            None => None,
            Some(v) => Some(
                v.parse::<u64>()
                    .ok()
                    .filter(|n| *n > 0)
                    .context("WW_DEFAULT_MAX_TOKENS must be a positive integer (unset = the remaining window)")?,
            ),
        };
        // `WW_THINKING_TEMPERATURE`: a bad value fails the boot (runtime changes are validated by /admin/flags).
        crate::thinking_temperature::validate_env()?;
        // `WW_THINK_STYLE`: likewise.
        crate::think_style::validate_env()?;
        let switch = |name: &str, default: bool| -> Result<bool> { switch_value(name, env(name)?.as_deref(), default) };
        let metrics_requests = switch("WW_METRICS_REQUESTS", true)?;
        let metrics_gpu = switch("WW_METRICS_GPU", true)?;
        // A client identifier: on by default only when a key is required.
        let metrics_client_tag = switch("WW_METRICS_CLIENT_TAG", key.is_some())?;
        Ok(Self {
            model_id,
            aliases,
            any_model,
            key,
            drop_unsupported_tools,
            default_max_tokens,
            image_tag: env("WW_IMAGE_TAG")?,
            metrics_requests,
            build_revision: env("WW_BUILD_REVISION")?.unwrap_or_else(|| GIT_REVISION.into()),
            metrics_gpu,
            metrics_client_tag,
        })
    }
    fn accepts(&self, id: &str) -> bool {
        self.any_model || id == self.model_id || self.aliases.iter().any(|a| a == id)
    }
    /// Ids `/v1/models` lists: the canonical id, then the aliases (never `*`).
    fn listed(&self) -> Vec<&str> {
        std::iter::once(self.model_id.as_str())
            .chain(self.aliases.iter().map(String::as_str))
            .collect()
    }
    fn describe(&self) -> String {
        let mut s = format!("{:?}", self.model_id);
        if !self.aliases.is_empty() {
            s += &format!(" (aliases: {})", self.aliases.join(", "));
        }
        if self.any_model {
            s += " (any model id accepted)";
        }
        s
    }
}

/// A 0/1 switch: unset (or empty) = `default`.
fn switch_value(name: &str, raw: Option<&str>, default: bool) -> Result<bool> {
    match raw {
        None => Ok(default),
        Some("1") => Ok(true),
        Some("0") => Ok(false),
        Some(_) => anyhow::bail!("{name} must be 0 or 1"),
    }
}

/// The requested model id is neither the served id nor an alias.
#[derive(Debug)]
struct ModelNotFound(String);
impl std::fmt::Display for ModelNotFound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for ModelNotFound {}
impl ModelNotFound {
    fn new(id: &str, config: &ApiConfig) -> Self {
        Self(format!(
            "The model `{id}` does not exist on this server. It serves {}; GET /v1/models lists the accepted ids.",
            config.describe()
        ))
    }
}
const QUEUE: usize = 8;
const MAX_SEQS: usize = 6;
const WRITE_TIMEOUT: Duration = Duration::from_secs(3);
const BODY_LIMIT: usize = 32 << 20;
const DEFAULT_MAX_TOKENS: u64 = 4096;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct ContextOverflow {
    model: String,
    window: usize,
    prompt: usize,
    output: Option<(&'static str, u64)>,
}
impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            model,
            window,
            prompt,
            output,
        } = self;
        match output {
            Some((field, requested)) => write!(
                f,
                "This model's maximum context length is {window} tokens ({model}). \
                 The prompt contains {prompt} tokens and {field} requests {requested} output tokens. \
                 At most {} output tokens fit with this prompt.",
                window.saturating_sub(*prompt),
            ),
            None => write!(
                f,
                "prompt is too long: {prompt} tokens > {} maximum for generation. \
                 This model's maximum context length is {window} tokens ({model}). \
                 Shorten the input to leave room for at least one output token.",
                window.saturating_sub(1),
            ),
        }
    }
}
impl std::error::Error for ContextOverflow {}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Wire {
    Anthropic,
    OpenAi,
    /// OpenAI Responses (`/v1/responses`); errors use the OpenAI shape.
    Responses,
}
impl Wire {
    /// `/metrics` `requests[].wire`.
    fn name(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Responses => "responses",
        }
    }
    /// The wire a path speaks (errors, 401, 404/405 fallbacks): `/anthropic/...`
    /// and `/v1/messages...` are Anthropic, `/v1/responses` and `/responses`
    /// are Responses, everything else is OpenAI.
    fn of_path(path: &str) -> Self {
        if path.starts_with("/anthropic/") || path == "/anthropic" || path.starts_with("/v1/messages") {
            Self::Anthropic
        } else if path.starts_with("/v1/responses") || path.starts_with("/responses") {
            Self::Responses
        } else {
            Self::OpenAi
        }
    }
    fn tools(self) -> chat::ToolWire {
        match self {
            Self::Anthropic => chat::ToolWire::Anthropic,
            Self::OpenAi => chat::ToolWire::OpenAi,
            Self::Responses => chat::ToolWire::Responses,
        }
    }
    fn model_not_found(self, msg: &str) -> Response {
        let body = match self {
            Self::Anthropic => json!({"type":"error","error":{"type":"not_found_error","message":msg}}),
            _ => json!({"error":{"message":msg,"type":"invalid_request_error","param":"model","code":"model_not_found"}}),
        };
        (StatusCode::NOT_FOUND, Json(body)).into_response()
    }
    fn error(self, code: StatusCode, msg: &str) -> Response {
        let ty = match code {
            StatusCode::UNAUTHORIZED => "authentication_error",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            StatusCode::NOT_FOUND => "not_found_error",
            StatusCode::PAYLOAD_TOO_LARGE => "request_too_large",
            StatusCode::INTERNAL_SERVER_ERROR | StatusCode::SERVICE_UNAVAILABLE => "api_error",
            _ => "invalid_request_error",
        };
        let body = match self {
            Self::Anthropic => json!({"type":"error","error":{"type":ty,"message":msg}}),
            Self::OpenAi | Self::Responses => {
                json!({"error":{"message":msg,"type":ty,"param":null,"code":null}})
            }
        };
        (code, Json(body)).into_response()
    }

    /// `error` for a response produced here, before the scheduler assigns a
    /// request id: logged and counted (request_errors) with id "-".
    fn logged_error(self, code: StatusCode, phase: ErrorPhase, msg: &str) -> Response {
        let class = match code {
            StatusCode::BAD_REQUEST | StatusCode::PAYLOAD_TOO_LARGE => ErrorClass::BadRequest,
            StatusCode::TOO_MANY_REQUESTS => ErrorClass::Overloaded,
            StatusCode::UNAUTHORIZED => ErrorClass::Unauthorized,
            _ => ErrorClass::of_internal(msg),
        };
        request_errors::record("-", phase, class, msg);
        self.error(code, msg)
    }

    fn bad_request(self, error: anyhow::Error) -> Response {
        if let Some(e) = error.downcast_ref::<ModelNotFound>() {
            return self.model_not_found(&e.0);
        }
        if let (Self::OpenAi | Self::Responses, Some(e)) = (self, error.downcast_ref::<ContextOverflow>()) {
            let whole = if self == Self::Responses { "input" } else { "messages" };
            let param = e.output.map_or(whole, |(field, _)| field);
            let body = json!({"error": {"message":e.to_string(), "type":"invalid_request_error",
                                        "param":param, "code":"context_length_exceeded"}});
            return (StatusCode::BAD_REQUEST, Json(body)).into_response();
        }
        self.error(StatusCode::BAD_REQUEST, &format!("{error:#}"))
    }
}

struct ServerState {
    config: ApiConfig,
    tokenizer: Arc<Tokenizer>,
    plain: Tokenizer,
    /// The exact fast tokenizer (`WW_TOKENIZER`), when the boot could build it.
    fast: Option<Arc<crate::tokenizer_fast::FastTokenizer>>,
    text_cache: Option<chat::TextCache>,
    queue: mpsc::Sender<Job>,
    context: usize,
    encoders: Arc<Semaphore>,
    metrics: Arc<Mutex<Metrics>>,
    swap: SwapStore,
    /// `GET /health`: down once the inference thread ended or the GPU faulted (`liveness`); the
    /// same `Arc` as `Metrics::liveness`.
    liveness: Arc<liveness::Liveness>,
}
/// The metrics lock, recovered when a panic poisoned it (review M1): the counters are plain values,
/// so a torn update is harmless, and a poisoned lock must not turn every later request into a
/// panicking handler. One log line at the first recovery.
fn lock_metrics(metrics: &Mutex<Metrics>) -> MutexGuard<'_, Metrics> {
    static LOGGED: AtomicBool = AtomicBool::new(false);
    metrics.lock().unwrap_or_else(|poisoned| {
        if !LOGGED.swap(true, Ordering::Relaxed) {
            eprintln!("warning: the metrics lock was poisoned by a panic; recovered (counters may be off by one update)");
        }
        metrics.clear_poison();
        poisoned.into_inner()
    })
}
struct Prepared {
    /// The model id as requested (echoed back in responses).
    model: String,
    ids: Vec<u32>,
    thinking: bool,
    tools: bool,
    max_tokens: usize,
    requested: Option<u64>,
    temperature: f32,
    /// `thinking_temperature` (OpenAI, Responses) / `thinking.temperature`
    /// (Anthropic): the thinking segment's temperature; None = the
    /// `WW_THINKING_TEMPERATURE` flag, else the request temperature.
    thinking_temperature: Option<f32>,
    /// The reasoning style in effect (`think_style` / `thinking.style`, else
    /// `WW_THINK_STYLE`); `None` when the request does not think.
    think_style: Option<crate::think_style::Style>,
    /// `seed`: the sampled session's random stream (`Model::start_request_seeded`).
    seed: Option<u64>,
    stops: Vec<String>,
    stream: bool,
    include_usage: bool,
    /// Output limit applied when the request sets none (for the `x-ww-*` headers).
    default_max: u64,
    /// Tool types removed under `WW_DROP_UNSUPPORTED_TOOLS=1`.
    dropped: Vec<String>,
    /// Responses: (tool name, namespace) of tools flattened out of `namespace` tools.
    namespaces: Vec<(String, String)>,
    /// `metadata.user_id` / `user` (`/metrics` `requests[].client_tag`).
    client_tag: Option<String>,
    /// What the request asks of the answer's tool calls (`chat::ToolRules`).
    tool_rules: chat::ToolRules,
}
fn prepare(mut req: Value, state: &ServerState, count: bool, wire: Wire) -> Result<Prepared> {
    let config = &state.config;
    let model = req["model"]
        .as_str()
        .with_context(|| format!("model is required (this server serves {})", config.describe()))?
        .to_owned();
    if !config.accepts(&model) {
        return Err(ModelNotFound::new(&model, config).into());
    }
    let client_tag = live::client_tag(&req);
    let namespaces = if wire == Wire::Responses {
        chat::flatten_namespaces(&mut req)
    } else {
        vec![]
    };
    let dropped = chat::screen_tools(&mut req, wire.tools(), config.drop_unsupported_tools)?;
    if wire == Wire::Responses {
        req = chat::responses_request(&req)?;
    }
    // Reasoning style (API.md "Reasoning style"): the request's field, else WW_THINK_STYLE;
    // validated even when the request does not think, applied only when it does.
    let style = crate::think_style::resolve(&req, wire == Wire::Anthropic)?;
    let mut tool_rules = chat::tool_rules(&req)?;
    let (prompt, thinking, tools, seed) =
        chat::render_seeded(&req, chat::ThinkingDefault::for_model(&model), style)?;
    tool_rules.seed = seed;
    if !count {
        let last = req["messages"]
            .as_array()
            .and_then(|m| m.last())
            .context("a final user or tool message is required")?;
        ensure!(
            matches!(
                last["role"].as_str(),
                Some("user" | "tool" | "developer" | "system")
            ),
            "assistant-prefill continuations are unsupported"
        );
        ensure!(
            req["messages"].as_array().unwrap().len() > 1
                || !matches!(last["role"].as_str(), Some("system" | "developer")),
            "a user message is required"
        );
    }
    let text = match (crate::tokenizer_mode::configured(), state.fast.as_deref()) {
        (crate::tokenizer_mode::Mode::Fast, Some(fast)) => chat::TextEncoder::Fast(fast),
        (crate::tokenizer_mode::Mode::Parallel, Some(fast)) => {
            chat::TextEncoder::Parallel(fast, crate::tokenizer_mode::pool())
        }
        _ => chat::TextEncoder::Hf,
    };
    let ids = prompt.encode_with(&state.tokenizer, &state.plain, state.text_cache.as_ref(), text)?;
    if !count && ids.len() >= state.context {
        return Err(ContextOverflow {
            model: config.model_id.clone(),
            window: state.context,
            prompt: ids.len(),
            output: None,
        }
        .into());
    }
    let field = if wire == Wire::Responses {
        "max_output_tokens"
    } else if !req["max_completion_tokens"].is_null() {
        "max_completion_tokens"
    } else {
        "max_tokens"
    };
    let requested = match req.get(field) {
        None | Some(Value::Null) => None,
        Some(v) => {
            let value = v
                .as_u64()
                .filter(|i| *i > 0)
                .with_context(|| format!("{field} must be a positive integer"))?;
            if !count && value > state.context as u64 {
                return Err(ContextOverflow {
                    model: config.model_id.clone(),
                    window: state.context,
                    prompt: ids.len(),
                    output: Some((field, value)),
                }
                .into());
            }
            Some(value)
        }
    };
    let room = state.context.saturating_sub(ids.len()) as u64;
    // Anthropic requires max_tokens; the OpenAI wires default to the window.
    let default_max = match wire {
        Wire::Anthropic => DEFAULT_MAX_TOKENS,
        Wire::OpenAi | Wire::Responses => config.default_max_tokens.unwrap_or(room),
    };
    let max_tokens = requested.unwrap_or(default_max).min(room) as usize;
    let temperature = match req.get("temperature") {
        None | Some(Value::Null) => 1.,
        Some(v) => v
            .as_f64()
            .filter(|t| (0.0..=2.0).contains(t))
            .context("temperature must be between 0 and 2")? as f32,
    };
    let temperature = crate::model::spec_sampling::request_temperature(temperature); // review F2
    // Anthropic nests it under `thinking`; the OpenAI wires take it top-level.
    let (field, raw) = match wire {
        Wire::Anthropic => ("thinking.temperature", req["thinking"].get("temperature")),
        Wire::OpenAi | Wire::Responses => ("thinking_temperature", req.get("thinking_temperature")),
    };
    let thinking_temperature = match raw {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_f64()
                .filter(|t| (0.0..=f64::from(crate::thinking_temperature::MAX)).contains(t))
                .with_context(|| format!("{field} must be between 0 and 2"))? as f32,
        ),
    };
    let thinking_temperature = thinking_temperature.map(crate::model::spec_sampling::request_temperature); // review F2
    let seed = match req.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().context("seed must be a non-negative integer")?),
    };
    ensure!(
        req["n"].is_null() || req["n"].as_u64() == Some(1),
        "only n=1 is supported"
    );
    let stop = req.get("stop_sequences").or(req.get("stop"));
    let stops = match stop {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_owned)
                    .context("stop sequences must be strings")
            })
            .collect::<Result<_>>()?,
        _ => anyhow::bail!("invalid stop sequences"),
    };
    ensure!(
        stops.len() <= 16 && stops.iter().all(|s| !s.is_empty() && s.len() <= 1024),
        "up to 16 nonempty stop sequences of at most 1024 bytes are supported"
    );
    let stream = match req.get("stream") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().context("stream must be a boolean")?,
    };
    Ok(Prepared {
        model,
        ids,
        thinking,
        tools,
        max_tokens,
        requested,
        temperature,
        thinking_temperature,
        think_style: thinking.then_some(style),
        seed,
        stops,
        stream,
        include_usage: req["stream_options"]["include_usage"] == true,
        default_max,
        dropped,
        namespaces,
        client_tag,
        tool_rules,
    })
}

/// The client went away (review M6): recorded as a cancellation (`requests_cancelled`, row phase
/// `cancelled`), never as an engine error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClientGone {
    /// The connection closed (stream receiver or JSON reply dropped).
    Disconnected,
    /// The stream was not read for `WRITE_TIMEOUT` while events were staged.
    StoppedReading,
}
impl std::fmt::Display for ClientGone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Disconnected => "client disconnected",
            Self::StoppedReading => "client stopped reading its response",
        })
    }
}
impl std::error::Error for ClientGone {}

// A step may emit a burst of verified tokens. Stage only the remainder of
// that step if the HTTP body cannot take it; other sessions stay runnable.
struct EventChannel {
    sender: mpsc::Sender<Result<Event, Infallible>>,
    pending: RefCell<VecDeque<Event>>,
    last_progress: Cell<Option<Instant>>,
}
impl EventChannel {
    fn new(sender: mpsc::Sender<Result<Event, Infallible>>) -> Self {
        Self {
            sender,
            pending: RefCell::default(),
            last_progress: Cell::new(None),
        }
    }
    fn send(&self, event: Event) -> Result<()> {
        if !self.pending.borrow().is_empty() {
            self.pending.borrow_mut().push_back(event);
            return Ok(());
        }
        match self.sender.try_send(Ok(event)) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(ClientGone::Disconnected.into()),
            Err(mpsc::error::TrySendError::Full(Ok(event))) => {
                self.pending.borrow_mut().push_back(event);
                self.last_progress.set(Some(Instant::now()));
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(Err(never))) => match never {},
        }
    }
    fn ready(&self) -> Result<bool, ClientGone> {
        if self.sender.is_closed() {
            return Err(ClientGone::Disconnected);
        }
        let mut pending = self.pending.borrow_mut();
        while !pending.is_empty() {
            match self.sender.try_reserve() {
                Ok(slot) => {
                    slot.send(Ok(pending.pop_front().unwrap()));
                    self.last_progress.set(Some(Instant::now()));
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return Err(ClientGone::Disconnected),
                Err(mpsc::error::TrySendError::Full(_)) => {
                    if !self.last_progress.get().is_some_and(|t| t.elapsed() < WRITE_TIMEOUT) {
                        return Err(ClientGone::StoppedReading);
                    }
                    return Ok(false);
                }
            }
        }
        self.last_progress.set(None);
        Ok(true)
    }
    // Once inference finishes, drain any terminal frames on the async runtime.
    // A slow socket never holds a finished model session or the compute thread.
    fn finish(self, runtime: &tokio::runtime::Handle) {
        let pending = self.pending.into_inner();
        if !pending.is_empty() && !self.sender.is_closed() {
            runtime.spawn(async move {
                for event in pending {
                    if self
                        .sender
                        .send_timeout(Ok(event), WRITE_TIMEOUT)
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
    }
}
enum Reply {
    Json(oneshot::Sender<Result<Value>>),
    Stream(EventChannel),
}
impl Reply {
    fn stream(&self) -> Option<&EventChannel> {
        match self {
            Self::Json(_) => None,
            Self::Stream(s) => Some(s),
        }
    }
    fn closed(&self) -> bool {
        match self {
            Self::Json(s) => s.is_closed(),
            Self::Stream(s) => s.sender.is_closed(),
        }
    }
}
struct Job {
    input: Prepared,
    wire: Wire,
    reply: Reply,
    /// Arrival time and the `/metrics` request row.
    track: live::Track,
    /// `WW_PREFIX_RESTORE_ASYNC`: the job's disk restore read (set when the
    /// scheduler queues it).
    restore: scheduler::RestoreHold,
}

/// `post_request` behind the body extractor: a refused body (over the 32 MiB
/// limit, unreadable) answers in the wire's JSON error shape.
async fn post_body(
    state: Arc<ServerState>,
    id: Option<axum::Extension<RequestId>>,
    body: RequestBody,
    wire: Wire,
    count: bool,
) -> Response {
    // Without the middleware (never in `router()`): arrival = now, id "-".
    let id = id.map_or_else(
        || RequestId { id: "-".into(), at: Instant::now(), unix_ms: live::unix_ms() },
        |axum::Extension(id)| id,
    );
    match body {
        Ok(body) => post_request_with_id(state, body, wire, count, id).await,
        Err(rejection) => wire.logged_error(rejection.status(), ErrorPhase::Request, &rejection.body_text()),
    }
}
type RequestBody = Result<Bytes, axum::extract::rejection::BytesRejection>;
async fn messages(State(s): State<Arc<ServerState>>, id: Option<axum::Extension<RequestId>>, body: RequestBody) -> Response {
    post_body(s, id, body, Wire::Anthropic, false).await
}
async fn count_tokens(State(s): State<Arc<ServerState>>, id: Option<axum::Extension<RequestId>>, body: RequestBody) -> Response {
    post_body(s, id, body, Wire::Anthropic, true).await
}
async fn chat_completions(State(s): State<Arc<ServerState>>, id: Option<axum::Extension<RequestId>>, body: RequestBody) -> Response {
    post_body(s, id, body, Wire::OpenAi, false).await
}
async fn responses(State(s): State<Arc<ServerState>>, id: Option<axum::Extension<RequestId>>, body: RequestBody) -> Response {
    post_body(s, id, body, Wire::Responses, false).await
}
#[cfg(test)]
async fn post_request(state: Arc<ServerState>, body: Bytes, wire: Wire, count: bool) -> Response {
    post_request_with_id(state, body, wire, count, RequestId::now("-")).await
}
/// `arrival`: the `request-id` header value and the arrival time (`/metrics` `requests[]`).
async fn post_request_with_id(
    state: Arc<ServerState>,
    body: Bytes,
    wire: Wire,
    count: bool,
    arrival: RequestId,
) -> Response {
    // Own-output round 5: counted from here until the job is queued (or
    // this handler returns without one): no idle replay step starts
    // meanwhile (`scheduler::Preparing`, its ordering argument).
    // Review H1: a dead engine answers 503 with the reason instead of queueing work nobody runs.
    if let (false, Some(reason)) = (count, state.liveness.reason()) {
        return wire.logged_error(StatusCode::SERVICE_UNAVAILABLE, ErrorPhase::Queue, &format!("engine is down: {reason}"));
    }
    let preparing = (!count).then(|| lock_metrics(&state.metrics).preparing.enter());
    let slot = match state.encoders.clone().try_acquire_owned() {
        Ok(slot) => slot,
        Err(_) => return wire.logged_error(StatusCode::TOO_MANY_REQUESTS, ErrorPhase::Queue, "too many pending requests"),
    };
    let task_state = state.clone();
    let input = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        match serde_json::from_slice::<Value>(&body) {
            Err(e) => (false, String::new(), Err(anyhow::Error::from(e).context("invalid request JSON"))),
            Ok(req) => {
                let stream = req["stream"] == true;
                let model = req["model"].as_str().unwrap_or_default().to_owned();
                (stream, model, prepare(req, &task_state, count, wire))
            }
        }
    })
    .await;
    let input = match input {
        Ok((_, _, Ok(i))) => i,
        Ok((stream, model, Err(e))) => {
            request_errors::record("-", ErrorPhase::Request, ErrorClass::BadRequest, &format!("{e:#}"));
            if e.downcast_ref::<ContextOverflow>().is_some() {
                CONTEXT_LENGTH_EXCEEDED.fetch_add(1, Ordering::Relaxed);
            }
            if let (Wire::Responses, true, false, Some(overflow)) =
                (wire, stream, count, e.downcast_ref::<ContextOverflow>())
            {
                return responses_overflow_stream(&model, &overflow.to_string());
            }
            return wire.bad_request(e);
        }
        Err(_) => {
            return wire.logged_error(StatusCode::INTERNAL_SERVER_ERROR, ErrorPhase::Request, "tokenizer worker failed")
        }
    };
    let dropped = (!input.dropped.is_empty()).then(|| input.dropped.join(","));
    let with_dropped = |mut response: Response| {
        if let Some(v) = dropped.as_deref().and_then(|d| HeaderValue::from_str(d).ok()) {
            response.headers_mut().insert("x-ww-dropped-tools", v);
        }
        response
    };
    if count {
        return with_dropped(Json(json!({"input_tokens":input.ids.len()})).into_response());
    }
    let slot = match state.queue.try_reserve() {
        Ok(s) => s,
        Err(mpsc::error::TrySendError::Full(_)) => {
            return wire.logged_error(StatusCode::TOO_MANY_REQUESTS, ErrorPhase::Queue, "inference queue is full")
        }
        Err(_) => {
            return wire.logged_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                ErrorPhase::Queue,
                "inference worker is unavailable",
            )
        }
    };
    let requested = input.requested;
    let default_max = input.default_max;
    let effective = input.max_tokens as u64;
    let mut track = live::Track { arrival: arrival.at, ..live::Track::default() };
    if state.config.metrics_requests {
        // An open server does not publish client identifiers unless WW_METRICS_CLIENT_TAG=1.
        let tag = input.client_tag.as_deref().filter(|_| state.config.metrics_client_tag);
        let mut row = live::Row::new(&arrival.id, wire.name(), &input.model, tag, input.ids.len());
        row.started_at_ms = arrival.unix_ms;
        row.prepare_ms = arrival.at.elapsed().as_secs_f64() * 1e3;
        row.think_style = input.think_style.map(crate::think_style::Style::name);
        let index = lock_metrics(&state.metrics).live.table.insert(row);
        track.row = Some(live::RowGuard::new(state.metrics.clone(), index));
    }
    // Pass 3, Q2: work is pending from the queueing on (`crate::step_watch`).
    let step_watch = lock_metrics(&state.metrics).step_watch.clone();
    let mut response = if input.stream {
        let (send, recv) = mpsc::channel(32);
        slot.send(Job {
            input,
            wire,
            reply: Reply::Stream(EventChannel::new(send)),
            track,
            restore: Default::default(),
        });
        step_watch.pending();
        drop(preparing);
        Sse::new(ReceiverStream::new(recv))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let (send, recv) = oneshot::channel();
        slot.send(Job {
            input,
            wire,
            reply: Reply::Json(send),
            track,
            restore: Default::default(),
        });
        step_watch.pending();
        drop(preparing);
        match recv.await {
            Ok(Ok(v)) => Json(v).into_response(),
            // The engine went down while the request waited (review H1): 503, as at intake.
            Ok(Err(e)) if e.downcast_ref::<scheduler::EngineDown>().is_some() => {
                wire.error(StatusCode::SERVICE_UNAVAILABLE, &format!("{e:#}"))
            }
            // The scheduler logged this error where it arose (request_errors).
            Ok(Err(e)) => wire.error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{e:#}")),
            Err(_) => wire.logged_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                ErrorPhase::Queue,
                "inference worker stopped",
            ),
        }
    };
    if response.status().is_success() && requested.unwrap_or(default_max) > effective {
        let headers = response.headers_mut();
        // API.md "Response headers" (the pre-rename x-ds4-* twins were retired on 2026-12-15).
        headers.insert("x-ww-effective-max-tokens", effective.into());
        if let Some(n) = requested {
            headers.insert("x-ww-requested-max-tokens", n.into());
        } else {
            headers.insert("x-ww-default-max-tokens", default_max.into());
        }
    }
    with_dropped(response)
}

/// A streamed Responses request whose prompt does not fit: Codex reads
/// `response.failed` with `context_length_exceeded` (and compacts), not an HTTP 400.
fn responses_overflow_stream(model: &str, message: &str) -> Response {
    let created = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let id = format!("resp_{created:x}_{:x}", NEXT_ID.fetch_add(1, Ordering::Relaxed));
    let mut response = json!({"id":id,"object":"response","created_at":created,"status":"in_progress",
        "model":model,"output":[],"usage":null,"error":null,"incomplete_details":null});
    let created_event = json!({"type":"response.created","sequence_number":0,"response":response.clone()});
    response["status"] = json!("failed");
    response["error"] = json!({"code":"context_length_exceeded","message":message});
    let failed = json!({"type":"response.failed","sequence_number":1,"response":response});
    let events = [("response.created", created_event), ("response.failed", failed)]
        .map(|(name, data)| Ok::<_, Infallible>(Event::default().event(name).data(data.to_string())));
    Sse::new(tokio_stream::iter(events)).into_response()
}
fn allowed(headers: &HeaderMap, key: &str) -> bool {
    let bearer = headers
        .get("authorization")
        .and_then(|h| h.to_str().ok())
        .and_then(|s| s.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
        .map(|(_, v)| v);
    let x_api_key = headers.get("x-api-key").and_then(|h| h.to_str().ok());
    // Both headers are always compared, each in fixed time (review L4).
    key_matches(bearer, key) | key_matches(x_api_key, key)
}
/// `given == Some(key)` in time independent of where the bytes differ: every byte of the longer
/// value is visited, and the length check is folded into the same accumulator (review L4).
/// A missing header never matches (its absence is not secret).
fn key_matches(given: Option<&str>, key: &str) -> bool {
    let Some(given) = given else { return false };
    let (given, key) = (given.as_bytes(), key.as_bytes());
    let mut diff = (given.len() ^ key.len()) as u64;
    for i in 0..given.len().max(key.len()) {
        let (a, b) = (given.get(i).copied().unwrap_or(0), key.get(i).copied().unwrap_or(0));
        diff |= u64::from(std::hint::black_box(a ^ b));
    }
    std::hint::black_box(diff) == 0
}
/// No key configured (`WW_API_KEY` unset or empty): every route is open and
/// credentials are ignored. Otherwise Bearer or x-api-key must match.
async fn authenticate(State(state): State<Arc<ServerState>>, req: Request, next: Next) -> Response {
    match &state.config.key {
        None => next.run(req).await,
        Some(key) if allowed(req.headers(), key) => next.run(req).await,
        Some(_) => Wire::of_path(req.uri().path()).logged_error(
            StatusCode::UNAUTHORIZED,
            ErrorPhase::Request,
            "a valid API key is required",
        ),
    }
}
/// One `/v1/models` entry, in a shape both the OpenAI and Anthropic SDKs parse. Once a model is
/// open, `metadata` names its pack (src/pack.rs); the id stays the served model id.
fn model_entry(id: &str) -> Value {
    model_entry_with(id, crate::pack::current())
}
fn model_entry_with(id: &str, pack: Option<&crate::pack::Info>) -> Value {
    let mut entry = json!({"id":id,"object":"model","created":0,"owned_by":"local","type":"model",
        "created_at":"1970-01-01T00:00:00Z","display_name":id});
    if let Some(pack) = pack {
        entry["metadata"] = json!({"model_pack": pack});
    }
    entry
}
async fn models(State(s): State<Arc<ServerState>>) -> Json<Value> {
    let ids = s.config.listed();
    Json(json!({"object":"list","data":ids.iter().map(|id| model_entry(id)).collect::<Vec<_>>(),
        "has_more":false,"first_id":ids.first(),"last_id":ids.last()}))
}
async fn model(State(s): State<Arc<ServerState>>, uri: Uri, Path(id): Path<String>) -> Response {
    if s.config.accepts(&id) {
        Json(model_entry(&id)).into_response()
    } else {
        Wire::of_path(uri.path()).model_not_found(&ModelNotFound::new(&id, &s.config).0)
    }
}
async fn fallback(method: Method, uri: Uri) -> Response {
    Wire::of_path(uri.path()).error(StatusCode::NOT_FOUND, &format!("no route for {method} {}", uri.path()))
}
async fn method_not_allowed(method: Method, uri: Uri) -> Response {
    Wire::of_path(uri.path()).error(
        StatusCode::METHOD_NOT_ALLOWED,
        &format!("method {method} is not allowed on {}", uri.path()),
    )
}
static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);
/// `request-id` and `x-request-id` on every response.
/// The `request-id` value and the arrival time (headers received, before the body is read,
/// parsed or tokenized), handed to the handlers: `/metrics` `requests[].id`, `started_at`, the
/// origin of `ttft_ms` and `prepare_ms`.
#[derive(Clone)]
struct RequestId {
    id: String,
    at: Instant,
    unix_ms: u64,
}
impl RequestId {
    #[cfg(test)]
    fn now(id: &str) -> Self {
        Self { id: id.into(), at: Instant::now(), unix_ms: live::unix_ms() }
    }
}
async fn request_id(mut req: Request, next: Next) -> Response {
    let (arrival, unix_ms) = (Instant::now(), live::unix_ms());
    let at = unix_ms / 1000;
    let id = format!("req_{at:x}{:06x}", NEXT_REQUEST.fetch_add(1, Ordering::Relaxed));
    req.extensions_mut().insert(RequestId { id: id.clone(), at: arrival, unix_ms });
    let mut response = next.run(req).await;
    match response.status().as_u16() {
        400..=499 => HTTP_4XX.fetch_add(1, Ordering::Relaxed),
        500..=599 => HTTP_5XX.fetch_add(1, Ordering::Relaxed),
        _ => 0,
    };
    let value = HeaderValue::from_str(&id).expect("ASCII request id");
    response.headers_mut().insert("request-id", value.clone());
    response.headers_mut().insert("x-request-id", value);
    response
}
#[derive(Default, Clone, serde::Serialize)]
struct Metrics {
    /// Engine name (`ENGINE_NAME`); the served model name is unchanged.
    engine: &'static str,
    /// The model pack the boot checked (src/pack.rs); absent before a model is opened.
    #[serde(skip_serializing_if = "Option::is_none")]
    model_pack: Option<crate::pack::Info>,
    max_seqs: usize,
    max_live_seqs: usize,
    swap_quantum_steps: usize,
    requests_started: u64,
    prefix_reused_tokens: u64,
    idle_tool_prefill_tokens: u64,
    /// Own-output round 5: generation requests between arrival and the
    /// scheduler queue (`scheduler::Preparing`); not published.
    #[serde(skip)]
    preparing: scheduler::Preparing,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_overlap: Option<scheduler::PrefixOverlap>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_wait: Option<scheduler::PrefixWait>,
    logical_active: usize,
    peak_logical_active: usize,
    resident: usize,
    waiting: usize,
    swapped: usize,
    peak_swapped: usize,
    rotations: u64,
    resumes: u64,
    suspend_failures: u64,
    resume_failures: u64,
    swap: SwapStats,
    active: usize,
    prefilling: usize,
    decoding: usize,
    peak_active: usize,
    batch_steps: u64,
    multi_sequence_steps: u64,
    multi_decode_steps: u64,
    peak_batch_size: usize,
    peak_decode_batch: usize,
    processed_tokens: usize,
    peak_processed_tokens: usize,
    six_target_passes: u64,
    multi_target_passes: u64,
    peak_target_batch: usize,
    /// Present only when `WW_DECODE_ARENA` is set (either A/B arm).
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_arena: Option<crate::runtime::decode_arena::Stats>,
    /// `WW_DECODE_ARENA=2` counters; present under the same condition.
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_arena_v2: Option<crate::runtime::decode_arena_v2::Stats>,
    /// `WW_PEER_OUTPUT_RING` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    peer_output_ring: Option<crate::moe::PeerRingStats>,
    /// `WW_MEMINFO_CACHE` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    meminfo_cache: Option<crate::moe::MeminfoStats>,
    /// `WW_PROMPT_BUFFER_RELEASE` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_buffer_release: Option<crate::runtime::prompt_release::Stats>,
    /// `WW_CP_INDEX` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    cp_index: Option<crate::attention::cp_index::Stats>,
    /// `WW_PROMPT_ORDER` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_order: Option<crate::model::prompt_order::stats::Stats>,
    /// `WW_PREFIX_GRID` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_grid: Option<crate::prefix::grid::Stats>,
    /// `WW_PREFIX_SHARE` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_share: Option<crate::model::prefix_share::Stats>,
    /// `WW_PREFIX_EVICT` counters (victims by class and depth, the last
    /// bursts); present when the variable is set (environment or runtime).
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_evict: Option<crate::prefix::evict::Stats>,
    /// `WW_PREFIX_RESTORE_ASYNC` counters (reads, staging, waits); present
    /// when the variable is set (environment or runtime) or a read started.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_restore_async: Option<crate::prefix::restore_pool::stats::Stats>,
    /// `WW_PREFIX_RESTORE_DIRECT` counters (direct reads, failures, buffered
    /// fallbacks); present when the variable is set or a direct read ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_restore_direct: Option<crate::prefix::direct::stats::Stats>,
    /// `WW_PREFIX_QUEUE_PIN` counters (pins taken, released, capped, held);
    /// present when the variable is set or a pin was taken.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_queue_pin: Option<crate::prefix::restore_pool::stats::QueuePinStats>,
    /// Disk-tier write and LRU counters (`WW_PREFIX_PERSIST_*`,
    /// `WW_PREFIX_DISK_TOUCH_S`); present when a disk tier is configured or
    /// a persist was accepted.
    #[serde(skip_serializing_if = "Option::is_none")]
    prefix_disk_io: Option<crate::prefix::persist::stats::Stats>,
    /// `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV` counters; present
    /// when either is set (environment or runtime) or a counter moved.
    #[serde(skip_serializing_if = "Option::is_none")]
    own_output: Option<crate::model::own_output::Stats>,
    /// `WW_PROMPT_LANES` counters; present whenever the variable is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_lanes: Option<crate::model::prompt_lanes::stats::Stats>,
    /// `WW_INDEX_SELECT_BATCH` counters; present when the flag is on.
    #[serde(skip_serializing_if = "Option::is_none")]
    index_select_batch: Option<crate::attention::index_batch::Stats>,
    /// Decode MoE path chosen at boot and resident layers per branch.
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_moe: Option<crate::moe::DecodeMoeStats>,
    /// Present only when `WW_DECODE_GRAPH` is set.
    #[serde(skip_serializing_if = "Option::is_none")]
    decode_graph: Option<crate::decode_graph::Stats>,
    /// `spec_k`, `spec_k_solo`, `spec_k_solo_steps`, `spec_k_multi_steps`
    /// (top level); present only when `WW_SPEC_K_SOLO` is on.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    spec_width: Option<crate::model::spec_width::Stats>,
    /// `hop_fusion_*` (top level); present only when `WW_HOP_FUSION` is on.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    hop_fusion: Option<crate::hop::Stats>,
    /// `upload_stream_*` (top level); present only when `WW_UPLOAD_STREAM` is on.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    upload_stream: Option<crate::upload_stream::Stats>,
    /// `split_argmax_*` (top level); present only when `WW_SPLIT_ARGMAX` is on.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    split_argmax: Option<crate::runtime::split_argmax::Stats>,
    /// `pdl_*` (top level); present while `WW_PDL` is on or once a step ran
    /// with it (docs/notes/pdl-decode-2026-12-12.md).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pdl: Option<crate::pdl::Stats>,
    /// `decode_fuse_*` (top level); present while `WW_DECODE_FUSE` is on or
    /// once a step ran with it (docs/notes/planning-gap-round2-2026-12-13.md §8).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    decode_fuse: Option<crate::decode_fuse::Stats>,
    /// `prefill_copy_hide_*` (top level); present only when
    /// `WW_PREFILL_COPY_HIDE=1` (docs/prefill-copy-hiding-2026-12-08.md).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    prefill_copy_hide: Option<crate::copy_hide::Stats>,
    /// `prompt_hc_side_tails`, `prefix_store_*`, `engram_return_*` (top
    /// level); present only when `WW_PROMPT_PEER_WORK`,
    /// `WW_PREFIX_STORE_ASYNC` or `WW_ENGRAM_RETURN_SLICED` is on
    /// (docs/prompt-owner-rebalance-2026-12-08.md).
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    prompt_rebalance: Option<crate::prompt_rebalance::Stats>,
    /// Requests that ended in an error response, by class (src/api/request_errors.rs).
    request_errors: request_errors::Stats,
    /// Tool-call blocks the model wrote that did not parse (malformed or
    /// unterminated) and were returned as answer text instead of an error
    /// (`chat::Parser`, review M3); not part of `request_errors`.
    tool_call_parse_failures: u64,
    /// Parameters an invoke repeated with the same value and string flag,
    /// used once (`chat::parse_invoke`); counted in blocks that parsed.
    tool_call_duplicate_params_merged: u64,
    /// Calls after the first of an answer whose request turned parallel
    /// tool calls off (`chat::ToolRules::single_call`), dropped.
    tool_calls_dropped_parallel_off: u64,
    /// The HTTP connection layer: open connections, the cap, and the
    /// connections each deadline closed (src/api/http_server.rs, review M4).
    http: http_server::Stats,
    /// `scratch_recoveries`, `scratch_recovery_failures` (top level):
    /// evict-and-retry of plain scratch growth (src/scratch_recovery.rs).
    #[serde(flatten)]
    scratch_recovery: crate::scratch_recovery::Stats,
    /// Runtime flag generation (0 = boot values; src/runtime_flags.rs): the
    /// harness splits counter deltas per arm on it.
    runtime_flags_generation: u64,
    /// `WW_ADMIN_FLAGS` (false = the endpoints are absent, the generation
    /// stays 0).
    runtime_flags_enabled: bool,
    /// Grouped decode attention launches per kernel version (host counters;
    /// `WW_FAST_ATTN_V3` / `WW_FAST_ATTN_V3_MIN_ROWS` split them).
    fast_attn_v3_launches: u64,
    fast_attn_v2_launches: u64,
    /// `GET /admin/flags` as of this sample.
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime_flags: Option<Value>,
    /// Cumulative `WW_STEP_TIMING` sums (present while it is on).
    #[serde(skip_serializing_if = "Option::is_none")]
    step_timing: Option<crate::model::step_timing::Stats>,
    /// `WW_SPEC_PROBE=1` counters (solo steps by class, gated-step hits;
    /// present while it is on).
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_probe: Option<crate::model::spec_probe::Counts>,
    /// `WW_TREE_LOWCONF` counters (tree rounds, root/child hits, extra
    /// tokens and rows, skipped gated rounds; present once the tree was on).
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_tree: Option<crate::model::spec_tree::Counts>,
    /// `WW_SPEC_SAMPLING` counters (`steps`, `proposed`, `accepted`,
    /// `residual_resamples`, `fallback_resamples`, `adaptive_argmax_positions`,
    /// `adaptive_sampled_positions`, and the `WW_SPEC_SAMPLING_DEVICE`
    /// round-trip counters `host_roundtrips`, `device_feed_steps`,
    /// `device_feed_stalls`, `device_feed_eager`, `verify_split_rounds`
    /// (`WW_SPEC_VERIFY_SPLIT`), `verify_hoisted_rounds`,
    /// `verify_hoist_declined` (`WW_SPEC_VERIFY_HOIST_Q`) and
    /// `verify_prefetch_rounds` (`WW_SPEC_VERIFY_PREFETCH`); present while it is on or once a sampled
    /// round was verified).
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_sampling: Option<crate::model::spec_sampling::Counts>,
    /// `WW_SPEC_ACCEPT=typical` counters (`typical_steps`, `proposed`,
    /// `accepted`, `typical_accepted`, `exact_fallbacks`; present while it is
    /// on or once a round was counted).
    #[serde(skip_serializing_if = "Option::is_none")]
    spec_accept: Option<crate::model::spec_accept::Counts>,
    /// `WW_GATE_MIN_CHAIN` counters (`steps`, `verified`, `accepted`;
    /// present while it is on or has counted).
    #[serde(skip_serializing_if = "Option::is_none")]
    gate_min_chain: Option<crate::model::gate_levers::MinChainCounts>,
    /// `WW_DRAFT_SKIP` counters (`steps_skipped`, `probe_steps`,
    /// `recoveries`; present while it is on or has counted).
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_skip: Option<crate::model::gate_levers::SkipCounts>,
    // ---- Dashboard fields (docs/dashboard.md, API.md "/metrics"): totals for rates ----
    /// Committed output tokens (thinking included) since boot.
    generated_tokens: u64,
    /// Prompt rows prefilled since boot (restored prefix rows are not counted: `prefix_reused_tokens`).
    prompt_tokens: u64,
    /// Output tokens emitted inside thinking segments since boot.
    reasoning_tokens: u64,
    /// Requests that ended with a complete answer.
    requests_completed: u64,
    /// Requests whose client went away (disconnect, or a stream not read for `WRITE_TIMEOUT`):
    /// not errors, not completions (review M6).
    requests_cancelled: u64,
    /// Draft tokens proposed / accepted by speculative decoding since boot.
    draft_proposed: u64,
    draft_accepted: u64,
    /// The same drafts by source (`learned`, `lookup`), cumulative and for the last step.
    spec: live::Spec,
    /// `GET /health` as this sample would see it.
    health: live::Health,
    /// Arrival to first output token, summed over `ttft_count` requests.
    ttft_ms_sum: f64,
    ttft_count: u64,
    /// Seconds since the engine started serving (`Startup` bound the listener earlier); process start to that point.
    uptime_s: f64,
    boot_time_s: f64,
    /// `WW_STEP_HANG_S` (0 = the step watchdog is off; pass 3, Q2, `crate::step_watch`).
    step_hang_s: u64,
    /// Seconds since the scheduler's last engine call (step, admission, resume) returned; null
    /// before the first.
    last_step_age_s: Option<f64>,
    /// The gap the step watchdog counts now: 0 without pending work or during a pause.
    step_stall_s: f64,
    build: live::Build,
    image: live::Image,
    /// In-flight and the last 16 finished requests (absent with `WW_METRICS_REQUESTS=0`).
    #[serde(skip_serializing_if = "Option::is_none")]
    requests: Option<Vec<live::RequestView>>,
    step_time_ms: live::StepTime,
    expert_cache: crate::moe::ExpertCacheStats,
    prefix_tier: crate::prefix::tier_stats::Tier,
    queue: live::Queue,
    errors: live::Errors,
    /// Engine-visible devices (cudaMemGetInfo); absent when none is visible.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    gpu: Vec<live::Gpu>,
    /// Scheduler-side state behind the views above.
    #[serde(skip)]
    live: live::Live,
    /// Serving since (uptime origin) and process start (boot-time origin).
    #[serde(skip)]
    serving_since: Option<Instant>,
    /// Engine liveness (`GET /health`); the scheduler marks it down (`liveness`).
    #[serde(skip)]
    liveness: Arc<liveness::Liveness>,
    /// The scheduler's progress clock (pass 3, Q2): the handler marks work pending as it queues a
    /// job, the scheduler records each engine call, `liveness::step_watchdog` reads it.
    #[serde(skip)]
    step_watch: Arc<crate::step_watch::StepWatch>,
}
/// Process start (`mark_process_start`, first thing in `main`): the `boot_time_s` origin.
static PROCESS_START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
pub fn mark_process_start() {
    PROCESS_START.get_or_init(Instant::now);
}
/// Responses by status class (counted in the `request_id` middleware) and context-length refusals.
static HTTP_4XX: AtomicU64 = AtomicU64::new(0);
static HTTP_5XX: AtomicU64 = AtomicU64::new(0);
static CONTEXT_LENGTH_EXCEEDED: AtomicU64 = AtomicU64::new(0);
/// Git revision of the build-script run (build.rs: `git rev-parse`, else "unknown"); the image's
/// `WW_BUILD_REVISION` wins (`ApiConfig::build_revision`).
const GIT_REVISION: &str = env!("WHITE_WHALE_GIT_REVISION");

async fn metrics(State(s): State<Arc<ServerState>>) -> Json<Metrics> {
    // Under the scheduler's lock only copies: the counters (with the scheduler state moved out
    // for the clone and back), the rings (fixed arrays) and the rows (`Arc<str>` strings). Sorting,
    // percentiles and the row views run after the lock is released (live::tests::snapshot_cost).
    let (mut sample, snap) = {
        let mut m = lock_metrics(&s.metrics);
        let state = std::mem::take(&mut m.live);
        let sample = m.clone();
        let snap = state.snapshot(Instant::now());
        m.live = state;
        (sample, snap)
    };
    let rendered = snap.render();
    sample.requests = rendered.requests;
    sample.step_time_ms = rendered.step_time;
    let mut queue = rendered.queue;
    // `waiting` is the scheduler's last record(); the channel is read now, so a job moving from
    // the channel to the waiting list in between can be counted 0 or 2 times (transient +-1).
    queue.depth = (sample.waiting + (s.queue.max_capacity() - s.queue.capacity())) as u64;
    sample.queue = queue;
    if let Some(since) = sample.serving_since {
        sample.uptime_s = since.elapsed().as_secs_f64();
        sample.boot_time_s = PROCESS_START.get().map_or(0.0, |p| since.saturating_duration_since(*p).as_secs_f64());
    }
    let watched = sample.step_watch.sample(Instant::now());
    (sample.last_step_age_s, sample.step_stall_s) = (watched.last_step_age_s, watched.stall_s);
    let (label, revision) = (s.config.image_tag.clone(), s.config.build_revision.clone());
    sample.build = live::Build {
        engine: ENGINE_NAME,
        version: env!("CARGO_PKG_VERSION"),
        revision: revision.clone(),
        image_label: label.clone(),
    };
    sample.image = live::Image { label, revision };
    sample.expert_cache = crate::moe::expert_cache_stats();
    sample.prefix_tier = crate::prefix::tier_stats::tier();
    sample.engine = ENGINE_NAME;
    sample.model_pack = crate::pack::current().cloned();
    (sample.multi_target_passes, sample.peak_target_batch) =
        crate::model::batch::target_batch_stats();
    sample.six_target_passes = crate::model::batch::six_target_passes();
    sample.decode_arena = crate::runtime::decode_arena::reported().then(crate::runtime::decode_arena::stats);
    sample.decode_arena_v2 = crate::runtime::decode_arena::reported().then(crate::runtime::decode_arena_v2::stats);
    sample.peer_output_ring = crate::moe::peer_ring_stats();
    sample.meminfo_cache = crate::moe::meminfo_stats();
    sample.prompt_buffer_release = crate::runtime::prompt_release::stats();
    sample.decode_moe = Some(crate::moe::decode_moe_stats());
    sample.cp_index = crate::attention::cp_index::stats();
    sample.prompt_order = crate::model::prompt_order::stats::stats();
    sample.prompt_lanes = crate::model::prompt_lanes::stats::stats();
    sample.prefix_grid = crate::prefix::grid::stats();
    sample.prefix_share = crate::model::prefix_share::stats();
    sample.prefix_evict = crate::prefix::evict::stats();
    sample.prefix_restore_async = crate::prefix::restore_pool::stats::stats();
    sample.prefix_restore_direct = crate::prefix::direct::stats::stats();
    sample.prefix_queue_pin = crate::prefix::restore_pool::stats::queue_pin_stats();
    sample.prefix_disk_io = crate::prefix::persist::stats::stats();
    sample.own_output = crate::model::own_output::stats();
    sample.index_select_batch = crate::attention::index_batch::stats();
    sample.swap = s.swap.stats();
    sample.decode_graph = crate::decode_graph::stats();
    sample.spec_width = crate::model::spec_width::stats();
    sample.hop_fusion = crate::hop::stats();
    sample.upload_stream = crate::upload_stream::stats();
    sample.split_argmax = crate::runtime::split_argmax::stats();
    sample.pdl = crate::pdl::stats();
    sample.decode_fuse = crate::decode_fuse::stats();
    sample.prefill_copy_hide = crate::copy_hide::stats();
    sample.prompt_rebalance = crate::prompt_rebalance::stats();
    sample.request_errors = request_errors::stats();
    sample.health = s.liveness.health();
    sample.tool_call_parse_failures = chat::tool_call_parse_failures();
    sample.tool_call_duplicate_params_merged = chat::tool_call_duplicate_params_merged();
    sample.tool_calls_dropped_parallel_off = chat::tool_calls_dropped_parallel_off();
    sample.http = http_server::stats();
    sample.scratch_recovery = crate::scratch_recovery::stats();
    let store = crate::runtime_flags::global();
    let flags = store.snapshot();
    sample.runtime_flags_generation = flags["generation"].as_u64().unwrap_or_default();
    sample.runtime_flags_enabled = store.enabled();
    sample.runtime_flags = Some(flags);
    (sample.fast_attn_v2_launches, sample.fast_attn_v3_launches) = fast_attn_launches();
    sample.step_timing = crate::model::step_timing::stats();
    sample.spec_probe = crate::model::spec_probe::stats();
    sample.spec_tree = crate::model::spec_tree::stats();
    sample.spec_sampling = crate::model::spec_sampling::stats();
    sample.spec_accept = crate::model::spec_accept::stats();
    (sample.gate_min_chain, sample.draft_skip) = crate::model::gate_levers::stats();
    sample.errors = live::Errors {
        http_4xx: HTTP_4XX.load(Ordering::Relaxed),
        http_5xx: HTTP_5XX.load(Ordering::Relaxed),
        oom_retries: sample.scratch_recovery.scratch_recoveries,
        context_length_exceeded: CONTEXT_LENGTH_EXCEEDED.load(Ordering::Relaxed),
        request_errors: sample.request_errors.total,
    };
    if s.config.metrics_gpu {
        sample.gpu = tokio::task::spawn_blocking(live::gpus).await.unwrap_or_default();
    }
    Json(sample)
}

fn flag_error(code: StatusCode, msg: impl Into<String>) -> (StatusCode, Value) {
    (code, json!({"error": msg.into()}))
}

/// `POST /admin/flags` against `store`: validate (400, nothing applied),
/// queue for the next step boundary and wait for the inference thread to
/// adopt it (200), or 409 for an idle-only flag on a busy engine.
async fn flags_post(store: &crate::runtime_flags::Store, body: &[u8]) -> (StatusCode, Value) {
    let value: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return flag_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    match store.parse(&value) {
        Ok(change) => flags_adopt(store, change).await,
        Err(msg) => flag_error(StatusCode::BAD_REQUEST, msg),
    }
}

async fn flags_adopt(store: &crate::runtime_flags::Store, change: crate::runtime_flags::Change) -> (StatusCode, Value) {
    use crate::runtime_flags::Outcome;
    match store.submit(change).await {
        Ok(Outcome::Applied { applied, generation }) => (StatusCode::OK, store.applied_json(&applied, generation)),
        Ok(Outcome::Busy(msg)) => flag_error(StatusCode::CONFLICT, msg),
        Ok(Outcome::Stopped) | Err(_) => flag_error(StatusCode::SERVICE_UNAVAILABLE, "inference worker stopped"),
    }
}

async fn admin_flags_get() -> Json<Value> {
    Json(crate::runtime_flags::global().snapshot())
}
async fn admin_flags_post(body: Bytes) -> Response {
    let (code, value) = flags_post(crate::runtime_flags::global(), &body).await;
    (code, Json(value)).into_response()
}
async fn admin_flags_reset() -> Response {
    let (code, value) = flags_adopt(crate::runtime_flags::global(), crate::runtime_flags::Change::Reset).await;
    (code, Json(value)).into_response()
}
unsafe extern "C" {
    fn ds4_attn_fast_launch_counts(v2: *mut u64, v3: *mut u64);
}
/// (v2, v3) grouped decode attention launches so far.
fn fast_attn_launches() -> (u64, u64) {
    let (mut v2, mut v3) = (0u64, 0u64);
    unsafe { ds4_attn_fast_launch_counts(&mut v2, &mut v3) };
    (v2, v3)
}
/// The runtime-flag routes, only when `enabled` (`WW_ADMIN_FLAGS`): when
/// disabled they are not routed at all, so every method answers 404.
fn admin_routes<S: Clone + Send + Sync + 'static>(router: Router<S>, enabled: bool) -> Router<S> {
    if !enabled {
        return router;
    }
    router
        .route("/admin/flags", get(admin_flags_get).post(admin_flags_post))
        .route("/admin/flags/reset", post(admin_flags_reset))
}
/// Every route `router()` serves (API.md's endpoint table is checked against
/// this list): (method, path, wire, authenticated).
#[cfg(test)]
const ROUTES: &[(&str, &str, &str, bool)] = &[
    ("GET", "/v1/models", "models", true),
    ("GET", "/models", "models", true),
    ("GET", "/anthropic/v1/models", "models", true),
    ("GET", "/v1/models/{id}", "models", true),
    ("GET", "/models/{id}", "models", true),
    ("GET", "/anthropic/v1/models/{id}", "models", true),
    ("POST", "/v1/messages", "anthropic", true),
    ("POST", "/anthropic/v1/messages", "anthropic", true),
    ("POST", "/v1/messages/count_tokens", "anthropic", true),
    ("POST", "/anthropic/v1/messages/count_tokens", "anthropic", true),
    ("POST", "/v1/chat/completions", "openai", true),
    ("POST", "/chat/completions", "openai", true),
    ("POST", "/v1/responses", "responses", true),
    ("POST", "/responses", "responses", true),
    ("GET", "/metrics", "-", true),
    ("GET", "/admin/flags", "-", true),
    ("POST", "/admin/flags", "-", true),
    ("POST", "/admin/flags/reset", "-", true),
    ("GET", "/health", "-", false),
];
/// `GET /health`: an empty 200 while the engine is up; 503 `{"status":"down","reason":...}` once the
/// inference thread ended or the GPU faulted (review H1, `liveness`).
async fn health(State(s): State<Arc<ServerState>>) -> Response {
    match s.liveness.reason() {
        None => StatusCode::OK.into_response(),
        Some(reason) => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status":"down","reason":reason}))).into_response(),
    }
}
/// A handler future with its panics caught (`catch_panic`).
struct CatchUnwind<F>(std::pin::Pin<Box<F>>);
impl<F: std::future::Future> std::future::Future for CatchUnwind<F> {
    type Output = std::thread::Result<F::Output>;
    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<Self::Output> {
        let inner = self.0.as_mut();
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| inner.poll(cx))) {
            Ok(std::task::Poll::Pending) => std::task::Poll::Pending,
            Ok(std::task::Poll::Ready(v)) => std::task::Poll::Ready(Ok(v)),
            Err(panic) => std::task::Poll::Ready(Err(panic)),
        }
    }
}
/// The text of a panic payload.
fn panic_text(panic: &(dyn std::any::Any + Send)) -> &str {
    panic
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload")
}
/// A panicking handler answers a logged JSON 500 in its wire's shape instead of a reset
/// connection (review M1). Dropping the future still cancels the handler, as before.
async fn catch_panic(req: Request, next: Next) -> Response {
    let wire = Wire::of_path(req.uri().path());
    match CatchUnwind(Box::pin(next.run(req))).await {
        Ok(response) => response,
        Err(panic) => wire.logged_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            ErrorPhase::Request,
            &format!("internal error: the request handler panicked ({})", panic_text(&*panic)),
        ),
    }
}
fn router(state: Arc<ServerState>) -> Router {
    let private = Router::new().route("/metrics", get(metrics));
    let private = admin_routes(private, crate::runtime_flags::global().enabled())
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/anthropic/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/models/{id}", get(model))
        .route("/anthropic/v1/models/{id}", get(model))
        .route("/v1/messages", post(messages))
        .route("/anthropic/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/anthropic/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/chat/completions", post(chat_completions))
        .route("/v1/responses", post(responses))
        .route("/responses", post(responses))
        .route_layer(middleware::from_fn_with_state(state.clone(), authenticate));
    private
        .route("/health", get(health))
        .fallback(fallback)
        .method_not_allowed_fallback(method_not_allowed)
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .layer(middleware::from_fn(catch_panic))
        .layer(middleware::from_fn(request_id))
        .with_state(state)
}
/// The boot warning for an open server on every interface (review M5): who
/// can use it, and the output a request without a budget may take.
fn open_server_warning(addr: &str, open: bool, default_max_tokens: Option<u64>) -> Option<String> {
    if !open || !(addr.starts_with("0.0.0.0") || addr.starts_with("[::]") || addr.starts_with("::")) {
        return None;
    }
    let cap = match default_max_tokens {
        Some(n) => format!("OpenAI-wire requests without a budget are capped at {n} tokens (WW_DEFAULT_MAX_TOKENS)"),
        None => "WW_DEFAULT_MAX_TOKENS is unset, so an OpenAI-wire request without max_tokens may generate up to the \
                 whole context window"
            .into(),
    };
    Some(format!(
        "warning: OPEN SERVER on {addr}: no API key is set (WW_API_KEY), so every inference route and /metrics \
         answer anyone who can reach this port; {cap}; set WW_API_KEY (and WW_DEFAULT_MAX_TOKENS=65536) or bind \
         --host 127.0.0.1"
    ))
}
/// Serve on the listener `Startup::bind` opened before the model load (ops review M7): it answered
/// 503 `starting` until here; the engine's router takes over once warm-up is done. The connection
/// layer (`http_server`, review M4: header and idle deadlines, connection cap) runs under both, from
/// the bind on.
pub fn serve(mut model: Model, tokenizer: Tokenizer, startup: Startup, config: ApiConfig) -> Result<()> {
    let addr = startup.addr.as_str();
    // Record the boot values of the runtime-switchable flags before serving.
    let open = config.key.is_none();
    let raw_admin = crate::env::var("WW_ADMIN_FLAGS").ok();
    let admin = crate::runtime_flags::admin_decision(raw_admin.as_deref(), open).map_err(|e| anyhow!(e))?;
    let flags = crate::runtime_flags::global();
    flags.boot();
    ensure!(
        flags.enabled() == admin,
        "runtime flag store armed before the open-server decision (call runtime_flags::set_open_server first)"
    );
    eprintln!(
        "admin flags: {}",
        match (admin, open) {
            (true, false) => "enabled (key required): GET/POST /admin/flags, POST /admin/flags/reset",
            (true, true) => "enabled (OPEN SERVER, explicit WW_ADMIN_FLAGS=1): anyone who can reach the port can change flags",
            (false, _) => "disabled (/admin/flags absent, every flag fixed at its boot value)",
        }
    );
    if let Some(line) = crate::think_style::boot_line() {
        eprintln!("{line}");
    }
    if let Some(line) = crate::thinking_temperature::boot_line() {
        eprintln!("{line}");
    }
    if let Some(line) = open_server_warning(addr, open, config.default_max_tokens) {
        eprintln!("{line}");
    }
    let limits = Limits::configured()?;
    // Review H1: exit this long after the engine went down (`liveness`); 0 = only report.
    let fault_exit = liveness::parse_fault_exit(crate::env::var("WW_FAULT_EXIT_SECONDS").ok().as_deref())?;
    // Review pass 2, N1: how long a graceful stop waits for open requests (0 = no deadline).
    let shutdown_drain = shutdown::parse_drain(crate::env::var("WW_SHUTDOWN_DRAIN_S").ok().as_deref())?;
    // Pass 3, Q2: mark the engine down when work is pending and no engine call returns for this long.
    let step_hang = crate::step_watch::parse_step_hang(crate::env::var("WW_STEP_HANG_S").ok().as_deref())?;
    let liveness = Arc::new(liveness::Liveness::default());
    // The HTTP limits (review M4) were read and logged by `Startup::bind`, before the model load.
    // Built before warm_up so a WW_TOKENIZER=fast|parallel boot with an unsupported tokenizer.json fails in
    // milliseconds, not after minutes of warm-up (review M2, docs/notes/tokenizer-fast-2026-12-13-review.md).
    let fast = crate::tokenizer_mode::build(&tokenizer)?.map(Arc::new);
    if let Some(line) = crate::tokenizer_mode::boot_line() {
        eprintln!("{line}");
    }
    startup.set_phase(StartPhase::Warming);
    model.warm_up(limits.resident)?;
    let mut plain = tokenizer.clone();
    plain.with_added_vocabulary(AddedVocabulary::new());
    let swap = SwapStore::configured()?;
    let (queue, jobs) = mpsc::channel(limits.live.max(QUEUE));
    let metrics = Arc::new(Mutex::new(Metrics {
        prefix_wait: scheduler::PrefixWait::configured()?,
        prefix_overlap: match crate::env::var("WW_PREFIX_OVERLAP").as_deref() {
            Ok("1") => Some(scheduler::PrefixOverlap::default()),
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => anyhow::bail!("WW_PREFIX_OVERLAP must be 0 or 1"),
        },
        max_seqs: limits.resident,
        max_live_seqs: limits.live,
        swap_quantum_steps: limits.quantum,
        live: live::Live { requests_enabled: config.metrics_requests, ..live::Live::default() },
        liveness: liveness.clone(),
        step_hang_s: step_hang.map_or(0, |d| d.as_secs()),
        step_watch: crate::step_watch::global().clone(),
        ..Metrics::default()
    }));
    let bound_metrics = metrics.clone();
    let (served, auth) = (
        config.describe(),
        if config.key.is_some() { "required" } else { "none (open server)" },
    );
    let state = Arc::new(ServerState {
        config,
        tokenizer: Arc::new(tokenizer),
        plain,
        fast,
        text_cache: match crate::env::var("WW_AGENT_TEXT_CACHE").as_deref() {
            // `WW_AGENT_TEXT_CACHE_MIB`: a bad budget fails the boot.
            Ok("1") => {
                chat::parse_text_cache_mib(crate::env::var("WW_AGENT_TEXT_CACHE_MIB").ok().as_deref())?;
                Some(chat::TextCache::default())
            }
            Ok("0") | Err(std::env::VarError::NotPresent) => None,
            _ => anyhow::bail!("WW_AGENT_TEXT_CACHE must be 0 or 1"),
        },
        queue,
        context: model.max_context(),
        encoders: Arc::new(Semaphore::new(limits.live.max(QUEUE))),
        swap: swap.clone(),
        metrics: metrics.clone(),
        liveness: liveness.clone(),
    });
    let tokenizer = state.tokenizer.clone();
    let Startup { runtime, gate, mut server, stop, force, local, .. } = startup;
    let app = router(state);
    let handle = runtime.handle().clone();
    let mut engine = ServingModel { model, swap };
    let exited = liveness.clone();
    // Set once the listener begins to stop: from then on the queue closing is the normal shutdown,
    // not a fault (review F1: the worker's exit used to mark the engine down on every SIGTERM, which
    // could turn a clean stop into a non-zero exit that skipped the prefix tier's flush).
    let stopping = Arc::new(AtomicBool::new(false));
    let stopping_worker = stopping.clone();
    let worker = std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || {
            schedule(&mut engine, &tokenizer, jobs, limits, &metrics, &handle);
            // A panic marked the engine down inside `schedule`; a return means the queue closed.
            if !stopping_worker.load(Ordering::SeqCst) {
                exited.mark_down("inference thread exited while serving (job queue closed)");
            }
            // `engine` (with the prefix tier: its drop flushes pending persists) is dropped here.
        })?;
    let fault_liveness = liveness.clone();
    let served = runtime.block_on(async {
        // Signal handlers only from here: SIGTERM during the load stops the process as before.
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        let mut interrupt =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
        crate::boot_progress::finish();
        gate.ready(app);
        lock_metrics(&bound_metrics).serving_since = Some(Instant::now());
        // Pass 3, Q2: the step watchdog, from serving on (boot and warm-up never trip it); it ends
        // with the runtime.
        tokio::spawn(liveness::step_watchdog(fault_liveness.clone(), crate::step_watch::global().clone(), step_hang));
        eprintln!("serving {served} on {local} (engine: {ENGINE_NAME}; api key: {auth})");
        let fault = tokio::select! {
            _ = terminate.recv() => false,
            _ = interrupt.recv() => false,
            () = liveness::fault_shutdown(&fault_liveness, fault_exit) => {
                eprintln!("engine down: stopping the listener (WW_FAULT_EXIT_SECONDS) and exiting");
                true
            }
        };
        stopping.store(true, Ordering::SeqCst);
        stop.notify_one();
        // A fault shutdown gives open connections `DRAIN` to finish, then stops waiting.
        let finished = if fault {
            tokio::time::timeout(liveness::DRAIN, &mut server).await.ok()
        } else {
            // Review pass 2, N1: a graceful stop waits `WW_SHUTDOWN_DRAIN_S` (a second signal: 5 s
            // more at most), then closes the remaining connections, so the worker below is joined
            // (prefix flush) before the container's SIGKILL.
            let again = async {
                tokio::select! {
                    _ = terminate.recv() => {}
                    _ = interrupt.recv() => {}
                }
            };
            shutdown::drain(&mut server, shutdown_drain, again, || force.notify_one()).await.0
        };
        // Dropping the router (its state holds the job queue's sender) lets the worker finish.
        gate.release();
        match finished {
            Some(joined) => joined.map_err(|e| anyhow!("listener task failed: {e}"))?.map_err(anyhow::Error::from),
            None => Ok(()),
        }
    });
    // Review H1: the engine is down and WW_FAULT_EXIT_SECONDS is on: exit non-zero. Pass 3, Q1: the
    // state is read after the drain, so a fault that began during a stop's drain takes this arm too
    // (exit 1). The worker's own exit after the stop began is no fault (`stopping`, review F1).
    let down = liveness::exit_result(fault_liveness.reason().as_deref(), fault_exit);
    let status = i32::from(down.is_err());
    let runtime = if down.is_err() {
        // The inference thread may be dead or stuck in the faulted device, so it gets a bounded wait
        // only (review F3): once the runtime's tasks (and with them the job queue's senders) are
        // gone it leaves its loop and drops the engine, whose prefix tier writes its pending
        // persists (host-only disk I/O).
        runtime.shutdown_timeout(Duration::from_secs(5));
        None
    } else {
        Some(runtime)
    };
    // Pass 3, Q1: a stop joins the inference thread with the same bound as the fault exit. The router
    // was released above, so the job queue is closed and a healthy thread leaves its loop; a thread
    // stuck in the driver would otherwise hold the stop until Docker's SIGKILL, and the prefix tier's
    // parked and pending writes would be lost.
    let joined = end_inference_thread(worker, status, down.as_ref().err());
    if let Some(runtime) = runtime {
        // Review L7: bounded, so a blocking task on a wedged device (a `/metrics` GPU sample)
        // cannot hold the exit either.
        runtime.shutdown_timeout(Duration::from_secs(5));
    }
    served.and(down).and(joined)
}

/// The end of the inference thread, for the stop (`status` 0) and the fault exit (`status` 1):
/// `shutdown::finish_worker` with `FLUSH_WAIT`, then join it, or (still busy after the wait and the
/// host-only prefix flush) `_exit(status)` without exit handlers.
fn end_inference_thread(worker: std::thread::JoinHandle<()>, status: i32, down: Option<&anyhow::Error>) -> Result<()> {
    let context = liveness::stuck_context(status);
    let flush = || {
        // Prefix review pass 2, N2: the engine drop that flushes the prefix tier never runs on a
        // stuck thread; its parked and pending writes need no GPU, so they are written here
        // (bounded by PERSIST_FLUSH_WAIT).
        let flushed = crate::prefix::persist::flush_process(liveness::PERSIST_FLUSH_WAIT);
        eprintln!("{}", liveness::stuck_flush_line(context, flushed));
    };
    match shutdown::finish_worker(|| worker.is_finished(), liveness::FLUSH_WAIT, Duration::from_millis(100), status, flush) {
        shutdown::Finish::Join => match worker.join() {
            Ok(()) => {
                if status != 0 {
                    eprintln!("inference thread ended (prefix tier flushed)");
                }
                Ok(())
            }
            Err(_) if status != 0 => {
                eprintln!("inference thread ended with a panic (prefix tier flush not confirmed)");
                Ok(())
            }
            Err(_) => Err(anyhow!("inference worker panicked")),
        },
        shutdown::Finish::HardExit(status) => {
            // API review pass 2, N3: returning from `main` would run the C exit handlers and the
            // CUDA runtime's teardown under a thread stuck in the driver, which can hang the
            // process so the restart policy never fires (fault) or the stop runs to SIGKILL. `_exit`
            // skips them.
            let error = down.map(|e| format!("\nError: {e:?}")).unwrap_or_default();
            eprintln!("{context}: exiting at once with status {status}, without exit handlers or CUDA teardown{error}");
            shutdown::hard_exit(status);
        }
    }
}

#[derive(PartialEq, Clone, Copy)]
enum Kind {
    Text,
    Reason,
}
struct Output {
    wire: Wire,
    id: String,
    /// The requested model id, echoed back.
    model: String,
    created: u64,
    prompt: usize,
    /// Prompt tokens restored from the prefix cache at admission.
    cached: usize,
    /// Generated tokens consumed while the model was still thinking.
    reasoning_tokens: usize,
    blocks: Vec<Value>,
    active: Option<Kind>,
    n_calls: usize,
    include_usage: bool,
    /// Responses `sequence_number` of the next event.
    seq: Cell<u64>,
    /// (tool name, namespace) for Responses calls (`function_call.namespace`).
    namespaces: Vec<(String, String)>,
}
impl Output {
    fn new(wire: Wire, input: &Prepared) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let id = match wire {
            Wire::Anthropic => format!("msg-{created:x}-{n:x}"),
            Wire::OpenAi => format!("chatcmpl-{created:x}-{n:x}"),
            Wire::Responses => format!("resp_{created:x}_{n:x}"),
        };
        Self {
            wire,
            id,
            model: input.model.clone(),
            created,
            prompt: input.ids.len(),
            cached: 0,
            reasoning_tokens: 0,
            blocks: vec![],
            active: None,
            n_calls: 0,
            include_usage: input.include_usage,
            seq: Cell::new(0),
            namespaces: input.namespaces.clone(),
        }
    }
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
    }
    fn anthropic_usage(&self, count: usize) -> Value {
        json!({"input_tokens":self.prompt - self.cached,"output_tokens":count,
            "cache_read_input_tokens":self.cached,"cache_creation_input_tokens":0})
    }
    fn anthropic(
        &self,
        blocks: &[Value],
        reason: Option<&str>,
        stop: Option<&str>,
        count: usize,
    ) -> Value {
        json!({"id":self.id,"type":"message","role":"assistant","model":self.model,"content":blocks,
            "stop_reason":reason,"stop_sequence":stop,"usage":self.anthropic_usage(count)})
    }
    fn openai_usage(&self, count: usize) -> Value {
        json!({"prompt_tokens":self.prompt,"completion_tokens":count,"total_tokens":self.prompt+count,
            "prompt_tokens_details":{"cached_tokens":self.cached},
            "completion_tokens_details":{"reasoning_tokens":self.reasoning_tokens},
            "prompt_cache_hit_tokens":self.cached,"prompt_cache_miss_tokens":self.prompt - self.cached})
    }
    fn responses_usage(&self, count: usize) -> Value {
        json!({"input_tokens":self.prompt,"input_tokens_details":{"cached_tokens":self.cached},
            "output_tokens":count,"output_tokens_details":{"reasoning_tokens":self.reasoning_tokens},
            "total_tokens":self.prompt+count})
    }
    /// Responses output item id for block `index`.
    fn item_id(&self, index: usize) -> String {
        let kind = match self.blocks[index]["type"].as_str() {
            Some("thinking") => "rs",
            Some("tool_use") => "fc",
            _ => "msg",
        };
        format!("{kind}_{}_{index}", self.id.trim_start_matches("resp_"))
    }
    /// Responses output item for block `index`, as it stands.
    fn item(&self, index: usize) -> Value {
        let b = &self.blocks[index];
        let id = self.item_id(index);
        match b["type"].as_str() {
            Some("thinking") => json!({"id":id,"type":"reasoning","summary":[],
                "content":[{"type":"reasoning_text","text":b["thinking"]}]}),
            Some("tool_use") => {
                let mut item = json!({"id":id,"type":"function_call","status":"completed",
                    "call_id":b["id"],"name":b["name"],"arguments":b["input"].to_string()});
                if let Some((_, ns)) = self.namespaces.iter().find(|(name, _)| b["name"] == name.as_str()) {
                    item["namespace"] = json!(ns);
                }
                item
            }
            _ => json!({"id":id,"type":"message","role":"assistant","status":"completed",
                "content":[{"type":"output_text","text":b["text"],"annotations":[],"logprobs":[]}]}),
        }
    }
    fn response(&self, status: &str, usage: Value) -> Value {
        let output: Vec<Value> = if status == "in_progress" {
            vec![]
        } else {
            (0..self.blocks.len()).map(|i| self.item(i)).collect()
        };
        json!({"id":self.id,"object":"response","created_at":self.created,"status":status,
            "model":self.model,"output":output,"usage":usage,"error":null,"incomplete_details":null})
    }
    /// One Responses SSE event: `event: <type>`, data `{type, sequence_number, ...fields}`.
    fn event(&self, tx: Option<&EventChannel>, ty: &str, fields: Value) -> Result<()> {
        let mut data = json!({"type":ty,"sequence_number":self.seq.get()});
        if let Value::Object(fields) = fields {
            data.as_object_mut().unwrap().extend(fields);
        }
        self.seq.set(self.seq.get() + 1);
        send(tx, Some(ty), data)
    }
    fn start(&self, tx: Option<&EventChannel>) -> Result<()> {
        if tx.is_none() {
            return Ok(());
        }
        match self.wire {
            Wire::Anthropic => {
                send(
                    tx,
                    Some("message_start"),
                    json!({"type":"message_start","message":self.anthropic(&[],None,None,0)}),
                )?;
                send(tx, Some("ping"), json!({"type":"ping"}))
            }
            Wire::OpenAi => send(
                tx,
                None,
                self.chunk(json!({"role":"assistant","content":""}), None),
            ),
            Wire::Responses => {
                let response = self.response("in_progress", Value::Null);
                self.event(tx, "response.created", json!({"response":response}))?;
                self.event(tx, "response.in_progress", json!({"response":response}))
            }
        }
    }
    fn close_block(&mut self, tx: Option<&EventChannel>) -> Result<()> {
        let Some(kind) = self.active.take() else { return Ok(()) };
        if tx.is_none() {
            return Ok(());
        }
        let index = self.blocks.len() - 1;
        match self.wire {
            Wire::Anthropic => send(
                tx,
                Some("content_block_stop"),
                json!({"type":"content_block_stop","index":index}),
            )?,
            Wire::OpenAi => {}
            Wire::Responses => {
                let item_id = self.item_id(index);
                match kind {
                    Kind::Reason => self.event(tx, "response.reasoning_text.done", json!({"item_id":item_id,
                        "output_index":index,"content_index":0,"text":self.blocks[index]["thinking"]}))?,
                    Kind::Text => {
                        let text = &self.blocks[index]["text"];
                        self.event(tx, "response.output_text.done", json!({"item_id":item_id,
                            "output_index":index,"content_index":0,"text":text,"logprobs":[]}))?;
                        self.event(tx, "response.content_part.done", json!({"item_id":item_id,
                            "output_index":index,"content_index":0,
                            "part":{"type":"output_text","text":text,"annotations":[]}}))?;
                    }
                }
                self.event(tx, "response.output_item.done", json!({"output_index":index,"item":self.item(index)}))?;
            }
        }
        Ok(())
    }
    fn append(&mut self, delta: Delta, tx: Option<&EventChannel>) -> Result<()> {
        let (kind, text, field, openai) = match delta {
            Delta::Reason(s) => (Kind::Reason, s, "thinking", "reasoning_content"),
            Delta::Text(s) => (Kind::Text, s, "text", "content"),
            Delta::Tool(c) => {
                self.close_block(tx)?;
                let id = format!("call-{}-{}", self.id, self.n_calls);
                let i = self.blocks.len();
                let args = c.args.to_string();
                if tx.is_some() {
                    match self.wire {
                    Wire::Anthropic => {
                        send(tx,Some("content_block_start"),json!({"type":"content_block_start","index":i,"content_block":{"type":"tool_use","id":id,"name":c.name,"input":{}}}))?;
                        send(tx,Some("content_block_delta"),json!({"type":"content_block_delta","index":i,"delta":{"type":"input_json_delta","partial_json":args}}))?;
                        send(tx,Some("content_block_stop"),json!({"type":"content_block_stop","index":i}))?;
                    }
                    Wire::OpenAi => send(tx,None,self.chunk(json!({"tool_calls":[{"index":self.n_calls,"type":"function","id":id,"function":{"name":c.name,"arguments":args}}]}),None))?,
                    Wire::Responses => {}
                }
                }
                self.n_calls += 1;
                self.blocks
                    .push(json!({"type":"tool_use","id":id,"name":c.name,"input":c.args}));
                if tx.is_some() && self.wire == Wire::Responses {
                    let item_id = self.item_id(i);
                    let mut item = self.item(i);
                    item["status"] = json!("in_progress");
                    item["arguments"] = json!("");
                    self.event(tx, "response.output_item.added", json!({"output_index":i,"item":item}))?;
                    self.event(tx, "response.function_call_arguments.delta",
                        json!({"item_id":item_id,"output_index":i,"delta":args}))?;
                    self.event(tx, "response.function_call_arguments.done",
                        json!({"item_id":item_id,"output_index":i,"name":c.name,"arguments":args}))?;
                    self.event(tx, "response.output_item.done", json!({"output_index":i,"item":self.item(i)}))?;
                }
                return Ok(());
            }
        };
        if self.active != Some(kind) {
            self.close_block(tx)?;
            let mut block = json!({"type":field,field:""});
            if kind == Kind::Reason {
                block["signature"] = json!("")
            }
            let index = self.blocks.len();
            if self.wire == Wire::Anthropic && tx.is_some() {
                send(
                    tx,
                    Some("content_block_start"),
                    json!({"type":"content_block_start","index":index,"content_block":block}),
                )?;
            }
            self.blocks.push(block);
            self.active = Some(kind);
            if self.wire == Wire::Responses && tx.is_some() {
                let item_id = self.item_id(index);
                let mut item = self.item(index);
                match kind {
                    Kind::Reason => item["content"] = json!([]),
                    Kind::Text => {
                        item["content"] = json!([]);
                        item["status"] = json!("in_progress");
                    }
                }
                self.event(tx, "response.output_item.added", json!({"output_index":index,"item":item}))?;
                if kind == Kind::Text {
                    self.event(tx, "response.content_part.added", json!({"item_id":item_id,"output_index":index,
                        "content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}))?;
                }
            }
        }
        let index = self.blocks.len() - 1;
        if let Value::String(s) = &mut self.blocks[index][field] {
            s.push_str(&text)
        }
        if tx.is_none() {
            return Ok(());
        }
        match self.wire {
            Wire::Anthropic => send(
                tx,
                Some("content_block_delta"),
                json!({"type":"content_block_delta","index":index,"delta":{"type":format!("{field}_delta"),field:text}}),
            ),
            Wire::OpenAi => send(tx, None, self.chunk(json!({openai:text}), None)),
            Wire::Responses => {
                let item_id = self.item_id(index);
                match kind {
                    Kind::Reason => self.event(tx, "response.reasoning_text.delta",
                        json!({"item_id":item_id,"output_index":index,"content_index":0,"delta":text})),
                    Kind::Text => self.event(tx, "response.output_text.delta",
                        json!({"item_id":item_id,"output_index":index,"content_index":0,"delta":text,"logprobs":[]})),
                }
            }
        }
    }
    fn finish(
        &mut self,
        tx: Option<&EventChannel>,
        length: bool,
        stop: Option<&str>,
        count: usize,
    ) -> Result<Value> {
        self.close_block(tx)?;
        let reason = if stop.is_some() {
            "stop_sequence"
        } else if length {
            "max_tokens"
        } else if self.n_calls > 0 {
            "tool_use"
        } else {
            "end_turn"
        };
        match self.wire {
            Wire::Anthropic => {
                if tx.is_some() {
                    let ordered = json!({"output_tokens":count,"input_tokens":self.prompt - self.cached,
                        "cache_read_input_tokens":self.cached,"cache_creation_input_tokens":0});
                    send(
                        tx,
                        Some("message_delta"),
                        json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":stop},"usage":ordered}),
                    )?;
                    send(tx, Some("message_stop"), json!({"type":"message_stop"}))?;
                    return Ok(Value::Null);
                }
                return Ok(self.anthropic(&self.blocks, Some(reason), stop, count));
            }
            Wire::Responses => {
                let status = if length { "incomplete" } else { "completed" };
                let mut response = self.response(status, self.responses_usage(count));
                if length {
                    response["incomplete_details"] = json!({"reason":"max_output_tokens"});
                }
                if tx.is_some() {
                    let ty = if length { "response.incomplete" } else { "response.completed" };
                    self.event(tx, ty, json!({"response":response}))?;
                    return Ok(Value::Null);
                }
                return Ok(response);
            }
            Wire::OpenAi => {}
        }
        let reason = match reason {
            "max_tokens" => "length",
            "tool_use" => "tool_calls",
            _ => "stop",
        };
        let usage = self.openai_usage(count);
        if tx.is_some() {
            send(tx, None, self.chunk(json!({}), Some(reason)))?;
            if self.include_usage {
                let mut last = self.chunk(json!({}), None);
                last["choices"] = json!([]);
                last["usage"] = usage;
                send(tx, None, last)?;
            }
            done(tx)?;
            return Ok(Value::Null);
        }
        let mut answer = String::new();
        let mut reasoning = String::new();
        let mut calls = vec![];
        for b in &self.blocks {
            match b["type"].as_str() {
                Some("text") => answer.push_str(b["text"].as_str().unwrap()),
                Some("thinking") => reasoning.push_str(b["thinking"].as_str().unwrap()),
                Some("tool_use") => calls.push(json!({"id":b["id"],"type":"function","function":{"name":b["name"],"arguments":b["input"].to_string()}})),
                _ => unreachable!()
            }
        }
        let mut msg = json!({"role":"assistant","content":answer});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            msg["tool_calls"] = json!(calls);
        }
        Ok(
            json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,
            "choices":[{"index":0,"message":msg,"finish_reason":reason}],"usage":usage}),
        )
    }
}
fn send(tx: Option<&EventChannel>, name: Option<&str>, value: Value) -> Result<()> {
    if let Some(tx) = tx {
        let mut event = Event::default().data(value.to_string());
        if let Some(n) = name {
            event = event.event(n);
        }
        tx.send(event)?;
    }
    Ok(())
}
fn done(tx: Option<&EventChannel>) -> Result<()> {
    if let Some(tx) = tx {
        tx.send(Event::default().data("[DONE]"))?
    }
    Ok(())
}
type Decoder<'t> = DecodeStream<
    't,
    ModelWrapper,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

struct Active<'t, S> {
    session: S,
    decoder: Decoder<'t>,
    parser: Parser,
    output: Output,
    reply: Reply,
    count: usize,
    ready: bool,
    prefix_donor: bool,
    slice_steps: usize,
    suspend_retry: Option<(Instant, Duration)>,
    /// `/metrics` bookkeeping (arrival, first token, steps, the row).
    track: live::Track,
    /// The request and thinking temperatures; the scheduler picks one per step.
    sampling: crate::thinking_temperature::Sampling,
    /// `WW_PREFIX_SHARE`: share-restored prompt rows already moved from
    /// prefilled to restored (`scheduler::fold`).
    share_restored: usize,
}
impl<S> Active<'_, S> {
    fn consume(&mut self, step: Step) -> Result<Option<Value>> {
        let stream = self.reply.stream();
        if self.track.first_token.is_none() && (!step.tokens.is_empty() || step.eos) {
            let now = Instant::now();
            self.track.first_token = Some(now);
            self.track.decode_since = Some(now);
        }
        for token in step.tokens {
            self.count += 1;
            if self.parser.reasoning() {
                self.output.reasoning_tokens += 1;
            }
            if let Some(text) = self.decoder.step(token).map_err(|e| anyhow!("{e}"))? {
                for delta in self.parser.push(&text, false)? {
                    self.output.append(delta, stream)?;
                }
            }
            if self.parser.stop.is_some() {
                break;
            }
        }
        if !step.finished && self.parser.stop.is_none() {
            return Ok(None);
        }
        let stopped = self.parser.stop.is_some();
        if step.eos && !stopped {
            self.count += 1;
        }
        for delta in self.parser.push("", true)? {
            self.output.append(delta, stream)?;
        }
        // The final push can fire a stop the parser held back while a calls
        // marker was still possible (`Parser::push`): the answer then ended at
        // that stop, not at the output limit, on every wire (review of
        // review/api-semantics, F1).
        let length = step.finished && !step.eos && self.parser.stop.is_none();
        // A calls block the model left open (or wrote malformed, `Parser::push`)
        // is answer text, not a server error (review M3). A block cut by the
        // output limit is dropped as before: `length` says why.
        if !length {
            if let Some(delta) = self.parser.abandon_call() {
                self.output.append(delta, stream)?;
            }
        }
        if self.parser.dropped_calls > 0 {
            eprintln!(
                "note: request {}: parallel tool calls are off, kept the first call and dropped {} later call(s)",
                self.output.id, self.parser.dropped_calls
            );
        }
        if let Some(error) = &self.parser.malformed_error {
            let error: String = error.chars().take(200).collect();
            eprintln!(
                "warning: request {}: the model wrote {} tool call block(s) that did not parse, returned as text: {}",
                self.output.id,
                self.parser.malformed,
                error.replace('\n', "\\n")
            );
        }
        Ok(Some(self.output.finish(
            stream,
            length,
            self.parser.stop.as_deref(),
            self.count,
        )?))
    }
}
fn respond(reply: Reply, output: &Output, result: Result<Value>, runtime: &tokio::runtime::Handle) {
    match reply {
        Reply::Json(tx) => {
            let _ = tx.send(result);
        }
        Reply::Stream(tx) => {
            if let Err(e) = result {
                if tx.sender.is_closed() {
                    return;
                }
                let detail = json!({"type":"api_error", "message":format!("{e:#}")});
                match output.wire {
                    Wire::Anthropic => {
                        let _ = send(
                            Some(&tx),
                            Some("error"),
                            json!({"type":"error","error":detail}),
                        );
                    }
                    Wire::OpenAi => {
                        let _ = send(Some(&tx), None, json!({"error":detail}));
                        let _ = done(Some(&tx));
                    }
                    Wire::Responses => {
                        let mut response = output.response("failed", Value::Null);
                        response["error"] = json!({"code":"server_error","message":format!("{e:#}")});
                        let _ = output.event(Some(&tx), "response.failed", json!({"response":response}));
                    }
                }
            }
            tx.finish(runtime);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{models::wordlevel::WordLevel, AddedToken};

    #[test]
    fn unit_test_default_never_samples_gpus() {
        // `/metrics` with `ApiConfig::default()` must not call cudaSetDevice/cudaMemGetInfo in tests.
        assert!(!ApiConfig::default().metrics_gpu);
        // Production reads WW_METRICS_GPU in `from_env`; unset keeps the sampling on.
        if crate::env::var_os("WW_METRICS_GPU").is_none() {
            assert!(ApiConfig::from_env(None).map(|c| c.metrics_gpu).unwrap_or(true));
        }
        assert!(switch_value("WW_METRICS_GPU", None, true).unwrap());
    }

    pub(super) struct TestSession {
        id: u32,
        prefix: u32,
        rounds: usize,
        limit: usize,
        prefill_ticks: usize,
        saved: Option<crate::swap::SwapHandle>,
        reused: usize,
        /// The sampling of the next step (`BatchEngine::set_sampling`).
        sampling: crate::thinking_temperature::Step,
        /// `TestEngine::drafts` / `restore` at admission.
        drafts: bool,
        restore: crate::model::Restore,
    }
    #[derive(Default)]
    pub(super) struct TestEngine {
        pub(super) calls: Vec<Vec<u32>>,
        // Inject requests after the first quantum of an existing request.
        pub(super) arrivals: Option<(mpsc::Sender<Job>, Vec<Job>)>,
        pub(super) arrival_step: usize,
        pub(super) stalled: Option<mpsc::Receiver<Result<Event, Infallible>>>,
        pub(super) output_token: u32,
        pub(super) prefill_ticks: usize,
        pub(super) reused: usize,
        pub(super) store: Option<SwapStore>,
        pub(super) fail_resume: Option<u32>,
        pub(super) large_state: Option<u32>,
        pub(super) cancel_on_suspend: Option<(u32, oneshot::Receiver<Result<Value>>)>,
        pub(super) restored: Vec<u32>,
        pub(super) idle_arrival: Option<(mpsc::Sender<Job>, Job)>,
        pub(super) grace_barrier: Mutex<Option<Arc<std::sync::Barrier>>>,
        pub(super) idle_calls: usize,
        pub(super) idle_calls_at_start: Option<usize>,
        /// Own-output round 5: idle replay steps left (`idle_pending` while
        /// nonzero; each `idle_tool_step` runs one, 64 rows), the hook run
        /// inside each with its number (from 1), the time of each step, and
        /// the time of the first `start`.
        pub(super) idle_work: usize,
        pub(super) idle_hook: Option<Box<dyn FnMut(usize)>>,
        pub(super) idle_step_times: Vec<Instant>,
        pub(super) started_at: Option<Instant>,
        pub(super) close_after_step: Option<oneshot::Receiver<Result<Value>>>,
        pub(super) first_step_delay: Duration,
        /// Runs inside every step (as the step's launches would), with the
        /// step number.
        pub(super) step_hook: Option<Box<dyn FnMut(usize)>>,
        /// When nonempty: emit these tokens one per step instead of
        /// `output_token`, ending with EOS after the last one.
        pub(super) script: Vec<u32>,
        /// Per step, each stepped session's sampling (temperature, boundary
        /// cut), as the model would read it in that step.
        pub(super) samplings: Vec<Vec<crate::thinking_temperature::Step>>,
        /// Report draft counts per step (`draft_split`): per round 1 learned round
        /// (3 proposed, 2 accepted), every second round 1 lookup round (2 proposed, 1 accepted).
        pub(super) drafts: bool,
        /// Every session's prefix restore (`/metrics` `requests[].restore_*`).
        pub(super) restore: crate::model::Restore,
        /// `WW_PREFIX_RESTORE_ASYNC`: the reader pool; the gated fake reads by
        /// job id (the read returns when the gate sends; whether it succeeds);
        /// per `start`, the job id and what its read held then (`None`: nothing
        /// landed, `Some(ok)`: landed bytes or a failed read).
        pub(super) reads: crate::prefix::restore_pool::Pool,
        pub(super) slow_reads: std::collections::HashMap<u32, (std::sync::mpsc::Receiver<()>, bool)>,
        pub(super) read_at_start: Vec<(u32, Option<bool>)>,
        /// `WW_PREFIX_QUEUE_PIN`: jobs (by id) whose prefetch pins their key
        /// `[id; 32]`, and per `start` whether that key was still pinned.
        pub(super) queue_pins: crate::prefix::restore_pool::QueuePins,
        pub(super) pin_ids: std::collections::HashSet<u32>,
        pub(super) pinned_at_start: Vec<(u32, bool)>,
        /// A lasting fault (`BatchEngine::fault`, as `Model::gpu_fault`).
        pub(super) gpu_fault: Option<String>,
        /// A sticky CUDA error: every step fails and `probe_fault` reports it.
        pub(super) sticky: Option<String>,
        /// Every `start` fails with this error (a sticky error that surfaces at admission).
        pub(super) fail_start: Option<String>,
        /// Review N2: prefix-tier idle ticks still wanted (`prefix_idle_work` while nonzero), and the
        /// time of each tick.
        pub(super) prefix_ticks_left: usize,
        pub(super) prefix_ticks: Vec<Instant>,
    }
    impl BatchEngine for TestEngine {
        type Session = TestSession;
        fn start(&mut self, ids: Vec<u32>, limit: usize, temperature: f32, _: Option<u64>) -> Result<TestSession> {
            if let Some(error) = &self.fail_start {
                return Err(anyhow!("{error}"));
            }
            self.idle_calls_at_start = Some(self.idle_calls);
            self.started_at.get_or_insert_with(Instant::now);
            let id = *ids.last().unwrap();
            self.read_at_start.push((id, self.reads.take(&[id as u8; 32]).map(|r| r.is_ok())));
            self.pinned_at_start.push((id, self.queue_pins.contains(&[id as u8; 32])));
            Ok(TestSession {
                id: *ids.last().unwrap(),
                prefix: ids[0],
                rounds: 0,
                limit,
                prefill_ticks: self.prefill_ticks,
                saved: None,
                reused: self.reused,
                sampling: crate::thinking_temperature::Step { temperature, ..Default::default() },
                drafts: self.drafts,
                restore: self.restore,
            })
        }
        fn prefetch(&mut self, ids: &[u32], _: usize) -> crate::prefix::restore_pool::Prefetch {
            let id = *ids.last().unwrap();
            match self.slow_reads.remove(&id) {
                Some((gate, ok)) => self.reads.start([id as u8; 32], 6, move || {
                    let _ = gate.recv();
                    if ok { Ok(vec![id as u8; 64]) } else { anyhow::bail!("damaged KV payload") }
                }),
                None if self.pin_ids.contains(&id) => {
                    crate::prefix::restore_pool::Prefetch::Pinned(self.queue_pins.pin(vec![([id as u8; 32], 0)]))
                }
                None => crate::prefix::restore_pool::Prefetch::NotNeeded,
            }
        }
        fn restore_room(&self) -> bool {
            self.reads.has_room(6)
        }
        fn idle_tool_delay(&self) -> Option<std::time::Duration> {
            self.grace_barrier.lock().unwrap().take().map(|gate| {
                gate.wait();
                std::time::Duration::from_secs(10)
            })
        }
        fn idle_tool_step(&mut self) -> Result<usize> {
            self.idle_calls += 1;
            if self.idle_work > 0 {
                self.idle_work -= 1;
                self.idle_step_times.push(Instant::now());
                let n = self.idle_step_times.len();
                if let Some(hook) = &mut self.idle_hook {
                    hook(n);
                }
                return Ok(64);
            }
            if let Some((tx, job)) = self.idle_arrival.take() {
                tx.try_send(job)
                    .unwrap_or_else(|_| panic!("queue full during idle step"));
                return Ok(64);
            }
            Ok(0)
        }
        fn idle_pending(&self) -> bool {
            self.idle_work > 0 || self.idle_arrival.is_some()
        }
        fn prefix_idle_work(&self) -> bool {
            self.prefix_ticks_left > 0
        }
        fn prefix_idle_tick(&mut self) {
            self.prefix_ticks_left = self.prefix_ticks_left.saturating_sub(1);
            self.prefix_ticks.push(Instant::now());
        }
        fn idle_step_own(&self) -> bool {
            self.idle_work > 0 || !self.idle_step_times.is_empty()
        }
        fn prefill(s: &TestSession) -> bool {
            s.rounds <= s.prefill_ticks
        }
        fn processed(s: &TestSession) -> usize {
            s.rounds + s.reused
        }
        fn draft_split(s: &TestSession) -> crate::model::DraftSplit {
            use crate::model::{DraftSplit, SourceCounts};
            if !s.drafts {
                return DraftSplit::default();
            }
            let (r, l) = (s.rounds as u64, (s.rounds / 2) as u64);
            DraftSplit {
                learned: SourceCounts { rounds: r, proposed: 3 * r, accepted: 2 * r },
                lookup: SourceCounts { rounds: l, proposed: 2 * l, accepted: l },
            }
        }
        fn restore(s: &TestSession) -> crate::model::Restore {
            s.restore
        }
        fn pending_shared_rows(&self, ids: &[u32], _: usize, donor: &TestSession) -> usize {
            if donor.prefix == ids[0] { 16384usize.saturating_sub(self.reused) } else { 0 }
        }
        fn suspend(&mut self, s: &mut TestSession) -> Result<()> {
            assert!(s.saved.is_none());
            let store = self
                .store
                .as_ref()
                .context("unexpected suspend in resident-only test")?;
            let mut bytes = s.rounds.to_le_bytes().to_vec();
            if self.large_state == Some(s.id) {
                bytes.resize(1024, 0);
            }
            s.saved = Some(store.put(bytes)?);
            s.rounds = 0;
            if self
                .cancel_on_suspend
                .as_ref()
                .is_some_and(|(id, _)| *id == s.id)
            {
                self.cancel_on_suspend.take();
            }
            Ok(())
        }
        fn resume(&mut self, s: &mut TestSession) -> Result<()> {
            self.restored.push(s.id);
            ensure!(self.fail_resume != Some(s.id), "unreadable test snapshot");
            let image = s.saved.take().unwrap().read()?;
            s.rounds = usize::from_le_bytes(image.as_ref().try_into()?);
            Ok(())
        }
        fn set_sampling(s: &mut TestSession, step: crate::thinking_temperature::Step) {
            s.sampling = step;
        }
        fn fault(&self) -> Option<&str> {
            self.gpu_fault.as_deref()
        }
        fn probe_fault(&mut self) -> Option<String> {
            self.sticky.clone()
        }
        fn step(&mut self, sessions: &mut [&mut TestSession]) -> Vec<Result<Step>> {
            self.calls.push(sessions.iter().map(|s| s.id).collect());
            if self.sticky.is_some() {
                return sessions.iter().map(|_| Err(anyhow!("CUDA error: an illegal memory access was encountered"))).collect();
            }
            self.samplings.push(sessions.iter().map(|s| s.sampling).collect());
            let n = self.calls.len();
            if let Some(hook) = self.step_hook.as_mut() {
                hook(n);
            }
            self.close_after_step.take();
            if self.calls.len() == 1 && !self.first_step_delay.is_zero() {
                std::thread::sleep(self.first_step_delay);
            }
            if self.calls.len() == self.arrival_step.max(1) {
                if let Some((tx, arrivals)) = self.arrivals.take() {
                    for job in arrivals {
                        tx.try_send(job)
                            .unwrap_or_else(|_| panic!("test queue full"));
                    }
                }
            }
            if self.calls.len() == 4 {
                self.stalled.take();
            }
            sessions
                .iter_mut()
                .map(|s| {
                    assert!(s.saved.is_none());
                    ensure!(s.id != 99, "bad session");
                    s.rounds += 1;
                    let emitted = s.rounds.saturating_sub(s.prefill_ticks);
                    let scripted_end = !self.script.is_empty() && emitted >= self.script.len();
                    Ok(Step {
                        tokens: if emitted == 0 {
                            vec![]
                        } else if self.script.is_empty() {
                            vec![self.output_token]
                        } else {
                            vec![self.script[(emitted - 1).min(self.script.len() - 1)]]
                        },
                        finished: s.rounds == s.limit + s.prefill_ticks || scripted_end,
                        eos: scripted_end && s.rounds < s.limit + s.prefill_ticks,
                    })
                })
                .collect()
        }
    }
    pub(super) fn tokenizer() -> (Tokenizer, u32) {
        let mut tokenizer = Tokenizer::new(WordLevel::default());
        tokenizer.add_tokens(&[AddedToken::from("abc", false)]);
        let token = tokenizer.token_to_id("abc").unwrap();
        (tokenizer, token)
    }
    pub(super) fn job(id: u32, max_tokens: usize) -> (Job, oneshot::Receiver<Result<Value>>) {
        let (send, recv) = oneshot::channel();
        let input = Prepared {
            model: DEFAULT_MODEL_ID.into(),
            ids: vec![id],
            thinking: false,
            tools: false,
            max_tokens,
            requested: Some(max_tokens as u64),
            temperature: 0.,
            thinking_temperature: None,
            think_style: None,
            seed: None,
            stops: vec![],
            stream: false,
            include_usage: false,
            default_max: DEFAULT_MAX_TOKENS,
            dropped: vec![],
            namespaces: vec![],
            client_tag: None,
            tool_rules: Default::default(),
        };
        (
            Job {
                input,
                wire: Wire::OpenAi,
                reply: Reply::Json(send),
                track: live::Track::default(),
                restore: Default::default(),
            },
            recv,
        )
    }
    #[test]
    fn spec_accept_metrics_are_absent_unless_counted() {
        assert!(serde_json::to_value(Metrics::default()).unwrap().get("spec_accept").is_none());
        let on = serde_json::to_value(Metrics {
            spec_accept: Some(crate::model::spec_accept::Counts {
                typical_steps: 3,
                proposed: 12,
                accepted: 7,
                typical_accepted: 2,
                exact_fallbacks: 1,
            }),
            ..Metrics::default()
        })
        .unwrap();
        let a = &on["spec_accept"];
        assert_eq!(
            (&a["typical_steps"], &a["typical_accepted"], &a["exact_fallbacks"], &a["proposed"], &a["accepted"]),
            (&3.into(), &2.into(), &1.into(), &12.into(), &7.into())
        );
    }
    #[test]
    fn spec_width_metrics_are_absent_unless_the_solo_width_is_on() {
        let off = serde_json::to_value(Metrics::default()).unwrap();
        assert!(["spec_k", "spec_k_solo", "spec_k_solo_steps", "spec_k_multi_steps"]
            .iter()
            .all(|key| off.get(key).is_none()));
        let on = serde_json::to_value(Metrics {
            spec_width: Some(crate::model::spec_width::Stats {
                spec_k: 7,
                spec_k_solo: 9,
                spec_k_solo_steps: 3,
                spec_k_multi_steps: 5,
            }),
            ..Metrics::default()
        })
        .unwrap();
        assert_eq!(
            (&on["spec_k"], &on["spec_k_solo"], &on["spec_k_solo_steps"], &on["spec_k_multi_steps"]),
            (&7.into(), &9.into(), &3.into(), &5.into())
        );
    }
    /// `WW_PREFIX_RESTORE_ASYNC` ordering (src/prefix_restore.rs): a job whose
    /// disk read is in flight is passed over, not admitted; the job behind it
    /// runs; it is admitted only after its read landed, with the bytes staged
    /// (or the failed read that sends its admission to the synchronous path).
    #[test]
    fn a_job_whose_restore_read_is_in_flight_is_admitted_only_after_it_lands() {
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        for ok in [true, false] {
            let (open, gate) = std::sync::mpsc::channel();
            let mut engine = TestEngine { output_token: token, ..Default::default() };
            engine.slow_reads.insert(10, (gate, ok));
            let (tx, rx) = mpsc::channel(4);
            let (a, reply_a) = job(10, 1);
            let (b, reply_b) = job(11, 1);
            tx.try_send(a).unwrap_or_else(|_| panic!("queue full"));
            tx.try_send(b).unwrap_or_else(|_| panic!("queue full"));
            drop(tx);
            let opener = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(150));
                open.send(()).unwrap();
            });
            let metrics = Mutex::new(Metrics::default());
            let limits = Limits { resident: 2, live: 4, quantum: 8 };
            schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
            opener.join().unwrap();
            assert!(reply_a.blocking_recv().unwrap().is_ok());
            assert!(reply_b.blocking_recv().unwrap().is_ok());
            assert_eq!(engine.read_at_start, vec![(11, None), (10, Some(ok))], "ok={ok}");
            assert!(engine.reads.has_room(1), "the admission released its slot");
        }
    }

    /// `WW_PREFIX_QUEUE_PIN` (src/prefix_restore.rs): a job whose RAM hit is
    /// pinned at queue time is runnable at once, still holds its pin when
    /// `start` restores, and releases it after admission; a job dropped before
    /// admission (client gone) releases its pin too.
    #[test]
    fn a_queue_pin_is_held_until_admission_and_released_with_the_job() {
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let mut engine = TestEngine { output_token: token, ..Default::default() };
        engine.pin_ids.extend([20, 21]);
        let (tx, rx) = mpsc::channel(4);
        let (a, reply_a) = job(20, 1);
        let (b, reply_b) = job(21, 1);
        drop(reply_b);
        tx.try_send(a).unwrap_or_else(|_| panic!("queue full"));
        tx.try_send(b).unwrap_or_else(|_| panic!("queue full"));
        drop(tx);
        let metrics = Mutex::new(Metrics::default());
        let limits = Limits { resident: 2, live: 4, quantum: 8 };
        schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
        assert!(reply_a.blocking_recv().unwrap().is_ok());
        assert_eq!(engine.pinned_at_start, vec![(20, true)], "pinned through its restore; 21 never started");
        assert!(engine.queue_pins.is_empty(), "released at admission and with the dropped job");
    }

    #[test]
    fn foreground_arrivals_and_shutdown_preempt_idle_prefill() {
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let limits = Limits {
            resident: 1,
            live: 1,
            quantum: 1,
        };
        // A request already in the queue and a request that arrives mid-chunk
        // must be admitted before the next idle model step.
        for mid_chunk in [false, true] {
            let (tx, rx) = mpsc::channel(1);
            let (j, reply) = job(7, 1);
            let mut engine = TestEngine {
                output_token: token,
                ..Default::default()
            };
            if mid_chunk {
                engine.idle_arrival = Some((tx, j));
            } else {
                tx.try_send(j).unwrap_or_else(|_| panic!("empty queue"));
                drop(tx);
            }
            let metrics = Mutex::new(Metrics::default());
            schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
            assert!(reply.blocking_recv().unwrap().is_ok());
            assert_eq!(engine.idle_calls, usize::from(mid_chunk));
            assert_eq!(
                metrics.into_inner().unwrap().idle_tool_prefill_tokens,
                if mid_chunk { 64 } else { 0 }
            );
        }
        // Synchronize with the grace period, then submit or disconnect. Both
        // events must wake the worker without executing any speculative work.
        for submit in [false, true] {
            let gate = Arc::new(std::sync::Barrier::new(2));
            let mut engine = TestEngine {
                output_token: token,
                grace_barrier: Mutex::new(Some(gate.clone())),
                ..Default::default()
            };
            let (tx, rx) = mpsc::channel(1);
            let (j, reply) = job(7, 1);
            let sender = std::thread::spawn(move || {
                gate.wait();
                if submit {
                    tx.blocking_send(j)
                        .unwrap_or_else(|_| panic!("closed queue"));
                }
            });
            let metrics = Mutex::new(Metrics::default());
            schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
            sender.join().unwrap();
            if submit {
                assert!(reply.blocking_recv().unwrap().is_ok());
                assert_eq!(engine.idle_calls_at_start, Some(0));
            } else {
                assert_eq!(engine.idle_calls, 0);
            }
            assert_eq!(metrics.into_inner().unwrap().idle_tool_prefill_tokens, 0);
        }
    }

    /// Own-output round 5 (session R's mixed-client wait): a request that
    /// arrives between two idle replay steps, and is still being prepared
    /// (parsed, tokenized) when the next step would start, preempts that
    /// step: the scheduler sees it in `Preparing` and starts no step until
    /// the request is queued and admitted, so it waits for none (no step
    /// between its arrival and its admission). Control: without the count
    /// (the round 4 behaviour) the remaining steps run in front of it.
    #[test]
    fn a_request_being_prepared_preempts_the_next_replay_step() {
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let limits = Limits { resident: 1, live: 1, quantum: 1 };
        for counted in [true, false] {
            let metrics = Mutex::new(Metrics::default());
            let preparing = metrics.lock().unwrap().preparing.clone();
            let (tx, rx) = mpsc::channel(1);
            let (mut j, reply) = job(7, 1);
            let arrival = Arc::new(Mutex::new(None));
            let seen = arrival.clone();
            let mut pending = Some((tx, preparing));
            let hook = move |step: usize| {
                // The request arrives right after replay step 1 ends; it
                // is queued 50 ms later (the handler's preparation).
                if step != 1 {
                    return;
                }
                let (tx, preparing) = pending.take().unwrap();
                let guard = counted.then(|| preparing.enter());
                j.track.arrival = Instant::now();
                *seen.lock().unwrap() = Some(j.track.arrival);
                let j = std::mem::replace(&mut j, job(8, 1).0);
                std::thread::spawn(move || {
                    std::thread::sleep(Duration::from_millis(50));
                    tx.blocking_send(j).unwrap_or_else(|_| panic!("closed queue"));
                    drop(guard);
                });
            };
            let mut engine = TestEngine {
                output_token: token,
                idle_work: 5,
                idle_hook: Some(Box::new(hook)),
                ..Default::default()
            };
            schedule(&mut engine, &tok, rx, limits, &metrics, runtime.handle());
            assert!(reply.blocking_recv().unwrap().is_ok());
            let arrival = arrival.lock().unwrap().unwrap();
            let started = engine.started_at.unwrap();
            let in_front = engine.idle_step_times.iter().filter(|&&t| t > arrival && t < started).count();
            if counted {
                assert_eq!(engine.idle_calls_at_start, Some(1), "only the step before the arrival ran");
                assert_eq!(in_front, 0, "no step between arrival and admission: zero wait");
            } else {
                assert!(in_front > 0, "control: steps ran in front of the request");
            }
        }
    }

    #[test]
    fn continuous_admission_bounds_slots_and_isolates_a_failing_row() {
        let (tok, token) = tokenizer();
        let (tx, rx) = mpsc::channel(8);
        let (first, first_reply) = job(0, 8);
        tx.try_send(first).unwrap_or_else(|_| panic!());
        let (arrivals, replies): (Vec<_>, Vec<_>) = [1, 2, 99, 4, 5, 6, 7]
            .into_iter()
            .map(|id| job(id, 3))
            .unzip();
        let mut engine = TestEngine {
            calls: vec![],
            arrivals: Some((tx, arrivals)),
            stalled: None,
            output_token: token,
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            rx,
            Limits {
                resident: MAX_SEQS,
                live: 12,
                quantum: 32,
            },
            &metrics,
            runtime.handle(),
        );
        assert_eq!(engine.calls[0], [0]);
        assert_eq!(engine.calls[1], [0, 1, 2, 99, 4, 5]);
        assert!(engine.calls[2].contains(&0) && engine.calls[2].contains(&6));
        assert!(engine.calls.iter().all(|rows| rows.len() <= 6));
        assert_eq!(
            first_reply.blocking_recv().unwrap().unwrap()["usage"]["completion_tokens"],
            8
        );
        for (index, reply) in replies.into_iter().enumerate() {
            let result = reply.blocking_recv().unwrap();
            if index == 2 {
                assert!(result.unwrap_err().to_string().contains("bad session"));
                // Logged server-side where the step failed, with its id and phase.
                let lines = request_errors::test_log::matching("bad session");
                assert!(
                    lines.iter().any(|l| l.starts_with("request error id=")
                        && l.contains(" phase=prefill class=internal: bad session")),
                    "{lines:?}"
                );
            } else {
                assert_eq!(result.unwrap()["usage"]["completion_tokens"], 3);
            }
        }
        let m = metrics.into_inner().unwrap();
        assert_eq!(m.active, 0);
        assert_eq!((m.peak_active, m.peak_batch_size), (6, 6));
        assert!(m.multi_decode_steps > 0);
    }
    #[test]
    fn slow_stream_pauses_only_its_own_session() {
        let (tok, token) = tokenizer();
        let (tx, rx) = mpsc::channel(8);
        let (mut slow, _) = job(1, 100);
        let (send, stalled) = mpsc::channel(1);
        slow.reply = Reply::Stream(EventChannel::new(send));
        let (fast, answer) = job(2, 6);
        tx.try_send(slow).unwrap_or_else(|_| panic!());
        tx.try_send(fast).unwrap_or_else(|_| panic!());
        drop(tx);
        let mut engine = TestEngine {
            calls: vec![],
            arrivals: None,
            stalled: Some(stalled),
            output_token: token,
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            rx,
            Limits {
                resident: 2,
                live: 12,
                quantum: 32,
            },
            &metrics,
            runtime.handle(),
        );
        assert_eq!(engine.calls[0], [1, 2]);
        assert!(engine.calls[1..].iter().all(|rows| rows == &[2]));
        assert_eq!(
            answer.blocking_recv().unwrap().unwrap()["usage"]["completion_tokens"],
            6
        );
    }
    fn enqueue(
        count: usize,
        limit: usize,
    ) -> (mpsc::Receiver<Job>, Vec<oneshot::Receiver<Result<Value>>>) {
        let (tx, rx) = mpsc::channel(count);
        let mut replies = Vec::new();
        for id in 0..count {
            let (job, reply) = job(id as u32, limit);
            tx.try_send(job)
                .unwrap_or_else(|_| panic!("test queue full"));
            replies.push(reply);
        }
        (rx, replies)
    }

    fn prefix_job(id: u32, group: u32, requested: u64, tools: bool) -> (Job, oneshot::Receiver<Result<Value>>) {
        let (mut job, rx) = job(id, 4);
        job.input.ids = vec![group; 16385];
        *job.input.ids.last_mut().unwrap() = id;
        job.input.requested = Some(requested);
        job.input.tools = tools;
        (job, rx)
    }

    fn run_prefix_jobs(engine: &mut TestEngine, rx: mpsc::Receiver<Job>, live: usize, ms: u64) -> Metrics {
        let (tokenizer, token) = tokenizer();
        engine.output_token = token;
        engine.prefill_ticks = 1;
        let metrics = Mutex::new(Metrics {
            prefix_wait: (ms != 0).then(|| scheduler::PrefixWait { max_ms: ms, ..Default::default() }),
            ..Metrics::default()
        });
        let runtime = tokio::runtime::Runtime::new().unwrap();
        schedule(engine, &tokenizer, rx, Limits { resident: 3, live, quantum: 32 }, &metrics, runtime.handle());
        metrics.into_inner().unwrap()
    }

    #[test]
    fn prefix_wait_holds_high_budget_tools_through_completion_once_per_follower() {
        let (tx, rx) = mpsc::channel(3);
        let mut replies = vec![];
        for id in 1..=3 {
            let (j, reply) = prefix_job(id, 7, 64000, true);
            tx.try_send(j).unwrap();
            replies.push(reply);
        }
        drop(tx);
        let mut e = TestEngine::default();
        let metrics = run_prefix_jobs(&mut e, rx, 6, 10_000);
        assert!(e.calls[..5].iter().all(|batch| batch == &[1]));
        assert!(e.calls[5..].iter().all(|batch| batch == &[2, 3]));
        assert_eq!(metrics.requests_started, 3);
        let m = metrics.prefix_wait.unwrap();
        assert_eq!((m.deferred, m.completed, m.waiting, m.bypassed), (2, 2, 0, 1));
        for reply in replies { assert!(reply.blocking_recv().unwrap().is_ok()); }
    }

    #[test]
    fn prefix_wait_skips_independent_warm_and_long_prose() {
        for (group, requested, restored, bound) in [(2, 8, 0, 10000), (1, 8, 16384, 10000),
            (1, 64000, 0, 10000), (1, 8, 0, 0)] {
            let (tx, rx) = mpsc::channel(2);
            let (donor, _a) = prefix_job(1, 1, requested, false);
            let (entrant, _b) = prefix_job(2, group, 8, false);
            tx.try_send(donor).unwrap();
            tx.try_send(entrant).unwrap();
            drop(tx);
            let mut engine = TestEngine { reused: restored, ..Default::default() };
            let m = run_prefix_jobs(&mut engine, rx, 6, bound);
            assert_eq!(engine.calls[0], [1, 2]);
            assert_eq!(m.prefix_wait.map(|w| w.deferred).unwrap_or(0), 0);
        }
        let (tx, rx) = mpsc::channel(3);
        let mut replies = Vec::new();
        for (id, requested) in [(1, 64000), (2, 8), (3, 8)] {
            let (job, reply) = prefix_job(id, 7, requested, false);
            tx.try_send(job).unwrap();
            replies.push(reply);
        }
        drop(tx);
        let mut e = TestEngine::default();
        let m = run_prefix_jobs(&mut e, rx, 6, 10_000);
        assert_eq!(e.calls[0], [1, 2, 3]);
        assert_eq!(m.prefix_wait.unwrap().deferred, 0);
    }

    #[test]
    fn prefix_wait_admits_unrelated_arrivals_past_held_requests_and_releases_on_decode() {
        let (tx, rx) = mpsc::channel(4);
        let mut replies = Vec::new();
        for id in 1..=3 {
            let (job, reply) = prefix_job(id, 1, 8, false);
            tx.try_send(job).unwrap();
            replies.push(reply);
        }
        let (independent, _reply) = prefix_job(4, 2, 8, false);
        let mut engine = TestEngine { arrivals: Some((tx, vec![independent])), ..Default::default() };
        // One excess live position may hold. The third matching request must
        // run and the later independent arrival must still reach a free slot.
        let m = run_prefix_jobs(&mut engine, rx, 4, 10_000);
        assert_eq!(engine.calls[0], [1, 3]);
        assert_eq!(engine.calls[1], [1, 3, 4]);
        assert_eq!(m.peak_logical_active, 4);
        let w = m.prefix_wait.unwrap();
        assert_eq!((w.deferred, w.interrupted, w.completed), (1, 1, 0));
    }

    #[test]
    fn prefix_wait_releases_on_timeout_and_cancellation() {
        for (close, timeout) in [(0, true), (1, false), (2, false)] {
            let (tx, rx) = mpsc::channel(2);
            let (donor, a) = prefix_job(1, 1, 64000, true);
            let (follower, b) = prefix_job(2, 1, 8, false);
            tx.try_send(donor).unwrap();
            tx.try_send(follower).unwrap();
            drop(tx);
            let mut replies = [Some(a), Some(b)];
            let mut e = TestEngine {
                close_after_step: (close != 0).then(|| replies[close - 1].take().unwrap()),
                first_step_delay: if timeout { Duration::from_millis(8) } else { Duration::ZERO },
                ..Default::default()
            };
            let m = run_prefix_jobs(&mut e, rx, 6, if timeout { 1 } else { 10_000 });
            let w = m.prefix_wait.unwrap();
            assert_eq!((w.deferred, w.waiting, w.completed), (1, 0, 0));
            assert_eq!((w.timed_out, w.interrupted, w.cancelled), (u64::from(timeout), u64::from(close == 1), u64::from(close == 2)));
            assert_eq!(m.requests_started, if close == 2 { 1 } else { 2 });
        }
    }

    #[test]
    fn prefix_wait_releases_backpressured_and_suspended_donors() {
        let (tx, rx) = mpsc::channel(2);
        let (mut slow, _) = prefix_job(1, 1, 8, false);
        let (send, stalled) = mpsc::channel(1);
        slow.reply = Reply::Stream(EventChannel::new(send));
        let (follower, _reply) = prefix_job(2, 1, 8, false);
        tx.try_send(slow).unwrap();
        tx.try_send(follower).unwrap();
        drop(tx);
        let mut e = TestEngine { stalled: Some(stalled), ..Default::default() };
        let m = run_prefix_jobs(&mut e, rx, 6, 10_000);
        assert!(e.calls.iter().any(|batch| batch == &[2]));
        assert_eq!(m.prefix_wait.unwrap().interrupted, 1);

        let (tx, rx) = mpsc::channel(3);
        let mut replies = Vec::new();
        for (id, group) in [(1, 1), (2, 1), (3, 2)] {
            let (job, reply) = prefix_job(id, group, 8, false);
            tx.try_send(job).unwrap();
            replies.push(reply);
        }
        drop(tx);
        let (tok, token) = tokenizer();
        let mut e = TestEngine { output_token: token, prefill_ticks: 1,
            store: Some(SwapStore::new(1024, 0, None).unwrap()), ..Default::default() };
        let metrics = Mutex::new(Metrics { prefix_wait: Some(scheduler::PrefixWait { max_ms: 10_000,
            ..Default::default() }), ..Default::default() });
        let runtime = tokio::runtime::Runtime::new().unwrap();
        schedule(&mut e, &tok, rx, Limits { resident: 1, live: 3, quantum: 1 }, &metrics, runtime.handle());
        let m = metrics.into_inner().unwrap();
        assert!(m.rotations > 0);
        let w = m.prefix_wait.unwrap();
        assert_eq!((w.deferred, w.interrupted, w.waiting), (1, 1, 0));
    }

    #[test]
    fn prefix_wait_releases_in_same_admission_pass_as_unrelated_decoder_resume() {
        let (tx, rx) = mpsc::channel(6);
        let mut replies = Vec::new();
        for (id, output) in [(10, 16), (11, 2), (12, 2)] {
            let (mut job, reply) = prefix_job(id, id, 16, false);
            job.input.max_tokens = output;
            tx.try_send(job).unwrap();
            replies.push(reply);
        }
        let (donor, a) = prefix_job(1, 7, 512, false);
        let (follower, b) = prefix_job(2, 7, 512, false);
        replies.extend([a, b]);
        let (tok, token) = tokenizer();
        let mut e = TestEngine {
            arrivals: Some((tx, vec![donor, follower])), arrival_step: 2,
            output_token: token, prefill_ticks: 1,
            store: Some(SwapStore::new(1024, 0, None).unwrap()), ..Default::default()
        };
        let metrics = Mutex::new(Metrics { prefix_wait: Some(scheduler::PrefixWait { max_ms: 10_000,
            ..Default::default() }), ..Default::default() });
        let runtime = tokio::runtime::Runtime::new().unwrap();
        schedule(&mut e, &tok, rx, Limits { resident: 3, live: 6, quantum: 2 }, &metrics, runtime.handle());
        assert_eq!(e.calls[2], [1, 11, 12]);
        // The short jobs end together. The follower initially waits for 1,
        // then 10 resumes decode and the follower can take the third slot now.
        assert_eq!(e.calls[3], [1, 10, 2]);
        let w = metrics.into_inner().unwrap().prefix_wait.unwrap();
        assert_eq!((w.deferred, w.interrupted, w.waiting), (1, 1, 0));
    }

    #[test]
    fn twelve_live_requests_take_fair_prefill_and_decode_quanta_across_both_tiers() {
        let (tok, token) = tokenizer();
        let (jobs, replies) = enqueue(12, 12);
        let dir = tempfile::tempdir().unwrap();
        let store = SwapStore::new(2 * size_of::<usize>(), 1024, Some(dir.path().into())).unwrap();
        let mut engine = TestEngine {
            output_token: token,
            prefill_ticks: 16,
            reused: 1,
            store: Some(store.clone()),
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            jobs,
            Limits {
                resident: 6,
                live: 12,
                quantum: 3,
            },
            &metrics,
            runtime.handle(),
        );
        for (id, reply) in replies.into_iter().enumerate() {
            let message = reply.blocking_recv().unwrap().unwrap();
            assert_eq!(message["usage"]["completion_tokens"], 12);
            // Every admitted job began prefill before an original resident could finish prefill.
            assert!(engine.calls[..16]
                .iter()
                .any(|rows| rows.contains(&(id as u32))));
            assert_eq!(
                engine
                    .calls
                    .iter()
                    .filter(|rows| rows.contains(&(id as u32)))
                    .count(),
                28
            );
        }
        assert!(engine.calls.iter().all(|rows| rows.len() <= 6));
        for pair in engine.calls[..16].windows(2) {
            assert!(pair[1].iter().filter(|id| !pair[0].contains(id)).count() <= 1);
        }
        let m = metrics.into_inner().unwrap();
        assert_eq!(
            (m.peak_logical_active, m.peak_active, m.peak_swapped),
            (12, 6, 6)
        );
        assert_eq!(
            (m.logical_active, m.resident, m.waiting, m.swapped),
            (0, 0, 0, 0)
        );
        assert!(m.rotations > 6 && m.resumes == m.rotations);
        assert_eq!((m.requests_started, m.prefix_reused_tokens), (12, 12));
        let tiers = store.stats();
        assert!(tiers.ram_reads > 0 && tiers.disk_reads > 0);
        assert_eq!((tiers.ram_bytes, tiers.disk_bytes), (0, 0));
    }

    #[test]
    fn unreadable_and_cancelled_swap_handles_release_and_leave_peers_running() {
        let (tok, token) = tokenizer();
        let (jobs, mut replies) = enqueue(5, 12);
        let store = SwapStore::new(128, 0, None).unwrap();
        let mut engine = TestEngine {
            output_token: token,
            store: Some(store.clone()),
            cancel_on_suspend: Some((0, replies.remove(0))),
            fail_resume: Some(1),
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            jobs,
            Limits {
                resident: 2,
                live: 5,
                quantum: 2,
            },
            &metrics,
            runtime.handle(),
        );
        assert!(format!(
            "{:#}",
            replies.remove(0).blocking_recv().unwrap().unwrap_err()
        )
        .contains("unreadable test snapshot"));
        for reply in replies {
            assert_eq!(
                reply.blocking_recv().unwrap().unwrap()["usage"]["completion_tokens"],
                12
            );
        }
        assert!(!engine.restored.contains(&0));
        assert_eq!(engine.restored.iter().filter(|&&id| id == 1).count(), 1);
        let m = metrics.into_inner().unwrap();
        assert_eq!((m.logical_active, m.swapped, m.resume_failures), (0, 0, 1));
        assert_eq!(store.stats().ram_bytes, 0);
    }

    #[test]
    fn full_backing_keeps_residents_runnable_and_bounds_failed_eviction_attempts() {
        let (tok, token) = tokenizer();
        let (jobs, replies) = enqueue(4, 25);
        let store = SwapStore::new(0, 0, None).unwrap();
        let mut engine = TestEngine {
            output_token: token,
            store: Some(store.clone()),
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            jobs,
            Limits {
                resident: 2,
                live: 4,
                quantum: 1,
            },
            &metrics,
            runtime.handle(),
        );
        for reply in replies {
            assert_eq!(
                reply.blocking_recv().unwrap().unwrap()["usage"]["completion_tokens"],
                25
            );
        }
        let m = metrics.into_inner().unwrap();
        assert_eq!(
            (
                m.peak_logical_active,
                m.peak_active,
                m.rotations,
                m.suspend_failures
            ),
            (4, 2, 0, 2)
        );
        assert_eq!(store.stats().write_failures, 2);
    }

    #[test]
    fn releasing_small_tickets_does_not_retry_an_oversized_resident_every_round() {
        let (tok, token) = tokenizer();
        let (jobs, replies) = enqueue(4, 32);
        let store = SwapStore::new(64, 0, None).unwrap();
        let mut engine = TestEngine {
            output_token: token,
            store: Some(store.clone()),
            large_state: Some(0),
            ..Default::default()
        };
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let metrics = Mutex::new(Metrics::default());
        schedule(
            &mut engine,
            &tok,
            jobs,
            Limits {
                resident: 2,
                live: 4,
                quantum: 1,
            },
            &metrics,
            runtime.handle(),
        );
        for reply in replies {
            assert_eq!(
                reply.blocking_recv().unwrap().unwrap()["usage"]["completion_tokens"],
                32
            );
        }
        let m = metrics.into_inner().unwrap();
        assert!(m.resumes > 10);
        assert_eq!((m.suspend_failures, m.resume_failures), (1, 0));
        assert_eq!(store.stats().ram_bytes, 0);
    }

    #[test]
    fn backed_up_stream_expires_without_waiting_on_the_compute_thread() {
        let (tx, _rx) = mpsc::channel(1);
        let stream = EventChannel::new(tx);
        stream.send(Event::default().data("first")).unwrap();
        stream.send(Event::default().data("staged")).unwrap();
        assert!(!stream.ready().unwrap());
        stream
            .last_progress
            .set(Some(Instant::now() - WRITE_TIMEOUT));
        assert!(stream
            .ready()
            .unwrap_err()
            .to_string()
            .contains("stopped reading"));
    }

    // ---- Runtime flags (src/runtime_flags.rs) ----------------------------

    static RF_X: crate::runtime_flags::Override = crate::runtime_flags::Override::new();
    static RF_IDLE: crate::runtime_flags::Override = crate::runtime_flags::Override::new();
    static RF_SERIAL: Mutex<()> = Mutex::new(());
    fn rf_bool(v: &str) -> bool {
        matches!(v, "0" | "1")
    }
    fn rf_one(v: Option<&str>) -> u64 {
        u64::from(v == Some("1"))
    }
    static RF_FLAGS: [crate::runtime_flags::Flag; 2] = [
        crate::runtime_flags::Flag { name: "WW_TEST_X", accepts: "0 or 1", valid: rf_bool, encode: rf_one,
            target: crate::runtime_flags::Target::Cell(&RF_X), idle_only: false },
        crate::runtime_flags::Flag { name: "WW_TEST_IDLE", accepts: "0 or 1", valid: rf_bool, encode: rf_one,
            target: crate::runtime_flags::Target::Cell(&RF_IDLE), idle_only: true },
    ];
    fn rf_store() -> &'static crate::runtime_flags::Store {
        RF_X.set(None);
        RF_IDLE.set(None);
        Box::leak(Box::new(crate::runtime_flags::Store::new(&RF_FLAGS, |_| None, || None, |_| None)))
    }
    fn rf_set(store: &crate::runtime_flags::Store, name: &str, value: &str) -> crate::runtime_flags::Change {
        store.parse(&json!({"set": {name: value}})).unwrap()
    }

    /// A change that arrives while a step is being issued is invisible to
    /// that step (every read inside it sees the old value) and is adopted at
    /// the next boundary, before the next step.
    #[test]
    fn runtime_flags_never_change_inside_a_step() {
        let _g = RF_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let store = rf_store();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let reply = Arc::new(Mutex::new(None));
        let mut engine = TestEngine { output_token: token, ..Default::default() };
        let (seen2, reply2) = (seen.clone(), reply.clone());
        engine.step_hook = Some(Box::new(move |n| {
            let before = RF_X.get();
            if n == 1 {
                *reply2.lock().unwrap() = Some(store.submit(rf_set(store, "WW_TEST_X", "1")));
            }
            let after = RF_X.get();
            seen2.lock().unwrap().push((n, before, after));
        }));
        let (tx, rx) = mpsc::channel(1);
        let (j, done) = job(7, 3);
        tx.try_send(j).unwrap_or_else(|_| panic!("empty queue"));
        drop(tx);
        let metrics = Mutex::new(Metrics::default());
        scheduler::schedule_with_flags(
            &mut engine,
            &tok,
            rx,
            Limits { resident: 1, live: 1, quantum: 32 },
            &metrics,
            runtime.handle(),
            store,
        );
        assert!(done.blocking_recv().unwrap().is_ok());
        assert_eq!(*seen.lock().unwrap(), vec![(1, None, None), (2, Some(1), Some(1)), (3, Some(1), Some(1))]);
        let answer = reply.lock().unwrap().take().unwrap().blocking_recv().unwrap();
        assert_eq!(
            answer,
            crate::runtime_flags::Outcome::Applied { applied: vec![(0, Some("1".into()))], generation: 1 }
        );
    }

    /// An idle scheduler (blocked waiting for work) wakes for a queued
    /// change, adopts it and answers it; idle-only flags apply when idle and
    /// answer 409 while a session is resident.
    #[test]
    fn idle_scheduler_adopts_flag_changes_and_busy_one_refuses_idle_only_flags() {
        let _g = RF_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let store = rf_store();
        let (tx, rx) = mpsc::channel(1);
        let client = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
            let ok = rt.block_on(flags_post(store, br#"{"set": {"WW_TEST_IDLE": "1"}}"#));
            let bad = rt.block_on(flags_post(store, br#"{"set": {"WW_HOP_FUSION": "tp"}}"#));
            let junk = rt.block_on(flags_post(store, b"{not json"));
            drop(tx);
            (ok, bad, junk)
        });
        let mut engine = TestEngine { output_token: token, ..Default::default() };
        let metrics = Mutex::new(Metrics::default());
        let limits = Limits { resident: 1, live: 1, quantum: 32 };
        scheduler::schedule_with_flags(&mut engine, &tok, rx, limits, &metrics, runtime.handle(), store);
        let (ok, bad, junk) = client.join().unwrap();
        assert_eq!(ok.0, StatusCode::OK);
        assert_eq!(ok.1, json!({"applied": {"WW_TEST_IDLE": "1"}, "generation": 1, "quiesced": true}));
        assert_eq!(RF_IDLE.get(), Some(1));
        assert_eq!(bad.0, StatusCode::BAD_REQUEST);
        assert!(bad.1["error"].as_str().unwrap().contains("boot-only"));
        assert_eq!(junk.0, StatusCode::BAD_REQUEST);
        // The worker has exited: later requests answer 503 instead of hanging.
        let late = runtime.block_on(flags_post(store, br#"{"set": {"WW_TEST_X": "1"}}"#));
        assert_eq!(late.0, StatusCode::SERVICE_UNAVAILABLE);

        // Busy: a resident session makes the idle-only flag answer 409 and
        // nothing of that request applies; an ordinary flag still applies.
        let store = rf_store();
        let answers = Arc::new(Mutex::new(Vec::new()));
        let answers2 = answers.clone();
        let mut engine = TestEngine { output_token: token, ..Default::default() };
        engine.step_hook = Some(Box::new(move |n| {
            if n == 1 {
                answers2.lock().unwrap().push(store.submit(store.parse(
                    &json!({"set": {"WW_TEST_X": "1", "WW_TEST_IDLE": "1"}})).unwrap()));
                answers2.lock().unwrap().push(store.submit(rf_set(store, "WW_TEST_X", "1")));
            }
        }));
        let (tx, rx) = mpsc::channel(1);
        let (j, done) = job(7, 3);
        tx.try_send(j).unwrap_or_else(|_| panic!("empty queue"));
        drop(tx);
        scheduler::schedule_with_flags(&mut engine, &tok, rx, limits, &metrics, runtime.handle(), store);
        assert!(done.blocking_recv().unwrap().is_ok());
        let mut answers = std::mem::take(&mut *answers.lock().unwrap()).into_iter();
        assert!(matches!(answers.next().unwrap().blocking_recv().unwrap(),
                         crate::runtime_flags::Outcome::Busy(m) if m.contains("WW_TEST_IDLE")));
        assert!(matches!(answers.next().unwrap().blocking_recv().unwrap(),
                         crate::runtime_flags::Outcome::Applied { generation: 1, .. }));
        assert_eq!((RF_X.get(), RF_IDLE.get()), (Some(1), None));
    }

    /// A panic inside an engine call ends the worker without reaching the
    /// loop's exit: queued and later flag requests still answer (503)
    /// instead of waiting for an adoption that never comes.
    #[test]
    fn a_panicking_worker_answers_queued_flag_requests() {
        let _g = RF_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (tok, token) = tokenizer();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let store = rf_store();
        let queued = Arc::new(Mutex::new(None));
        let queued2 = queued.clone();
        let mut engine = TestEngine { output_token: token, ..Default::default() };
        engine.step_hook = Some(Box::new(move |_| {
            *queued2.lock().unwrap() = Some(store.submit(rf_set(store, "WW_TEST_X", "1")));
            panic!("engine fault (test)");
        }));
        let (tx, rx) = mpsc::channel(1);
        let (j, _done) = job(7, 3);
        tx.try_send(j).unwrap_or_else(|_| panic!("empty queue"));
        let metrics = Mutex::new(Metrics::default());
        let limits = Limits { resident: 1, live: 1, quantum: 32 };
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            scheduler::schedule_with_flags(&mut engine, &tok, rx, limits, &metrics, runtime.handle(), store)
        }));
        assert!(run.is_err());
        let answer = queued.lock().unwrap().take().unwrap().blocking_recv().unwrap();
        assert_eq!(answer, crate::runtime_flags::Outcome::Stopped);
        let late = runtime.block_on(flags_post(store, br#"{"set": {"WW_TEST_X": "1"}}"#));
        assert_eq!(late.0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(RF_X.get(), None);
        drop(tx);
    }

    /// `WW_ADMIN_FLAGS=0`: the runtime-flag routes are absent (404 for
    /// every method); enabled, they answer as before (GET 200 with the
    /// snapshot, a malformed POST 400). Served over a real socket.
    #[test]
    fn admin_routes_are_absent_when_disabled() {
        use std::io::{Read, Write};
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let status = |enabled: bool, method: &str, path: &str, body: &str| -> (u16, String) {
            let app = admin_routes(Router::new().route("/metrics", get(|| async { "m" })), enabled);
            let listener = runtime.block_on(tokio::net::TcpListener::bind("127.0.0.1:0")).unwrap();
            let addr = listener.local_addr().unwrap();
            let server = runtime.spawn(async move { axum::serve(listener, app).await });
            let mut conn = std::net::TcpStream::connect(addr).unwrap();
            let req = format!(
                "{method} {path} HTTP/1.1\r\nHost: t\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            conn.write_all(req.as_bytes()).unwrap();
            let mut out = String::new();
            conn.read_to_string(&mut out).unwrap();
            server.abort();
            let code = out.split_whitespace().nth(1).unwrap().parse().unwrap();
            (code, out.split("\r\n\r\n").nth(1).unwrap_or_default().to_string())
        };
        for (method, path, body) in [
            ("GET", "/admin/flags", ""),
            ("POST", "/admin/flags", r#"{"set": {"WW_FAST_ATTN_V3": "1"}}"#),
            ("POST", "/admin/flags/reset", ""),
        ] {
            assert_eq!(status(false, method, path, body).0, 404, "{method} {path}");
        }
        assert_eq!(status(false, "GET", "/metrics", "").0, 200);
        let (code, body) = status(true, "GET", "/admin/flags", "");
        assert_eq!(code, 200);
        let snap: Value = serde_json::from_str(&body).unwrap();
        assert!(snap["switchable"].as_array().unwrap().iter().any(|n| n == "WW_FAST_ATTN_V3_MIN_ROWS"));
        assert_eq!(status(true, "POST", "/admin/flags", "{not json").0, 400);
        assert_eq!(status(true, "GET", "/metrics", "").0, 200);
    }

    #[test]
    fn metrics_carry_the_runtime_flag_generation_and_block() {
        let mut m = Metrics::default();
        m.runtime_flags = Some(crate::runtime_flags::global().snapshot());
        let v = serde_json::to_value(&m).unwrap();
        assert!(v["engine"].is_string());
        assert!(v["runtime_flags_generation"].is_u64());
        assert!(v["runtime_flags_enabled"].is_boolean());
        assert!(v["fast_attn_v3_launches"].is_u64() && v["fast_attn_v2_launches"].is_u64());
        assert!(v["runtime_flags"]["switchable"].as_array().unwrap().iter().any(|n| n == "WW_DECODE_INDEX_MMA"));
        assert!(v["runtime_flags"]["generation"].is_u64());
    }
}
