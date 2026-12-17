// SPDX-License-Identifier: MIT. Prompt rendering follows DeepSeek-V4.1-Flash-1017 encoding/encoding.py (Copyright (c) 2023 DeepSeek, MIT); see THIRD_PARTY_NOTICES.md.
//! DeepSeek V4.1 prompt rendering. Keep text and template control tokens
//! separate: user text spelling a role marker must encode as ordinary BPE.
use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::{json, Map, Value};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
};
use tokenizers::Tokenizer;

type EncodedText = (Box<str>, Arc<[u32]>);

/// `WW_AGENT_TEXT_CACHE_MIB` default and bounds (MiB).
pub(crate) const TEXT_CACHE_MIB_DEFAULT: usize = 32;
pub(crate) const TEXT_CACHE_MIB_MAX: usize = 1024;

/// `WW_AGENT_TEXT_CACHE_MIB`: unset or empty = 32; else 1..=1024.
pub(crate) fn parse_text_cache_mib(value: Option<&str>) -> Result<usize> {
    match value.map(str::trim) {
        None | Some("") => Ok(TEXT_CACHE_MIB_DEFAULT),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=TEXT_CACHE_MIB_MAX).contains(&n) && !v.starts_with('0') && v.bytes().all(|b| b.is_ascii_digit()) => Ok(n),
            _ => bail!("WW_AGENT_TEXT_CACHE_MIB must be an integer in 1..={TEXT_CACHE_MIB_MAX}, got {v:?}"),
        },
    }
}
pub(crate) fn valid_text_cache_mib(v: &str) -> bool {
    v.trim() == v && parse_text_cache_mib(Some(v)).is_ok()
}
pub(crate) fn encode_text_cache_mib(v: Option<&str>) -> u64 {
    parse_text_cache_mib(v).unwrap_or(TEXT_CACHE_MIB_DEFAULT) as u64
}
/// The budget in effect (a runtime override wins), in bytes. Read at each
/// lookup and insert.
fn text_cache_budget_now() -> usize {
    static BOOT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let mib = crate::runtime_flags::AGENT_TEXT_CACHE_MIB.get().map_or_else(
        || {
            *BOOT.get_or_init(|| {
                parse_text_cache_mib(crate::env::var("WW_AGENT_TEXT_CACHE_MIB").ok().as_deref())
                    .unwrap_or(TEXT_CACHE_MIB_DEFAULT)
            })
        },
        |v| v as usize,
    );
    mib << 20
}

/// How ordinary text spans are encoded (`WW_TOKENIZER`, src/tokenizer_mode.rs). Every variant gives the same ids.
#[derive(Clone, Copy)]
pub enum TextEncoder<'a> {
    /// HF `tokenizers` (`plain`).
    Hf,
    /// The exact fast path on the calling thread.
    Fast(&'a crate::tokenizer_fast::FastTokenizer),
    /// The fast path; large spans cut at proven split points and encoded on this pool.
    Parallel(&'a crate::tokenizer_fast::FastTokenizer, &'a rayon::ThreadPool),
}

/// Belongs to one serving tokenizer. Only complete ordinary-text spans enter this cache.
/// Byte budget: `WW_AGENT_TEXT_CACHE_MIB` (text + ids, at most 64 entries). The
/// tokenizer runs once per merged ordinary-text span (`Prompt::encode`), so a
/// re-sent message is one lookup; a hit returns the ids of the identical text.
#[derive(Default)]
pub struct TextCache {
    entries: Mutex<VecDeque<EncodedText>>,
    /// Tests: this budget (bytes) instead of the flag.
    budget: Option<usize>,
}

impl TextCache {
    /// Tests: a cache with its own byte budget.
    #[cfg(test)]
    pub(crate) fn with_budget(bytes: usize) -> Self {
        Self { budget: Some(bytes), ..Self::default() }
    }
    fn budget(&self) -> usize {
        self.budget.unwrap_or_else(text_cache_budget_now)
    }
    fn hit(&self, text: &str) -> Option<Arc<[u32]>> {
        let mut entries = self.entries.lock().unwrap();
        let index = entries.iter().rposition(|(key, _)| key.as_ref() == text)?;
        let pair = entries.remove(index)?;
        let ids = Arc::clone(&pair.1);
        entries.push_back(pair);
        Some(ids)
    }

    fn insert(&self, text: &str, ids: &[u32]) {
        let bytes = text.len() + std::mem::size_of_val(ids);
        let budget = self.budget();
        if bytes > budget {
            return;
        }
        let mut entries = self.entries.lock().unwrap();
        if entries.iter().any(|(key, _)| key.as_ref() == text) {
            return;
        }
        let mut used = entries
            .iter()
            .map(|(k, v)| k.len() + std::mem::size_of_val(v.as_ref()))
            .sum::<usize>();
        while used + bytes > budget || entries.len() >= 64 {
            let (key, value) = entries.pop_front().unwrap();
            used -= key.len() + std::mem::size_of_val(value.as_ref());
        }
        entries.push_back((text.into(), Arc::from(ids)));
    }
}

const BOS: &str = "<｜begin▁of▁sentence｜>";
const EOS: &str = "<｜end▁of▁sentence｜>";
const USER: &str = "<｜User｜>";
const SYSTEM: &str = "<｜System｜>";
const ASSISTANT: &str = "<｜Assistant｜>";
const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
const DSML: &str = "｜DSML｜";
const CALLS: &str = "<｜DSML｜ calls>";
const CALLS_END: &str = "</｜DSML｜ calls>";
const INVOKE: &str = "<｜DSML｜ invoke name=\"";
const INVOKE_END: &str = "</｜DSML｜ invoke>";
const PARAM: &str = "<｜DSML｜ parameter name=\"";
const PARAM_END: &str = "</｜DSML｜ parameter>";
/// The eight grounding markers of the 1214 reference encoder (`encoding/encoding.py`
/// `_GROUNDING_TOKENS`): control tokens inside assistant content, reasoning and tool-call argument
/// names and values (`Prompt::assistant`); the same spellings in user text, system prompts and tool
/// results stay ordinary text. Goldens: tests/fixtures/encoding/pack-1214-grounding.json.
const GROUNDING: [&str; 8] = [
    "<｜/polygon｜>", "<｜polygon｜>", "<｜/point｜>", "<｜point｜>", "<｜/box｜>", "<｜box｜>", "<｜/ref｜>", "<｜ref｜>",
];

#[derive(Default)]
pub struct Prompt(Vec<(String, bool)>);

impl Prompt {
    fn text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        if let Some((text, false)) = self.0.last_mut() {
            text.push_str(s)
        } else {
            self.0.push((s.into(), false))
        }
    }
    fn control(&mut self, s: &str) {
        self.0.push((s.into(), true));
    }
    /// Assistant-written text (content, reasoning, tool-call argument names and values): the
    /// grounding markers become control tokens, everything else is ordinary text (the 1214
    /// reference's `_assistant_content`).
    fn assistant(&mut self, mut s: &str) {
        while let Some((pos, token)) = GROUNDING
            .iter()
            .filter_map(|t| s.find(t).map(|i| (i, *t)))
            .min_by_key(|x| x.0)
        {
            self.text(&s[..pos]);
            self.control(token);
            s = &s[pos + token.len()..];
        }
        self.text(s)
    }
    // Use only on constant template fragments, never on user-provided data.
    fn template(&mut self, mut s: &str) {
        while let Some((pos, token)) = [DSML, OPEN, CLOSE]
            .iter()
            .filter_map(|t| s.find(t).map(|i| (i, *t)))
            .min_by_key(|x| x.0)
        {
            self.text(&s[..pos]);
            self.control(token);
            s = &s[pos + token.len()..];
        }
        self.text(s)
    }
    pub fn encode(
        &self,
        full: &Tokenizer,
        plain: &Tokenizer,
        cache: Option<&TextCache>,
    ) -> Result<Vec<u32>> {
        self.encode_with(full, plain, cache, TextEncoder::Hf)
    }

    /// `encode` with ordinary text encoded by `text` (the text cache and the control tokens are unchanged).
    pub fn encode_with(
        &self,
        full: &Tokenizer,
        plain: &Tokenizer,
        cache: Option<&TextCache>,
        text: TextEncoder,
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for (s, control) in &self.0 {
            if *control {
                ids.push(
                    full.token_to_id(s)
                        .with_context(|| format!("missing checkpoint token {s}"))?,
                );
            } else {
                let memo = cache.filter(|c| (512..=c.budget()).contains(&s.len()));
                if let Some(hit) = memo.and_then(|m| m.hit(s)) {
                    ids.extend_from_slice(&hit);
                    continue;
                }
                let start = ids.len();
                match text {
                    TextEncoder::Hf => {
                        let encoded = plain.encode(s.as_str(), false).map_err(|e| anyhow!("{e}"))?;
                        ids.extend_from_slice(encoded.get_ids());
                    }
                    TextEncoder::Fast(fast) => ids.extend(fast.encode(s)),
                    TextEncoder::Parallel(fast, pool) => ids.extend(pool.install(|| fast.encode_parallel(s))),
                }
                if let Some(m) = memo {
                    m.insert(s, &ids[start..]);
                }
            }
        }
        Ok(ids)
    }
}

// Match Python json.dumps(ensure_ascii=False) from the checkpoint template.
fn schema_json(v: &Value) -> String {
    match v {
        Value::Object(fields) => format!(
            "{{{}}}",
            fields
                .iter()
                .map(|(k, v)| format!("{}: {}", json!(k), schema_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(schema_json).collect::<Vec<_>>().join(", ")
        ),
        other => other.to_string(),
    }
}

fn array<'a>(v: &'a Value, field: &str) -> Result<&'a [Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .with_context(|| format!("{field} must be an array"))
}
fn string<'a>(v: &'a Value, field: &str) -> Result<&'a str> {
    v.as_str()
        .with_context(|| format!("{field} must be a string"))
}

/// Stands in for an image block: the server is text-only.
pub const IMAGE_PLACEHOLDER: &str = "[image omitted: text-only server]";
/// Stands in for a document / file block.
pub const DOCUMENT_PLACEHOLDER: &str = "[document omitted: text-only server]";

/// Text for a non-text content block this text-only server can still accept:
/// media become a placeholder, server-tool history a short note. `None` for
/// `redacted_thinking` (dropped) and for every other type (rejected by the caller).
fn substitute(b: &Value) -> Option<Option<String>> {
    let ty = b["type"].as_str()?;
    Some(match ty {
        "image" | "input_image" | "image_url" => Some(IMAGE_PLACEHOLDER.into()),
        "document" | "input_file" | "file" => Some(DOCUMENT_PLACEHOLDER.into()),
        "redacted_thinking" => None,
        "server_tool_use" => Some(format!(
            "[server tool call omitted: {}]",
            b["name"].as_str().unwrap_or("unknown")
        )),
        t if t.ends_with("_tool_result") && t != "tool_result" => {
            Some(format!("[server tool result omitted: {t}]"))
        }
        _ => return None,
    })
}

fn text_content(v: &Value) -> Result<String> {
    if let Some(text) = v.as_str() {
        return Ok(text.into());
    }
    let mut parts = Vec::new();
    for b in array(v, "content")? {
        if matches!(b["type"].as_str(), Some("text" | "input_text" | "output_text")) {
            parts.push(string(&b["text"], "text")?.to_owned());
            continue;
        }
        match substitute(b) {
            Some(Some(text)) => parts.push(text),
            Some(None) => {}
            None => bail!("unsupported content type {}", b["type"]),
        }
    }
    Ok(parts.join("\n\n"))
}

#[derive(Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub args: Value,
}
impl Call {
    fn from_history(name: &Value, args: &Value) -> Result<Self> {
        let mut args = args.clone();
        for _ in 0..2 {
            if let Value::String(s) = &args {
                args = serde_json::from_str(s).context("invalid JSON tool arguments")?
            }
        }
        ensure!(args.is_object(), "tool input must be an object");
        Ok(Self {
            name: string(name, "tool name")?.to_owned(),
            args,
        })
    }
    fn render(&self, p: &mut Prompt) {
        p.template(INVOKE);
        p.text(&self.name);
        p.text("\">\n");
        for (index, (name, val)) in self.args.as_object().unwrap().iter().enumerate() {
            if index > 0 {
                p.text("\n");
            }
            p.template(PARAM);
            p.assistant(name);
            if let Some(s) = val.as_str() {
                p.text("\" string=\"true\">");
                p.assistant(s);
            } else {
                p.text("\" string=\"false\">");
                p.assistant(&schema_json(val));
            }
            p.template(PARAM_END);
        }
        p.text("\n");
        p.template(INVOKE_END);
    }
}
enum Block {
    Text(String),
    Tool { id: String, text: String },
}
enum Message {
    System(String),
    User(Vec<Block>),
    Assistant {
        reason: String,
        text: String,
        calls: Vec<(String, Call)>,
    },
}
fn append_user(messages: &mut Vec<Message>, blocks: Vec<Block>) {
    if let Some(Message::User(previous)) = messages.last_mut() {
        previous.extend(blocks)
    } else {
        messages.push(Message::User(blocks))
    }
}
fn append_system(messages: &mut Vec<Message>, content: &Value) -> Result<()> {
    let text = text_content(content)?;
    let text = if text.starts_with("x-anthropic-billing-header") {
        [text.find('\n'), text.find("You are")]
            .into_iter()
            .flatten()
            .min()
            .map(|i| text[i..].trim_start())
            .unwrap_or("")
    } else {
        &text
    };
    if !text.is_empty() {
        messages.push(Message::System(text.into()));
    }
    Ok(())
}
fn normalize(req: &Value) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    if !req["system"].is_null() {
        append_system(&mut messages, &req["system"])?
    }
    for msg in array(&req["messages"], "messages")? {
        let c = &msg["content"];
        match string(&msg["role"], "role")? {
            "system" | "developer" => append_system(&mut messages, c)?,
            "user" => {
                let mut blocks = Vec::new();
                if let Some(s) = c.as_str() {
                    blocks.push(Block::Text(s.into()))
                } else {
                    for b in array(c, "user content")? {
                        let block = match b["type"].as_str() {
                            Some("text" | "input_text") => {
                                Block::Text(string(&b["text"], "text")?.into())
                            }
                            Some("tool_result") => Block::Tool {
                                id: string(&b["tool_use_id"], "tool_use_id")?.into(),
                                text: if b["content"].is_null() {
                                    String::new()
                                } else {
                                    text_content(&b["content"])?
                                },
                            },
                            _ => match substitute(b) {
                                Some(Some(text)) => Block::Text(text),
                                Some(None) => continue,
                                None => bail!("unsupported user content type {}", b["type"]),
                            },
                        };
                        blocks.push(block);
                    }
                }
                append_user(&mut messages, blocks);
            }
            "tool" => append_user(
                &mut messages,
                vec![Block::Tool {
                    id: msg["tool_call_id"].as_str().unwrap_or("").into(),
                    text: text_content(c)?,
                }],
            ),
            "assistant" => {
                let mut reason = msg["reasoning_content"]
                    .as_str()
                    .or(msg["reasoning"].as_str())
                    .unwrap_or("")
                    .to_owned();
                let mut calls = Vec::new();
                let mut texts = Vec::new();
                let mut notes: Vec<String> = Vec::new();
                if let Some(s) = c.as_str() {
                    texts.push(s)
                } else if !c.is_null() {
                    for b in array(c, "assistant content")? {
                        match b["type"].as_str() {
                            Some("text" | "output_text") => texts.push(string(&b["text"], "text")?),
                            Some("thinking") => {
                                reason.push_str(string(&b["thinking"], "thinking")?)
                            }
                            Some("tool_use") => calls.push((
                                string(&b["id"], "tool_use id")?.into(),
                                Call::from_history(&b["name"], &b["input"])?,
                            )),
                            _ => match substitute(b) {
                                Some(Some(text)) => notes.push(text),
                                Some(None) => {}
                                None => bail!("unsupported assistant content type {}", b["type"]),
                            },
                        }
                    }
                }
                if !msg["tool_calls"].is_null() {
                    for call in array(&msg["tool_calls"], "tool_calls")? {
                        let fun = &call["function"];
                        calls.push((
                            call["id"].as_str().unwrap_or("").into(),
                            Call::from_history(&fun["name"], &fun["arguments"])?,
                        ));
                    }
                }
                texts.extend(notes.iter().map(String::as_str));
                messages.push(Message::Assistant {
                    reason,
                    text: texts.join("\n\n"),
                    calls,
                });
            }
            role => bail!("unsupported role {role}"),
        }
    }
    ensure!(
        !messages.is_empty(),
        "messages must have at least one entry"
    );
    Ok(messages)
}
/// `tool_choice`, in every wire's spelling (API.md "Forced tool choice").
#[derive(Clone, Debug, PartialEq)]
pub enum ToolChoice {
    /// The model decides (`auto`, absent).
    Auto,
    /// No tools: they are not rendered, and DSML in the answer is text (`none`).
    None,
    /// At least one call (OpenAI and Responses `required`, Anthropic `any`).
    Required,
    /// A call of this tool (OpenAI `{"type":"function","function":{"name":X}}`, Responses
    /// `{"type":"function","name":X}`, Anthropic `{"type":"tool","name":X}`).
    Named(String),
}

/// The request's `tool_choice`. Every spelling is accepted on every wire; other shapes
/// (`allowed_tools`, hosted-tool choices) are a 400.
pub fn tool_choice(req: &Value) -> Result<ToolChoice> {
    let choice = &req["tool_choice"];
    let named = |v: &Value| -> Result<ToolChoice> {
        let name = v.as_str().filter(|n| !n.is_empty()).with_context(|| format!("tool_choice {choice} names no tool"))?;
        Ok(ToolChoice::Named(name.into()))
    };
    Ok(match choice {
        Value::Null => ToolChoice::Auto,
        Value::String(s) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" | "any" => ToolChoice::Required,
            _ => bail!("tool_choice {choice} is not supported: use \"auto\", \"none\", \"required\" or a named tool"),
        },
        Value::Object(_) => match choice["type"].as_str() {
            Some("auto") => ToolChoice::Auto,
            Some("none") => ToolChoice::None,
            Some("any" | "required") => ToolChoice::Required,
            Some("tool") => named(&choice["name"])?,
            Some("function") if choice["function"].is_object() => named(&choice["function"]["name"])?,
            Some("function") => named(&choice["name"])?,
            _ => bail!(
                "tool_choice {choice} is not supported: use \"auto\", \"none\", \"required\" / {{\"type\":\"any\"}}, \
                 or a named function / tool"
            ),
        },
        _ => bail!("tool_choice must be a string or an object, got {choice}"),
    })
}

/// The rendered tool schemas (empty: no tools section) and the tool choice. A forced choice
/// (`Required`, `Named`) needs tools, and a named tool must be one of them.
fn tool_schemas(req: &Value) -> Result<(Vec<String>, ToolChoice)> {
    let choice = tool_choice(req)?;
    if choice == ToolChoice::None {
        return Ok((vec![], choice));
    }
    let tools = match &req["tools"] {
        Value::Null => &[][..],
        tools => array(tools, "tools")?,
    };
    if matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) {
        ensure!(!tools.is_empty(), "tool_choice {} forces a tool call but the request has no tools", req["tool_choice"]);
    }
    if let ToolChoice::Named(name) = &choice {
        let names: Vec<&str> =
            tools.iter().filter_map(|t| t.get("function").unwrap_or(t)["name"].as_str()).collect();
        ensure!(
            names.contains(&name.as_str()),
            "tool_choice names tool {name:?}, which is not in tools ({})",
            names.join(", ")
        );
    }
    let schemas = tools
        .iter()
        .map(|tool| {
            let fun = tool.get("function").unwrap_or(tool);
            let name = string(&fun["name"], "tool name")?;
            let desc = fun["description"].as_str().unwrap_or("");
            let params = fun
                .get("parameters")
                .or(fun.get("input_schema"))
                .cloned()
                .unwrap_or_else(|| json!({}));
            ensure!(params.is_object(), "tool parameters must be an object");
            Ok(schema_json(
                &json!({"name":name,"description":desc,"parameters":params}),
            ))
        })
        .collect::<Result<_>>()?;
    Ok((schemas, choice))
}

/// The request shape a tools list follows.
#[derive(Clone, Copy, PartialEq)]
pub enum ToolWire {
    Anthropic,
    OpenAi,
    Responses,
}

/// Function tools this server can render, per wire. Everything else (server
/// tools such as `web_search_20250305` or `web_search`, `custom`, `mcp`, ...)
/// is rejected, or removed when `drop` is set (`WW_DROP_UNSUPPORTED_TOOLS=1`).
/// Returns the removed tool types.
pub fn screen_tools(req: &mut Value, wire: ToolWire, drop: bool) -> Result<Vec<String>> {
    let Some(tools) = req.get_mut("tools").and_then(Value::as_array_mut) else {
        return Ok(vec![]);
    };
    let supported = |tool: &Value| match (wire, tool["type"].as_str()) {
        (ToolWire::Anthropic, None | Some("custom")) => true,
        (ToolWire::OpenAi, None | Some("function")) => true,
        (ToolWire::Responses, Some("function")) => true,
        _ => false,
    };
    let unsupported: Vec<String> = tools
        .iter()
        .filter(|t| !supported(t))
        .map(|t| t["type"].as_str().unwrap_or("(missing)").to_owned())
        .collect();
    if unsupported.is_empty() {
        return Ok(vec![]);
    }
    if !drop {
        let list = unsupported.join(", ");
        match wire {
            ToolWire::Anthropic => bail!(
                "unsupported tool type {list}: this server runs no Anthropic server tools (web search, \
                 code execution, ...) and only renders client tools with an input_schema. Route web search \
                 through LiteLLM's web-search interception, or set WW_DROP_UNSUPPORTED_TOOLS=1 on the \
                 server to drop such tools"
            ),
            _ => bail!(
                "unsupported tool type {list}: only function tools are supported (no hosted web_search, \
                 custom/freeform, mcp or other built-in tools); set WW_DROP_UNSUPPORTED_TOOLS=1 on the \
                 server to drop such tools"
            ),
        }
    }
    tools.retain(|t| supported(t));
    Ok(unsupported)
}

/// Responses `namespace` tools (Codex 0.173 sends `multi_agent_v1`) group
/// plain tools. Replace each by its nested tools under their own names and
/// return (tool name, namespace) so calls can name the namespace back.
pub fn flatten_namespaces(req: &mut Value) -> Vec<(String, String)> {
    let mut map = Vec::new();
    let Some(tools) = req.get_mut("tools").and_then(Value::as_array_mut) else {
        return map;
    };
    let mut flat = Vec::with_capacity(tools.len());
    for tool in tools.drain(..) {
        match (tool["type"].as_str(), tool["tools"].as_array()) {
            (Some("namespace"), Some(nested)) => {
                let namespace = tool["name"].as_str().unwrap_or_default();
                for inner in nested {
                    if let Some(name) = inner["name"].as_str() {
                        map.push((name.to_owned(), namespace.to_owned()));
                    }
                    flat.push(inner.clone());
                }
            }
            _ => flat.push(tool),
        }
    }
    *tools = flat;
    map
}

/// Text of a Responses content list (or string); images and files become placeholders.
fn responses_text(v: &Value, field: &str) -> Result<String> {
    if let Some(s) = v.as_str() {
        return Ok(s.into());
    }
    let mut parts = Vec::new();
    for part in array(v, field)? {
        match part["type"].as_str() {
            Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => {
                parts.push(string(&part["text"], "text")?.to_owned())
            }
            Some("refusal") => parts.push(string(&part["refusal"], "refusal")?.to_owned()),
            Some("input_image") => parts.push(IMAGE_PLACEHOLDER.into()),
            Some("input_file") => parts.push(DOCUMENT_PLACEHOLDER.into()),
            _ => bail!("unsupported {field} part type {}", part["type"]),
        }
    }
    Ok(parts.join("\n\n"))
}

/// Convert an OpenAI Responses request into the chat-completions form the
/// renderer reads. Responses-only settings that need state (`previous_response_id`,
/// `item_reference`) are refused; the server stores nothing.
pub fn responses_request(req: &Value) -> Result<Value> {
    ensure!(
        req["previous_response_id"].is_null(),
        "previous_response_id is not supported: this server stores no responses; send the full \
         conversation in input (Codex: keep the default stateless mode)"
    );
    let mut out = serde_json::Map::new();
    // The fields common to every wire (API.md "Fields common to all wires")
    // pass through unchanged and are validated as on chat completions
    // (ops review M12): `seed`, `stop` / `stop_sequences`, `n`,
    // `chat_template_kwargs`, `reasoning_effort`, `thinking`,
    // `response_format`. The Responses spellings `reasoning.effort` and
    // `text.format` win when both are sent.
    for key in [
        "model", "stream", "temperature", "thinking_temperature", "think_style", "max_output_tokens", "tools",
        "tool_choice", "seed", "stop", "stop_sequences", "n", "chat_template_kwargs", "reasoning_effort", "thinking",
        "response_format", "parallel_tool_calls",
    ] {
        if let Some(v) = req.get(key) {
            out.insert(key.into(), v.clone());
        }
    }
    if let Some(tools) = req["tools"].as_array() {
        let converted = tools
            .iter()
            .map(|t| {
                json!({"type":"function","function":{"name":t["name"],"description":t["description"],
                    "parameters":t.get("parameters").cloned().unwrap_or_else(|| json!({}))}})
            })
            .collect::<Vec<_>>();
        out.insert("tools".into(), json!(converted));
    }
    if let Some(effort) = req["reasoning"].get("effort").filter(|e| !e.is_null()) {
        out.insert("reasoning_effort".into(), effort.clone());
    }
    match req["text"]["format"]["type"].as_str() {
        None => {}
        Some("text") => {
            out.remove("response_format");
        }
        Some("json_object") => {
            out.insert("response_format".into(), json!({"type":"json_object"}));
        }
        Some("json_schema") => {
            let schema = req["text"]["format"].get("schema").context("missing text.format.schema")?;
            out.insert(
                "response_format".into(),
                json!({"type":"json_schema","json_schema":{"schema":schema}}),
            );
        }
        Some(other) => bail!("unsupported text.format type {other}"),
    }
    let mut messages: Vec<Value> = Vec::new();
    if let Some(instructions) = req["instructions"].as_str().filter(|s| !s.is_empty()) {
        messages.push(json!({"role":"system","content":instructions}));
    }
    // Consecutive reasoning, assistant message and function_call items form one
    // assistant turn; reasoning folds into that turn's reasoning.
    let mut turn: Option<(String, Vec<String>, Vec<Value>)> = None;
    fn flush(messages: &mut Vec<Value>, turn: &mut Option<(String, Vec<String>, Vec<Value>)>) {
        if let Some((reason, texts, calls)) = turn.take() {
            let mut msg = json!({"role":"assistant","content":texts.join("\n\n")});
            if !reason.is_empty() {
                msg["reasoning_content"] = json!(reason);
            }
            if !calls.is_empty() {
                msg["tool_calls"] = json!(calls);
            }
            messages.push(msg);
        }
    }
    match &req["input"] {
        Value::String(s) => messages.push(json!({"role":"user","content":s})),
        Value::Array(items) => {
            for item in items {
                let ty = match item["type"].as_str() {
                    Some(t) => t,
                    None if item.get("role").is_some() => "message",
                    None => bail!("input items need a type"),
                };
                match ty {
                    "message" => {
                        let role = string(&item["role"], "role")?;
                        let text = responses_text(&item["content"], "content")?;
                        if role == "assistant" {
                            turn.get_or_insert_default().1.push(text);
                        } else {
                            ensure!(
                                matches!(role, "user" | "system" | "developer"),
                                "unsupported input message role {role}"
                            );
                            flush(&mut messages, &mut turn);
                            messages.push(json!({"role":role,"content":text}));
                        }
                    }
                    "reasoning" => {
                        let text = if item["content"].as_array().is_some_and(|c| !c.is_empty()) {
                            responses_text(&item["content"], "reasoning content")?
                        } else if item["summary"].is_array() {
                            responses_text(&item["summary"], "reasoning summary")?
                        } else {
                            String::new()
                        };
                        turn.get_or_insert_default().0.push_str(&text);
                    }
                    "function_call" => {
                        let call = json!({"id":item["call_id"],"type":"function",
                            "function":{"name":item["name"],"arguments":item["arguments"]}});
                        turn.get_or_insert_default().2.push(call);
                    }
                    "function_call_output" => {
                        flush(&mut messages, &mut turn);
                        let output = responses_text(&item["output"], "function_call_output output")?;
                        messages.push(json!({"role":"tool","tool_call_id":item["call_id"],"content":output}));
                    }
                    "item_reference" => bail!(
                        "input item type item_reference is not supported: this server stores no \
                         responses; send the full item"
                    ),
                    other => bail!("unsupported input item type {other}"),
                }
            }
        }
        Value::Null => bail!("input is required"),
        _ => bail!("input must be a string or an array of items"),
    }
    flush(&mut messages, &mut turn);
    out.insert("messages".into(), json!(messages));
    Ok(Value::Object(out))
}

/// How a request that does not decide thinking itself is served; chosen by
/// the requested model id (`deepseek-chat` / `deepseek-reasoner`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ThinkingDefault {
    /// Thinking unless the request disables it (every other id).
    #[default]
    On,
    /// No thinking unless the request enables it (`deepseek-chat`).
    OffUnlessEnabled,
    /// Always thinking (`deepseek-reasoner`).
    Forced,
}
impl ThinkingDefault {
    pub fn for_model(id: &str) -> Self {
        match id {
            "deepseek-chat" => Self::OffUnlessEnabled,
            "deepseek-reasoner" => Self::Forced,
            _ => Self::On,
        }
    }
}

/// `render_with` for the default id and no reasoning style (tests and offline replays).
#[cfg(test)]
pub fn render(req: &Value) -> Result<(Prompt, bool, bool)> {
    render_with(req, ThinkingDefault::On, crate::think_style::Style::None)
}

/// `style`: the request's reasoning style (src/think_style.rs), applied only
/// when the request thinks; `Style::None` renders exactly as before the style existed.
pub fn render_with(req: &Value, mode: ThinkingDefault, style: crate::think_style::Style) -> Result<(Prompt, bool, bool)> {
    render_seeded(req, mode, style).map(|(p, thinking, tools, _)| (p, thinking, tools))
}

/// `render_with`, and the seed a forced tool choice put at the end of the prompt (`ToolSeed`; the
/// parser starts inside that calls block, `Parser::seeded`).
pub fn render_seeded(
    req: &Value,
    mode: ThinkingDefault,
    style: crate::think_style::Style,
) -> Result<(Prompt, bool, bool, ToolSeed)> {
    use crate::model::own_output::{replay_mode, Replay};
    render_blank(req, mode, style, replay_mode() != Replay::Off)
}

/// A whitespace-only reasoning of a re-sent assistant turn (omp's deepseek
/// route sends an empty reasoning back as `" "`) becomes empty, which the
/// template renders as nothing before `</think>`: what the engine generated
/// when its reasoning was empty, so the re-send matches the own-output
/// prediction (`WW_IDLE_OWN_OUTPUT`, round 3; flag off: unchanged). A model
/// whose own reasoning was whitespace only (rare) re-sent faithfully now
/// misses instead; a miss costs only the replay, never exactness.
fn blank_reasoning_as_empty(messages: &mut [Message]) {
    for m in messages {
        if let Message::Assistant { reason, .. } = m {
            if !reason.is_empty() && reason.trim().is_empty() {
                reason.clear();
            }
        }
    }
}

/// `render_with`, with `blank` = `WW_IDLE_OWN_OUTPUT` in effect
/// (`blank_reasoning_as_empty`).
fn render_blank(
    req: &Value,
    mode: ThinkingDefault,
    style: crate::think_style::Style,
    blank: bool,
) -> Result<(Prompt, bool, bool, ToolSeed)> {
    let args = &req["chat_template_kwargs"];
    let toggle = args
        .get("thinking")
        .or(args.get("enable_thinking"))
        .and_then(Value::as_bool);
    let effort = args
        .get("reasoning_effort")
        .or(req.get("reasoning_effort"))
        .or(req["output_config"].get("effort"));
    let thinking = match mode {
        ThinkingDefault::On => {
            toggle.unwrap_or(req["thinking"]["type"] != "disabled") && effort != Some(&json!("none"))
        }
        ThinkingDefault::OffUnlessEnabled => {
            toggle.unwrap_or(matches!(req["thinking"]["type"].as_str(), Some("enabled" | "adaptive")))
                && effort != Some(&json!("none"))
        }
        ThinkingDefault::Forced => true,
    };
    let budget = match effort {
        None | Some(Value::Null) => 75,
        Some(v) => match v.as_str() {
            Some("minimal" | "low") => 50,
            Some("medium" | "high" | "xhigh" | "none") => 75,
            Some("max" | "ultra") => 100,
            _ => v
                .as_u64()
                .filter(|n| (1..=100).contains(n))
                .context("unsupported reasoning effort")?,
        },
    };
    let (tools, choice) = tool_schemas(req)?;
    let response_format = match req["response_format"]["type"].as_str() {
        Some("json_object") => Some(json!({"type":"json_object"})),
        Some("json_schema") => Some(
            req["response_format"]["json_schema"]
                .get("schema")
                .context("missing response schema")?
                .clone(),
        ),
        None | Some("text") => None,
        _ => bail!("unsupported response format"),
    };
    let mut messages = normalize(req)?;
    if blank {
        blank_reasoning_as_empty(&mut messages);
    }
    if (!tools.is_empty() || response_format.is_some())
        && !matches!(messages.first(), Some(Message::System(_)))
    {
        messages.insert(0, Message::System(String::new()));
    }
    // Reasoning style (API.md "Reasoning style"): in front of the first system
    // message, or as the system prompt; skipped when that message already
    // starts with the text (a client applied the same style).
    if thinking {
        match messages.first_mut() {
            Some(Message::System(s)) => {
                if let Some(styled) = crate::think_style::apply(s, style) {
                    *s = styled
                }
            }
            _ => {
                if let Some(styled) = crate::think_style::apply("", style) {
                    messages.insert(0, Message::System(styled))
                }
            }
        }
    }
    let keep_all = !tools.is_empty() || args["drop_thinking"] == false;
    let last_user = messages
        .iter()
        .enumerate()
        .rev()
        .find_map(|(i, m)| match m {
            Message::User(blocks) if blocks.iter().any(|b| matches!(b, Block::Text(_))) => Some(i),
            Message::System(_) if i > 0 => Some(i),
            _ => None,
        });
    let mut p = Prompt::default();
    p.control(BOS);
    let mut call_ids: Vec<&str> = vec![];
    // The prompt ends in a generation prompt (`<｜Assistant｜>` + `<think>` or `</think>`).
    let mut generation = false;
    for (i, m) in messages.iter().enumerate() {
        if i == 0 && (thinking || matches!(m, Message::System(_))) {
            p.control(SYSTEM)
        }
        if i == 0 && thinking {
            p.text(&format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"));
        }
        let keep = thinking && (keep_all || last_user.is_none_or(|u| i >= u));
        match m {
            Message::System(s) => {
                if i > 0 {
                    p.control(SYSTEM);
                }
                p.text(s);
                if i == 0 && !tools.is_empty() {
                    let (start, end) = include_str!("tool_prompt.txt")
                        .split_once("{SCHEMAS}")
                        .unwrap();
                    p.text("\n\n");
                    p.template(start);
                    p.text(&tools.join("\n"));
                    p.template(end);
                }
                if i == 0 {
                    if let Some(schema) = &response_format {
                        p.text("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                        p.text(&schema_json(schema));
                    }
                }
            }
            Message::User(blocks) => {
                p.control(USER);
                let mut results: Vec<_> = blocks
                    .iter()
                    .filter_map(|b| match b {
                        Block::Tool { id, text } => Some((id, text)),
                        _ => None,
                    })
                    .collect();
                results.sort_by_key(|(id, _)| call_ids.iter().position(|c| c == id).unwrap_or(0));
                let mut sorted = results.into_iter();
                for (index, b) in blocks.iter().enumerate() {
                    if index > 0 {
                        p.text("\n\n")
                    }
                    match b {
                        Block::Text(s) => p.text(s),
                        Block::Tool { .. } => {
                            p.text("<tool_result>");
                            p.text(sorted.next().unwrap().1);
                            p.text("</tool_result>");
                        }
                    }
                }
            }
            Message::Assistant {
                reason,
                text,
                calls,
            } => {
                if keep {
                    p.assistant(reason);
                    p.control(CLOSE)
                }
                p.assistant(text);
                if !calls.is_empty() {
                    call_ids = calls.iter().map(|(id, _)| id.as_str()).collect();
                    p.text("\n\n");
                    p.template(CALLS);
                    p.text("\n");
                    for (_, call) in calls {
                        call.render(&mut p);
                        p.text("\n");
                    }
                    p.template(CALLS_END);
                }
                p.control(EOS);
            }
        }
        if (matches!(m, Message::User(_)) || (i > 0 && matches!(m, Message::System(_))))
            && matches!(messages.get(i + 1), None | Some(Message::Assistant { .. }))
        {
            p.control(ASSISTANT);
            p.control(if keep { OPEN } else { CLOSE });
            generation = i + 1 == messages.len();
        }
    }
    // Forced tool choice (API.md "Forced tool choice"): the assistant turn starts with the calls
    // block, as the reference encoder renders an assistant message with an empty reasoning and
    // a call (`{reasoning}</think>{content}\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="X">\n...`),
    // cut after the calls opener (`Required`) or the named invoke's opener (`Named`). Thinking on:
    // the reasoning is closed empty first (the seed cannot wait for a reasoning the model has
    // not written). Goldens: the `forced_*` cases of tests/fixtures/encoding/pack-1214-grounding.json.
    let seed = match (&choice, generation) {
        (ToolChoice::Required, true) => ToolSeed::Calls,
        (ToolChoice::Named(name), true) => ToolSeed::Invoke(name.clone()),
        _ => ToolSeed::None,
    };
    if seed != ToolSeed::None {
        if thinking {
            p.control(CLOSE);
        }
        p.text("\n\n");
        p.template(CALLS);
        p.text("\n");
        if let ToolSeed::Invoke(name) = &seed {
            p.template(INVOKE);
            p.text(name);
            p.text("\">\n");
        }
    }
    // Assistant-prefill continuations are unsupported. An ordinary completed
    // history still renders faithfully for token counting and golden checks.
    Ok((p, thinking, !tools.is_empty(), seed))
}

#[derive(Debug, PartialEq)]
pub enum Delta {
    Reason(String),
    Text(String),
    Tool(Call),
}
enum Phase {
    Reason,
    Text,
    Tools,
    Done,
}
pub struct Parser {
    phase: Phase,
    tools: bool,
    buf: String,
    tool_body: String,
    /// The marker that opened the current calls block (part of the raw text
    /// a malformed block is returned as).
    tool_open: String,
    pub stop: Option<String>,
    stops: Vec<String>,
    /// Calls blocks of this output that did not parse and were returned as
    /// text, and the first one's error (review M3).
    pub malformed: usize,
    pub malformed_error: Option<String>,
    /// `single_call`: calls returned so far, and later calls dropped.
    single_call: bool,
    calls: usize,
    pub dropped_calls: usize,
}

/// `/metrics` `tool_call_parse_failures`: calls blocks the model wrote that
/// did not parse (malformed or unterminated) and were returned as text.
static TOOL_CALL_PARSE_FAILURES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn tool_call_parse_failures() -> u64 {
    TOOL_CALL_PARSE_FAILURES.load(std::sync::atomic::Ordering::Relaxed)
}
/// `/metrics` `tool_call_duplicate_params_merged`: parameters an invoke repeated with the
/// same value and the same `string` flag, used once (`parse_invoke`), in blocks that parsed.
static TOOL_CALL_DUPLICATE_PARAMS_MERGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn tool_call_duplicate_params_merged() -> u64 {
    TOOL_CALL_DUPLICATE_PARAMS_MERGED.load(std::sync::atomic::Ordering::Relaxed)
}

/// `/metrics` `tool_calls_dropped_parallel_off`: calls after the first of an answer whose request
/// turned parallel tool calls off (`ToolRules::single_call`), dropped.
static TOOL_CALLS_DROPPED_PARALLEL_OFF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn tool_calls_dropped_parallel_off() -> u64 {
    TOOL_CALLS_DROPPED_PARALLEL_OFF.load(std::sync::atomic::Ordering::Relaxed)
}

/// What a request asks of the tool calls in its answer, besides the schemas (API.md "Tools").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToolRules {
    /// At most one call per answer: OpenAI and Responses `parallel_tool_calls: false`, Anthropic
    /// `tool_choice.disable_parallel_tool_use: true`. The prompt is unchanged (the reference
    /// encoder has no such instruction); the parser keeps the first call and drops the rest, as
    /// vLLM does (`maybe_filter_parallel_tool_calls`).
    pub single_call: bool,
    /// A forced tool choice's seed at the end of the prompt (`render_seeded`): the parser starts
    /// inside that calls block.
    pub seed: ToolSeed,
}

/// The start of a calls block a forced tool choice puts at the end of the prompt
/// (`render_seeded`, API.md "Forced tool choice").
#[derive(Clone, Debug, Default, PartialEq)]
pub enum ToolSeed {
    /// No seed (`auto`, `none`, or the prompt does not end in a generation prompt).
    #[default]
    None,
    /// `required` / `any`: `\n\n<｜DSML｜ calls>\n`.
    Calls,
    /// A named tool: the calls opener and `<｜DSML｜ invoke name="X">\n`.
    Invoke(String),
}

/// The request's `ToolRules` (the seed is set from `render_seeded`); a field of the wrong type is
/// a 400. A named tool choice returns one call: the forced one (as OpenAI's and vLLM's
/// constrained named choice do).
pub fn tool_rules(req: &Value) -> Result<ToolRules> {
    let flag = |v: Option<&Value>, field: &str, default: bool| -> Result<bool> {
        match v {
            None | Some(Value::Null) => Ok(default),
            Some(Value::Bool(b)) => Ok(*b),
            Some(other) => bail!("{field} must be a boolean, got {other}"),
        }
    };
    let parallel = flag(req.get("parallel_tool_calls"), "parallel_tool_calls", true)?;
    let disable = flag(
        req["tool_choice"].as_object().and_then(|c| c.get("disable_parallel_tool_use")),
        "tool_choice.disable_parallel_tool_use",
        false,
    )?;
    let named = matches!(tool_choice(req)?, ToolChoice::Named(_));
    Ok(ToolRules { single_call: !parallel || disable || named, seed: ToolSeed::None })
}

/// The earliest stop sequence in `text` (the shortest at a tie, as a
/// token-by-token push would fire it first).
fn earliest_stop<'s>(stops: &'s [String], text: &str) -> Option<(usize, &'s str)> {
    stops
        .iter()
        .filter_map(|x| text.find(x.as_str()).map(|i| (i, x.as_str())))
        .min_by_key(|(i, x)| (*i, x.len()))
}

fn partial_marker_len(buf: &str, marker: &str) -> usize {
    marker
        .char_indices()
        .map(|(n, _)| n)
        .rev()
        .find(|n| buf.ends_with(&marker[..*n]))
        .unwrap_or(0)
}
/// One invoke at the start of `s`: the call, the text after it, and the identical duplicate
/// parameters it merged.
///
/// Duplicates (API.md "Tools"): DeepSeek's reference parser (`encoding.py` `parse_tool_calls`)
/// rejects every repeated parameter name. A copy with the same value (`string="true"`: the same
/// text; `"false"`: the same JSON value) and the same `string` flag is used once instead, since
/// the call means the same either way (production 2026-12-16: `timeout` written twice lost a
/// block of three calls). A copy that differs in value or flag still fails the block.
fn parse_invoke(s: &str) -> Result<(Call, &str, u64)> {
    let s = s.strip_prefix(INVOKE).context("expected DSML invoke")?;
    let (name, mut body) = s.split_once("\">").context("unterminated invoke header")?;
    let mut args = Map::new();
    let mut flags: Vec<(&str, &str)> = vec![];
    let mut merged = 0;
    let rest = loop {
        body = body.trim_start();
        if let Some(tail) = body.strip_prefix(INVOKE_END) {
            break tail.trim_start();
        }
        let header = body.strip_prefix(PARAM).context("expected DSML parameter")?;
        let (key, value_header) = header
            .split_once("\" string=\"")
            .context("invalid DSML parameter header")?;
        let (string_flag, value_body) = value_header
            .split_once("\">")
            .context("unterminated parameter header")?;
        let (value, rest) = value_body.split_once(PARAM_END).context("unterminated DSML parameter")?;
        let value = match string_flag {
            "true" => Value::String(value.into()),
            "false" => serde_json::from_str(value).context("invalid DSML JSON value")?,
            _ => bail!("invalid DSML string flag"),
        };
        match args.get(key) {
            None => {
                args.insert(key.into(), value);
                flags.push((key, string_flag));
            }
            Some(first) => {
                let first_flag = flags.iter().find(|(k, _)| *k == key).map_or("", |(_, f)| *f);
                ensure!(first_flag == string_flag, "duplicate DSML parameter {key} with a different string flag");
                ensure!(*first == value, "duplicate DSML parameter {key} with a different value");
                merged += 1;
            }
        }
        body = rest;
    };
    ensure!(!name.is_empty(), "empty tool name");
    Ok((Call { name: name.into(), args: Value::Object(args) }, rest, merged))
}

/// Every invoke of one calls block, in order. An error names the invoke (1-based, with its
/// tool name when the header parsed), so a block of several calls says which one failed.
fn parse_calls(mut s: &str) -> Result<Vec<Delta>> {
    let mut calls = vec![];
    let mut merged = 0;
    s = s.trim_start();
    while !s.is_empty() {
        let index = calls.len() + 1;
        let (call, rest, m) = parse_invoke(s).with_context(|| {
            match s.strip_prefix(INVOKE).and_then(|h| h.split_once("\">")).map(|(n, _)| n) {
                Some(name) if !name.is_empty() && !name.contains('\n') => format!("invoke {index} ({name})"),
                _ => format!("invoke {index}"),
            }
        })?;
        calls.push(Delta::Tool(call));
        merged += m;
        s = rest;
    }
    ensure!(!calls.is_empty(), "empty DSML calls block");
    TOOL_CALL_DUPLICATE_PARAMS_MERGED.fetch_add(merged, std::sync::atomic::Ordering::Relaxed);
    Ok(calls)
}

impl Parser {
    pub fn new(thinking: bool, tools: bool, stops: Vec<String>) -> Self {
        Self {
            phase: if thinking { Phase::Reason } else { Phase::Text },
            tools,
            buf: String::new(),
            tool_body: String::new(),
            tool_open: String::new(),
            stop: None,
            stops,
            malformed: 0,
            malformed_error: None,
            single_call: false,
            calls: 0,
            dropped_calls: 0,
        }
    }
    /// The prompt ended in a forced tool choice's seed (`ToolSeed`): the output continues that
    /// calls block. The parser starts inside it with the seed as the block's opening text, so the
    /// block parses with the seed, a malformed or unterminated block is returned as text with the
    /// seed in front, and nothing of the seed is streamed (it is prompt, not output).
    pub fn seeded(mut self, seed: &ToolSeed) -> Self {
        let invoke = match seed {
            ToolSeed::None => return self,
            ToolSeed::Calls => String::new(),
            ToolSeed::Invoke(name) => format!("{INVOKE}{name}\">\n"),
        };
        self.phase = Phase::Tools;
        self.tool_open = format!("\n\n{CALLS}");
        self.tool_body = format!("\n{invoke}");
        self
    }
    /// Keep only the first call of the answer (`ToolRules::single_call`); later calls are dropped
    /// and counted (`dropped_calls`, `/metrics` `tool_calls_dropped_parallel_off`).
    pub fn single_call(mut self, on: bool) -> Self {
        self.single_call = on;
        self
    }
    /// Records one calls block that did not parse and returns its raw text
    /// (opening marker, body, closing marker if any) as answer text.
    fn malformed_block(&mut self, error: String, closed: bool) -> Delta {
        TOOL_CALL_PARSE_FAILURES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.malformed += 1;
        self.malformed_error.get_or_insert(error);
        let mut raw = std::mem::take(&mut self.tool_open);
        raw.push_str(&std::mem::take(&mut self.tool_body));
        if closed {
            raw.push_str(CALLS_END);
        }
        // The raw block is now answer text, so the answer's stop sequences
        // apply to it: the text ends before the earliest match and the output
        // stops there (`push` then moves to `Phase::Done`). A match that
        // began in answer text already sent cannot be taken back.
        if let Some((i, stop)) = earliest_stop(&self.stops, &raw) {
            raw.truncate(i);
            self.stop = Some(stop.to_owned());
        }
        Delta::Text(raw)
    }
    /// The output ended (end of sequence, not the length limit) inside a
    /// calls block: the unterminated block as answer text (review M3).
    pub fn abandon_call(&mut self) -> Option<Delta> {
        if !matches!(self.phase, Phase::Tools) {
            return None;
        }
        self.tool_body.push_str(&std::mem::take(&mut self.buf));
        self.phase = Phase::Done;
        Some(self.malformed_block("unterminated DSML calls block".into(), false))
    }
    pub fn push(&mut self, text: &str, end: bool) -> Result<Vec<Delta>> {
        self.buf.push_str(text);
        let mut events = Vec::new();
        loop {
            let controls: &[&str] = match self.phase {
                Phase::Reason => &[CLOSE],
                Phase::Text if self.tools => &["\n\n<｜DSML｜ calls>", CALLS],
                Phase::Text => &[],
                Phase::Tools => &[CALLS_END],
                Phase::Done => break,
            };
            let control = controls
                .iter()
                .filter_map(|x| self.buf.find(x).map(|i| (i, *x)))
                .min_by_key(|x| x.0);
            // Stop sequences end only the visible answer (Phase::Text): never
            // inside the reasoning or a calls block, and a match that reaches
            // into the calls-block marker is part of the marker (review M2).
            let text = matches!(self.phase, Phase::Text);
            let stop = self
                .stops
                .iter()
                .filter(|_| text)
                .filter_map(|x| self.buf.find(x.as_str()).map(|i| (i, x.clone())))
                .filter(|(i, x)| control.is_none_or(|(j, _)| i + x.len() <= j))
                .min_by_key(|(i, x)| (*i, x.len()));
            // A stop that overlaps the start of a calls-block marker still
            // arriving waits until the marker is complete or ruled out.
            let pending = if end || control.is_some() {
                0
            } else {
                controls.iter().map(|c| partial_marker_len(&self.buf, c)).max().unwrap_or(0)
            };
            let hold = stop
                .as_ref()
                .filter(|(i, x)| pending > 0 && i + x.len() > self.buf.len() - pending)
                .map(|(i, _)| *i);
            let stopping = hold.is_none() && stop.is_some();
            let marker: Option<(usize, String)> = if stopping {
                stop
            } else if hold.is_some() {
                None
            } else {
                control.map(|(i, c)| (i, c.to_owned()))
            };
            // A held stop keeps the possible marker's start too: text before
            // the stop that may open the marker is not sent yet (F3).
            let hold = hold.map(|i| i.min(self.buf.len() - pending));
            let split = marker.as_ref().map(|(i, _)| *i).or(hold).unwrap_or_else(|| {
                if end {
                    self.buf.len()
                } else {
                    let retained = controls
                        .iter()
                        .copied()
                        .chain(self.stops.iter().map(String::as_str).filter(|_| text))
                        .map(|s| partial_marker_len(&self.buf, s))
                        .max()
                        .unwrap_or(0);
                    self.buf.len() - retained
                }
            });
            let consumed = marker.as_ref().map_or(split, |(_, s)| split + s.len());
            let before = &self.buf[..split];
            if !before.is_empty() {
                match self.phase {
                    Phase::Reason => events.push(Delta::Reason(before.into())),
                    Phase::Text => events.push(Delta::Text(before.into())),
                    Phase::Tools => self.tool_body.push_str(before),
                    _ => {}
                }
            }
            if matches!(self.phase, Phase::Tools) && marker.is_some() {
                // A block that does not parse is returned as text (review M3).
                match parse_calls(&self.tool_body) {
                    Ok(calls) => {
                        for call in calls {
                            if self.single_call && self.calls > 0 {
                                self.dropped_calls += 1;
                                TOOL_CALLS_DROPPED_PARALLEL_OFF.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                self.calls += 1;
                                events.push(call);
                            }
                        }
                        self.tool_body.clear();
                        self.tool_open.clear();
                    }
                    Err(e) => events.push(self.malformed_block(format!("{e:#}"), true)),
                }
            }
            if matches!(self.phase, Phase::Text) && !stopping {
                if let Some((_, open)) = &marker {
                    self.tool_open = open.clone();
                }
            }
            if stopping {
                self.stop = marker.as_ref().map(|(_, s)| s.clone())
            }
            self.buf.drain(..consumed);
            if marker.is_none() {
                break;
            }
            // `stopping`, or a stop inside a malformed block returned as text.
            self.phase = if self.stop.is_some() {
                Phase::Done
            } else {
                match self.phase {
                    Phase::Reason => Phase::Text,
                    Phase::Text => Phase::Tools,
                    Phase::Tools => Phase::Text,
                    Phase::Done => unreachable!(),
                }
            };
        }
        Ok(events)
    }
    /// The request offered tools (its history keeps every reasoning).
    pub fn tools(&self) -> bool {
        self.tools
    }
    /// Still inside the thinking section (before `</think>`).
    pub fn reasoning(&self) -> bool {
        matches!(self.phase, Phase::Reason)
    }
    #[cfg(test)]
    pub fn incomplete_call(&self) -> bool {
        matches!(self.phase, Phase::Tools)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Offline helper for CPU replays (`benchmarks/harness/analysis/
    /// draft_blend_replay.py corpus`): render every chat request of the JSON
    /// array in `WW_RENDER_IN` with the serving template and encoder, and
    /// write the prompt ids (one array per request) to `WW_RENDER_OUT`.
    #[test]
    #[ignore = "offline helper: needs WW_RENDER_IN, WW_RENDER_OUT and WW_TEST_PACK"]
    fn render_requests_for_replay() -> Result<()> {
        let pack = std::path::PathBuf::from(crate::env::var("WW_TEST_PACK")?);
        let full = Tokenizer::from_file(pack.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
        let mut plain = full.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        let requests: Vec<Value> =
            serde_json::from_slice(&std::fs::read(crate::env::var("WW_RENDER_IN")?)?)?;
        let ids = requests
            .iter()
            .map(|req| render(req)?.0.encode(&full, &plain, None))
            .collect::<Result<Vec<_>>>()?;
        std::fs::write(crate::env::var("WW_RENDER_OUT")?, serde_json::to_vec(&ids)?)?;
        Ok(())
    }

    #[test]
    fn split_markers_unicode_and_tool_json() {
        let mut parser = Parser::new(true, true, vec!["STOP".into()]);
        let mut reason = String::new();
        let mut answer = String::new();
        let mut calls = vec![];
        let output = "推論</think>Here\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">[3, true]</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"s\" string=\"true\"> &<>\n</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>STOP and more";
        for ch in output.chars() {
            for event in parser.push(&ch.to_string(), false).unwrap() {
                match event {
                    Delta::Reason(s) => reason += &s,
                    Delta::Text(s) => answer += &s,
                    Delta::Tool(c) => calls.push(c),
                }
            }
        }
        assert_eq!(reason, "推論");
        assert_eq!(answer, "Here");
        assert_eq!(
            calls,
            [Call {
                name: "lookup".into(),
                args: json!({"a":[3,true],"s":" &<>\n"})
            }]
        );
        assert_eq!(parser.stop.as_deref(), Some("STOP"));
        assert!(parser.push("", true).unwrap().is_empty());
    }

    /// Feeds `output` whole or one character at a time (stopping at a stop
    /// sequence, as `Active::consume` does), then ends it; returns
    /// (reasoning, answer, calls).
    fn parse_all(parser: &mut Parser, output: &str, chunked: bool) -> (String, String, Vec<Call>) {
        let (mut reason, mut answer, mut calls) = (String::new(), String::new(), vec![]);
        let mut feed = |events: Vec<Delta>| {
            for event in events {
                match event {
                    Delta::Reason(s) => reason += &s,
                    Delta::Text(s) => answer += &s,
                    Delta::Tool(c) => calls.push(c),
                }
            }
        };
        if chunked {
            for ch in output.chars() {
                feed(parser.push(&ch.to_string(), false).unwrap());
                if parser.stop.is_some() {
                    break;
                }
            }
        } else {
            feed(parser.push(output, false).unwrap());
        }
        feed(parser.push("", true).unwrap());
        (reason, answer, calls)
    }

    /// Review M2 (and ops review H4): stop sequences end only the visible
    /// answer. A stop inside the reasoning or inside a tool call is not
    /// triggered; a stop in the answer is, with the reasoning complete.
    #[test]
    fn stop_sequences_apply_to_the_answer_only() {
        for chunked in [false, true] {
            // Inside the reasoning: not triggered.
            let mut p = Parser::new(true, false, vec!["\n\n".into()]);
            let (r, t, _) = parse_all(&mut p, "a\n\nb</think>c", chunked);
            assert_eq!((r.as_str(), t.as_str(), p.stop.as_deref()), ("a\n\nb", "c", None), "chunked {chunked}");
            // In the answer: triggered, the reasoning intact.
            let mut p = Parser::new(true, false, vec!["\n\n".into()]);
            let (r, t, _) = parse_all(&mut p, "a\n\nb</think>c\n\nd", chunked);
            assert_eq!((r.as_str(), t.as_str(), p.stop.as_deref()), ("a\n\nb", "c", Some("\n\n")), "chunked {chunked}");
            // Inside a tool call (a string value, a JSON value) and in the
            // calls-block marker's leading blank line: not triggered.
            let output = "plan\n\nSTOP</think>Look\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">x\n\ny STOP</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">{\"k\": \"STOP\"}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            let mut p = Parser::new(true, true, vec!["STOP".into(), "\n\n".into()]);
            let (r, t, calls) = parse_all(&mut p, output, chunked);
            assert_eq!((r.as_str(), t.as_str(), p.stop.as_deref()), ("plan\n\nSTOP", "Look", None), "chunked {chunked}");
            assert_eq!(calls, [Call { name: "f".into(), args: json!({"s":"x\n\ny STOP","n":{"k":"STOP"}}) }]);
            assert_eq!(p.malformed, 0);
            // With tools offered, a blank line that is not a calls block still stops.
            let mut p = Parser::new(false, true, vec!["\n\n".into()]);
            let (_, t, calls) = parse_all(&mut p, "A\n\nB", chunked);
            assert_eq!((t.as_str(), p.stop.as_deref(), calls.len()), ("A", Some("\n\n"), 0), "chunked {chunked}");
            // After a calls block, the answer's stop applies again.
            let mut p = Parser::new(false, true, vec!["\n".into()]);
            let block = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            let (_, t, calls) = parse_all(&mut p, &format!("{block}ok\nmore"), chunked);
            assert_eq!((t.as_str(), p.stop.as_deref(), calls.len()), ("ok", Some("\n"), 1), "chunked {chunked}");
        }
    }

    /// Review M3: a calls block that does not parse (bad JSON value, an
    /// unbalanced parameter) or never closes is returned as answer text,
    /// byte for byte, and counted; well-formed calls before it stay calls.
    #[test]
    fn malformed_or_unterminated_tool_calls_are_returned_as_text() {
        let good = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let bad_json = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">{bad</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let unbalanced = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">1\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let truncated = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"true\">Pa";
        for chunked in [false, true] {
            for (block, needle) in [(bad_json, "invalid DSML JSON value"), (unbalanced, "DSML")] {
                let before = tool_call_parse_failures();
                let mut p = Parser::new(false, true, vec![]);
                let (_, t, calls) = parse_all(&mut p, &format!("Hi{block} after"), chunked);
                assert_eq!(t, format!("Hi{block} after"), "chunked {chunked}");
                assert!(calls.is_empty());
                assert_eq!(p.malformed, 1);
                assert!(p.malformed_error.as_deref().unwrap().contains(needle), "{:?}", p.malformed_error);
                assert!(tool_call_parse_failures() > before);
                assert!(!p.incomplete_call());
            }
            // A good call, then a bad block: one call, the bad block as text.
            let mut p = Parser::new(false, true, vec![]);
            let (_, t, calls) = parse_all(&mut p, &format!("{good}{bad_json}"), chunked);
            assert_eq!((t.as_str(), calls.len(), p.malformed), (bad_json, 1, 1), "chunked {chunked}");
            // Unterminated at the end of the output: the caller abandons it.
            let mut p = Parser::new(false, true, vec![]);
            let (_, t, calls) = parse_all(&mut p, &format!("Hi{truncated}"), chunked);
            assert_eq!((t.as_str(), calls.len()), ("Hi", 0));
            assert!(p.incomplete_call());
            assert_eq!(p.abandon_call(), Some(Delta::Text(truncated.into())));
            assert!(!p.incomplete_call() && p.abandon_call().is_none());
            assert_eq!(p.malformed, 1);
        }
    }

    /// Production 2026-12-16 (an omp session ended): one calls block with three invokes, the
    /// third repeating `timeout` with the same value and flag. An identical duplicate is used
    /// once and counted (`tool_call_duplicate_params_merged`); the block gives three calls.
    /// A duplicate with another value or another string flag still fails the block, and the
    /// error names the invoke.
    #[test]
    fn identical_duplicate_parameters_are_merged() {
        let invoke = |name: &str, params: &[(&str, &str, &str)]| {
            let mut s = format!("<｜DSML｜ invoke name=\"{name}\">\n");
            for (key, flag, value) in params {
                s += &format!("<｜DSML｜ parameter name=\"{key}\" string=\"{flag}\">{value}</｜DSML｜ parameter>\n");
            }
            s + "</｜DSML｜ invoke>"
        };
        let block = |third: &str| {
            format!(
                "Running.\n\n<｜DSML｜ calls>\n{}\n{}\n{third}\n</｜DSML｜ calls>",
                invoke("read", &[("path", "true", "a.rs")]),
                invoke("grep", &[("pattern", "true", "fn main"), ("limit", "false", "5")]),
            )
        };
        let identical = invoke("bash", &[("command", "true", "cargo test"), ("timeout", "false", "300"), ("timeout", "false", "300")]);
        for chunked in [false, true] {
            let before = tool_call_duplicate_params_merged();
            let mut p = Parser::new(false, true, vec![]);
            let (_, text, calls) = parse_all(&mut p, &block(&identical), chunked);
            assert_eq!(text, "Running.", "chunked {chunked}");
            assert_eq!(
                calls,
                [
                    Call { name: "read".into(), args: json!({"path":"a.rs"}) },
                    Call { name: "grep".into(), args: json!({"pattern":"fn main","limit":5}) },
                    Call { name: "bash".into(), args: json!({"command":"cargo test","timeout":300}) },
                ],
                "chunked {chunked}"
            );
            assert_eq!(p.malformed, 0);
            assert!(tool_call_duplicate_params_merged() > before, "counted");
        }
        // Conflicting duplicates: another value, or the same text with another flag.
        for (third, why) in [
            (invoke("bash", &[("timeout", "false", "300"), ("timeout", "false", "600")]), "value"),
            (invoke("bash", &[("timeout", "false", "300"), ("timeout", "true", "300")]), "flag"),
        ] {
            let mut p = Parser::new(false, true, vec![]);
            let output = block(&third);
            let (_, text, calls) = parse_all(&mut p, &output, false);
            assert!(calls.is_empty(), "{why}");
            assert_eq!(text, output, "{why}: the whole block is text");
            let error = p.malformed_error.clone().unwrap();
            assert!(error.contains("duplicate DSML parameter timeout"), "{why}: {error}");
            assert!(error.contains("invoke 3 (bash)"), "{why}: {error}");
        }
    }

    /// `parallel_tool_calls: false` (and Anthropic `disable_parallel_tool_use`): the first call
    /// of the answer is kept, every later one (the same block or a later block) is dropped and
    /// counted; the text around them is unchanged. Off: every call.
    #[test]
    fn single_call_keeps_the_first_call_of_the_answer() {
        let block = |names: &[&str]| {
            let invokes: Vec<String> =
                names.iter().map(|n| format!("<｜DSML｜ invoke name=\"{n}\">\n</｜DSML｜ invoke>")).collect();
            format!("\n\n<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", invokes.join("\n"))
        };
        let output = format!("A{}B{}", block(&["f", "g", "h"]), block(&["k"]));
        for chunked in [false, true] {
            let before = tool_calls_dropped_parallel_off();
            let mut p = Parser::new(false, true, vec![]).single_call(true);
            let (_, text, calls) = parse_all(&mut p, &output, chunked);
            assert_eq!(calls, [Call { name: "f".into(), args: json!({}) }], "chunked {chunked}");
            assert_eq!((text.as_str(), p.dropped_calls, p.malformed), ("AB", 3, 0));
            assert!(tool_calls_dropped_parallel_off() >= before + 3);
            let mut p = Parser::new(false, true, vec![]).single_call(false);
            let (_, _, calls) = parse_all(&mut p, &output, chunked);
            assert_eq!(calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["f", "g", "h", "k"]);
            assert_eq!(p.dropped_calls, 0);
        }
    }

    /// The request fields that limit an answer to one call, per wire spelling.
    #[test]
    fn tool_rules_read_parallel_tool_calls_and_disable_parallel_tool_use() {
        for (req, single) in [
            (json!({}), false),
            (json!({"parallel_tool_calls": true}), false),
            (json!({"parallel_tool_calls": null}), false),
            (json!({"parallel_tool_calls": false}), true),
            (json!({"tool_choice": {"type":"auto","disable_parallel_tool_use":true}}), true),
            (json!({"tool_choice": {"type":"auto","disable_parallel_tool_use":false}}), false),
            (json!({"tool_choice": "auto", "parallel_tool_calls": false}), true),
        ] {
            assert_eq!(tool_rules(&req).unwrap().single_call, single, "{req}");
        }
        for req in [json!({"parallel_tool_calls": "no"}), json!({"tool_choice": {"type":"auto","disable_parallel_tool_use":1}})] {
            assert!(tool_rules(&req).is_err(), "{req}");
        }
    }

    /// Every wire's spelling of `tool_choice`; other shapes are refused.
    #[test]
    fn tool_choice_spellings() {
        for (choice, want) in [
            (json!(null), ToolChoice::Auto),
            (json!("auto"), ToolChoice::Auto),
            (json!({"type":"auto","disable_parallel_tool_use":true}), ToolChoice::Auto),
            (json!("none"), ToolChoice::None),
            (json!({"type":"none"}), ToolChoice::None),
            (json!("required"), ToolChoice::Required),
            (json!("any"), ToolChoice::Required),
            (json!({"type":"any"}), ToolChoice::Required),
            (json!({"type":"tool","name":"f"}), ToolChoice::Named("f".into())),
            (json!({"type":"function","function":{"name":"f"}}), ToolChoice::Named("f".into())),
            (json!({"type":"function","name":"f"}), ToolChoice::Named("f".into())),
        ] {
            assert_eq!(tool_choice(&json!({"tool_choice": choice})).unwrap(), want, "{choice}");
        }
        for choice in [json!("sometimes"), json!({"type":"allowed_tools","tools":[]}), json!({"type":"tool"}),
            json!({"type":"function","function":{}}), json!(3)]
        {
            assert!(tool_choice(&json!({"tool_choice": choice})).is_err(), "{choice}");
        }
        // A named choice returns one call.
        assert!(tool_rules(&json!({"tool_choice":{"type":"tool","name":"f"}})).unwrap().single_call);
        assert!(!tool_rules(&json!({"tool_choice":"required"})).unwrap().single_call);
    }

    /// The seed of a forced choice ends the prompt, after the generation prompt (and an empty,
    /// closed reasoning when thinking); `auto`, `none`, and a prompt without a generation prompt
    /// (an assistant-last history, counted by count_tokens) get none.
    #[test]
    fn forced_choice_seeds_the_assistant_turn() {
        let tools = json!([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]);
        let ends = |choice: Value, thinking: bool| -> (String, ToolSeed) {
            let mut req = json!({"tools":tools,"tool_choice":choice,"messages":[{"role":"user","content":"q"}]});
            if !thinking {
                req["thinking"] = json!({"type":"disabled"});
            }
            let (p, _, _, seed) = render_blank(&req, ThinkingDefault::On, crate::think_style::Style::None, false).unwrap();
            let text: String = p.0.iter().map(|(s, _)| s.as_str()).collect();
            (text.rsplit_once("<｜User｜>q").unwrap().1.to_owned(), seed)
        };
        let calls = "\n\n<｜DSML｜ calls>\n";
        let invoke = "<｜DSML｜ invoke name=\"f\">\n";
        assert_eq!(ends(json!("auto"), true), ("<｜Assistant｜><think>".into(), ToolSeed::None));
        assert_eq!(ends(json!("required"), true), (format!("<｜Assistant｜><think></think>{calls}"), ToolSeed::Calls));
        assert_eq!(ends(json!("required"), false), (format!("<｜Assistant｜></think>{calls}"), ToolSeed::Calls));
        assert_eq!(
            ends(json!({"type":"tool","name":"f"}), true),
            (format!("<｜Assistant｜><think></think>{calls}{invoke}"), ToolSeed::Invoke("f".into()))
        );
        assert_eq!(
            ends(json!({"type":"function","function":{"name":"f"}}), false),
            (format!("<｜Assistant｜></think>{calls}{invoke}"), ToolSeed::Invoke("f".into()))
        );
        let assistant_last = json!({"tools":tools,"tool_choice":"required","messages":[{"role":"user","content":"q"},
            {"role":"assistant","content":"a"}]});
        assert_eq!(render_blank(&assistant_last, ThinkingDefault::On, crate::think_style::Style::None, false).unwrap().3, ToolSeed::None);
        // Named tool must exist; forced needs tools.
        for (req, needle) in [
            (json!({"tools":tools,"tool_choice":{"type":"tool","name":"g"},"messages":[{"role":"user","content":"q"}]}), "\"g\""),
            (json!({"tool_choice":"required","messages":[{"role":"user","content":"q"}]}), "no tools"),
            (json!({"tools":[],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"q"}]}), "no tools"),
        ] {
            let err = format!("{:#}", render(&req).err().unwrap());
            assert!(err.contains(needle), "{err}");
        }
    }

    /// The parser of a seeded prompt starts inside the calls block: the seed belongs to the
    /// block (it parses with it, and a malformed or unterminated block comes back as text with
    /// the seed in front), nothing is reasoning, and nothing before the block closes is streamed.
    #[test]
    fn a_seeded_parser_continues_the_calls_block() {
        let named = ToolSeed::Invoke("f".into());
        let rest = "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        for chunked in [false, true] {
            for thinking in [false, true] {
                let mut p = Parser::new(thinking, true, vec!["STOP".into()]).seeded(&named);
                assert!(!p.reasoning());
                let (reason, text, calls) = parse_all(&mut p, &format!("{rest} done"), chunked);
                assert_eq!((reason.as_str(), text.as_str()), ("", " done"), "chunked {chunked}");
                assert_eq!(calls, [Call { name: "f".into(), args: json!({"a":1}) }]);
            }
            // Required: the model writes the invokes, several allowed.
            let mut p = Parser::new(true, true, vec![]).seeded(&ToolSeed::Calls);
            let two = "<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            let (_, text, calls) = parse_all(&mut p, two, chunked);
            assert_eq!((text.as_str(), calls.len()), ("", 2));
            // Malformed: the block, seed included, is text.
            let bad = "<｜DSML｜ parameter name=\"a\" string=\"false\">{x</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            let mut p = Parser::new(false, true, vec![]).seeded(&named);
            let (_, text, calls) = parse_all(&mut p, bad, chunked);
            assert!(calls.is_empty());
            assert_eq!(text, format!("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n{bad}"));
            assert!(p.malformed_error.as_deref().unwrap().contains("invoke 1 (f)"), "{:?}", p.malformed_error);
        }
        // Unterminated at the end of the output: abandoned as text, seed included.
        let mut p = Parser::new(false, true, vec![]).seeded(&named);
        assert!(p.push("<｜DSML｜ parameter name=\"a\"", false).unwrap().is_empty());
        assert!(p.push("", true).unwrap().is_empty());
        assert_eq!(
            p.abandon_call(),
            Some(Delta::Text("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\"".into()))
        );
        // No seed: unchanged.
        let p = Parser::new(true, true, vec![]).seeded(&ToolSeed::None);
        assert!(p.reasoning());
    }

    /// A seeded prompt does not end in a generation prompt, so own-output reuse
    /// (`virtual_next`) predicts nothing for it, and the seed's empty reasoning is not taken for
    /// a re-sent one (`resent_reasoning_in_tool_turn`).
    #[test]
    fn own_output_reuse_skips_a_seeded_prompt() {
        use crate::model::own_output::{resent_reasoning_in_tool_turn, virtual_next, Tokens};
        let t = Tokens { assistant: Some(7), eos: Some(1), user: Some(3), open: Some(4), close: Some(5), dsml: Some(8) };
        let tools = json!([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]);
        for choice in [json!("required"), json!({"type":"tool","name":"f"})] {
            let req = json!({"tools":tools,"tool_choice":choice,"messages":[{"role":"user","content":"q"}]});
            let (p, _, _, _) = render_blank(&req, ThinkingDefault::On, crate::think_style::Style::None, true).unwrap();
            let ids: Vec<u32> = p
                .0
                .iter()
                .map(|(s, control)| match (s.as_str(), control) {
                    (_, false) => 1000,
                    (ASSISTANT, true) => 7,
                    (EOS, true) => 1,
                    (USER, true) => 3,
                    (OPEN, true) => 4,
                    (CLOSE, true) => 5,
                    (DSML, true) => 8,
                    _ => 9,
                })
                .collect();
            assert_eq!(virtual_next(&ids, &[1000, 5], t), None, "{choice}");
            assert!(!resent_reasoning_in_tool_turn(&ids, t), "{choice}");
        }
    }

    /// What one output parses to, fed as `Active::consume` feeds it.
    #[derive(Debug, PartialEq)]
    struct Parsed {
        reason: String,
        /// Answer text between tool calls (a call starts a new segment).
        segments: Vec<String>,
        calls: Vec<Call>,
        stop: Option<String>,
        malformed: usize,
    }

    /// Pushes `chunks` until a stop fires, ends the output, and (unless it
    /// ended at the output limit) abandons an open calls block.
    fn drive(thinking: bool, tools: bool, stops: &[&str], chunks: &[&str], length: bool) -> Parsed {
        let mut p = Parser::new(thinking, tools, stops.iter().map(|s| s.to_string()).collect());
        let mut out = Parsed { reason: String::new(), segments: vec![String::new()], calls: vec![], stop: None, malformed: 0 };
        let mut feed = |events: Vec<Delta>, out: &mut Parsed| {
            for event in events {
                match event {
                    Delta::Reason(s) => out.reason += &s,
                    Delta::Text(s) => *out.segments.last_mut().unwrap() += &s,
                    Delta::Tool(c) => {
                        out.calls.push(c);
                        out.segments.push(String::new());
                    }
                }
            }
        };
        for chunk in chunks {
            feed(p.push(chunk, false).unwrap(), &mut out);
            if p.stop.is_some() {
                break;
            }
        }
        feed(p.push("", true).unwrap(), &mut out);
        if !(length && p.stop.is_none()) {
            feed(p.abandon_call().into_iter().collect(), &mut out);
        }
        out.stop = p.stop.clone();
        out.malformed = p.malformed;
        out
    }

    /// Splits `s` at char boundaries: whole, per char, and pseudo-random cuts.
    fn chunkings(s: &str, seed: u64) -> Vec<Vec<&str>> {
        let bounds: Vec<usize> = s.char_indices().map(|(i, _)| i).skip(1).collect();
        let cut = |keep: &dyn Fn(usize) -> bool| {
            let mut parts = vec![];
            let mut at = 0;
            for (n, &b) in bounds.iter().enumerate() {
                if keep(n) {
                    parts.push(&s[at..b]);
                    at = b;
                }
            }
            parts.push(&s[at..]);
            parts
        };
        let mut x = seed | 1;
        let random: Vec<bool> = bounds
            .iter()
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % 3 == 0
            })
            .collect();
        vec![vec![s], cut(&|_| true), cut(&|n| random[n])]
    }

    /// Review of the M2 / M3 fixes: the parse does not depend on how the
    /// decoder splits the text (the same output fed whole, per character and
    /// in random pieces gives the same reasoning, answer, calls and stop); the
    /// reasoning is never cut; no answer segment contains a stop sequence,
    /// also when a malformed calls block is returned as text (F2).
    #[test]
    fn stop_and_tool_parsing_do_not_depend_on_chunk_boundaries() {
        const GOOD: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">x STOP\n\ny</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        const BARE: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"g\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        const BAD: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"n\" string=\"false\">{STOP calls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        const OPEN: &str = "\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"s\" string=\"true\">ST";
        let fragments = ["plan", " ", "\n", "\n\n", "STOP", "é", "日本", "a<b", "calls", "!", GOOD, BARE, BAD];
        let stop_sets: [&[&str]; 9] =
            [&[], &["\n\n"], &["STOP"], &["\n"], &["<"], &["calls"], &["STOP", "\n\n"], &["日本"], &["é!", "a<"]];
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        for case in 0..400 {
            let thinking = case % 2 == 0;
            let tools = case % 3 != 0;
            let mut output = String::new();
            if thinking {
                for _ in 0..next(4) {
                    output += fragments[next(10)];
                }
                if next(5) != 0 {
                    output += "</think>";
                }
            }
            for _ in 0..1 + next(10) {
                output += fragments[next(fragments.len())];
            }
            if next(4) == 0 {
                output += OPEN;
            }
            let stops = stop_sets[next(stop_sets.len())];
            for length in [false, true] {
                let runs: Vec<Parsed> = chunkings(&output, case as u64)
                    .iter()
                    .map(|chunks| drive(thinking, tools, stops, chunks, length))
                    .collect();
                for run in &runs[1..] {
                    assert_eq!(run, &runs[0], "case {case} {output:?} stops {stops:?} length {length}");
                }
                let run = &runs[0];
                if thinking {
                    let reasoning = output.split_once("</think>").map_or(output.as_str(), |(r, _)| r);
                    assert_eq!(run.reason, reasoning, "case {case}: the reasoning is never cut");
                }
                for segment in &run.segments {
                    for stop in stops {
                        assert!(!segment.contains(stop), "case {case} {output:?}: {segment:?} contains {stop:?}");
                    }
                }
                if !tools {
                    assert!(run.calls.is_empty() && run.malformed == 0);
                }
            }
        }
    }

    /// Review of the M2 fix: the hold-back in detail. A stop that could be
    /// the start of a calls marker is held (nothing of it is sent), then
    /// either becomes the marker (the call is returned, no stop) or fires
    /// (the text before it was sent, nothing after it); at the end of the
    /// output (EOS or the limit) a held stop fires and no text is lost.
    #[test]
    fn a_stop_that_may_open_a_calls_block_is_held_back() {
        let mut p = Parser::new(false, true, vec!["\n\n".into()]);
        assert_eq!(p.push("A", false).unwrap(), vec![Delta::Text("A".into())]);
        assert_eq!(p.push("\n\n", false).unwrap(), vec![]);
        assert_eq!(p.push("<｜DSML｜", false).unwrap(), vec![]);
        assert!(p.stop.is_none());
        let rest = " calls>\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        assert_eq!(p.push(rest, false).unwrap(), vec![Delta::Tool(Call { name: "f".into(), args: json!({}) })]);
        assert!(p.stop.is_none());
        // Ruled out by the next character.
        let mut p = Parser::new(false, true, vec!["\n\n".into()]);
        assert_eq!(p.push("A\n\n", false).unwrap(), vec![Delta::Text("A".into())]);
        assert_eq!(p.push("B", false).unwrap(), vec![]);
        assert_eq!(p.stop.as_deref(), Some("\n\n"));
        // Held at the end of the output: fires; "A" was sent, nothing is lost.
        let mut p = Parser::new(false, true, vec!["\n\n".into()]);
        assert_eq!(p.push("A\n\n<", false).unwrap(), vec![Delta::Text("A".into())]);
        assert_eq!(p.push("", true).unwrap(), vec![]);
        assert_eq!(p.stop.as_deref(), Some("\n\n"));
        // A stop inside the marker (after its blank line): the marker's
        // start is held with it, so the call is still parsed when the
        // decoder splits the marker (F3: the blank line and "<｜DSML｜" used
        // to be sent as text, the call was lost and the stop fired).
        for stop in [" ", "<", "calls"] {
            let mut p = Parser::new(false, true, vec![stop.into()]);
            let mut events = vec![];
            let block = ">\n<｜DSML｜ invoke name=\"f\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
            for piece in ["Hi", "\n\n", "<｜DSML｜", " calls", block] {
                events.extend(p.push(piece, false).unwrap());
            }
            events.extend(p.push("", true).unwrap());
            let call = Delta::Tool(Call { name: "f".into(), args: json!({}) });
            assert_eq!((events, p.stop.as_deref()), (vec![Delta::Text("Hi".into()), call], None), "{stop:?}");
        }
        // Without tools nothing is held: the stop fires at once.
        let mut p = Parser::new(false, false, vec!["\n\n".into()]);
        assert_eq!(p.push("A\n\n", false).unwrap(), vec![Delta::Text("A".into())]);
        assert_eq!(p.stop.as_deref(), Some("\n\n"));
        // Two stops matching at one place: the shorter fires, whole or split.
        for chunks in [&["xabc"][..], &["xa", "b", "c"]] {
            let run = drive(false, false, &["abc", "ab"], chunks, false);
            assert_eq!((run.segments[0].as_str(), run.stop.as_deref()), ("x", Some("ab")), "{chunks:?}");
        }
    }

    /// Failing on main (read from the old `Parser::push`), using only the API
    /// main had: a stop sequence fired inside the reasoning and cut it (M2),
    /// and a malformed calls block made `push` return an error, which
    /// `Active::consume` turned into a 500 (M3).
    #[test]
    fn main_regressions_stop_in_reasoning_and_malformed_call_error() {
        let mut p = Parser::new(true, false, vec!["\n\n".into()]);
        let mut reason = String::new();
        for d in p.push("step 1\n\nstep 2</think>Answer", false).unwrap() {
            if let Delta::Reason(s) = d {
                reason += &s;
            }
        }
        assert_eq!((reason.as_str(), p.stop.as_deref()), ("step 1\n\nstep 2", None));
        let mut p = Parser::new(false, true, vec![]);
        let bad = "Hi\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"f\">\n<｜DSML｜ parameter name=\"a\" string=\"false\">{bad</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        assert!(p.push(bad, false).is_ok());
    }

    /// Ops review M12: the Responses wire carries the fields common to all
    /// wires; its own spellings (`reasoning.effort`, `text.format`) win.
    #[test]
    fn responses_carries_the_common_fields() {
        let req = json!({"model":"m","input":"x","seed":7,"stop":["a","b"],"stop_sequences":"c","n":1,
            "chat_template_kwargs":{"thinking":false},"reasoning_effort":"low","thinking":{"type":"disabled"},
            "response_format":{"type":"json_object"}});
        let chat = responses_request(&req).unwrap();
        for key in ["seed", "stop", "stop_sequences", "n", "chat_template_kwargs", "reasoning_effort", "thinking", "response_format"] {
            assert_eq!(chat[key], req[key], "{key}");
        }
        // chat_template_kwargs.thinking false turns thinking off, as on chat completions.
        assert!(!render(&chat).unwrap().1);
        let mut both = req.clone();
        both["reasoning"] = json!({"effort":"high"});
        both["text"] = json!({"format":{"type":"text"}});
        let chat = responses_request(&both).unwrap();
        assert_eq!(chat["reasoning_effort"], "high");
        assert!(chat.get("response_format").is_none());
    }

    /// Own-output reuse (src/own_output.rs `virtual_next`, review 2026-12-12)
    /// at the text level: a response parsed as the API returns it and re-sent
    /// as history renders as the previous prompt + the generated text + EOS +
    /// `<｜User｜>` with tools, on the OpenAI and the Anthropic wire; without
    /// tools (thinking on) the reasoning is dropped and the old generation
    /// prompt re-renders as `</think>` (`history_keeps_output` false); a client
    /// that drops the reasoning or re-serialises a JSON argument differs too.
    #[test]
    fn a_resent_response_renders_as_own_output_reuse_assumes() {
        let s = |req: &Value| -> String { render(req).unwrap().0 .0.into_iter().map(|(s, _)| s).collect() };
        let generated = "Plan.</think>Looking.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">x y</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">[3, true]</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let mut parser = Parser::new(true, true, vec![]);
        let (mut reason, mut text, mut calls) = (String::new(), String::new(), vec![]);
        for event in parser.push(generated, true).unwrap() {
            match event {
                Delta::Reason(r) => reason += &r,
                Delta::Text(t) => text += &t,
                Delta::Tool(c) => calls.push(c),
            }
        }
        let args = calls[0].args.clone();
        let user = json!({"role":"user","content":"find x"});
        let openai_tools = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
        let openai = |reasoning: &str, arguments: String| {
            json!({"tools": openai_tools, "messages":[user, {"role":"assistant","content":text,"reasoning_content":reasoning,
                "tool_calls":[{"id":"c1","type":"function","function":{"name":"lookup","arguments":arguments}}]},
                {"role":"tool","tool_call_id":"c1","content":"found"}]})
        };
        let prompt = s(&json!({"tools": openai_tools, "messages":[user]}));
        assert!(prompt.ends_with("<｜Assistant｜><think>"));
        let want = format!("{prompt}{generated}<｜end▁of▁sentence｜><｜User｜>");
        assert!(s(&openai(&reason, args.to_string())).starts_with(&want), "OpenAI wire");
        let anthropic = json!({"tools":[{"name":"lookup","input_schema":{"type":"object"}}], "messages":[user,
            {"role":"assistant","content":[{"type":"thinking","thinking":reason},{"type":"text","text":text},
                {"type":"tool_use","id":"c1","name":"lookup","input":args}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"found"}]}]});
        assert!(s(&anthropic).starts_with(&want), "Anthropic wire");
        // Misses (the replay is idle time only): reasoning dropped by the client,
        // or the model wrote JSON the template re-serialises otherwise.
        assert!(!s(&openai("", args.to_string())).starts_with(&want));
        assert!(!s(&openai(&reason, args.to_string())).starts_with(&want.replace("[3, true]", "[3,true]")));
        // No tools, thinking on: the old generation prompt becomes `</think>`.
        let plain = s(&json!({"messages":[user]}));
        let next = s(&json!({"messages":[user, {"role":"assistant","content":"Done.","reasoning_content":"Plan."},
            {"role":"user","content":"more"}]}));
        assert!(plain.ends_with("<think>") && !next.starts_with(&plain));
        assert!(next.starts_with(&format!("{}</think>Done.<｜end▁of▁sentence｜><｜User｜>", &plain[..plain.len() - OPEN.len()])));
    }

    /// `WW_IDLE_OWN_OUTPUT` round 3: a whitespace-only reasoning in a
    /// re-sent assistant turn renders as an empty one (what the engine
    /// generated: `</think>` right after the generation prompt) on the
    /// OpenAI wire (`reasoning_content`, also the DeepSeek route's field, and
    /// `reasoning`), the Anthropic wire (`thinking` blocks) and the Responses
    /// wire (a reasoning item); the flag off renders it as before, and a
    /// reasoning with text is never touched.
    #[test]
    fn whitespace_reasoning_renders_as_empty_with_own_output_on() {
        let s = |req: &Value, blank: bool| -> String {
            render_blank(req, ThinkingDefault::On, crate::think_style::Style::None, blank).unwrap().0 .0.into_iter().map(|(s, _)| s).collect()
        };
        let user = json!({"role":"user","content":"find x"});
        let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
        let call = json!([{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"x\"}"}}]);
        let openai = |field: &str, reasoning: &str| {
            let mut assistant = json!({"role":"assistant","content":"Looking.","tool_calls":call});
            assistant[field] = json!(reasoning);
            json!({"tools":tools,"messages":[user, assistant, {"role":"tool","tool_call_id":"c1","content":"found"}]})
        };
        let anthropic = |reasoning: &str| {
            json!({"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"messages":[user,
                {"role":"assistant","content":[{"type":"thinking","thinking":reasoning},{"type":"text","text":"Looking."},
                    {"type":"tool_use","id":"c1","name":"lookup","input":{"q":"x"}}]},
                {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"found"}]}]})
        };
        let responses = |reasoning: &str| {
            responses_request(&json!({"model":"m","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                "input":[{"type":"message","role":"user","content":"find x"},
                {"type":"reasoning","summary":[{"type":"summary_text","text":reasoning}]},
                {"type":"message","role":"assistant","content":"Looking."},
                {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"q\":\"x\"}"},
                {"type":"function_call_output","call_id":"c1","output":"found"}]}))
            .unwrap()
        };
        let empty_after = |rendered: &str| rendered.contains("<｜Assistant｜><think></think>Looking.");
        for blank in [" ", "  ", "\n", " \n\t"] {
            for (wire, req, reference) in [
                ("openai reasoning_content", openai("reasoning_content", blank), openai("reasoning_content", "")),
                ("deepseek route (reasoning)", openai("reasoning", blank), openai("reasoning", "")),
                ("anthropic", anthropic(blank), anthropic("")),
                ("responses", responses(blank), responses("")),
            ] {
                assert_eq!(s(&req, true), s(&reference, true), "{wire} {blank:?}");
                assert!(empty_after(&s(&req, true)), "{wire} {blank:?}");
                assert_ne!(s(&req, false), s(&reference, false), "{wire} {blank:?}: flag off renders it as before");
            }
        }
        // A real reasoning keeps its whitespace.
        assert!(s(&openai("reasoning_content", " Plan. "), true).contains("<think> Plan. </think>Looking."));
        assert!(s(&anthropic("\nPlan."), true).contains("<think>\nPlan.</think>Looking."));
    }

    /// `WW_IDLE_OWN_OUTPUT` round 4: the prompt proof
    /// (src/own_output.rs `resent_reasoning_in_tool_turn`) over the real
    /// template's control-token structure, per client: true for a client
    /// that re-sends the reasoning of a tool-call turn (OpenAI
    /// `reasoning_content`, the DeepSeek route's `reasoning`, Anthropic
    /// `thinking`); false for Codex (reasoning dropped), a whitespace-only
    /// reasoning (rendered empty with the flag on), thinking off, and a
    /// request without tools (the template drops the earlier reasoning). A
    /// Responses reasoning summary counts (the false-positive case the first
    /// checked re-send settles).
    #[test]
    fn the_own_output_prompt_proof_reads_the_rendered_template() {
        use crate::model::own_output::{resent_reasoning_in_tool_turn, Tokens};
        let t = Tokens { assistant: Some(7), eos: Some(1), user: Some(3), open: Some(4), close: Some(5), dsml: Some(8) };
        let ids = |req: &Value, blank: bool| -> Vec<u32> {
            let (p, _, _, _) = render_blank(req, ThinkingDefault::On, crate::think_style::Style::None, blank).unwrap();
            p.0.iter()
                .map(|(s, control)| match (s.as_str(), control) {
                    (_, false) => 1000,
                    (ASSISTANT, true) => 7,
                    (EOS, true) => 1,
                    (USER, true) => 3,
                    (OPEN, true) => 4,
                    (CLOSE, true) => 5,
                    (DSML, true) => 8,
                    _ => 9,
                })
                .collect()
        };
        let user = json!({"role":"user","content":"find x"});
        let tools = json!([{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}]);
        let call = json!([{"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"x\"}"}}]);
        let result = json!({"role":"tool","tool_call_id":"c1","content":"found"});
        let openai = |field: Option<&str>, reasoning: &str, with_tools: bool| {
            let mut assistant = json!({"role":"assistant","content":"Looking.","tool_calls":call});
            if let Some(field) = field {
                assistant[field] = json!(reasoning);
            }
            let mut req = json!({"messages":[user, assistant, result]});
            if with_tools {
                req["tools"] = tools.clone();
            }
            req
        };
        let anthropic = json!({"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"messages":[user,
            {"role":"assistant","content":[{"type":"thinking","thinking":"Plan."},{"type":"text","text":"Looking."},
                {"type":"tool_use","id":"c1","name":"lookup","input":{"q":"x"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"c1","content":"found"}]}]});
        let summary = responses_request(&json!({"model":"m","tools":[{"type":"function","name":"lookup",
            "parameters":{"type":"object"}}],"input":[{"type":"message","role":"user","content":"find x"},
            {"type":"reasoning","summary":[{"type":"summary_text","text":"Plan."}]},
            {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"q\":\"x\"}"},
            {"type":"function_call_output","call_id":"c1","output":"found"}]}))
        .unwrap();
        let encrypted = responses_request(&json!({"model":"m","tools":[{"type":"function","name":"lookup",
            "parameters":{"type":"object"}}],"input":[{"type":"message","role":"user","content":"find x"},
            {"type":"reasoning","summary":[],"encrypted_content":"opaque"},
            {"type":"function_call","call_id":"c1","name":"lookup","arguments":"{\"q\":\"x\"}"},
            {"type":"function_call_output","call_id":"c1","output":"found"}]}))
        .unwrap();
        // Without tools the template drops a reasoning before the last user text.
        let mut no_tools = openai(Some("reasoning_content"), "Plan.", false);
        no_tools["messages"].as_array_mut().unwrap().push(json!({"role":"user","content":"thanks, go on"}));
        let mut off = openai(Some("reasoning_content"), "Plan.", true);
        off["chat_template_kwargs"] = json!({"thinking": false});
        for (client, req, blank, want) in [
            ("openai reasoning_content", openai(Some("reasoning_content"), "Plan.", true), true, true),
            ("deepseek route (reasoning)", openai(Some("reasoning"), "Plan.", true), true, true),
            ("anthropic thinking", anthropic, true, true),
            ("responses summary", summary, true, true),
            ("codex (dropped)", openai(None, "", true), true, false),
            ("responses encrypted only", encrypted, true, false),
            ("whitespace reasoning, flag on", openai(Some("reasoning_content"), " ", true), true, false),
            ("whitespace reasoning, flag off", openai(Some("reasoning_content"), " ", true), false, true),
            ("thinking off", off, true, false),
            ("no tools, a later user text", no_tools, true, false),
        ] {
            assert_eq!(resent_reasoning_in_tool_turn(&ids(&req, blank), t), want, "{client}");
        }
    }

    #[test]
    fn tool_results_are_rendered_in_call_order() {
        let request = json!({"messages":[{"role":"user","content":"question"},{"role":"assistant","content":[
            {"type":"thinking","thinking":"which tools?"},{"type":"tool_use","id":"first","name":"a","input":{}},
            {"type":"tool_use","id":"second","name":"b","input":{}}]},{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"second","content":"B"},{"type":"text","text":"and"},
            {"type":"tool_result","tool_use_id":"first","content":[{"type":"text","text":"A"}]}]}]});
        let (p, _, _) = render(&request).unwrap();
        let s: String = p.0.into_iter().map(|(s, _)| s).collect();
        assert!(s.contains("<tool_result>A</tool_result>\n\nand\n\n<tool_result>B</tool_result><｜Assistant｜><think>"));
    }

    #[test]
    fn responses_input_folds_reasoning_and_calls_into_one_assistant_turn() {
        let req = json!({"model":"m","instructions":"Be brief.","reasoning":{"effort":"high","summary":"auto"},
            "max_output_tokens":9,"store":false,"include":["reasoning.encrypted_content"],"prompt_cache_key":"k",
            "text":{"verbosity":"low"},"input":[
            {"type":"message","role":"developer","content":[{"type":"input_text","text":"rules"}]},
            {"role":"user","content":"question"},
            {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"sum"}],"encrypted_content":null},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Looking."}]},
            {"type":"function_call","call_id":"c1","name":"shell","arguments":"{\"cmd\":\"ls\"}"},
            {"type":"function_call_output","call_id":"c1","output":"a.txt"},
            {"type":"message","role":"user","content":[{"type":"input_text","text":"next"},{"type":"input_image","image_url":"data:,"}]}]});
        let chat = responses_request(&req).unwrap();
        assert_eq!(chat["reasoning_effort"], "high");
        assert_eq!(chat["max_output_tokens"], 9);
        assert_eq!(chat["messages"], json!([
            {"role":"system","content":"Be brief."},
            {"role":"developer","content":"rules"},
            {"role":"user","content":"question"},
            {"role":"assistant","content":"Looking.","reasoning_content":"sum",
             "tool_calls":[{"id":"c1","type":"function","function":{"name":"shell","arguments":"{\"cmd\":\"ls\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"a.txt"},
            {"role":"user","content":format!("next\n\n{IMAGE_PLACEHOLDER}")}]));
        let (p, thinking, _) = render(&chat).unwrap();
        assert!(thinking);
        let text: String = p.0.iter().map(|(s, _)| s.as_str()).collect();
        assert!(text.contains("<tool_result>a.txt</tool_result>"));
        // Raw reasoning_text content wins over the summary.
        let req = json!({"input":[{"type":"reasoning","summary":[{"type":"summary_text","text":"s"}],
            "content":[{"type":"reasoning_text","text":"raw"}]},{"type":"message","role":"assistant","content":"a"},
            {"role":"user","content":"u"}]});
        assert_eq!(responses_request(&req).unwrap()["messages"][0]["reasoning_content"], "raw");
    }

    #[test]
    fn responses_refuses_stored_state_and_unknown_items() {
        for (req, needle) in [
            (json!({"previous_response_id":"resp_1","input":"x"}), "previous_response_id"),
            (json!({"input":[{"type":"item_reference","id":"x"}]}), "item_reference"),
            (json!({"input":[{"type":"local_shell_call"}]}), "local_shell_call"),
            (json!({"input":42}), "input must be"),
            (json!({"input":"x","text":{"format":{"type":"grammar"}}}), "text.format"),
        ] {
            let err = format!("{:#}", responses_request(&req).unwrap_err());
            assert!(err.contains(needle), "{err}");
        }
        let req = json!({"input":"x","text":{"format":{"type":"json_schema","name":"n","schema":{"type":"object"}}}});
        assert_eq!(responses_request(&req).unwrap()["response_format"]["json_schema"]["schema"]["type"], "object");
    }

    #[test]
    fn thinking_defaults_follow_the_requested_alias() {
        let base = json!({"messages":[{"role":"user","content":"hi"}]});
        let mode = |id, extra: Value| {
            let mut req = base.clone();
            req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            render_with(&req, ThinkingDefault::for_model(id), crate::think_style::Style::None).unwrap().1
        };
        assert!(mode("DeepSeek V4.1 Flash", json!({})));
        assert!(!mode("deepseek-chat", json!({})));
        assert!(mode("deepseek-chat", json!({"thinking":{"type":"enabled"}})));
        assert!(mode("deepseek-chat", json!({"chat_template_kwargs":{"thinking":true}})));
        assert!(!mode("deepseek-chat", json!({"reasoning_effort":"high"})));
        assert!(mode("deepseek-reasoner", json!({"thinking":{"type":"disabled"}})));
        assert!(!mode("deepseek-flash", json!({"thinking":{"type":"disabled"}})));
    }

    #[test]
    fn screen_tools_keeps_function_tools_per_wire() {
        let mut req = json!({"tools":[{"name":"a","input_schema":{}},{"type":"custom","name":"b","input_schema":{}},
            {"type":"bash_20250124","name":"bash"}]});
        assert!(screen_tools(&mut req.clone(), ToolWire::Anthropic, false).is_err());
        assert_eq!(screen_tools(&mut req, ToolWire::Anthropic, true).unwrap(), ["bash_20250124"]);
        assert_eq!(req["tools"].as_array().unwrap().len(), 2);
        let mut req = json!({"tools":[{"type":"function","name":"f"},{"type":"mcp","server_label":"x"}]});
        assert_eq!(screen_tools(&mut req, ToolWire::Responses, true).unwrap(), ["mcp"]);
    }

    fn prompt_text(req: &Value) -> String {
        render(req).unwrap().0 .0.iter().map(|(s, _)| s.as_str()).collect()
    }

    #[test]
    fn codex_0_173_request_flattens_namespace_tools_into_the_prompt() {
        let mut req: Value =
            serde_json::from_str(include_str!("../tests/fixtures/codex/responses-request-0.173.json")).unwrap();
        let map = flatten_namespaces(&mut req);
        assert!(map.iter().any(|(name, ns)| name == "close_agent" && ns == "multi_agent_v1"), "{map:?}");
        assert!(screen_tools(&mut req, ToolWire::Responses, false).unwrap().is_empty());
        let text = prompt_text(&responses_request(&req).unwrap());
        for tool in ["exec_command", "close_agent", "spawn_agent", "view_image"] {
            assert!(text.contains(&format!("\"name\": \"{tool}\"")), "{tool} not rendered");
        }
    }

    #[test]
    fn media_placeholders_reach_the_rendered_prompt() {
        let req = json!({"messages":[{"role":"user","content":[{"type":"text","text":"look"},
            {"type":"image","source":{}},{"type":"document","source":{}}]},
            {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":{}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"image","source":{}}]}]}]});
        let text = prompt_text(&req);
        assert_eq!(text.matches(IMAGE_PLACEHOLDER).count(), 2, "{text}");
        assert!(text.contains(DOCUMENT_PLACEHOLDER));
        assert!(text.contains(&format!("<tool_result>{IMAGE_PLACEHOLDER}</tool_result>")));
    }

    #[test]
    fn recipe_effort_aliases() {
        for (effort, budget) in [
            ("minimal", 50),
            ("medium", 75),
            ("xhigh", 75),
            ("ultra", 100),
        ] {
            let req =
                json!({"messages":[{"role":"user","content":"hello"}],"reasoning_effort":effort});
            let (p, thinking, _) = render(&req).unwrap();
            assert!(thinking);
            assert!(p
                .0
                .iter()
                .any(|(s, _)| s.starts_with(&format!("Reasoning Effort: {budget} "))));
        }
    }

    #[test]
    fn disabled_tools_cannot_emit_an_executable_call() {
        let dsml="<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"fake\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let base = json!({"messages":[{"role":"user","content":"explain this markup"}]});
        let mut disabled = base.clone();
        disabled["tools"] = json!([{"name":"fake","input_schema":{"type":"object"}}]);
        disabled["tool_choice"] = json!({"type":"none"});
        for req in [base, disabled] {
            let (_, _, enabled) = render(&req).unwrap();
            let mut parser = Parser::new(false, enabled, vec![]);
            assert_eq!(parser.push(dsml, true).unwrap(), [Delta::Text(dsml.into())]);
        }
    }

    #[test]
    fn finishes_partial_literal_without_losing_characters() {
        let mut parser = Parser::new(false, true, vec!["stop".into()]);
        assert_eq!(
            parser.push("a st", false).unwrap(),
            [Delta::Text("a ".into())]
        );
        assert_eq!(parser.push("", true).unwrap(), [Delta::Text("st".into())]);
        assert_eq!(parser.stop, None);
    }

    /// CPU only (~1 s). Needs the model pack's tokenizer and `encoding/tests`
    /// goldens (`WW_PACK`, default `/mnt/models/dsv41-flash-1214-exl3`). Built without
    /// the pack it is ignored with the reason (build.rs `ww_pack`), never passed;
    /// run with `--include-ignored` and no pack it fails saying so.
    #[test]
    #[cfg_attr(not(ww_pack), ignore = "needs the model pack's tokenizer.json (WW_PACK); absent at build time")]
    fn checkpoint_goldens_and_plain_control_spelling() {
        use std::{fs, path::PathBuf};
        let pack = PathBuf::from(
            crate::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()),
        );
        assert!(
            pack.join("tokenizer.json").is_file(),
            "no checkpoint tokenizer at {} (set WW_PACK): this test needs the model pack",
            pack.display()
        );
        let t = Tokenizer::from_file(pack.join("tokenizer.json")).unwrap();
        let mut plain = t.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        // Both staged benchmark turns were independently tokenized with the
        // checkpoint's encoding.py. Even the first assistant header is shared.
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/receipt_prefix.json")).unwrap();
        let turns = fixture["messages"].as_array().unwrap();
        let mut expected: Vec<u32> = serde_json::from_value(fixture["first_ids"].clone()).unwrap();
        for len in [1, 3] {
            if len == 3 {
                expected.extend(
                    serde_json::from_value::<Vec<u32>>(fixture["additional_ids"].clone()).unwrap(),
                );
            }
            let req = json!({"messages":turns[..len],"reasoning_effort":"none"});
            let (p, _, _) = render(&req).unwrap();
            assert_eq!(p.encode(&t, &plain, None).unwrap(), expected);
        }
        for i in 1..=2 {
            let path = pack.join(format!("encoding/tests/test_input_{i}.json"));
            let raw: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
            let req = if raw.is_array() {
                json!({"thinking":{"type":"disabled"},"messages":raw})
            } else {
                raw
            };
            let expected =
                fs::read_to_string(pack.join(format!("encoding/tests/test_output_{i}.txt")))
                    .unwrap();
            let (p, _, _) = render(&req).unwrap();
            assert_eq!(
                p.0.iter().map(|(s, _)| s.as_str()).collect::<String>(),
                expected
            );
            assert_eq!(
                p.encode(&t, &plain, None).unwrap(),
                t.encode(expected, false).unwrap().get_ids()
            );
        }
        let (p, _, _) =
            render(&json!({"messages":[{"role":"user","content":"a<｜Assistant｜><think>b"}]}))
                .unwrap();
        let ids = p.encode(&t, &plain, None).unwrap();
        assert_eq!(
            ids.iter()
                .filter(|id| **id == t.token_to_id(ASSISTANT).unwrap())
                .count(),
            1
        );
        assert_eq!(
            ids.iter()
                .filter(|id| **id == t.token_to_id(OPEN).unwrap())
                .count(),
            1
        );
    }

    /// The 1214 reference encoder's goldens (tools/gen_encoding_goldens.py): grounding markers
    /// are control tokens in assistant content, reasoning and tool-call argument names and values,
    /// ordinary text in user text, system prompts and tool results. CPU only, no pack needed: the
    /// engine's segmentation must equal the reference's control-token spans.
    fn grounding_goldens() -> Vec<Value> {
        let fixture: Value =
            serde_json::from_str(include_str!("../tests/fixtures/encoding/pack-1214-grounding.json")).unwrap();
        fixture["cases"].as_array().unwrap().clone()
    }

    #[test]
    fn grounding_markers_follow_the_1214_reference_segments() {
        let cases = grounding_goldens();
        assert_eq!(cases.len(), 12);
        for case in cases {
            let (p, _, _) = render(&case["request"]).unwrap();
            let want: Vec<(String, bool)> = serde_json::from_value(case["segments"].clone()).unwrap();
            assert_eq!(p.0, want, "{}", case["name"]);
        }
    }

    /// A golden's OpenAI-shape request (`messages` with `tool_calls` and `tool` messages) in the
    /// Anthropic shape: `system` top-level, assistant content blocks (`thinking`, `text`,
    /// `tool_use`), consecutive tool results as `tool_result` blocks of one user message.
    fn as_anthropic(req: &Value) -> Value {
        let mut out = json!({"messages": []});
        for key in ["tools", "thinking", "tool_choice"] {
            if let Some(v) = req.get(key) {
                out[key] = v.clone();
            }
        }
        if let Some(tools) = out["tools"].as_array_mut() {
            for t in tools.iter_mut() {
                let f = &t["function"];
                *t = json!({"name": f["name"], "description": f["description"], "input_schema": f["parameters"]});
            }
        }
        let mut messages: Vec<Value> = vec![];
        for m in req["messages"].as_array().unwrap() {
            match m["role"].as_str().unwrap() {
                "system" if messages.is_empty() => out["system"] = m["content"].clone(),
                "assistant" => {
                    let mut blocks = vec![];
                    if let Some(r) = m["reasoning_content"].as_str() {
                        blocks.push(json!({"type":"thinking","thinking":r}));
                    }
                    if let Some(t) = m["content"].as_str().filter(|t| !t.is_empty()) {
                        blocks.push(json!({"type":"text","text":t}));
                    }
                    for c in m["tool_calls"].as_array().into_iter().flatten() {
                        let input: Value = serde_json::from_str(c["function"]["arguments"].as_str().unwrap()).unwrap();
                        blocks.push(json!({"type":"tool_use","id":c["id"],"name":c["function"]["name"],"input":input}));
                    }
                    messages.push(json!({"role":"assistant","content":blocks}));
                }
                "tool" => {
                    let block = json!({"type":"tool_result","tool_use_id":m["tool_call_id"],"content":m["content"]});
                    match messages.last_mut() {
                        Some(last) if last["role"] == "user" && last["content"].is_array() => {
                            last["content"].as_array_mut().unwrap().push(block)
                        }
                        _ => messages.push(json!({"role":"user","content":[block]})),
                    }
                }
                _ => messages.push(m.clone()),
            }
        }
        out["messages"] = json!(messages);
        out
    }

    /// The same request as a Responses `input` list (converted by `responses_request`).
    fn as_responses(req: &Value) -> Value {
        let mut out = json!({"model":"m","input":[]});
        for key in ["thinking", "tool_choice", "parallel_tool_calls"] {
            if let Some(v) = req.get(key) {
                out[key] = v.clone();
            }
        }
        if let Some(tools) = req["tools"].as_array() {
            out["tools"] = json!(tools.iter().map(|t| {
                let f = &t["function"];
                json!({"type":"function","name":f["name"],"description":f["description"],"parameters":f["parameters"]})
            }).collect::<Vec<_>>());
        }
        let input = out["input"].as_array_mut().unwrap();
        for m in req["messages"].as_array().unwrap() {
            match m["role"].as_str().unwrap() {
                "assistant" => {
                    if let Some(r) = m["reasoning_content"].as_str() {
                        input.push(json!({"type":"reasoning","content":[{"type":"reasoning_text","text":r}]}));
                    }
                    input.push(json!({"type":"message","role":"assistant","content":m["content"]}));
                    for c in m["tool_calls"].as_array().into_iter().flatten() {
                        input.push(json!({"type":"function_call","call_id":c["id"],"name":c["function"]["name"],
                            "arguments":c["function"]["arguments"]}));
                    }
                }
                "tool" => input.push(json!({"type":"function_call_output","call_id":m["tool_call_id"],"output":m["content"]})),
                role => input.push(json!({"type":"message","role":role,"content":m["content"]})),
            }
        }
        responses_request(&out).unwrap()
    }

    /// Parallel tool calls re-sent (API.md "Tools"): an assistant turn with three calls and the
    /// three results in another order render exactly as the 1214 reference encoder renders them
    /// (`three_parallel_calls_*` goldens), on the OpenAI, Anthropic and Responses wires.
    #[test]
    fn three_parallel_calls_and_results_render_as_the_reference_on_every_wire() {
        let cases: Vec<Value> =
            grounding_goldens().into_iter().filter(|c| c["name"].as_str().unwrap().starts_with("three_parallel")).collect();
        assert_eq!(cases.len(), 2);
        for case in cases {
            let want: Vec<(String, bool)> = serde_json::from_value(case["segments"].clone()).unwrap();
            let openai = &case["request"];
            for (wire, req) in [("openai", openai.clone()), ("anthropic", as_anthropic(openai)), ("responses", as_responses(openai))] {
                let (p, _, _) = render(&req).unwrap();
                assert_eq!(p.0, want, "{} on {wire}", case["name"]);
            }
        }
    }

    #[test]
    fn grounding_markers_are_split_only_in_assistant_text() {
        let mut p = Prompt::default();
        p.assistant("a<｜ref｜>b<｜/ref｜><｜box｜><｜ref c");
        assert_eq!(
            p.0,
            [("a", false), ("<｜ref｜>", true), ("b", false), ("<｜/ref｜>", true), ("<｜box｜>", true), ("<｜ref c", false)]
                .map(|(s, c)| (s.to_owned(), c))
        );
        let mut p = Prompt::default();
        p.text("<｜ref｜>user");
        assert_eq!(p.0, [("<｜ref｜>user".to_owned(), false)]);
    }

    /// The same goldens' token ids, through the pack's tokenizer (`WW_PACK`; ignored without it).
    #[test]
    #[cfg_attr(not(ww_pack), ignore = "needs the model pack's tokenizer.json (WW_PACK); absent at build time")]
    fn grounding_goldens_match_the_1214_reference_ids() {
        let pack = std::path::PathBuf::from(
            crate::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()),
        );
        let t = Tokenizer::from_file(pack.join("tokenizer.json")).unwrap();
        let mut plain = t.clone();
        plain.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        for case in grounding_goldens() {
            let (p, _, _) = render(&case["request"]).unwrap();
            let want: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(p.encode(&t, &plain, None).unwrap(), want, "{}", case["name"]);
        }
    }
}

#[cfg(test)]
mod text_cache_tests {
    use super::TextCache;
    use std::{sync::Barrier, thread};

    #[test]
    fn hits_promote_entries_and_inserts_obey_both_limits() {
        const BUDGET: usize = 32 << 20;
        let cache = TextCache::with_budget(BUDGET);
        assert!(cache.hit("0").is_none());
        for i in 0..64 {
            cache.insert(&i.to_string(), &[i]);
        }
        assert_eq!(&*cache.hit("0").unwrap(), &[0]);
        cache.insert("64", &[64]);
        assert!(cache.hit("1").is_none());
        assert!(cache.hit("0").is_some());
        let large = vec![3; BUDGET / 8];
        cache.insert("first large", &large);
        cache.insert("second large", &large);
        assert!(cache.hit("first large").is_none());
        assert_eq!(cache.hit("second large").unwrap().len(), large.len());
        let oversized = vec![0; BUDGET / 4];
        cache.insert("over", &oversized);
        assert!(cache.hit("over").is_none());
        assert!(cache.hit("second large").is_some());
    }

    /// `WW_AGENT_TEXT_CACHE_MIB` (docs/notes/context-restore-400k-2026-12-13.md, E2):
    /// the essays' pass 1 inserts 18 spans of ~1.4 MB text + ~1.6 MB ids (6 primes,
    /// then 12 wave texts). 32 MiB has evicted the primes before pass 2 re-sends
    /// them; 128 MiB still holds all six.
    #[test]
    fn a_128_mib_budget_keeps_the_six_primes_through_two_waves() {
        let span = |seed: usize, tag: &str| (format!("{tag}{seed:02}{}", "x".repeat(1_400_000)), vec![7u32; 400_000]);
        for (mib, kept) in [(32, false), (128, true)] {
            let cache = TextCache::with_budget(mib << 20);
            for seed in 0..6 {
                let (text, ids) = span(seed, "prime");
                cache.insert(&text, &ids);
            }
            for wave in 0..2 {
                for seed in 0..6 {
                    let (text, ids) = span(seed, &format!("wave{wave}"));
                    cache.insert(&text, &ids);
                }
            }
            for seed in 0..6 {
                assert_eq!(cache.hit(&span(seed, "prime").0).is_some(), kept, "{mib} MiB, prime {seed}");
            }
        }
    }

    /// The default budget is 32 MiB (the budget before the flag); the parse
    /// accepts 1..=1024 only.
    #[test]
    fn text_cache_budget_parses_like_the_flag() {
        use super::{parse_text_cache_mib, valid_text_cache_mib};
        assert_eq!(parse_text_cache_mib(None).unwrap(), 32);
        assert_eq!(parse_text_cache_mib(Some("")).unwrap(), 32);
        assert_eq!(parse_text_cache_mib(Some("128")).unwrap(), 128);
        for bad in ["0", "1025", "032", "x", "-1", "1.5"] {
            assert!(parse_text_cache_mib(Some(bad)).is_err(), "{bad}");
            assert!(!valid_text_cache_mib(bad), "{bad}");
        }
        assert!(valid_text_cache_mib("1024") && !valid_text_cache_mib(" 64"));
    }

    /// Tokenizer cost of one ~1.4 MB span (docs/notes/context-restore-400k-2026-12-13.md
    /// §8.2), CPU only: `encode` (the engine's call) against `encode_fast` (no offsets;
    /// the same ids). `cargo test --release ... -- --ignored tokenize_speed --nocapture`;
    /// skipped without the pack's tokenizer (`WW_PACK`).
    #[test]
    #[ignore]
    fn tokenize_speed() {
        let pack = std::path::PathBuf::from(
            crate::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()),
        );
        let Ok(tok) = tokenizers::Tokenizer::from_file(pack.join("tokenizer.json")) else {
            eprintln!("skipped: no checkpoint tokenizer at {} (set WW_PACK)", pack.display());
            return;
        };
        let words = ["the", "of", "and", "to", "in", "a", "is", "that", "for", "it", "as", "was", "with", "be", "by"];
        let text: String = (0..350_000usize)
            .map(|i| words[(i.wrapping_mul(2_654_435_761) >> 7) % words.len()])
            .collect::<Vec<_>>()
            .join(" ");
        let ids = tok.encode(text.as_str(), false).unwrap().get_ids().to_vec();
        assert_eq!(ids, tok.encode_fast(text.as_str(), false).unwrap().get_ids());
        println!("{} bytes, {} ids", text.len(), ids.len());
        for round in 0..2 {
            let t = std::time::Instant::now();
            tok.encode(text.as_str(), false).unwrap();
            let encode = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            tok.encode_fast(text.as_str(), false).unwrap();
            let fast = t.elapsed().as_secs_f64();
            println!("run {round}: encode {:.0} ms, encode_fast {:.0} ms", encode * 1e3, fast * 1e3);
        }
    }

    #[test]
    fn concurrent_inserts_share_the_same_retained_entry() {
        let cache = TextCache::default();
        let gate = Barrier::new(4);
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    gate.wait();
                    cache.insert("shared", &[4, 5]);
                });
            }
        });
        assert_eq!(cache.entries.lock().unwrap().len(), 1);
        assert_eq!(&*cache.hit("shared").unwrap(), &[4, 5]);
    }
}

#[cfg(test)]
#[path = "chat_think_style_tests.rs"]
mod think_style_tests;
