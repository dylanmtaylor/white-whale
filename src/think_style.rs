//! `WW_THINK_STYLE` (runtime-switchable, engine default `none`) and the
//! per-request `think_style` (OpenAI chat, Responses) / `thinking.style`
//! (Anthropic) (API.md, "Reasoning style"): a reasoning-style instruction
//! prepended to the system prompt of requests that think.
//!
//! - `none` (unset or empty): every prompt renders byte-identically to the
//!   engine before the flag existed.
//! - `terse`: the text of `tools/think_styles/terse.txt` (the file
//!   `tools/think_styles.py` reads: one copy, compiled in here) is prepended,
//!   followed by a blank line, to the first system message; a request without
//!   a system prompt gets the text as its system prompt. A request that does
//!   not think (thinking disabled, `reasoning_effort: "none"`, `deepseek-chat`
//!   without enabling it) is never changed.
//! - No double injection: when the first system message already starts with
//!   the text (a client such as `tools/app_build.py --think-style terse` or
//!   `benchmarks/harness/quality_system.py` applied it itself), nothing is
//!   added and the prompt is the client's, byte for byte (a leading BOM or
//!   whitespace is tolerated; only the first system prompt is checked).
//! - The request field wins over the flag; an unknown value is a 400. The
//!   Anthropic wire also reads a top-level `think_style` when `thinking.style`
//!   is absent (what LiteLLM forwards from OpenAI-format clients).
//!
//! The injected text is part of the rendered prompt: the prefix cache keys of
//! a terse request differ from the same request under `none`, so switching the
//! style (or the first boot with it) misses the stored prefixes once.
use std::sync::OnceLock;

use anyhow::{Context, Result};
use serde_json::Value;

/// `tools/think_styles/terse.txt`; trailing newlines are not part of the text.
const TERSE_FILE: &str = include_str!("../tools/think_styles/terse.txt");

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Style {
    /// No instruction (the engine default).
    #[default]
    None,
    /// The terse reasoning instruction.
    Terse,
}

impl Style {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "terse" => Some(Self::Terse),
            _ => None,
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Terse => "terse",
        }
    }
    /// The instruction text ("" for none).
    pub(crate) fn text(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Terse => TERSE_FILE.trim_end_matches(['\n', '\r']),
        }
    }
    fn code(self) -> u64 {
        match self {
            Self::None => 0,
            Self::Terse => 1,
        }
    }
    fn from_code(code: u64) -> Self {
        if code == 1 {
            Self::Terse
        } else {
            Self::None
        }
    }
}

/// `None` / empty = none; else `none` or `terse` exactly.
pub(crate) fn parse(v: Option<&str>) -> Result<Style, String> {
    match v {
        None | Some("") => Ok(Style::None),
        Some(s) => Style::parse(s).ok_or_else(|| format!("WW_THINK_STYLE must be empty, none or terse, got {s:?}")),
    }
}

/// The runtime-flag encoding (`runtime_flags::FLAGS`).
pub(crate) fn encode(v: Option<&str>) -> u64 {
    parse(v).unwrap_or_default().code()
}

fn boot() -> Style {
    static BOOT: OnceLock<Style> = OnceLock::new();
    // `validate_env` failed the boot on a bad value; the tests read here.
    *BOOT.get_or_init(|| parse(crate::env::var("WW_THINK_STYLE").ok().as_deref()).unwrap_or_default())
}

/// Fail the boot on a malformed value (`ApiConfig::from_env`).
pub(crate) fn validate_env() -> Result<()> {
    parse(crate::env::var("WW_THINK_STYLE").ok().as_deref()).map_err(anyhow::Error::msg)?;
    Ok(())
}

/// The boot line, only with a style other than none set at boot.
pub(crate) fn boot_line() -> Option<String> {
    let style = boot();
    (style != Style::None).then(|| {
        format!(
            "reasoning style: {} (prepended to the system prompt of thinking requests; request think_style / thinking.style wins)",
            style.name()
        )
    })
}

/// The server-wide style in effect: a runtime override wins over the boot
/// environment. Read once per request, when its prompt is rendered.
pub(crate) fn configured() -> Style {
    configured_in(&crate::runtime_flags::THINK_STYLE)
}
/// `configured` over a given cell (the tests use their own, never the
/// process-wide one: every thinking `prepare()` reads that).
fn configured_in(cell: &crate::runtime_flags::Override) -> Style {
    cell.get().map_or_else(boot, Style::from_code)
}

fn field(name: &str, raw: Option<&Value>) -> Result<Option<Style>> {
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_str()
            .and_then(Style::parse)
            .map(Some)
            .with_context(|| format!("{name} must be \"none\" or \"terse\"")),
    }
}

/// The request's own style (`None` = not set, or null). OpenAI wires: the
/// top-level `think_style` (`thinking.style` is ignored there). Anthropic:
/// `thinking.style`, else a top-level `think_style` (LiteLLM's anthropic
/// route forwards an OpenAI-format client's extra top-level field as is).
/// An unknown value is an error naming the field.
pub(crate) fn requested(req: &Value, anthropic: bool) -> Result<Option<Style>> {
    let top = field("think_style", req.get("think_style"))?;
    if !anthropic {
        return Ok(top);
    }
    Ok(field("thinking.style", req["thinking"].get("style"))?.or(top))
}

/// The style of one request: its own field, else the flag.
pub(crate) fn resolve(req: &Value, anthropic: bool) -> Result<Style> {
    Ok(requested(req, anthropic)?.unwrap_or_else(configured))
}

/// `system` with the style's text in front (the `tools/think_styles.py`
/// `apply` spelling: text, blank line, system; the text alone for an empty
/// system). `None` when nothing changes: style none, or `system` already
/// starts with the text (after a leading BOM and whitespace). Only the first
/// system prompt is checked: the text placed elsewhere (mid-prompt, or in a
/// later system message) is not detected and ends up twice.
pub(crate) fn apply(system: &str, style: Style) -> Option<String> {
    let text = style.text();
    let lead = system.trim_start_matches(|c: char| c == '\u{feff}' || c.is_whitespace());
    if text.is_empty() || lead.starts_with(text) {
        return None;
    }
    Some(if system.is_empty() { text.to_owned() } else { format!("{text}\n\n{system}") })
}

#[cfg(test)]
mod tests;
