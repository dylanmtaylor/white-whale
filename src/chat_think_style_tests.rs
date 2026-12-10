//! Reasoning style in the rendered prompt (src/think_style.rs, API.md
//! "Reasoning style"): where the instruction lands, when it does not, and
//! that `none` renders exactly as before the style existed.
use super::*;
use crate::think_style::Style;

const EFFORT: &str =
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

fn chunks(req: &Value, mode: ThinkingDefault, style: Style) -> Vec<(String, bool)> {
    render_with(req, mode, style).unwrap().0 .0
}
fn text(req: &Value, style: Style) -> String {
    chunks(req, ThinkingDefault::On, style).iter().map(|(s, _)| s.as_str()).collect()
}
fn terse() -> &'static str {
    Style::Terse.text()
}
fn sys(system: &str) -> Value {
    user(Some(system))
}
fn user(system: Option<&str>) -> Value {
    let mut messages = vec![];
    if let Some(s) = system {
        messages.push(json!({"role":"system","content":s}));
    }
    messages.push(json!({"role":"user","content":"hi"}));
    json!({"messages":messages})
}

/// `none`: the exact template output of the engine before the style (the
/// checkpoint goldens in chat.rs's tests render with `none` as well).
#[test]
fn none_renders_the_plain_template() {
    assert_eq!(text(&user(Some("S")), Style::None), format!("{BOS}{SYSTEM}{EFFORT}S{USER}hi{ASSISTANT}{OPEN}"));
    assert_eq!(text(&user(None), Style::None), format!("{BOS}{SYSTEM}{EFFORT}{USER}hi{ASSISTANT}{OPEN}"));
    let off = json!({"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"hi"}]});
    assert_eq!(text(&off, Style::None), format!("{BOS}{USER}hi{ASSISTANT}{CLOSE}"));
    // The test helper `render` is `none` (control-token boundaries included).
    for req in [user(Some("S")), user(None), off] {
        assert_eq!(chunks(&req, ThinkingDefault::On, Style::None), render(&req).unwrap().0 .0);
    }
}

#[test]
fn terse_prepends_the_text_to_the_system_prompt_of_a_thinking_request() {
    assert!(terse().starts_with("Reasoning style: "), "{}", terse());
    assert!(!terse().ends_with('\n'));
    assert_eq!(
        text(&user(Some("S")), Style::Terse),
        format!("{BOS}{SYSTEM}{EFFORT}{}\n\nS{USER}hi{ASSISTANT}{OPEN}", terse())
    );
    // No system prompt: the text becomes the system prompt.
    assert_eq!(text(&user(None), Style::Terse), format!("{BOS}{SYSTEM}{EFFORT}{}{USER}hi{ASSISTANT}{OPEN}", terse()));
    // Anthropic `system` (string and blocks) and the billing-header strip.
    let anthropic = json!({"system":[{"type":"text","text":"S"}],"messages":[{"role":"user","content":"hi"}]});
    assert_eq!(text(&anthropic, Style::Terse), text(&sys(&format!("{}\n\nS", terse())), Style::None));
    let billed = json!({"system":"x-anthropic-billing-header: cc_version=1\nYou are Claude Code.",
        "messages":[{"role":"user","content":"hi"}]});
    assert!(text(&billed, Style::Terse).contains(&format!("{EFFORT}{}\n\nYou are Claude Code.{USER}", terse())));
    // Only the first system message gets it; a later one is untouched.
    let two = json!({"messages":[{"role":"system","content":"A"},{"role":"user","content":"hi"},
        {"role":"system","content":"B"},{"role":"user","content":"again"}]});
    let t = text(&two, Style::Terse);
    assert_eq!(t.matches(terse()).count(), 1, "{t}");
    assert!(t.contains(&format!("{}\n\nA", terse())));
}

/// With tools (or a response format) and no system prompt the renderer
/// inserts an empty one; the text then precedes the tool prompt exactly as a
/// client-sent system prompt holding the text would.
#[test]
fn terse_with_tools_matches_a_client_sent_system_prompt() {
    let tools = json!([{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object"}}}]);
    let plain = json!({"tools":tools,"messages":[{"role":"user","content":"hi"}]});
    let client = json!({"tools":tools,"messages":[{"role":"system","content":terse()},{"role":"user","content":"hi"}]});
    assert_eq!(chunks(&plain, ThinkingDefault::On, Style::Terse), chunks(&client, ThinkingDefault::On, Style::None));
    let schema = json!({"response_format":{"type":"json_object"},"messages":[{"role":"user","content":"hi"}]});
    assert!(text(&schema, Style::Terse).contains(&format!("{EFFORT}{}\n\n## Response Format:", terse())));
}

/// Thinking off (Anthropic `disabled`, `reasoning_effort: none`,
/// `chat_template_kwargs.thinking: false`, `deepseek-chat` by default): the
/// style changes nothing, byte for byte.
#[test]
fn no_injection_without_thinking() {
    let base = |extra: Value| {
        let mut r = user(Some("S"));
        r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        r
    };
    for (extra, mode) in [
        (json!({"thinking":{"type":"disabled"}}), ThinkingDefault::On),
        (json!({"reasoning_effort":"none"}), ThinkingDefault::On),
        (json!({"chat_template_kwargs":{"thinking":false}}), ThinkingDefault::On),
        (json!({}), ThinkingDefault::OffUnlessEnabled),
    ] {
        let req = base(extra.clone());
        let (_, thinking, _) = render_with(&req, mode, Style::Terse).unwrap();
        assert!(!thinking, "{extra}");
        assert_eq!(chunks(&req, mode, Style::Terse), chunks(&req, mode, Style::None), "{extra}");
    }
    // deepseek-chat with thinking enabled, deepseek-reasoner always: injected.
    let enabled = base(json!({"thinking":{"type":"enabled"}}));
    assert_ne!(
        chunks(&enabled, ThinkingDefault::OffUnlessEnabled, Style::Terse),
        chunks(&enabled, ThinkingDefault::OffUnlessEnabled, Style::None)
    );
    let forced = base(json!({"thinking":{"type":"disabled"}}));
    let t: String = chunks(&forced, ThinkingDefault::Forced, Style::Terse).iter().map(|(s, _)| s.as_str()).collect();
    assert!(t.contains(&format!("{}\n\nS", terse())));
}

/// A client that applied the style itself (tools/app_build.py --think-style
/// terse: text, blank line, system; quality_system.py and needles.py: the text
/// as its own system message) gets its own prompt, byte for byte.
#[test]
fn no_double_injection() {
    for req in [
        sys(&format!("{}\n\nS", terse())),
        user(Some(terse())),
        json!({"messages":[{"role":"system","content":terse()},{"role":"system","content":"S"},
            {"role":"user","content":"hi"}]}),
        json!({"system":format!("{}\n\nS", terse()),"messages":[{"role":"user","content":"hi"}]}),
    ] {
        assert_eq!(chunks(&req, ThinkingDefault::On, Style::Terse), chunks(&req, ThinkingDefault::On, Style::None), "{req}");
        assert_eq!(text(&req, Style::Terse).matches(terse()).count(), 1);
    }
    // The tool's spelling and the engine's are the same prompt.
    assert_eq!(text(&user(Some("S")), Style::Terse), text(&sys(&format!("{}\n\nS", terse())), Style::None));
    // Only a prefix match counts: the text further down is not the style.
    let later = sys(&format!("S\n\n{}", terse()));
    assert_eq!(text(&later, Style::Terse).matches(terse()).count(), 2);
}

/// Responses: `instructions` is the system prompt; `think_style` survives
/// the conversion so prepare() can read it.
#[test]
fn responses_instructions_get_the_text() {
    let req = json!({"model":"m","think_style":"terse","instructions":"Be brief.","input":"hi"});
    let chat = responses_request(&req).unwrap();
    assert_eq!(chat["think_style"], "terse");
    assert!(text(&chat, Style::Terse).contains(&format!("{EFFORT}{}\n\nBe brief.{USER}hi", terse())));
}

/// Where the first system prompt comes from on each spelling, and what happens
/// when the conversation's first message is not a system prompt.
#[test]
fn system_prompt_spellings() {
    // `developer` is a system prompt.
    let developer = json!({"messages":[{"role":"developer","content":"D"},{"role":"user","content":"hi"}]});
    assert_eq!(text(&developer, Style::Terse), text(&sys(&format!("{}\n\nD", terse())), Style::None));
    // A system message after the first user turn: the text becomes the (new) first system prompt, the later
    // system message is rendered unchanged.
    let late = json!({"messages":[{"role":"user","content":"hi"},{"role":"system","content":"S"},
        {"role":"user","content":"again"}]});
    let t = text(&late, Style::Terse);
    assert!(t.starts_with(&format!("{BOS}{SYSTEM}{EFFORT}{}{USER}hi", terse())), "{t}");
    assert!(t.contains(&format!("{SYSTEM}S")), "{t}");
    assert_eq!(t.matches(terse()).count(), 1);
    // Responses: `instructions` is the first system prompt; an input system message stays a later one.
    let req = json!({"model":"m","instructions":"I","input":[
        {"type":"message","role":"system","content":[{"type":"input_text","text":"S2"}]},
        {"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}]});
    let t = text(&responses_request(&req).unwrap(), Style::Terse);
    assert!(t.contains(&format!("{EFFORT}{}\n\nI", terse())), "{t}");
    assert_eq!(t.matches(terse()).count(), 1);
    assert!(t.contains("S2"));
    // Anthropic system blocks with cache_control: joined as before, the text in front of the first block.
    let blocks = json!({"system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},
        {"type":"text","text":"B"}],"messages":[{"role":"user","content":"hi"}]});
    assert_eq!(text(&blocks, Style::Terse), text(&sys(&format!("{}\n\nA\n\nB", terse())), Style::None));
    // A client copy after a leading BOM / whitespace is recognised (not doubled).
    let bom = sys(&format!("\u{feff}{}\n\nS", terse()));
    assert_eq!(chunks(&bom, ThinkingDefault::On, Style::Terse), chunks(&bom, ThinkingDefault::On, Style::None));
}

/// A multi-turn agent conversation with tools, calls and results: only the
/// first system prompt changes; every later turn renders as without the style.
#[test]
fn multi_turn_with_tool_calls() {
    let conv = |system: &str| {
        json!({"tools":[{"type":"function","function":{"name":"read","description":"r",
            "parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}],
          "messages":[{"role":"system","content":system},{"role":"user","content":"open a.txt"},
            {"role":"assistant","content":"","reasoning_content":"need the file",
             "tool_calls":[{"id":"c1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.txt\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"hello"},
            {"role":"user","content":"and now?"}]})
    };
    let engine = chunks(&conv("S"), ThinkingDefault::On, Style::Terse);
    assert_eq!(engine, chunks(&conv(&format!("{}\n\nS", terse())), ThinkingDefault::On, Style::None));
    let plain: String = chunks(&conv("S"), ThinkingDefault::On, Style::None).iter().map(|(s, _)| s.as_str()).collect();
    let styled: String = engine.iter().map(|(s, _)| s.as_str()).collect();
    assert_eq!(styled.replacen(&format!("{}\n\n", terse()), "", 1), plain);
    assert!(styled.contains("<tool_result>hello</tool_result>"));
}
