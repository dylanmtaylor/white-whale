//! Request semantics on every wire, through the full router and the scripted
//! engine (CPU only): stop sequences apply to the answer only (code review
//! 2026-12-13 M2, ops review H4), a tool call the model wrote malformed is
//! answer text and not an error (M3), and the Responses wire honours the
//! fields common to all wires (ops review M12).
use super::conformance_tests::{
    anthropic_body, call, names, openai_body, responses_body, state_with, tokenizer, Engine, Script, BAD_CALL,
    TRUNCATED_CALL,
};
use super::*;

fn text_engine() -> Engine {
    Engine { script: Script::Text, ..Engine::default() }
}

/// The streamed OpenAI deltas of one field, joined.
fn openai_stream_field(events: &[(Option<String>, Value)], field: &str) -> String {
    events
        .iter()
        .filter_map(|(_, d)| d["choices"][0]["delta"][field].as_str())
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_inside_the_reasoning_is_not_triggered_on_any_wire() {
    // The scripted reasoning is "Let me think."; the answer "Hello world.".
    for path in ["/v1/chat/completions", "/chat/completions"] {
        let mut body = openai_body("deepseek-reasoner", false);
        body["stop"] = json!(["think"]);
        let v = call(text_engine(), "POST", path, Some(body), true).await.json();
        let msg = &v["choices"][0]["message"];
        assert_eq!((msg["reasoning_content"].as_str(), msg["content"].as_str()), (Some("Let me think."), Some("Hello world.")), "{path}: {v}");
        assert_eq!(v["choices"][0]["finish_reason"], "stop");
    }
    let mut body = anthropic_body(DEFAULT_MODEL_ID, false);
    body["stop_sequences"] = json!(["think"]);
    let v = call(text_engine(), "POST", "/v1/messages", Some(body), true).await.json();
    assert_eq!(v["content"][0]["thinking"], "Let me think.", "{v}");
    assert_eq!(v["content"][1]["text"], "Hello world.");
    assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("end_turn"), None));
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    body["stop"] = json!("think");
    let v = call(text_engine(), "POST", "/v1/responses", Some(body), true).await.json();
    assert_eq!(v["output"][0]["content"][0]["text"], "Let me think.", "{v}");
    assert_eq!(v["output"][1]["content"][0]["text"], "Hello world.");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_in_the_answer_ends_it_with_the_reasoning_complete_on_every_wire() {
    for (path, stream) in [("/v1/chat/completions", false), ("/chat/completions", false), ("/v1/chat/completions", true)] {
        let mut body = openai_body("deepseek-reasoner", stream);
        body["stop"] = json!(["world"]);
        let reply = call(text_engine(), "POST", path, Some(body), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
        if stream {
            let events = reply.events();
            assert!(events.iter().all(|(_, d)| d.get("error").is_none()), "{}", reply.body);
            assert_eq!(openai_stream_field(&events, "reasoning_content"), "Let me think.");
            assert_eq!(openai_stream_field(&events, "content"), "Hello ");
            assert!(events.iter().any(|(_, d)| d["choices"][0]["finish_reason"] == "stop"));
        } else {
            let v = reply.json();
            let msg = &v["choices"][0]["message"];
            assert_eq!((msg["reasoning_content"].as_str(), msg["content"].as_str()), (Some("Let me think."), Some("Hello ")), "{path}: {v}");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
        }
    }
    for stream in [false, true] {
        let mut body = anthropic_body(DEFAULT_MODEL_ID, stream);
        body["stop_sequences"] = json!(["world"]);
        let reply = call(text_engine(), "POST", "/v1/messages", Some(body), true).await;
        if stream {
            let events = reply.events();
            let delta = events.iter().find(|(n, _)| n.as_deref() == Some("message_delta")).unwrap();
            assert_eq!(delta.1["delta"], json!({"stop_reason":"stop_sequence","stop_sequence":"world"}));
            assert!(!names(&events).contains(&"error".to_string()));
        } else {
            let v = reply.json();
            assert_eq!((v["content"][0]["thinking"].as_str(), v["content"][1]["text"].as_str()), (Some("Let me think."), Some("Hello ")), "{v}");
            assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("stop_sequence"), Some("world")));
        }
    }
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    body["stop"] = json!(["world"]);
    let v = call(text_engine(), "POST", "/v1/responses", Some(body), true).await.json();
    assert_eq!(v["status"], "completed", "{v}");
    assert_eq!(v["output"][0]["content"][0]["text"], "Let me think.");
    assert_eq!(v["output"][1]["content"][0]["text"], "Hello ");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_stop_inside_a_tool_call_is_not_triggered_on_any_wire() {
    // The scripted call is get_weather {"city": "Paris"}; its block starts with a blank line.
    for stop in ["Paris", "\n\n", "city"] {
        for path in ["/v1/chat/completions", "/chat/completions"] {
            let mut body = openai_body("deepseek-reasoner", false);
            body["stop"] = json!([stop]);
            let reply = call(Engine::default(), "POST", path, Some(body), true).await;
            assert_eq!(reply.status, StatusCode::OK, "{stop:?} {path}: {}", reply.body);
            let v = reply.json();
            assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{stop:?}: {v}");
            assert_eq!(v["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"city\":\"Paris\"}");
        }
        let mut body = anthropic_body(DEFAULT_MODEL_ID, false);
        body["stop_sequences"] = json!([stop]);
        let v = call(Engine::default(), "POST", "/v1/messages", Some(body), true).await.json();
        assert_eq!(v["stop_reason"], "tool_use", "{stop:?}: {v}");
        assert_eq!(v["content"][2]["input"], json!({"city":"Paris"}));
        let mut body = responses_body(DEFAULT_MODEL_ID, false);
        body["stop"] = json!([stop]);
        let v = call(Engine::default(), "POST", "/v1/responses", Some(body), true).await.json();
        assert_eq!(v["output"][2]["arguments"], "{\"city\":\"Paris\"}", "{stop:?}: {v}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_malformed_or_unterminated_tool_call_is_answer_text_on_every_wire() {
    let before = chat::tool_call_parse_failures();
    for (script, raw) in [(Script::BadTool, BAD_CALL), (Script::TruncatedTool, TRUNCATED_CALL)] {
        let engine = || Engine { script, ..Engine::default() };
        let answer = format!("Hello world.{raw}");
        // OpenAI and the DeepSeek route: finish_reason stop, the raw text in content, no tool_calls.
        for (path, model) in [("/v1/chat/completions", DEFAULT_MODEL_ID), ("/chat/completions", "deepseek-reasoner")] {
            let reply = call(engine(), "POST", path, Some(openai_body(model, false)), true).await;
            assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
            let v = reply.json();
            let msg = &v["choices"][0]["message"];
            assert_eq!(msg["content"].as_str(), Some(answer.as_str()), "{path}: {v}");
            assert_eq!(msg["reasoning_content"], "Let me think.");
            assert!(msg.get("tool_calls").is_none(), "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
            let reply = call(engine(), "POST", path, Some(openai_body(model, true)), true).await;
            let events = reply.events();
            assert!(events.iter().all(|(_, d)| d.get("error").is_none()), "{}", reply.body);
            assert_eq!(openai_stream_field(&events, "content"), answer);
            assert!(events.iter().all(|(_, d)| d["choices"][0]["delta"].get("tool_calls").is_none()));
            assert!(events.iter().any(|(_, d)| d["choices"][0]["finish_reason"] == "stop"));
        }
        // Anthropic: a text block with the raw text, end_turn.
        let reply = call(engine(), "POST", "/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, false)), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        let v = reply.json();
        let types: Vec<_> = v["content"].as_array().unwrap().iter().map(|b| b["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["thinking", "text"], "{v}");
        assert_eq!(v["content"][1]["text"].as_str(), Some(answer.as_str()));
        assert_eq!(v["stop_reason"], "end_turn");
        let reply = call(engine(), "POST", "/v1/messages", Some(anthropic_body(DEFAULT_MODEL_ID, true)), true).await;
        let events = reply.events();
        assert!(!names(&events).contains(&"error".to_string()), "{}", reply.body);
        let delta = events.iter().find(|(n, _)| n.as_deref() == Some("message_delta")).unwrap();
        assert_eq!(delta.1["delta"]["stop_reason"], "end_turn");
        // Responses: completed, a message item, no function_call item.
        let v = call(engine(), "POST", "/v1/responses", Some(responses_body(DEFAULT_MODEL_ID, false)), true).await.json();
        assert_eq!(v["status"], "completed", "{v}");
        let types: Vec<_> = v["output"].as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["reasoning", "message"], "{v}");
        assert_eq!(v["output"][1]["content"][0]["text"].as_str(), Some(answer.as_str()));
    }
    // Counted (2 scripts x 7 requests), and never logged as a request error.
    assert!(chat::tool_call_parse_failures() >= before + 14);
    assert!(request_errors::test_log::matching("DSML").is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn responses_honours_seed_stop_n_and_chat_template_kwargs() {
    // seed and n are validated as on chat completions.
    for (field, value) in [("seed", json!(-1)), ("n", json!(2)), ("stop", json!(3))] {
        let mut body = responses_body(DEFAULT_MODEL_ID, false);
        body[field] = value;
        let reply = call(text_engine(), "POST", "/v1/responses", Some(body), true).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{field}: {}", reply.body);
    }
    // seed and stop reach the prepared request.
    let tok = tokenizer();
    let (state, _jobs) = state_with(&tok, ApiConfig::default(), 4096);
    let mut body = responses_body(DEFAULT_MODEL_ID, false);
    body["seed"] = json!(7);
    body["stop"] = json!(["world"]);
    body["n"] = json!(1);
    let input = prepare(body, &state, false, Wire::Responses).unwrap();
    assert_eq!((input.seed, input.stops.as_slice()), (Some(7), ["world".to_string()].as_slice()));
    // chat_template_kwargs and a top-level reasoning_effort turn thinking off.
    for (field, value) in [("chat_template_kwargs", json!({"thinking": false})), ("reasoning_effort", json!("none"))] {
        let mut body = responses_body(DEFAULT_MODEL_ID, false);
        body[field] = value;
        let v = call(text_engine(), "POST", "/v1/responses", Some(body), true).await.json();
        let types: Vec<_> = v["output"].as_array().unwrap().iter().map(|i| i["type"].as_str().unwrap()).collect();
        assert_eq!(types, ["message"], "{field}: {v}");
    }
}

/// Review M5: the open-server boot warning names the missing output cap.
#[test]
fn the_open_server_warning_names_the_output_cap() {
    let line = open_server_warning("0.0.0.0:8001", true, None).unwrap();
    assert!(line.contains("OPEN SERVER on 0.0.0.0:8001") && line.contains("up to the whole context window"), "{line}");
    let line = open_server_warning("[::]:8001", true, Some(65536)).unwrap();
    assert!(line.contains("capped at 65536 tokens"), "{line}");
    assert!(open_server_warning("127.0.0.1:8001", true, None).is_none());
    assert!(open_server_warning("0.0.0.0:8001", false, None).is_none());
}

/// Review of the M2 fix, F1: a stop held back at the output limit (the answer
/// ends with a blank line that could open a calls block, then `max_tokens`)
/// fires on the final push. Every wire reports the stop, not the limit; before
/// the fix the Responses wire said `incomplete` while OpenAI said `stop`.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_held_back_at_the_output_limit_ends_the_answer_on_every_wire() {
    let engine = || Engine { script: Script::TrailingBlankLine, ..Engine::default() };
    // Seven scripted tokens: four of reasoning, "Hello", " world.", "\n\n".
    for stream in [false, true] {
        let mut body = openai_body(DEFAULT_MODEL_ID, stream);
        body["stop"] = json!(["\n\n"]);
        body["max_tokens"] = json!(7);
        let reply = call(engine(), "POST", "/v1/chat/completions", Some(body), true).await;
        if stream {
            let events = reply.events();
            assert_eq!(openai_stream_field(&events, "content"), "Hello world.", "{}", reply.body);
            assert!(events.iter().any(|(_, d)| d["choices"][0]["finish_reason"] == "stop"), "{}", reply.body);
        } else {
            let v = reply.json();
            assert_eq!(v["choices"][0]["message"]["content"], "Hello world.", "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
        }
        let mut body = anthropic_body(DEFAULT_MODEL_ID, stream);
        body["stop_sequences"] = json!(["\n\n"]);
        body["max_tokens"] = json!(7);
        let reply = call(engine(), "POST", "/v1/messages", Some(body), true).await;
        if stream {
            let events = reply.events();
            let delta = events.iter().find(|(n, _)| n.as_deref() == Some("message_delta")).unwrap();
            assert_eq!(delta.1["delta"], json!({"stop_reason":"stop_sequence","stop_sequence":"\n\n"}));
        } else {
            let v = reply.json();
            assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("stop_sequence"), Some("\n\n")), "{v}");
            assert_eq!(v["content"][1]["text"], "Hello world.");
        }
        let mut body = responses_body(DEFAULT_MODEL_ID, stream);
        body["stop"] = json!(["\n\n"]);
        body["max_output_tokens"] = json!(7);
        let reply = call(engine(), "POST", "/v1/responses", Some(body), true).await;
        if stream {
            let n = names(&reply.events());
            assert!(n.contains(&"response.completed".to_string()) && !n.contains(&"response.incomplete".to_string()), "{n:?}");
        } else {
            let v = reply.json();
            assert_eq!(v["status"], "completed", "{v}");
            assert!(v.get("incomplete_details").is_none_or(Value::is_null), "{v}");
            assert_eq!(v["output"][1]["content"][0]["text"], "Hello world.");
        }
    }
    // Without the stop the same output ends at the limit, the blank line kept.
    let mut body = openai_body(DEFAULT_MODEL_ID, false);
    body["max_tokens"] = json!(7);
    let v = call(engine(), "POST", "/v1/chat/completions", Some(body), true).await.json();
    let choice = &v["choices"][0];
    assert_eq!((choice["message"]["content"].as_str(), choice["finish_reason"].as_str()), (Some("Hello world.\n\n"), Some("length")), "{v}");
}

/// Review of the M3 fix, F2: a malformed calls block returned as answer text
/// is answer text for the stop sequences too, so the visible answer never
/// contains a stop sequence. `BAD_CALL` holds `Paris`.
#[tokio::test(flavor = "multi_thread")]
async fn a_stop_inside_a_malformed_tool_call_ends_the_answer_on_every_wire() {
    let engine = || Engine { script: Script::BadTool, ..Engine::default() };
    let answer = format!("Hello world.{}", &BAD_CALL[..BAD_CALL.find("Paris").unwrap()]);
    for stream in [false, true] {
        let mut body = openai_body(DEFAULT_MODEL_ID, stream);
        body["stop"] = json!(["Paris"]);
        let reply = call(engine(), "POST", "/v1/chat/completions", Some(body), true).await;
        if stream {
            let events = reply.events();
            assert_eq!(openai_stream_field(&events, "content"), answer, "{}", reply.body);
            assert!(events.iter().any(|(_, d)| d["choices"][0]["finish_reason"] == "stop"));
        } else {
            let v = reply.json();
            assert_eq!(v["choices"][0]["message"]["content"].as_str(), Some(answer.as_str()), "{v}");
            assert_eq!(v["choices"][0]["finish_reason"], "stop");
        }
        let mut body = anthropic_body(DEFAULT_MODEL_ID, stream);
        body["stop_sequences"] = json!(["Paris"]);
        let reply = call(engine(), "POST", "/v1/messages", Some(body), true).await;
        if stream {
            let events = reply.events();
            let delta = events.iter().find(|(n, _)| n.as_deref() == Some("message_delta")).unwrap();
            assert_eq!(delta.1["delta"], json!({"stop_reason":"stop_sequence","stop_sequence":"Paris"}));
        } else {
            let v = reply.json();
            assert_eq!(v["content"][1]["text"].as_str(), Some(answer.as_str()), "{v}");
            assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("stop_sequence"), Some("Paris")));
        }
    }
}
