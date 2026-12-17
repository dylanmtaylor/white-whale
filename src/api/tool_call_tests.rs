//! Tool calls on every wire, through the full router and the scripted engine (CPU only): several
//! invokes in one calls block come back as separate calls in order, with distinct ids and per-call
//! indices, streamed and not (API.md "Tools"); `parallel_tool_calls: false` and Anthropic
//! `disable_parallel_tool_use` keep the first call only.
use super::conformance_tests::{anthropic_body, call, openai_body, responses_body, Engine, Script};
use super::*;

fn parallel() -> Engine {
    Engine { script: Script::Parallel, ..Engine::default() }
}

/// The three calls of `PARALLEL_CALLS`, as (name, arguments).
fn want() -> Vec<(&'static str, Value)> {
    vec![
        ("get_weather", json!({"city":"Paris"})),
        ("get_time", json!({"zone":"UTC","hours":24})),
        ("get_weather", json!({"city":"Rome"})),
    ]
}

/// Arguments as the wires carry them: a JSON string (OpenAI, Responses) or an object (Anthropic).
fn args(v: &Value) -> Value {
    match v.as_str() {
        Some(s) => serde_json::from_str(s).unwrap_or_else(|e| panic!("{e}: {s}")),
        None => v.clone(),
    }
}

fn distinct(ids: &[String]) {
    let set: std::collections::HashSet<_> = ids.iter().collect();
    assert_eq!(set.len(), ids.len(), "ids not distinct: {ids:?}");
    assert!(ids.iter().all(|id| !id.is_empty()), "{ids:?}");
}

/// The calls of one reply on each wire, in order: (id, name, arguments).
async fn calls_on_every_wire(engine: fn() -> Engine, edit: fn(&mut Value, &str)) -> Vec<(String, Vec<(String, String, Value)>)> {
    let mut out = vec![];
    // OpenAI chat completions and the DeepSeek route.
    for (path, model) in [("/v1/chat/completions", DEFAULT_MODEL_ID), ("/chat/completions", "deepseek-reasoner")] {
        for stream in [false, true] {
            let mut body = openai_body(model, stream);
            edit(&mut body, "openai");
            let reply = call(engine(), "POST", path, Some(body), true).await;
            assert_eq!(reply.status, StatusCode::OK, "{path}: {}", reply.body);
            let mut calls = vec![];
            if stream {
                let events = reply.events();
                let mut indices = vec![];
                for (_, d) in &events {
                    for c in d["choices"][0]["delta"]["tool_calls"].as_array().into_iter().flatten() {
                        indices.push(c["index"].as_u64().unwrap());
                        let f = &c["function"];
                        calls.push((c["id"].as_str().unwrap().to_owned(), f["name"].as_str().unwrap().to_owned(), args(&f["arguments"])));
                    }
                }
                assert_eq!(indices, (0..calls.len() as u64).collect::<Vec<_>>(), "{path}: per-call index");
                assert!(events.iter().any(|(_, d)| d["choices"][0]["finish_reason"] == "tool_calls"), "{}", reply.body);
            } else {
                let v = reply.json();
                assert_eq!(v["choices"][0]["finish_reason"], "tool_calls", "{v}");
                assert_eq!(v["choices"][0]["message"]["content"], "Hello world.");
                for c in v["choices"][0]["message"]["tool_calls"].as_array().unwrap() {
                    assert_eq!(c["type"], "function");
                    let f = &c["function"];
                    calls.push((c["id"].as_str().unwrap().to_owned(), f["name"].as_str().unwrap().to_owned(), args(&f["arguments"])));
                }
            }
            out.push((format!("{path} {model} stream={stream}"), calls));
        }
    }
    // Anthropic: one tool_use block per call; streamed, each block opens, gets its whole input and
    // closes before the next opens (no interleaving), at its own content-block index.
    for stream in [false, true] {
        let mut body = anthropic_body(DEFAULT_MODEL_ID, stream);
        edit(&mut body, "anthropic");
        let reply = call(engine(), "POST", "/v1/messages", Some(body), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        let mut calls = vec![];
        if stream {
            let events = reply.events();
            let mut open: Option<(u64, String, String, String)> = None;
            let mut last_index = None;
            for (name, d) in &events {
                match name.as_deref() {
                    Some("content_block_start") => {
                        assert!(open.is_none(), "a block opened inside another: {}", reply.body);
                        let index = d["index"].as_u64().unwrap();
                        assert!(last_index.is_none_or(|l| index == l + 1), "block indices count up: {}", reply.body);
                        last_index = Some(index);
                        let b = &d["content_block"];
                        if b["type"] == "tool_use" {
                            assert_eq!(b["input"], json!({}));
                            open = Some((index, b["id"].as_str().unwrap().into(), b["name"].as_str().unwrap().into(), String::new()));
                        }
                    }
                    Some("content_block_delta") if d["delta"]["type"] == "input_json_delta" => {
                        let o = open.as_mut().expect("input delta outside a tool_use block");
                        assert_eq!(d["index"].as_u64(), Some(o.0));
                        o.3.push_str(d["delta"]["partial_json"].as_str().unwrap());
                    }
                    Some("content_block_stop") => {
                        if let Some((index, id, name, json)) = open.take() {
                            assert_eq!(d["index"].as_u64(), Some(index));
                            calls.push((id, name, args(&json!(json))));
                        }
                    }
                    _ => {}
                }
            }
            let delta = events.iter().find(|(n, _)| n.as_deref() == Some("message_delta")).unwrap();
            assert_eq!(delta.1["delta"]["stop_reason"], "tool_use");
        } else {
            let v = reply.json();
            assert_eq!(v["stop_reason"], "tool_use", "{v}");
            let blocks = v["content"].as_array().unwrap();
            assert_eq!((blocks[0]["type"].as_str(), blocks[1]["type"].as_str()), (Some("thinking"), Some("text")));
            for b in &blocks[2..] {
                assert_eq!(b["type"], "tool_use", "{v}");
                calls.push((b["id"].as_str().unwrap().to_owned(), b["name"].as_str().unwrap().to_owned(), b["input"].clone()));
            }
        }
        out.push((format!("anthropic stream={stream}"), calls));
    }
    // Responses: one function_call item per call; streamed, each item's events carry its own output_index.
    for stream in [false, true] {
        let mut body = responses_body(DEFAULT_MODEL_ID, stream);
        edit(&mut body, "responses");
        let reply = call(engine(), "POST", "/v1/responses", Some(body), true).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        let mut calls = vec![];
        let output = if stream {
            let events = reply.events();
            let mut added = vec![];
            for (name, d) in &events {
                if name.as_deref() == Some("response.output_item.added") && d["item"]["type"] == "function_call" {
                    added.push(d["output_index"].as_u64().unwrap());
                }
                if name.as_deref() == Some("response.function_call_arguments.done") {
                    assert_eq!(added.last().copied(), d["output_index"].as_u64(), "arguments of the item just added");
                }
            }
            assert_eq!(added, (2..2 + added.len() as u64).collect::<Vec<_>>());
            events.iter().find(|(n, _)| n.as_deref() == Some("response.completed")).unwrap().1["response"]["output"].clone()
        } else {
            reply.json()["output"].clone()
        };
        for item in output.as_array().unwrap().iter().filter(|i| i["type"] == "function_call") {
            calls.push((item["call_id"].as_str().unwrap().to_owned(), item["name"].as_str().unwrap().to_owned(), args(&item["arguments"])));
        }
        let ids: Vec<String> = output.as_array().unwrap().iter().map(|i| i["id"].as_str().unwrap().to_owned()).collect();
        distinct(&ids);
        out.push((format!("responses stream={stream}"), calls));
    }
    out
}

#[tokio::test(flavor = "multi_thread")]
async fn several_invokes_are_separate_calls_in_order_on_every_wire() {
    let replies = calls_on_every_wire(parallel, |_, _| {}).await;
    assert_eq!(replies.len(), 8);
    for (wire, calls) in replies {
        let got: Vec<(&str, Value)> = calls.iter().map(|(_, n, a)| (n.as_str(), a.clone())).collect();
        assert_eq!(got, want(), "{wire}");
        distinct(&calls.iter().map(|(id, _, _)| id.clone()).collect::<Vec<_>>());
    }
}

/// `parallel_tool_calls: false` (OpenAI chat, the DeepSeek route, Responses) and Anthropic
/// `tool_choice.disable_parallel_tool_use` keep the first call, as vLLM does
/// (`maybe_filter_parallel_tool_calls`); the prompt is unchanged. Counted in `/metrics`.
#[tokio::test(flavor = "multi_thread")]
async fn parallel_tool_calls_off_keeps_the_first_call_on_every_wire() {
    let before = chat::tool_calls_dropped_parallel_off();
    let replies = calls_on_every_wire(parallel, |body, wire| match wire {
        "anthropic" => body["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":true}),
        _ => body["parallel_tool_calls"] = json!(false),
    })
    .await;
    for (wire, calls) in replies {
        let got: Vec<(&str, Value)> = calls.iter().map(|(_, n, a)| (n.as_str(), a.clone())).collect();
        assert_eq!(got, want()[..1], "{wire}");
    }
    assert!(chat::tool_calls_dropped_parallel_off() >= before + 16, "8 replies x 2 dropped calls");
    // `true` (the default) keeps all three.
    for (wire, calls) in calls_on_every_wire(parallel, |body, wire| match wire {
        "anthropic" => body["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":false}),
        _ => body["parallel_tool_calls"] = json!(true),
    })
    .await
    {
        assert_eq!(calls.len(), 3, "{wire}");
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn parallel_tool_calls_must_be_a_boolean() {
    for (path, mut body, field) in [
        ("/v1/chat/completions", openai_body(DEFAULT_MODEL_ID, false), "parallel_tool_calls"),
        ("/v1/responses", responses_body(DEFAULT_MODEL_ID, false), "parallel_tool_calls"),
        ("/v1/messages", anthropic_body(DEFAULT_MODEL_ID, false), "disable_parallel_tool_use"),
    ] {
        if field == "disable_parallel_tool_use" {
            body["tool_choice"] = json!({"type":"auto","disable_parallel_tool_use":"yes"});
        } else {
            body[field] = json!("no");
        }
        let reply = call(parallel(), "POST", path, Some(body), true).await;
        assert_eq!(reply.status, StatusCode::BAD_REQUEST, "{path}: {}", reply.body);
        assert!(reply.body.contains(field), "{}", reply.body);
    }
}
