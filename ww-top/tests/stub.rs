//! `ww-top --json` / `--screen` against an in-process HTTP stub serving recorded `/metrics` samples.
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::Command;

const LIVE: &str = include_str!("fixtures/metrics-sample.json");
const PROPOSED: &str = include_str!("fixtures/metrics-proposed.json");
/// Written by the engine's serializer (src/api/context_tests.rs `write_ww_top_engine_fixture`).
const ENGINE: &str = include_str!("fixtures/metrics-engine.json");

/// Serve `metrics` on `/metrics` (401 without `Bearer <key>` when `key` is set) until the test ends.
fn stub(metrics: &'static str, key: Option<&'static str>) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for conn in l.incoming() {
            let Ok(mut s) = conn else { continue };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut first = String::new();
            let _ = r.read_line(&mut first);
            let mut auth = None;
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':')
                    && k.eq_ignore_ascii_case("authorization")
                {
                    auth = Some(v.trim().to_string());
                }
            }
            let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
            let authed = key.is_none_or(|k| auth.as_deref() == Some(&format!("Bearer {k}")));
            let (code, body) = match path.as_str() {
                _ if !authed => ("401 Unauthorized", "{}".to_string()),
                "/metrics" => ("200 OK", metrics.to_string()),
                "/v1/models" => (
                    "200 OK",
                    r#"{"object":"list","data":[{"id":"DeepSeek V4.1 Flash"}]}"#.to_string(),
                ),
                _ => ("404 Not Found", String::new()),
            };
            let _ = write!(
                s,
                "HTTP/1.1 {code}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    format!("http://{addr}")
}

fn ww_top(args: &[&str]) -> (i32, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_ww-top"))
        .args(["--no-gpu", "--interval", "0.1"])
        .args(args)
        .env_remove("WW_API_KEY")
        .env_remove("LITELLM_MASTER_KEY")
        .env_remove("DSV41_API_KEY")
        .env("WW_ENV_FILE", "/nonexistent/ww-top-test.env")
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
    )
}

#[test]
fn json_against_recorded_sample() {
    let base = stub(LIVE, Some("test-key"));
    let (code, out) = ww_top(&["--json", "--base", &base, "--api-key", "test-key"]);
    assert_eq!(code, 0, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["status"], "CONNECTED");
    assert_eq!(v["engine"], "White Whale");
    assert_eq!(v["model"], "DeepSeek V4.1 Flash");
    assert_eq!(v["key_mode"], "key: --api-key");
    assert_eq!(
        v["derived"]["requests_per_s"], 0.0,
        "identical samples: zero rates"
    );
    assert_eq!(
        v["derived"]["decode_tok_s"],
        serde_json::Value::Null,
        "not exposed by the live engine"
    );
    assert!(v["counters"].as_array().unwrap().len() > 100);
    assert_eq!(v["runtime_flags"]["generation"], 0);
    assert!(v["gpus"].is_null());
    assert!(!out.contains("test-key"), "the key is never printed");
}

#[test]
fn unauthorized_and_disconnected() {
    let base = stub(LIVE, Some("test-key"));
    let (code, out) = ww_top(&["--json", "--base", &base]);
    assert_eq!(code, 1);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["status"], "unauthorized: set WW_API_KEY");
    assert_eq!(v["key_mode"], "key: none");

    let dead = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let (code, out) = ww_top(&["--json", "--base", &format!("http://{dead}")]);
    assert_eq!(code, 1);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert!(
        v["status"].as_str().unwrap().starts_with("DISCONNECTED"),
        "{out}"
    );
}

#[test]
fn screen_hides_proposed_panels_until_published() {
    let (code, live) = ww_top(&["--screen", "150x50", "--base", &stub(LIVE, None)]);
    assert_eq!(code, 0);
    assert!(live.contains("White Whale") && live.contains("capacity") && live.contains("counters"));
    assert!(!live.contains(" requests (") && !live.contains("step ms p50"));

    let (code, prop) = ww_top(&["--screen", "150x56", "--base", &stub(PROPOSED, None)]);
    assert_eq!(code, 0);
    assert!(prop.contains(" requests (3) "), "{prop}");
    assert!(
        prop.contains("req-00000016") && prop.contains("prefill") && prop.contains("anthropic")
    );
    assert!(prop.contains("step ms p50 18.4 p95 41.0 max 96.3") && prop.contains("since boot"));
    assert!(prop.contains("prefix RAM") && prop.contains("experts"));
    assert!(prop.contains("white-whale:latest @ 6c3a5e2") && prop.contains("uptime 1h23m"));
}

#[test]
fn no_terminal_falls_back_to_one_screen_frame() {
    // `Command::output` gives the child no terminal (as `docker exec` without `-it`): one frame of
    // $COLUMNS x $LINES, else 120x40.
    let (code, out) = ww_top(&["--base", &stub(LIVE, None)]);
    assert_eq!(code, 0);
    let rows = std::env::var("LINES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(40, |n| n.max(20));
    assert_eq!(out.lines().count(), rows, "{out}");
    assert!(
        out.contains("White Whale") && out.contains("counters"),
        "{out}"
    );
}

#[test]
fn screen_renders_the_engine_serializer_sample() {
    let (code, out) = ww_top(&["--screen", "150x56", "--base", &stub(ENGINE, None)]);
    assert_eq!(code, 0);
    assert!(out.contains(" requests (2) "), "{out}");
    assert!(
        out.contains("req_live")
            && out.contains("req_done")
            && out.contains("decode")
            && out.contains("agent-"),
        "{out}"
    );
    assert!(
        out.contains("step ms p50 18.5 p95 18.5 max 18.5") && out.contains("since boot"),
        "{out}"
    );
    assert!(
        out.contains("white-whale:test @ 1ba724cea040") && out.contains("uptime 1h23m"),
        "{out}"
    );
    let (code, json) = ww_top(&["--json", "--base", &stub(ENGINE, None)]);
    assert_eq!(code, 0);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        v["derived"]["decode_tok_s"], 0.0,
        "generated_tokens present: identical samples, zero rate"
    );
    assert_eq!(v["derived"]["step_ms"], 18.5);
}
