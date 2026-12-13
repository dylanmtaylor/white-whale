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
                _ if !authed && path != "/health" => ("401 Unauthorized", "{}".to_string()),
                "/health" => ("200 OK", String::new()),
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
fn screen_pages_hide_proposed_panels_until_published() {
    let live_base = stub(LIVE, None);
    let (code, live) = ww_top(&["--screen", "150x50", "--base", &live_base]);
    assert_eq!(code, 0);
    assert!(
        live.contains("White Whale")
            && live.contains("Generation (decode) · tok/s")
            && live.contains("prompt (prefix) cache")
            && live.contains("7 Counters"),
        "{live}"
    );
    assert!(live.contains("not published by this engine"), "{live}");
    let (_, req) = ww_top(&["--screen", "150x50", "--page", "3", "--base", &live_base]);
    assert!(req.contains("requests[] is not in /metrics"), "{req}");
    let (_, steps) = ww_top(&["--screen", "150x50", "--page", "4b", "--base", &live_base]);
    assert!(steps.contains("not in /metrics (step_time_ms)"), "{steps}");

    let prop_base = stub(PROPOSED, None);
    let (code, prop) = ww_top(&["--screen", "150x56", "--base", &prop_base]);
    assert_eq!(code, 0);
    assert!(
        prop.contains("Active requests · ") && prop.contains("  0 more on page 3 (requests)"),
        "{prop}"
    );
    assert!(prop.contains("prompt (prefix) cache"), "{prop}");
    assert!(
        prop.contains("white-whale:latest @ 6c3a5e2") && prop.contains("up  1h23m"),
        "{prop}"
    );
    let (_, req) = ww_top(&["--screen", "150x56", "--page", "3", "--base", &prop_base]);
    assert!(
        req.contains(" requests 3 ") && req.contains("req-00000016"),
        "{req}"
    );
    assert!(
        req.contains("prefill") && req.contains("anthropic") && req.contains("65536/120034"),
        "{req}"
    );
    let (_, steps) = ww_top(&["--screen", "150x56", "--page", "4b", "--base", &prop_base]);
    assert!(
        steps.contains("18.40 ms") && steps.contains("since boot, idle interval"),
        "{steps}"
    );
}

#[test]
fn screen_renders_every_page() {
    let base = stub(ENGINE, None);
    let marks = [
        "Generation (decode) · tok/s",
        "decode step",
        "requests 2",
        "tokens per step",
        "GPU sampling is off",
        "prefix tier",
        "counters · 1–",
        "runtime flags · generation 0",
        "events ·",
    ];
    for (n, mark) in (1..=9).zip(marks) {
        let page = n.to_string();
        let (code, out) = ww_top(&["--screen", "120x40", "--page", &page, "--base", &base]);
        assert_eq!(code, 0, "page {n}: {out}");
        assert_eq!(out.lines().count(), 40, "page {n}");
        assert!(out.contains(mark), "page {n}: {mark}\n{out}");
        let (code, plain) = ww_top(&[
            "--screen",
            "120x40",
            "--page",
            &page,
            "--no-color",
            "--base",
            &base,
        ]);
        assert_eq!(code, 0);
        assert_eq!(plain.lines().count(), 40);
    }
    let (code, out) = ww_top(&["--screen", "120x40", "--page", "9", "--base", &base]);
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("events ·"), "page 9 is errors & events\n{out}");
    let (code, _) = ww_top(&["--screen", "120x40", "--page", "10", "--base", &base]);
    assert_eq!(code, 2, "--page takes 1 to 9");
    let (code, _) = ww_top(&["--screen", "120x40", "--page", "0", "--base", &base]);
    assert_eq!(code, 2);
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
        out.contains("White Whale") && (out.contains("7 Counters") || out.contains(" 7 ")),
        "{out}"
    );
}

#[test]
fn screen_renders_the_engine_serializer_sample() {
    let base = stub(ENGINE, None);
    let (code, out) = ww_top(&["--screen", "150x56", "--page", "3", "--base", &base]);
    assert_eq!(code, 0);
    assert!(out.contains(" requests 2 "), "{out}");
    assert!(
        out.contains("req_live")
            && out.contains("req_done")
            && out.contains("decode")
            && out.contains("agent-"),
        "{out}"
    );
    let (_, steps) = ww_top(&["--screen", "150x56", "--page", "4b", "--base", &base]);
    assert!(
        steps.contains("18.50 ms") && steps.contains("since boot, idle interval"),
        "{steps}"
    );
    let (_, out) = ww_top(&["--screen", "150x56", "--base", &base]);
    assert!(
        out.contains("white-whale:test @ 1ba724c") && out.contains("up  1h23m"),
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

/// A sidebar row at 120 columns, the same whatever the mode.
const SIDEBAR_TREE: &str = "  Prefix & restores";

/// The sidebar column of a 120-column frame (rows 0-15).
fn sidebar_tree(t: &str) -> Vec<String> {
    t.lines()
        .take(16)
        .map(|l| {
            l.chars()
                .take(19)
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

/// A 120-column frame without the sidebar.
fn without_sidebar(t: &str) -> String {
    let n = ww_top::ui::sidebar_width(120) as usize;
    t.lines()
        .map(|l| l.chars().skip(n).collect::<String>() + "\n")
        .collect()
}

#[test]
fn mode_sets_only_the_start_page() {
    let base = stub(ENGINE, None);
    let (code, user) = ww_top(&["--screen", "120x40", "--base", &base]);
    assert_eq!(code, 0);
    assert!(
        user.contains("Generation (decode) · tok/s"),
        "user mode starts on page 1\n{user}"
    );
    assert!(user.contains(SIDEBAR_TREE), "{user}");
    let (code, tuner) = ww_top(&["--screen", "120x40", "--mode", "tuner", "--base", &base]);
    assert_eq!(code, 0);
    assert!(
        tuner.contains("Engine   CONNECTED") && tuner.contains("decode by concurrency"),
        "tuner mode starts on page 2\n{tuner}"
    );
    assert!(
        sidebar_tree(&tuner) == sidebar_tree(&user),
        "same numeric footer in both modes\n{tuner}"
    );
    // --page wins over the mode's start page.
    let (_, p1) = ww_top(&[
        "--screen", "120x40", "--mode", "tuner", "--page", "1", "--base", &base,
    ]);
    assert!(p1.contains("Generation (decode) · tok/s"), "{p1}");
    let (code, _) = ww_top(&["--screen", "120x40", "--mode", "admin", "--base", &base]);
    assert_eq!(code, 2);
}

#[test]
fn screen_shows_the_first_whale_frame_with_or_without_animation() {
    let base = stub(ENGINE, None);
    let (code, plain) = ww_top(&["--screen", "120x40", "--base", &base]);
    assert_eq!(code, 0);
    let (code, still) = ww_top(&["--screen", "120x40", "--no-animation", "--base", &base]);
    assert_eq!(code, 0);
    let whale = ww_top::whale::frame(ww_top::whale::Style::Braille, 0);
    for out in [&plain, &still] {
        let page = without_sidebar(out);
        let first = page.lines().next().unwrap();
        assert!(first.starts_with(&format!(" {}", whale[0])), "{out}");
        assert!(!first.contains("White Whale"), "{out}");
        assert_eq!(
            out.matches("White Whale").count(),
            1,
            "the name once, at the top of the sidebar\n{out}"
        );
    }
    let (plain, still) = (without_sidebar(&plain), without_sidebar(&still));
    // Frames differ only in the sampled values; the whale field is the same.
    let field = |t: &str| -> Vec<String> {
        t.lines()
            .take(3)
            .map(|l| {
                l.chars()
                    .take(1 + ww_top::whale::field_w(ww_top::whale::Style::Braille))
                    .collect()
            })
            .collect()
    };
    assert_eq!(field(&plain), field(&still));
}

#[test]
fn whale_flag_picks_the_style() {
    let base = stub(ENGINE, None);
    let (code, out) = ww_top(&["--screen", "120x40", "--whale", "ascii", "--base", &base]);
    assert_eq!(code, 0);
    let w = ww_top::whale::frame(ww_top::whale::Style::Ascii, 0);
    assert!(
        without_sidebar(&out)
            .lines()
            .next()
            .unwrap()
            .starts_with(&format!(" {}", w[0])),
        "{out}"
    );
    let (code, _) = ww_top(&["--screen", "120x40", "--whale", "emoji", "--base", &base]);
    assert_eq!(code, 2);
}

#[test]
fn screen_page_with_subpage() {
    let base = stub(ENGINE, None);
    for (arg, want) in [
        ("4b", "histogram"),
        ("steps/speculation", "speculation"),
        ("6c", "expert cache"),
    ] {
        let (code, out) = ww_top(&["--screen", "120x40", "--page", arg, "--base", &base]);
        assert_eq!(code, 0, "{arg}");
        assert!(
            out.lines().next().unwrap().contains(&format!("▸ ")),
            "{arg}\n{out}"
        );
        assert!(out.contains(want), "{arg}\n{out}");
    }
    let (code, _) = ww_top(&["--screen", "120x40", "--page", "4z", "--base", &base]);
    assert_eq!(code, 2);
}

/// Serve `metrics` on `/metrics` (no key) and count the `GET /health` requests.
fn counting_stub(metrics: String) -> (String, std::sync::Arc<std::sync::atomic::AtomicUsize>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let hits = std::sync::Arc::new(AtomicUsize::new(0));
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let counter = hits.clone();
    std::thread::spawn(move || {
        for conn in l.incoming() {
            let Ok(mut s) = conn else { continue };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut first = String::new();
            let _ = r.read_line(&mut first);
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                    break;
                }
            }
            let (code, body) = match first.split_whitespace().nth(1).unwrap_or("") {
                "/health" => {
                    counter.fetch_add(1, Ordering::SeqCst);
                    ("200 OK", String::new())
                }
                "/metrics" => ("200 OK", metrics.clone()),
                "/v1/models" => ("200 OK", r#"{"data":[{"id":"m"}]}"#.to_string()),
                _ => ("404 Not Found", String::new()),
            };
            let _ = write!(
                s,
                "HTTP/1.1 {code}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (format!("http://{addr}"), hits)
}

/// `/metrics` `health` (v3) replaces the separate `GET /health` poll; an engine without it is still probed.
#[test]
fn health_from_metrics_skips_the_health_probe() {
    use std::sync::atomic::Ordering;
    use ww_top::client::{Client, Health};
    let (base, hits) = counting_stub(ENGINE.to_string());
    let mut c = Client::new(base, None, None);
    for _ in 0..2 {
        let h = c.sample().health.unwrap();
        assert!(h.ok() && h.via_metrics, "{h:?}");
        assert!(h.label().starts_with("200 OK in ") && h.label().ends_with("(in /metrics)"));
    }
    assert_eq!(hits.load(Ordering::SeqCst), 0, "no GET /health");

    let (base, hits) = counting_stub(LIVE.to_string());
    let mut c = Client::new(base, None, None);
    let h = c.sample().health.unwrap();
    assert!(h.ok() && !h.via_metrics, "{h:?}");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "fallback: GET /health");

    // The block itself: a non-200 status, `ok: false`, an absent or malformed block.
    let m = |h: serde_json::Value| serde_json::json!({ "health": h });
    let code = |v: serde_json::Value| Health::from_metrics(&m(v), 1.0).map(|h| (h.code, h.ok()));
    assert_eq!(
        code(serde_json::json!({"status": 200, "ok": true})),
        Some((Some(200), true))
    );
    assert_eq!(
        code(serde_json::json!({"status": 503, "ok": false})),
        Some((Some(503), false))
    );
    assert_eq!(
        code(serde_json::json!({"status": 200, "ok": false})),
        Some((Some(503), false))
    );
    assert_eq!(code(serde_json::json!({"ok": true})), None);
    assert_eq!(code(serde_json::json!("up")), None);
    assert_eq!(Health::from_metrics(&serde_json::json!({}), 1.0), None);
}
