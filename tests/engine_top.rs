//! `white-whale top` (the ww-top dashboard inside the engine binary, docs/dashboard.md) against an
//! in-process HTTP stub serving a recorded `/metrics` sample. No GPU, CUDA context or model is touched.
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};

const SAMPLE: &str = include_str!("../ww-top/tests/fixtures/metrics-sample.json");

/// Serve `SAMPLE` on `/metrics`, 401 without `Bearer <key>`, until the test ends.
fn stub(key: &'static str) -> String {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    std::thread::spawn(move || {
        for conn in l.incoming() {
            let Ok(mut s) = conn else { continue };
            let mut r = BufReader::new(s.try_clone().unwrap());
            let mut first = String::new();
            let _ = r.read_line(&mut first);
            let mut authed = false;
            loop {
                let mut h = String::new();
                if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    if k.eq_ignore_ascii_case("authorization") && v.trim() == format!("Bearer {key}") {
                        authed = true;
                    }
                }
            }
            let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
            let (code, body) = match path.as_str() {
                _ if !authed => ("401 Unauthorized", "{}".to_string()),
                "/metrics" => ("200 OK", SAMPLE.to_string()),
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

/// Run the engine binary with `args` and no terminal (piped stdin/stdout, as `docker exec` without `-it`).
/// The key comes from the environment the way the engine container passes it (`LITELLM_MASTER_KEY`).
fn engine(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_white-whale"))
        .args(args)
        .env_remove("WW_API_KEY")
        .env_remove("DSV41_API_KEY")
        .env_remove("WW_BASE")
        .env_remove("WW_PORT")
        .env("LITELLM_MASTER_KEY", "container-key")
        .env("WW_ENV_FILE", "/nonexistent/engine-top-test.env")
        .env_remove("COLUMNS")
        .env_remove("LINES")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[test]
fn top_json_snapshot() {
    let base = stub("container-key");
    let (code, out, err) =
        engine(&["top", "--json", "--no-gpu", "--interval", "0.1", "--base", &base]);
    assert_eq!(code, 0, "{out}{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["status"], "CONNECTED");
    assert_eq!(v["engine"], "White Whale");
    assert_eq!(v["key_mode"], "key: $LITELLM_MASTER_KEY");
    assert!(v["counters"].as_array().unwrap().len() > 100);
    assert!(!out.contains("container-key"), "the key is never printed");
}

#[test]
fn top_screen_frame() {
    let base = stub("container-key");
    let (code, out, err) = engine(&[
        "top", "--screen", "120x40", "--no-gpu", "--interval", "0.1", "--base", &base,
    ]);
    assert_eq!(code, 0, "{err}");
    assert_eq!(out.lines().count(), 40, "{out}");
    // The sidebar tree lists the pages (`7 Counters`).
    assert!(out.contains("White Whale") && out.contains("7 Counters"), "{out}");
}

#[test]
fn top_without_terminal_prints_one_frame() {
    let base = stub("container-key");
    let (code, out, err) = engine(&["top", "--no-gpu", "--interval", "0.1", "--base", &base]);
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("no terminal") && err.contains("--screen 120x40"), "{err}");
    assert_eq!(out.lines().count(), 40);
    assert!(out.contains("White Whale"), "{out}");
}

#[test]
fn top_through_the_image_entrypoint_and_global_flags() {
    let base = stub("container-key");
    // `docker run <image> white-whale top ...`: the ENTRYPOINT is the binary, so its name is argv[1].
    for prefix in [&["white-whale", "top"][..], &["--model-dir", "/nonexistent", "top"][..]] {
        let mut args = prefix.to_vec();
        args.extend(["--json", "--no-gpu", "--interval", "0.1", "--base", &base]);
        let (code, out, err) = engine(&args);
        assert_eq!(code, 0, "{args:?}: {err}");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["status"], "CONNECTED");
    }
}

#[test]
fn top_help_and_errors_use_the_subcommand_name() {
    let (code, out, _) = engine(&["top", "--help"]);
    assert_eq!(code, 0);
    assert!(out.contains("white-whale top") && out.contains("--screen"), "{out}");
    let (code, _, err) = engine(&["top", "--interval", "0"]);
    assert_eq!(code, 2);
    assert!(err.contains("white-whale top: --interval"), "{err}");
    let (code, _, err) = engine(&["top", "--bogus"]);
    assert_eq!(code, 2, "{err}");
}

#[test]
fn engine_help_lists_top_and_engine_errors_unchanged() {
    let (code, out, _) = engine(&["--help"]);
    assert_eq!(code, 0);
    for sub in ["infer", "bench", "verify", "serve", "top"] {
        assert!(out.contains(sub), "{sub}: {out}");
    }
    let (code, _, err) = engine(&["nonsense"]);
    assert_eq!(code, 2, "{err}");
}
