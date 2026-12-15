// Builds without both native features (plain `cargo test`) leave the feature-only
// helpers, FFI declarations and probe constants unused. The production build
// (`--features recipe-prefill,flashinfer-prefill`) keeps dead_code enforced.
#![cfg_attr(
    not(all(feature = "recipe-prefill", feature = "flashinfer-prefill")),
    allow(dead_code)
)]
mod api;
mod attention;
mod chat;
mod copy_hide;
mod cuda_fault;
mod prompt_rebalance;
mod prefix_store;
mod decode_fuse;
mod decode_graph;
mod draft;
mod draft_attention;
mod engram;
mod env;
mod env_registry;
mod hop;
mod upload_stream;
mod model;
mod moe;
mod pack;
mod pdl;
mod prefix;
mod restore_timing;
mod runtime;
mod runtime_flags;
mod scratch_recovery;
mod step_watch;
mod swap;
mod think_style;
mod thinking_temperature;
// `pieces`, `byte_level`, `safe_split` and `corpus` serve the tests and benchmarks/micro/tokenizer-20261213.
#[allow(dead_code)]
mod tokenizer_fast;
mod tokenizer_mode;
mod weights;

use anyhow::{anyhow, ensure, Result};
use clap::{Parser, Subcommand};
use model::Model;
use serde::Deserialize;
use std::{
    ffi::OsString,
    path::PathBuf,
    process::{Command, ExitCode},
    time::Instant,
};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Standalone DeepSeek V4.1 Flash EXL3 text inference")]
struct Args {
    #[arg(long, global = true, default_value = "/mnt/models/dsv41-flash-1214-exl3")]
    model_dir: PathBuf,
    #[arg(
        long,
        visible_alias = "max-model-len",
        global = true,
        default_value_t = 16384
    )]
    max_context: usize,
    #[arg(long, global = true, default_value_t = 32)]
    chunk_size: usize,
    /// Choose the checkpoint's original or code-tuned DSpark drafter.
    #[arg(long, global = true, value_parser = ["none","released","code"])]
    drafter: Option<String>,
    /// Number of speculative tokens proposed per target verification.
    #[arg(long, global = true)]
    spec_k: Option<usize>,
    #[command(subcommand)]
    command: Action,
}
#[derive(Subcommand)]
enum Action {
    /// Generate a greedy continuation from a raw text prompt.
    Infer {
        prompt: String,
        #[arg(long, default_value_t = 16)]
        max_tokens: usize,
    },
    /// Measure first-token latency and steady single-stream decode on a repeatable raw prompt.
    Bench {
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = 6)]
        samples: usize,
        #[arg(default_value = "The first twenty prime numbers are 2, 3, 5, 7,")]
        prompt: String,
    },
    /// Compare greedy output IDs to saved tokens from the serving recipe.
    Verify {
        #[arg(default_value = "tests/reference.json")]
        fixture: PathBuf,
    },
    /// Serve the Anthropic Messages, OpenAI chat and OpenAI Responses APIs (API.md). A bearer
    /// token is required only when WW_API_KEY (or DSV41_API_KEY / LITELLM_MASTER_KEY) is set and
    /// nonempty; otherwise the server is open.
    Serve {
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8001)]
        port: u16,
        /// Served model id; same as WW_MODEL_ID (default "DeepSeek V4.1 Flash"). Kept for
        /// compatibility: the flag wins over WW_MODEL_ID when both are set.
        #[arg(long)]
        served_model_name: Option<String>,
    },
    /// Terminal dashboard for a running server (`GET /metrics` + nvidia-smi; no GPU or model needed).
    /// Same program as `ww-top`: `white-whale top --help` lists its flags (docs/dashboard.md).
    #[command(disable_help_flag = true)]
    Top {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<OsString>,
    },
}
#[derive(Deserialize)]
struct Fixture {
    prompt: String,
    ids: Vec<u32>,
    output_ids: Vec<u32>,
}
fn select_cards() -> Result<()> {
    if let Ok(value) = crate::env::var("CUDA_VISIBLE_DEVICES") {
        ensure!(
            value.split(',').count() == 2 && !value.split(',').any(|s| s.trim().is_empty()),
            "set CUDA_VISIBLE_DEVICES to the two inference GPU UUIDs"
        );
    } else {
        let q = Command::new("nvidia-smi")
            .args(["--query-gpu=name,uuid", "--format=csv,noheader"])
            .output()?;
        ensure!(q.status.success(), "nvidia-smi GPU inventory failed");
        let cards: Vec<String> = std::str::from_utf8(&q.stdout)?
            .lines()
            .filter_map(|l| l.split_once(','))
            .filter(|(n, _)| n.contains("RTX PRO 6000"))
            .map(|(_, u)| u.trim().to_owned())
            .collect();
        ensure!(
            cards.len() == 2,
            "set CUDA_VISIBLE_DEVICES to two inference GPU UUIDs"
        );
        std::env::set_var("CUDA_VISIBLE_DEVICES", cards.join(","));
    }
    check_inference_devices()
}
extern "C" {
    fn ds_check_inference_devices() -> std::ffi::c_int;
    fn ds_dense_error() -> *const std::ffi::c_char;
}
/// Exactly two visible devices, both RTX PRO 6000 Blackwell (sm_120), before any CUDA context exists
/// (docs/notes/portability-2026-12-09.md). Compose selects the host cards with `WW_GPUS`.
fn check_inference_devices() -> Result<()> {
    if unsafe { ds_check_inference_devices() } == 0 {
        return Ok(());
    }
    let why = unsafe { std::ffi::CStr::from_ptr(ds_dense_error()) }.to_string_lossy().into_owned();
    let show = |name: &str| crate::env::var(name).unwrap_or_else(|_| "unset".into());
    Err(anyhow!(
        "inference GPUs: {why}. Set WW_GPUS to the host indices or UUIDs (nvidia-smi -L) of exactly two \
         RTX PRO 6000 Blackwell GPUs (container NVIDIA_VISIBLE_DEVICES={}, CUDA_VISIBLE_DEVICES={})",
        show("NVIDIA_VISIBLE_DEVICES"),
        show("CUDA_VISIBLE_DEVICES"),
    ))
}
/// `white-whale top [flags]`: the ww-top dashboard (docs/dashboard.md), HTTP + optional nvidia-smi only.
/// Runs before anything touches CUDA, the environment or the model, so it works beside a running server.
fn top(rest: &[OsString]) -> ExitCode {
    ww_top::run(
        "white-whale top",
        std::iter::once(OsString::from("white-whale top")).chain(rest.iter().cloned()),
    )
}
/// `docker run <image> white-whale top`: the image's ENTRYPOINT is this binary, so the program's own name
/// arrives as the first argument. Drop it (no subcommand has that name) so `docker run <image> top` and
/// `docker run <image> white-whale top` (or `... white-whale serve ...`) both work.
fn strip_own_name(mut argv: Vec<OsString>) -> Vec<OsString> {
    let own = argv.get(1).and_then(|a| a.to_str()).is_some_and(|a| {
        matches!(a.rsplit('/').next(), Some("white-whale" | "ds4-flash-rs"))
    });
    if own {
        argv.remove(1);
    }
    argv
}
fn main() -> ExitCode {
    let argv = strip_own_name(std::env::args_os().collect());
    if argv.get(1).is_some_and(|a| a == "top") {
        return top(&argv[2..]);
    }
    // `/metrics` `boot_time_s` counts from here.
    api::mark_process_start();
    // First, while single-threaded: legacy-prefix flag names become `WW_*` (one line each).
    env::normalize_process_env();
    let args = Args::parse_from(argv);
    if let Action::Top { args: rest } = &args.command {
        // Global engine flags before `top` (`white-whale --model-dir X top`) are accepted and ignored.
        return top(rest);
    }
    // Same output and status as `fn main() -> anyhow::Result<()>`.
    match engine_main(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("Error: {e:?}");
            ExitCode::FAILURE
        }
    }
}
fn engine_main(args: Args) -> Result<()> {
    use std::io::Write;
    if let Some(name) = &args.drafter {
        std::env::set_var("WW_DRAFTER", name);
    }
    if let Some(k) = args.spec_k {
        std::env::set_var("WW_SPEC_K", k.to_string());
    }
    // Every WW_* value in its accepted form (integers, 0/1 switches, runtime flags, the native
    // table) before anything reads one; unknown names warn (WW_STRICT_ENV=1: fail).
    let strict = env::var("WW_STRICT_ENV").as_deref() == Ok("1");
    for line in env_registry::check_boot(strict).map_err(|e| anyhow!(e))? {
        eprintln!("{line}");
    }
    // `WW_CUBLAS_WORKSPACE_MIB`: set the cuBLAS pool variable while the
    // process is still single-threaded (Runtime::open repeats it as a no-op).
    runtime::dense_contexts::configure_cublas_pool()?;
    // Read the API settings (model id, aliases, optional key) before loading weights.
    let api_config = match &args.command {
        Action::Serve { served_model_name, .. } => Some(api::ApiConfig::from_env(served_model_name.clone())?),
        _ => None,
    };
    // Before anything arms the runtime flag store: an open server keeps /admin/flags off
    // unless WW_ADMIN_FLAGS=1 is explicit.
    if let Some(config) = &api_config {
        runtime_flags::set_open_server(config.key.is_none());
    }
    // Before the bind: `select_cards` may set CUDA_VISIBLE_DEVICES, which must happen while the
    // process is still single-threaded (the bind starts Tokio's worker threads; review F6).
    select_cards()?;
    // Ops review M7: bind the port before the model load, so a taken port fails in about a second
    // (after the card check) instead of after the load; until `api::serve` takes over, GET /health
    // answers 503 `starting`.
    let startup = match &args.command {
        Action::Serve { host, port, .. } => Some(api::Startup::bind(&format!("{host}:{port}"))?),
        _ => None,
    };
    let tok =
        Tokenizer::from_file(args.model_dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
    let t = Instant::now();
    let mut model = Model::open(
        &args.model_dir,
        &tok,
        [0, 1],
        args.max_context,
        args.chunk_size,
    )?;
    eprintln!("Opened checkpoint in {:.2}s", t.elapsed().as_secs_f64());
    match args.command {
        Action::Top { .. } => unreachable!("handled before CUDA setup"),
        Action::Serve { .. } => api::serve(
            model,
            tok,
            startup.expect("bound for serve"),
            api_config.expect("read for serve"),
        ),
        Action::Infer { prompt, max_tokens } => {
            let input = tok.encode(prompt, false).map_err(|e| anyhow!("{e}"))?;
            let mut ids = Vec::new();
            let start = Instant::now();
            let n = model.generate(input.get_ids(), max_tokens, 0., |id| {
                ids.push(id);
                true
            })?;
            let text = tok.decode(&ids, false).map_err(|e| anyhow!("{e}"))?;
            writeln!(std::io::stdout(), "{text}")?;
            eprintln!(
                "{n} output tokens in {:.3}s including prefill",
                start.elapsed().as_secs_f64()
            );
            Ok(())
        }
        Action::Bench {
            prompt,
            max_tokens,
            samples,
        } => {
            ensure!(
                (1..=100).contains(&samples) && max_tokens >= 2,
                "bench needs 1–100 samples and at least two tokens per sample"
            );
            let ids = tok
                .encode(prompt.as_str(), false)
                .map_err(|e| anyhow!("{e}"))?;
            let mut rates = vec![];
            let mut records = vec![];
            let mut baseline = vec![];
            for run in 0..=samples {
                let start = Instant::now();
                let mut tokens = vec![];
                let mut times = vec![];
                model.generate(ids.get_ids(), max_tokens, 0., |id| {
                    tokens.push(id);
                    times.push(Instant::now());
                    true
                })?;
                ensure!(times.len() >= 2, "model emitted fewer than two tokens");
                if run == 0 {
                    baseline = tokens.clone();
                } else {
                    ensure!(tokens == baseline, "greedy output changed across runs");
                }
                let rate = (times.len() - 1) as f64
                    / times.last().unwrap().duration_since(times[0]).as_secs_f64();
                let ttft = times[0].duration_since(start).as_secs_f64();
                if run > 0 {
                    rates.push(rate);
                }
                records.push(serde_json::json!({"warmup":run==0,"visible_tokens":times.len(),"ttft_s":ttft,"decode_tok_s":rate}));
            }
            rates.sort_by(f64::total_cmp);
            let median = (rates[(rates.len() - 1) / 2] + rates[rates.len() / 2]) / 2.;
            let continuation = tok.decode(&baseline, false).map_err(|e| anyhow!("{e}"))?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &serde_json::json!({"prompt":prompt,"prompt_tokens":ids.len(),"continuation":continuation,"runs":records,"median_decode_tok_s":median})
                )?
            );
            Ok(())
        }
        Action::Verify { fixture } => {
            let fixtures: Vec<Fixture> = serde_json::from_reader(std::fs::File::open(fixture)?)?;
            ensure!(!fixtures.is_empty(), "empty fixture");
            let mut matches = 0;
            for f in &fixtures {
                let encoded = tok
                    .encode(f.prompt.as_str(), false)
                    .map_err(|e| anyhow!("{e}"))?;
                ensure!(
                    encoded.get_ids() == f.ids,
                    "tokenizer disagrees on {:?}",
                    f.prompt
                );
                let mut got = vec![];
                let mut times = vec![];
                let start = Instant::now();
                let n = model.generate(&f.ids, f.output_ids.len(), 0., |id| {
                    got.push(id);
                    times.push(Instant::now());
                    true
                })?;
                if n > got.len() {
                    got.push(1);
                }
                let elapsed = start.elapsed().as_secs_f64();
                let speed = if times.len() > 1 {
                    (times.len() - 1) as f64
                        / times.last().unwrap().duration_since(times[0]).as_secs_f64()
                } else {
                    0.
                };
                println!(
                    "{:?} expected {:?} generated {:?} ({elapsed:.2}s, {speed:.2} decode tok/s)",
                    f.prompt, f.output_ids, got
                );
                matches += usize::from(got == f.output_ids);
            }
            ensure!(
                matches == fixtures.len(),
                "{matches}/{} exact continuations",
                fixtures.len()
            );
            Ok(())
        }
    }
}
#[cfg(test)]
mod cli_tests {
    use super::*;
    use clap::CommandFactory;

    fn os(args: &[&str]) -> Vec<OsString> {
        args.iter().map(OsString::from).collect()
    }

    #[test]
    fn own_name_is_dropped_once() {
        let s = |a: &[&str]| strip_own_name(os(a));
        assert_eq!(
            s(&["/usr/local/bin/white-whale", "white-whale", "top"]),
            os(&["/usr/local/bin/white-whale", "top"])
        );
        assert_eq!(
            s(&["white-whale", "/usr/local/bin/white-whale", "serve"]),
            os(&["white-whale", "serve"])
        );
        assert_eq!(s(&["white-whale", "ds4-flash-rs", "verify"]), os(&["white-whale", "verify"]));
        assert_eq!(
            s(&["white-whale", "serve", "--port", "8001"]),
            os(&["white-whale", "serve", "--port", "8001"])
        );
        assert_eq!(s(&["white-whale"]), os(&["white-whale"]));
    }

    #[test]
    fn engine_cli_unchanged_and_top_listed() {
        Args::command().debug_assert();
        let a = Args::try_parse_from(["white-whale", "serve", "--port", "8123", "--max-context", "4096"])
            .unwrap();
        assert_eq!(a.max_context, 4096);
        assert!(matches!(a.command, Action::Serve { port: 8123, .. }));
        let a = Args::try_parse_from(["white-whale", "--max-model-len", "9", "infer", "hi"]).unwrap();
        assert_eq!(a.max_context, 9);
        assert!(matches!(a.command, Action::Infer { max_tokens: 16, .. }));
        // `top` takes every following argument verbatim, including flags clap would otherwise own.
        let a = Args::try_parse_from(["white-whale", "--model-dir", "/x", "top", "--json", "--help"])
            .unwrap();
        match a.command {
            Action::Top { args } => assert_eq!(args, os(&["--json", "--help"])),
            _ => panic!("expected top"),
        }
        let help = Args::command().render_help().to_string();
        assert!(help.contains("top"), "{help}");
    }
}
