// CPU micro-benchmark for code review M14 (docs/notes/code-review-ops-2026-12-13.md): the cost of one
// `crate::env::var` read before and after the change, of a cached OnceLock switch, and of an eager
// `format!` stage text. Standalone: it compiles the engine's src/env.rs (std-only) by path.
//
//   rustc -O --edition 2021 benchmarks/micro/env-read-cost-20261213.rs -o /tmp/env-read-cost
//   /tmp/env-read-cost benchmarks/harness/production.env
//
// The production settings are exported first: getenv scans the whole environment, so its size matters.
#[path = "../../src/env.rs"]
mod env;

use std::hint::black_box;
use std::sync::OnceLock;
use std::time::Instant;

fn time(label: &str, n: u32, mut f: impl FnMut(u32)) -> f64 {
    for i in 0..n / 10 {
        f(i);
    }
    let t = Instant::now();
    for i in 0..n {
        f(i);
    }
    let ns = t.elapsed().as_nanos() as f64 / n as f64;
    println!("{label:<62} {ns:>8.1} ns");
    ns
}

/// The read as it was before 2026-12-13 (`env::var_os`): resolve both spellings (two getenv
/// calls and the legacy name's `format!`), then `report`, whose `message` formats the legacy
/// name again before finding nothing to log.
fn old_read(name: &str) -> bool {
    let r = env::resolve(name, |n| std::env::var_os(n));
    black_box(env::message(name, r.source));
    r.value.and_then(|v| v.into_string().ok()).as_deref() == Some("1")
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: env-read-cost <production.env>");
    let text = std::fs::read_to_string(path).unwrap();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        if let Some((k, v)) = l.split_once('=') {
            std::env::set_var(k, v);
        }
    }
    println!("environment: {} variables", std::env::vars_os().count());
    const N: u32 = 2_000_000;
    let old_unset = time("before: crate::env::var, unset name (WW_ACT_TRACE)", N, |_| {
        black_box(old_read(black_box("WW_ACT_TRACE")));
    });
    time("before: crate::env::var, set name (WW_Y_BF16)", N, |_| {
        black_box(old_read(black_box("WW_Y_BF16")));
    });
    env::normalize_process_env();
    let new_unset = time("after normalisation: crate::env::var, unset name", N, |_| {
        black_box(env::var(black_box("WW_ACT_TRACE")).as_deref() == Ok("1"));
    });
    time("after normalisation: crate::env::var, set name", N, |_| {
        black_box(env::var(black_box("WW_Y_BF16")).as_deref() == Ok("1"));
    });
    static ON: OnceLock<bool> = OnceLock::new();
    let cached = time("OnceLock switch (runtime::act_trace_on, debug_sync_on)", N, |_| {
        black_box(*ON.get_or_init(|| env::var("WW_ACT_TRACE").as_deref() == Ok("1")));
    });
    let eager = time("eager format!(\"moe layer {layer} rows {rows}\")", N, |i| {
        let layer = i % 40;
        black_box(format!("moe layer {layer} rows {}", black_box(6)));
    });
    let lazy = time("lazy stage text, switch off (the closure never runs)", N, |i| {
        let layer = i % 40;
        if *ON.get().unwrap() {
            black_box(format!("moe layer {layer} rows {}", black_box(6)));
        }
    });
    // The decode layer loop (src/batch.rs): 40 layers x (2 reads: WW_ACT_TRACE, then WW_DEBUG_SYNC)
    // and 5 stage strings per layer (attention debug_sync + trace_act, moe debug_sync + trace_act,
    // residual trace_act). The draft step (src/confidence.rs Gate, src/draft.rs): 6 reads.
    let (reads, strings, draft) = (80.0, 200.0, 6.0);
    let before = reads * old_unset + strings * eager;
    let after = reads * cached + strings * lazy;
    println!("decode layer loop per step: before {:.1} us, after {:.2} us", before / 1e3, after / 1e3);
    println!("draft step: before {:.1} us, after {:.3} us", draft * old_unset / 1e3, draft * cached / 1e3);
    println!("any other read after normalisation: {:.0} ns saved per read", old_unset - new_unset);
}
