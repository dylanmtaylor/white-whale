//! Page 2, the engine (tuner) summary (docs/dashboard.md, "Two audiences"): one screen of the numbers an engine
//! tuner checks before opening the detail pages. Internal names are fine here; `GLOSSARY` explains them in the
//! `?` overlay. Per-step values divide interval deltas by `Δbatch_steps`; without a previous sample they fall
//! back to totals since boot (marked "boot").
use crate::app::App;
use crate::client::GpuState;
use crate::metrics;
use crate::overview;
use crate::ui::{
    Kv, Section, draw_sections, fmt_bytes, fmt_dur, fmt_exact, fmt_num, kv, kv_section,
};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

/// Terms of the engine page, for the `?` overlay (shown when the overlay opens on page 2).
pub const GLOSSARY: [(&str, &str); 14] = [
    ("step", "one batched model pass (batch_steps)"),
    (
        "rows / step",
        "sequence x token rows the forward pass computes per step",
    ),
    (
        "tokens / step",
        "generated tokens per step per decoding request",
    ),
    (
        "C1 / Cn max",
        "highest decode tok/s with exactly 1 / n requests generating (since ww-top started or r)",
    ),
    (
        "round",
        "one speculation round = one step of a decoding request",
    ),
    (
        "learned / lookup",
        "drafter (MTP) proposals vs prompt/output n-gram lookup",
    ),
    ("gate truncation", "drafts cut short by the confidence gate"),
    (
        "fills",
        "expert uploads into the decode path (decode_expert_fills)",
    ),
    (
        "cold from cache/host",
        "missed experts served from the VRAM ring vs host RAM",
    ),
    (
        "grid / turn restore",
        "prefix restore at a grid row vs at the previous turn's end",
    ),
    (
        "own output / share",
        "restore of the request's own output / of a concurrent leader",
    ),
    (
        "clips",
        "turn restores clipped to the grid (prefix_grid.turn_clips)",
    ),
    (
        "hop wait",
        "time a TP hop (staging, tp, collect) waited for its peer",
    ),
    (
        "both busy",
        "nvidia-smi samples with both GPUs >= 50 % utilisation",
    ),
];

struct Ctx<'a> {
    app: &'a App,
}

impl Ctx<'_> {
    fn n(&self, k: &str) -> Option<f64> {
        self.app.metrics().and_then(|m| metrics::num(m, k))
    }
    fn d(&self, k: &str) -> Option<f64> {
        let p = self.app.prev_metrics().and_then(|p| metrics::num(p, k));
        metrics::delta(p, self.n(k))
    }
    /// `Δa / Δsteps` this interval, else `a / steps` since boot; with the window.
    fn per_step(&self, a: &str) -> Option<(f64, &'static str)> {
        if let Some(v) = metrics::ratio(self.d(a), self.d("batch_steps")) {
            return Some((v, ""));
        }
        metrics::ratio(self.n(a), self.n("batch_steps")).map(|v| (v, " (boot)"))
    }
    /// `Δa / Δb`, else `a / b` since boot.
    fn ratio(&self, a: &str, b: &str) -> Option<(f64, &'static str)> {
        if let Some(v) = metrics::ratio(self.d(a), self.d(b)) {
            return Some((v, ""));
        }
        metrics::ratio(self.n(a), self.n(b)).map(|v| (v, " (boot)"))
    }
    /// Change per minute over the last interval of the sum of `keys`.
    fn per_min(&self, keys: &[&str]) -> Option<f64> {
        let dt = self.app.dt()?;
        let mut sum = None;
        for k in keys {
            if let Some(v) = self.d(k) {
                sum = Some(sum.unwrap_or(0.0) + v);
            }
        }
        sum.map(|s| s / dt * 60.0)
    }
}

fn na() -> String {
    "n/a".into()
}

fn ms(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.2} ms")).unwrap_or_else(na)
}

fn num2((v, w): (f64, &str)) -> String {
    format!("{v:.2}{w}")
}

fn pct((v, w): (f64, &str)) -> String {
    format!("{:.1} %{w}", v * 100.0)
}

/// A gauge only for an interval value; a `(boot)` fallback stays plain (keeps the columns narrow).
trait LiveGauge {
    fn with_gauge_live(self, v: Option<(f64, &str)>) -> Self;
}

impl LiveGauge for crate::ui::Kv {
    fn with_gauge_live(self, v: Option<(f64, &str)>) -> Self {
        match v {
            Some((r, w)) if w.is_empty() => self.with_gauge(Some(r)),
            _ => self,
        }
    }
}

/// `key: NAME from /path/.env` as `NAME (.env)`; `--api-key`, `$NAME` and `none` as they are.
fn key_source(mode: &str) -> String {
    let s = mode.strip_prefix("key: ").unwrap_or(mode);
    match s.split_once(" from ") {
        Some((name, path)) => {
            let file = std::path::Path::new(path)
                .file_name()
                .map(|f| f.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string());
            format!("{name} ({file})")
        }
        None => s.to_string(),
    }
}

/// Counter paths that contain any of `needles` (lower case).
fn paths_with(app: &App, needles: &[&str]) -> Vec<String> {
    app.counter_rows()
        .into_iter()
        .map(|r| r.path)
        .filter(|p| {
            let l = p.to_ascii_lowercase();
            !l.starts_with("runtime_flags") && needles.iter().any(|n| l.contains(n))
        })
        .collect()
}

pub fn sections(app: &App) -> Vec<Section> {
    let th = app.theme;
    let c = Ctx { app };
    let mut secs = Vec::new();

    // Identity and health.
    let m = app.metrics();
    let text = |k: &str| m.and_then(|m| metrics::text(m, k)).map(str::to_string);
    secs.push(kv_section(
        "engine",
        vec![
            kv("engine", crate::ui::engine_name(app), th.bold()),
            kv(
                "image",
                text("image.label")
                    .or(text("build.image_label"))
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "revision",
                text("image.revision")
                    .or(text("build.revision"))
                    .map(|r| r.chars().take(12).collect())
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "uptime",
                app.uptime_s().map(fmt_dur).unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "boot",
                c.n("boot_time_s")
                    .map(|s| format!("{s:.1} s"))
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "/health",
                match app.health() {
                    Some(h) if h.ok() && h.via_metrics => "200 (in /metrics)".into(),
                    Some(h) if h.ok() => format!("200 in {:.1} ms", h.ms),
                    Some(h) => h
                        .code
                        .map(|c| c.to_string())
                        .or(h.error.clone())
                        .unwrap_or_else(na),
                    None => app.status().label(),
                },
                match app.health() {
                    Some(h) if h.ok() => th.ok(),
                    _ => th.err(),
                },
            ),
            // The key's source only, never its value; a file by its name (the full path is in `ww env`).
            kv("api key", key_source(&app.key_mode), th.dim()),
        ],
        th,
    ));
    secs.push(kv_section(
        "session totals",
        overview::session_totals(app),
        th,
    ));

    // Step time and its split.
    let stt = |k: &str| {
        metrics::ratio(c.d(&format!("step_timing.{k}")), c.d("step_timing.steps"))
            .or_else(|| metrics::ratio(c.n(&format!("step_timing.{k}")), c.n("step_timing.steps")))
    };
    let has_st = m.is_some_and(|m| m.get("step_timing").is_some());
    let st = |k: &str, unit: &str| {
        if has_st {
            stt(k).map(|v| format!("{v:.2}{unit}")).unwrap_or_else(na)
        } else {
            // One note row below says why (keeps the column narrow).
            "n/a".into()
        }
    };
    let gen_n = overview::generating(app).max(1) as f64;
    let of_max = |k: &str| metrics::ratio(c.n(k), c.n("step_time_ms.max"));
    secs.push(kv_section(
        "decode step",
        [
            // p50 / p95 / max as a bar triplet against the max.
            kv("p50", ms(c.n("step_time_ms.p50")), th.ok()).with_gauge(of_max("step_time_ms.p50")),
            kv("p95", ms(c.n("step_time_ms.p95")), th.accent())
                .with_gauge(of_max("step_time_ms.p95")),
            kv("max", ms(c.n("step_time_ms.max")), th.warn())
                .with_gauge(of_max("step_time_ms.max")),
            kv("forward / step", st("forward_ms_sum", " ms"), Style::new()),
            kv("draft / step", st("draft_ms_sum", " ms"), Style::new()),
            kv("finish / step", st("finish_ms_sum", " ms"), Style::new()),
            kv("rows / step", st("rows_sum", ""), Style::new()),
            kv("sessions / step", st("sessions_sum", ""), Style::new()),
            kv(
                "tokens / step",
                c.per_step("generated_tokens")
                    .map(|(v, w)| format!("{:.2}{w}", v / gen_n))
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "steps/s",
                app.derived
                    .steps_per_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "spec k multi / solo",
                match (c.n("spec_k"), c.n("spec_k_solo")) {
                    (Some(a), Some(b)) => format!("{a:.0} / {b:.0}"),
                    _ => na(),
                },
                Style::new(),
            ),
        ]
        .into_iter()
        .chain((!has_st).then(|| kv("split needs", "WW_STEP_TIMING=1".into(), th.dim())))
        .collect(),
        th,
    ));

    // Speculation per round.
    let acceptance = c.ratio("draft_accepted", "draft_proposed");
    let mut spec = vec![
        kv(
            "proposed / round",
            c.per_step("draft_proposed")
                .map(|(v, w)| format!("{:.2}{w}", v / gen_n))
                .unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "accepted / round",
            c.per_step("draft_accepted")
                .map(|(v, w)| format!("{:.2}{w}", v / gen_n))
                .unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "acceptance",
            acceptance.map(pct).unwrap_or_else(na),
            th.good(acceptance.map(|a| a.0)),
        )
        .with_gauge_live(acceptance),
    ];
    // Learned vs lookup since boot and the last step's split (`spec`, `/metrics` v3); older engines: any counter
    // named after a source, else `n/a`.
    let m = app.metrics();
    let boot: Vec<_> = metrics::SPEC_SOURCES
        .iter()
        .filter_map(|s| Some((*s, m.and_then(|m| metrics::spec_source(m, s, false))?)))
        .collect();
    let split = if boot.is_empty() {
        paths_with(app, &["lookup", "learned"])
    } else {
        Vec::new()
    };
    if !boot.is_empty() {
        for (s, c) in &boot {
            let a = c.acceptance();
            spec.push(
                kv(
                    &format!("{s} (boot)"),
                    format!(
                        "{}/{} {}",
                        fmt_num(c.accepted),
                        fmt_num(c.proposed),
                        a.map(|a| format!("{:.0} %", a * 100.0)).unwrap_or_else(na)
                    ),
                    th.good(a),
                )
                .with_gauge(a),
            );
        }
        let step: Vec<String> = metrics::SPEC_SOURCES
            .iter()
            .filter_map(|s| {
                let c = m.and_then(|m| metrics::spec_source(m, s, true))?;
                Some(format!(
                    "{s} {}/{}",
                    fmt_num(c.accepted),
                    fmt_num(c.proposed)
                ))
            })
            .collect();
        spec.push(kv(
            "last step",
            if step.is_empty() {
                na()
            } else {
                step.join(" · ")
            },
            Style::new(),
        ));
    } else if split.is_empty() {
        spec.push(kv("learned / lookup", "n/a (no metric)".into(), th.dim()));
    } else {
        for p in split {
            spec.push(kv(
                &p,
                c.n(&p).map(fmt_exact).unwrap_or_else(na),
                Style::new(),
            ));
        }
    }
    let gate = paths_with(app, &["gate", "trunc"]);
    if gate.is_empty() {
        spec.push(kv("gate truncations", "n/a (no metric)".into(), th.dim()));
    } else {
        for p in gate {
            spec.push(kv(
                &p,
                c.per_step(&p)
                    .map(num2)
                    .map(|v| v + " /step")
                    .unwrap_or_else(na),
                Style::new(),
            ));
        }
    }
    secs.push(kv_section("speculation", spec, th));

    // Expert cache.
    let cold_share = match (
        c.d("expert_cache.cold_from_cache"),
        c.d("expert_cache.cold_from_host"),
    ) {
        (Some(a), Some(b)) if a + b > 0.0 => Some((a / (a + b), "")),
        _ => metrics::ratio(
            c.n("expert_cache.cold_from_cache"),
            c.n("expert_cache.cold_from_cache")
                .zip(c.n("expert_cache.cold_from_host"))
                .map(|(a, b)| a + b),
        )
        .map(|v| (v, " (boot)")),
    };
    let hit = c
        .ratio("expert_cache.hits", "expert_cache.misses")
        .map(|(r, w)| (r / (1.0 + r), w));
    let ps = |k: &str| c.per_step(k).map(num2).unwrap_or_else(na);
    secs.push(kv_section(
        "expert cache (per step)",
        vec![
            kv("hits", ps("expert_cache.hits"), Style::new()),
            kv("misses", ps("expert_cache.misses"), Style::new()),
            kv(
                "fills",
                ps("decode_arena.decode_expert_fills"),
                Style::new(),
            ),
            kv("evictions", ps("expert_cache.evictions"), Style::new()),
            kv(
                "hit ratio",
                hit.map(pct).unwrap_or_else(na),
                th.good(hit.map(|h| h.0)),
            )
            .with_gauge_live(hit),
            kv(
                "cold from cache",
                cold_share.map(pct).unwrap_or_else(na),
                th.good(cold_share.map(|c| c.0)),
            )
            .with_gauge_live(cold_share),
            kv(
                "cold from host",
                cold_share
                    .map(|(v, w)| pct((1.0 - v, w)))
                    .unwrap_or_else(na),
                Style::new(),
            ),
            kv(
                "resident / capacity",
                match (
                    c.n("expert_cache.resident_experts"),
                    c.n("expert_cache.capacity"),
                ) {
                    (Some(a), Some(b)) => format!("{a:.0} / {b:.0}"),
                    _ => na(),
                },
                Style::new(),
            ),
        ],
        th,
    ));

    // Prefix restores per minute, by kind.
    let pm = |keys: &[&str]| {
        c.per_min(keys)
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(na)
    };
    let own: Vec<String> = paths_with(app, &["own_output"])
        .into_iter()
        .filter(|p| p.contains("restore"))
        .collect();
    let own_refs: Vec<&str> = own.iter().map(String::as_str).collect();
    secs.push(kv_section(
        "prefix restores / min",
        vec![
            kv(
                "grid",
                pm(&["prefix_grid.restores_grid", "prefix_grid.restores_pow2"]),
                Style::new(),
            ),
            kv(
                "last compute / prefix",
                pm(&[
                    "prefix_grid.restores_last_compute",
                    "prefix_grid.restores_last_prefix",
                ]),
                Style::new(),
            ),
            kv("turn", pm(&["prefix_grid.restores_turn"]), Style::new()),
            kv(
                "own output",
                if own_refs.is_empty() {
                    "n/a".into()
                } else {
                    pm(&own_refs)
                },
                Style::new(),
            ),
            kv("share", pm(&["prefix_share.restores"]), Style::new()),
            kv(
                "all (prefix tier)",
                pm(&["prefix_tier.restores"]),
                Style::new(),
            ),
            kv("turn clips", pm(&["prefix_grid.turn_clips"]), Style::new()),
            kv(
                "tokens reused / min",
                c.per_min(&["prefix_reused_tokens"])
                    .map(fmt_num)
                    .unwrap_or_else(na),
                Style::new(),
            ),
        ],
        th,
    ));

    // Prefill.
    let chunk_flags: Vec<(String, String)> = app
        .flag_rows()
        .into_iter()
        .filter(|f| f.name.contains("CHUNK"))
        .map(|f| (f.name, f.live))
        .collect();
    let mut pre = vec![
        kv(
            "prompt tok/s now",
            app.derived.prompt_tok_s.map(fmt_num).unwrap_or_else(na),
            Style::new(),
        ),
        // Since ww-top started or `r`, like the generation session max.
        kv(
            "session max",
            (app.prompt_max > 0.0)
                .then(|| fmt_num(app.prompt_max))
                .unwrap_or_else(na),
            th.series("prompt"),
        ),
        // Growth of the live sessions' context: misses requests that start and end between samples.
        kv(
            "ctx tok/s (est.)",
            app.derived.context_tok_s.map(fmt_num).unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "last prompt tok/s",
            overview::last_big_prompt(app)
                .map(|(_, _, r)| fmt_num(r.round()))
                .unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "last prompt",
            overview::last_big_prompt(app)
                .map(|(n, s, _)| format!("{} tok, {s:.2} s", fmt_num(n)))
                .unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "prefilling",
            c.n("prefilling").map(fmt_exact).unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "idle tool prefill",
            c.n("idle_tool_prefill_tokens")
                .map(fmt_exact)
                .unwrap_or_else(na),
            Style::new(),
        ),
    ];
    if chunk_flags.is_empty() {
        pre.push(kv("prompt chunk", "n/a (no metric)".into(), th.dim()));
    }
    for (k, v) in chunk_flags {
        pre.push(kv(
            &k,
            if v.is_empty() { "default".into() } else { v },
            Style::new(),
        ));
    }
    secs.push(kv_section("prefill", pre, th));

    // Hop / peer waits.
    let mut hops: Vec<Kv> = Vec::new();
    for h in ["staging", "tp", "collect"] {
        let us = format!("hop_fusion_{h}_wait_us");
        let n = format!("hop_fusion_{h}_waits");
        if c.n(&us).is_none() {
            continue;
        }
        let per_wait = c.ratio(&us, &n).map(|(v, w)| format!("{v:.1} us{w}"));
        let per_step = c
            .per_step(&us)
            .map(|(v, w)| format!("{:.2} ms{w}", v / 1000.0));
        hops.push(kv(
            &format!("{h} / wait"),
            per_wait.unwrap_or_else(na),
            Style::new(),
        ));
        hops.push(kv(
            &format!("{h} / step"),
            per_step.unwrap_or_else(na),
            Style::new(),
        ));
    }
    if hops.is_empty() {
        hops.push(kv("hop waits", "n/a (no metric)".into(), th.dim()));
    }
    secs.push(kv_section("hop / peer waits", hops, th));

    // GPUs.
    let mut g = Vec::new();
    match app.gpus() {
        GpuState::Ok(list) => {
            for x in list {
                g.push(
                    kv(
                        &format!("GPU{} busy", x.index),
                        x.util_pct.map(|u| format!("{u:.0} %")).unwrap_or_else(na),
                        th.ok(),
                    )
                    .with_gauge(x.util_pct.map(|u| u / 100.0)),
                );
                g.push(kv(
                    &format!("GPU{} VRAM", x.index),
                    x.mem_used_mib
                        .map(|m| fmt_bytes(m * 1024.0 * 1024.0))
                        .unwrap_or_else(na),
                    Style::new(),
                ));
            }
            // Both-busy share over the trend window of the sampled GPUs.
            let hist: Vec<_> = app.gpu_history.iter().take(2).collect();
            if hist.len() == 2 {
                let n = hist[0].1.len().min(hist[1].1.len());
                let both = (0..n)
                    .filter(|i| {
                        let a = &hist[0].1[hist[0].1.len() - n + i];
                        let b = &hist[1].1[hist[1].1.len() - n + i];
                        a.util_pct.unwrap_or(0.0) >= 50.0 && b.util_pct.unwrap_or(0.0) >= 50.0
                    })
                    .count();
                let r = (n > 0).then(|| both as f64 / n as f64);
                g.push(
                    kv(
                        "both busy",
                        r.map(|r| format!("{:.0} %, n={n}", r * 100.0))
                            .unwrap_or_else(na),
                        th.good(r),
                    )
                    .with_gauge(r),
                );
            }
        }
        GpuState::Err(e) => g.push(kv("nvidia-smi", e.clone(), th.warn())),
        GpuState::Disabled => g.push(kv("nvidia-smi", "off (--no-gpu)".into(), th.dim())),
    }
    secs.push(kv_section("GPUs", g, th));

    // Flags that differ from their boot (first-seen) value.
    let changed: Vec<_> = app
        .flag_rows()
        .into_iter()
        .filter(|f| f.changed())
        .collect();
    let mut fl = vec![kv(
        if app.flags_boot_known() {
            "changed since boot"
        } else {
            "changed since first seen"
        },
        format!("{}", changed.len()),
        if changed.is_empty() {
            th.ok()
        } else {
            th.warn()
        },
    )];
    for f in changed {
        fl.push(kv(
            &f.name,
            format!("{} -> {}", f.base.unwrap_or_default(), f.live),
            th.warn(),
        ));
    }
    if let Some(g) = c.n("runtime_flags_generation") {
        fl.push(kv("generation", format!("{g:.0}"), th.dim()));
    }
    secs.push(kv_section("runtime flags", fl, th));

    // Errors.
    let mut er = Vec::new();
    for (label, k) in [
        ("request errors", "request_errors.total"),
        ("http 5xx", "errors.http_5xx"),
        ("http 4xx", "errors.http_4xx"),
        ("OOM retries", "errors.oom_retries"),
        ("scratch fails", "scratch_recovery_failures"),
    ] {
        if let Some(v) = c.n(k) {
            er.push(kv(
                label,
                fmt_exact(v),
                if v > 0.0 && !label.starts_with("OOM") {
                    th.err()
                } else {
                    Style::new()
                },
            ));
        }
    }
    let xid = paths_with(app, &["xid"]);
    if xid.is_empty() {
        er.push(kv("Xid", "n/a (dmesg)".into(), th.dim()));
    }
    for p in xid {
        let v = c.n(&p).unwrap_or(0.0);
        er.push(kv(
            &p,
            fmt_exact(v),
            if v > 0.0 { th.err() } else { Style::new() },
        ));
    }
    secs.push(kv_section("errors", er, th));

    // Generation rate by concurrency: the aggregate rate now, the session maxima (since ww-top started or `r`)
    // per number of generating requests, C1 to C6 always, higher counts once seen. Shown first (`ORDER`).
    let gen_now = overview::generating(app);
    let mut by_n = vec![
        kv(
            "now",
            match app.derived.decode_tok_s {
                Some(v) => format!("{v:.1} ({gen_now} generating)"),
                None => na(),
            },
            crate::ui::decode_style(app),
        ),
        kv(
            "session max",
            (app.decode_max > 0.0)
                .then(|| format!("{:.1}", app.decode_max))
                .unwrap_or_else(na),
            th.series("decode"),
        ),
    ];
    for n in 1..=app.decode_max_by_n.len().max(6) {
        let val = match app.decode_max_at(n) {
            Some(v) if n == 1 => format!("{v:.1}"),
            Some(v) => format!("{v:.1} ({:.1} each)", v / n as f64),
            None => na(),
        };
        by_n.push(kv(&format!("C{n} max"), val, Style::new()));
    }
    secs.push(kv_section("decode by concurrency", by_n, th));
    // What people care about first (docs/dashboard.md, "What comes first"): decode, prefill, speculation, then
    // caches, hardware, configuration and bookkeeping; errors last.
    secs.sort_by_key(|s| {
        ORDER
            .iter()
            .position(|t| *t == s.title)
            .unwrap_or(ORDER.len())
    });
    secs
}

/// Page 2's section order, by title: decode, prefill, speculation, caches, hardware, flags, bookkeeping, errors.
/// `draw_sections` places the first section top-left, so the decode rates never need a scroll.
pub const ORDER: [&str; 12] = [
    "decode by concurrency",
    "decode step",
    "prefill",
    "speculation",
    "prefix restores / min",
    "expert cache (per step)",
    "GPUs",
    "hop / peer waits",
    "runtime flags",
    "session totals",
    "engine",
    "errors",
];

pub fn draw(f: &mut Frame, area: Rect, app: &App) {
    if app.metrics().is_none() {
        f.render_widget(
            Paragraph::new(Line::styled(
                format!("no /metrics sample yet: {}", app.status().label()),
                app.theme.dim(),
            )),
            area,
        );
        return;
    }
    draw_sections(f, area, sections(app), app);
}
