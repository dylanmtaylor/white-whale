//! Pages 3–9 (docs/dashboard.md, "Pages"). Layout helpers live in `ui.rs`, pages 1 and 2 in `overview.rs` and `tuner.rs`.
use crate::app::{App, Level, event_level};
use crate::client::GpuState;
use crate::metrics::{self, CounterRow};
use crate::theme::Theme;
use crate::ui::{
    Col, Kv, REQ_COLS, Section, TRow, col, draw_sections, fmt_bytes, fmt_dur, fmt_exact, fmt_hms,
    fmt_num, fmt_opt, gauge, is_bytes, kv, kv_section, line_w, now_s, pad, panel, pick, req_cell,
    spark, table, temp_style, tw,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Wrap};
use serde_json::Value;

fn no_metrics(f: &mut Frame, area: Rect, app: &App, title: &str) -> bool {
    if app.metrics().is_some() {
        return false;
    }
    f.render_widget(
        Paragraph::new(Line::styled(
            format!("no /metrics sample yet: {}", app.status().label()),
            app.theme.dim(),
        ))
        .block(panel(app.theme, title)),
        area,
    );
    true
}

// ---------------------------------------------------------------- 2 requests

/// Value of one request field for the details pane.
fn field_text(v: &Value) -> String {
    match v {
        Value::Null => "-".into(),
        Value::Number(n) => n.as_f64().map(fmt_exact).unwrap_or_else(|| n.to_string()),
        Value::String(s) => s.clone(),
        Value::Bool(b) => b.to_string(),
        other => other.to_string(),
    }
}

/// `key value` pairs laid out column-major in as many columns as fit `width`.
fn pairs_lines(pairs: &[(String, String)], width: usize, th: Theme) -> Vec<Line<'static>> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let kw = pairs.iter().map(|(k, _)| tw(k)).max().unwrap_or(0);
    let vw = pairs.iter().map(|(_, v)| tw(v)).max().unwrap_or(0);
    let cw = kw + 2 + vw;
    let ncols = ((width + 4) / (cw + 4)).max(1);
    let nrows = pairs.len().div_ceil(ncols);
    (0..nrows)
        .map(|r| {
            let mut spans = Vec::new();
            for c in 0..ncols {
                let Some((k, v)) = pairs.get(c * nrows + r) else {
                    break;
                };
                if c > 0 {
                    spans.push(Span::raw("    "));
                }
                spans.push(Span::styled(pad(k, kw, false), th.dim()));
                spans.push(Span::raw("  "));
                spans.push(Span::raw(pad(v, vw, false)));
            }
            Line::from(spans)
        })
        .collect()
}

pub fn requests(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    if no_metrics(f, area, app, " requests ") {
        return;
    }
    if app.metrics().and_then(metrics::requests).is_none() {
        f.render_widget(
            Paragraph::new(Line::styled(
                "requests[] is not in /metrics (an engine without the dashboard schema)",
                th.dim(),
            ))
            .block(panel(th, " requests ")),
            area,
        );
        return;
    }
    let rows = app.request_rows();
    let now = now_s(app);
    let sel = app.req_sel.min(rows.len().saturating_sub(1));
    let w = area.width.saturating_sub(2) as usize;

    // Details pane of the selected row: every field, plus the derived acceptance and age.
    let mut pairs: Vec<(String, String)> = Vec::new();
    if let Some(r) = rows.get(sel) {
        if let Some(o) = r.as_object() {
            for (k, v) in o {
                pairs.push((k.clone(), field_text(v)));
            }
        }
        let n = |k: &str| r.get(k).and_then(Value::as_f64);
        if let (Some(a), Some(p)) = (n("accepted_draft_tokens"), n("proposed_draft_tokens")) {
            let pct = metrics::ratio(Some(a), Some(p))
                .map(|x| format!(" ({:.1}%)", x * 100.0))
                .unwrap_or_default();
            pairs.push((
                "draft accepted/proposed".into(),
                format!("{a:.0}/{p:.0}{pct}"),
            ));
        }
        // `restore_kind` / `restore_label` / `restore_rows` (`/metrics` v3) are among the fields above; an older
        // engine's restored row says the kind is unknown rather than leaving it out.
        if r.get("restore_kind").is_none() && n("restored_prefix_tokens").is_some_and(|t| t > 0.0) {
            pairs.push(("restore_kind".into(), "n/a (no metric)".into()));
        }
        pairs.push(("age".into(), req_cell(r, 10, now)));
        pairs.push((
            "avg tok/s".into(),
            crate::app::request_avg_tok_s(r, now)
                .map(|v| format!("{v:.1} (generated / time since first token)"))
                .unwrap_or_else(|| "n/a (no finished_at / ttft_ms yet)".into()),
        ));
    }
    let details = pairs_lines(&pairs, w, th);
    let details_h = if rows.is_empty() {
        0
    } else if app.req_open {
        // Enter: the details take the content area; the table keeps its title row and the selected row.
        area.height.saturating_sub(4)
    } else {
        (details.len() as u16 + 2).min(area.height / 2)
    };
    let [ta, da] =
        Layout::vertical([Constraint::Min(4), Constraint::Length(details_h)]).areas(area);

    let cols: Vec<Col> = REQ_COLS.iter().map(|(h, r)| col(h, *r)).collect();
    let view = ta.height.saturating_sub(3) as usize;
    app.viewport.set(view.max(1));
    let off = if sel >= view { sel + 1 - view } else { 0 };
    let trows: Vec<TRow> = rows
        .iter()
        .map(|r| {
            let phase = req_cell(r, 2, now);
            let mut cells: Vec<(String, Option<Style>)> = (0..REQ_COLS.len())
                .map(|i| (req_cell(r, i, now), None))
                .collect();
            // tok/s: live for generating rows, the average for done rows (see App::request_speed).
            cells[6].0 = app
                .request_speed(r, now)
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into());
            cells[2].1 = Some(th.phase(&phase));
            TRow {
                cells,
                style: if metrics::finished_phase(&phase) {
                    th.dim()
                } else {
                    Style::new()
                },
            }
        })
        .collect();
    let t = table(&cols, &trows, w, 1, app.req_hscroll, Some(sel), th);
    app.req_hscroll_max.set(t.hmax);
    t.heads.iter().for_each(|h| crate::ui::note_label(h));
    let mut lines = vec![t.lines[0].clone()];
    lines.extend(t.lines.into_iter().skip(1 + off).take(view));
    if rows.is_empty() {
        lines.push(Line::styled("no requests yet", th.dim()));
    }
    let side = match (t.hidden_left, t.hidden_right) {
        (0, 0) => String::new(),
        (l, r) => format!(" · h/l columns ({l} left, {r} right)"),
    };
    let n = rows.len();
    let pos = if n == 0 { 0 } else { sel + 1 };
    let title = pick(
        &[
            format!(
                " requests {n} · sort {} (o) · row {pos}/{n} (↑/↓, Enter details){side} ",
                app.req_sort.label()
            ),
            format!(" requests {n} · sort {} (o){side} ", app.req_sort.label()),
            format!(" requests {n}{side} "),
            format!(" requests {n} "),
        ],
        ta.width,
    )
    .unwrap_or_default();
    f.render_widget(Paragraph::new(lines).block(panel(th, &title)), ta);
    if details_h > 0 {
        let id = rows
            .get(sel)
            .and_then(|r| r.get("id"))
            .and_then(Value::as_str)
            .unwrap_or("?");
        let title = pick(
            &[
                if app.req_open {
                    format!(" request {id} · all fields · Esc closes ")
                } else {
                    format!(" request {id} · all fields · Enter opens ")
                },
                format!(" request {id} · all fields "),
                " request ".into(),
            ],
            da.width,
        )
        .unwrap_or_default();
        f.render_widget(Paragraph::new(details).block(panel(th, &title)), da);
    }
}

// ---------------------------------------------------------------- 3 steps & speculation

/// `Δa / Δb` over the last interval when `b` moved, else `a / b` since boot, with the window name.
fn per(app: &App, a: &str, b: &str) -> Option<(f64, &'static str)> {
    let m = app.metrics()?;
    let p = app.prev_metrics();
    let d = |k: &str| metrics::delta(p.and_then(|p| metrics::num(p, k)), metrics::num(m, k));
    if let Some(x) = metrics::ratio(d(a), d(b)) {
        return Some((x, "interval"));
    }
    metrics::ratio(metrics::num(m, a), metrics::num(m, b)).map(|x| (x, "since boot"))
}

/// Bucket labels `< 5 ms`, `5–10 ms`, ..., `>= 500 ms` of upper bounds `bounds` (+ the open bucket).
pub fn bucket_labels(bounds: &[f64]) -> Vec<String> {
    let mut v = Vec::new();
    for (i, b) in bounds.iter().enumerate() {
        v.push(if i == 0 {
            format!("< {} ms", fmt_num(*b))
        } else {
            format!("{}–{} ms", fmt_num(bounds[i - 1]), fmt_num(*b))
        });
    }
    if let Some(last) = bounds.last() {
        v.push(format!(">= {} ms", fmt_num(*last)));
    }
    v
}

fn histogram_section(app: &App) -> Section {
    let th = app.theme;
    let Some(m) = app.metrics() else {
        return kv_section("step time histogram", vec![], th);
    };
    let Some((bounds, interval)) = metrics::histogram_delta(app.prev_metrics(), m) else {
        return Section {
            title: "step time histogram".into(),
            lines: vec![Line::styled("not in /metrics (step_time_ms)", th.dim())],
        };
    };
    let total = metrics::histogram_delta(None, m)
        .map(|(_, c)| c)
        .unwrap_or_default();
    let idle = interval.iter().all(|c| *c == 0.0);
    let shown = if idle { &total } else { &interval };
    let sum: f64 = shown.iter().sum();
    let max = shown.iter().copied().fold(0.0f64, f64::max);
    let labels = bucket_labels(&bounds);
    // The buckets holding p50 and p95.
    let bucket_of =
        |v: Option<f64>| v.map(|v| bounds.iter().position(|b| v < *b).unwrap_or(bounds.len()));
    let p50 = bucket_of(metrics::num(m, "step_time_ms.p50"));
    let p95 = bucket_of(metrics::num(m, "step_time_ms.p95"));
    let cols = [
        col("bucket", false),
        col("interval", true),
        col("since boot", true),
        col("share", true),
        col("distribution", false),
        col("mark", false),
    ];
    let rows: Vec<TRow> = labels
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let c = shown.get(i).copied().unwrap_or(0.0);
            let bar = if max > 0.0 {
                "█".repeat(((c / max) * 20.0).round() as usize)
            } else {
                String::new()
            };
            let mark = match (p50 == Some(i), p95 == Some(i)) {
                (true, true) => "p50 p95",
                (true, false) => "p50",
                (false, true) => "p95",
                _ => "",
            };
            TRow {
                cells: vec![
                    (l.clone(), None),
                    (fmt_exact(interval.get(i).copied().unwrap_or(0.0)), None),
                    (fmt_exact(total.get(i).copied().unwrap_or(0.0)), None),
                    (
                        if sum > 0.0 {
                            format!("{:.0}%", c / sum * 100.0)
                        } else {
                            "-".into()
                        },
                        None,
                    ),
                    (format!("{bar:<20}"), Some(th.bar())),
                    (mark.into(), Some(th.marker())),
                ],
                style: if c == 0.0 { th.dim() } else { Style::new() },
            }
        })
        .collect();
    Section {
        title: format!(
            "step time histogram ({})",
            if idle {
                "since boot, idle interval"
            } else {
                "last interval"
            }
        ),
        lines: table(&cols, &rows, 200, 0, 0, None, th).lines,
    }
}

pub fn steps(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    if no_metrics(f, area, app, " steps ") {
        return;
    }
    let m = app.metrics().unwrap();
    let n = |p: &str| metrics::num(m, p);
    let ms = |v: Option<f64>| {
        v.map(|x| format!("{x:.2} ms"))
            .unwrap_or_else(|| "n/a".into())
    };
    let d = &app.derived;
    // Subpages: 4a speculation (tokens, speculation counters), 4b timing (step time, histogram, split, queue,
    // decode history).
    //
    // speculation counters).
    let timing = app.sub == 1;
    let mut secs = Vec::new();

    let p95 = n("step_time_ms.p95");
    let max_style = match (n("step_time_ms.max"), p95) {
        (Some(mx), Some(p)) if mx > 2.0 * p => th.warn(),
        _ => Style::new(),
    };
    secs.push(kv_section(
        "step time (rolling window)",
        vec![
            kv("p50", ms(n("step_time_ms.p50")), th.ok()),
            kv("p95", ms(p95), Style::new()),
            kv("max", ms(n("step_time_ms.max")), max_style),
            kv("mean", ms(n("step_time_ms.mean")), Style::new()),
            kv(
                "forward p50",
                ms(n("step_time_ms.forward_ms_p50")),
                Style::new(),
            ),
            kv(
                "forward p95",
                ms(n("step_time_ms.forward_ms_p95")),
                Style::new(),
            ),
            kv(
                "window",
                match (
                    n("step_time_ms.steps_in_window"),
                    n("step_time_ms.window_steps"),
                ) {
                    (Some(a), Some(b)) => format!("{a:.0} of {b:.0} steps"),
                    _ => "n/a".into(),
                },
                th.dim(),
            ),
        ],
        th,
    ));
    secs.push(histogram_section(app));
    let mut spec_secs = Vec::new();

    let split = if m.get("step_timing").is_some() {
        let one = |k: &str, unit: &str| {
            per(app, &format!("step_timing.{k}"), "step_timing.steps")
                .map(|(v, w)| (format!("{v:.2}{unit}"), w))
        };
        let mut rows = Vec::new();
        let mut window = "n/a";
        // The draft / forward / finish times as shares of their sum (a stacked split read top to bottom).
        let part =
            |k: &str| per(app, &format!("step_timing.{k}"), "step_timing.steps").map(|x| x.0);
        let parts = ["draft_ms_sum", "forward_ms_sum", "finish_ms_sum"].map(part);
        let total: f64 = parts.iter().flatten().sum();
        for (label, key, unit) in [
            ("draft per step", "draft_ms_sum", " ms"),
            ("forward per step", "forward_ms_sum", " ms"),
            ("finish per step", "finish_ms_sum", " ms"),
            ("rows per step", "rows_sum", ""),
            ("sessions per step", "sessions_sum", ""),
            ("draft tokens per step", "draft_tokens_sum", ""),
        ] {
            let (v, w) = one(key, unit).unwrap_or_else(|| ("n/a".into(), "n/a"));
            window = w;
            let colour = match key {
                "draft_ms_sum" => th.color(ratatui::style::Color::Magenta),
                "forward_ms_sum" => th.color(ratatui::style::Color::Green),
                "finish_ms_sum" => th.color(ratatui::style::Color::Cyan),
                _ => Style::new(),
            };
            let row = kv(label, v, colour);
            rows.push(if unit == " ms" && total > 0.0 {
                row.with_gauge(part(key).map(|x| x / total))
            } else {
                row
            });
        }
        rows.push(kv("window", window.into(), th.dim()));
        kv_section("forward / draft / finish (WW_STEP_TIMING)", rows, th)
    } else {
        Section {
            title: "forward / draft / finish".into(),
            lines: vec![Line::styled(
                "not in /metrics (step_timing needs WW_STEP_TIMING=1)",
                th.dim(),
            )],
        }
    };
    secs.push(split);

    let tok_step = per(app, "generated_tokens", "batch_steps");
    spec_secs.push(kv_section(
        "tokens",
        vec![
            kv(
                "decode tok/s",
                fmt_opt(d.decode_tok_s, ""),
                th.series("decode"),
            ),
            kv(
                "prompt tok/s",
                fmt_opt(app.prompt_tok_s_recent(), ""),
                th.series("prompt"),
            ),
            kv(
                "prompt session max",
                fmt_opt((app.prompt_max > 0.0).then_some(app.prompt_max), ""),
                th.series("prompt"),
            ),
            kv("steps/s", fmt_opt(d.steps_per_s, ""), Style::new()),
            // Tokens per step against the most a step can give (spec k + 1).
            kv(
                "tokens per step",
                tok_step
                    .map(|(v, w)| format!("{v:.2} ({w})"))
                    .unwrap_or_else(|| "n/a".into()),
                th.ok(),
            )
            .with_gauge(tok_step.zip(n("spec_k")).map(|((v, _), k)| v / (k + 1.0))),
            kv("rows per step", fmt_opt(d.rows_per_step, ""), Style::new()),
            kv(
                "spec k (multi / solo)",
                match (n("spec_k"), n("spec_k_solo")) {
                    (Some(a), Some(b)) => format!("{a:.0} / {b:.0}"),
                    (a, _) => fmt_opt(a, ""),
                },
                Style::new(),
            ),
        ],
        th,
    ));

    let mut spec = Vec::new();
    for (label, a, b) in [
        ("accepted / proposed", "draft_accepted", "draft_proposed"),
        (
            "sampled accepted / proposed",
            "spec_sampling.accepted",
            "spec_sampling.proposed",
        ),
    ] {
        if let Some((r, w)) = per(app, a, b) {
            spec.push(Kv {
                key: label.into(),
                val: format!("{:.1}% ({w})", r * 100.0),
                rate: None,
                style: th.ok(),
                gauge: Some(Some(r)),
            });
        }
    }
    if let Some((r, w)) = per(app, "draft_accepted", "batch_steps") {
        spec.push(kv(
            "accepted per step",
            format!("{r:.2} ({w})"),
            Style::new(),
        ));
    }
    // Learned (drafter) vs lookup proposals: `spec` (`/metrics` v3) per source since boot (counters with their
    // rate, acceptance as a gauge) and the last step's split; an older engine: any counter named after a source.
    let rows = app.counter_rows();
    let m = app.metrics();
    let has_spec = m.is_some_and(|m| {
        metrics::SPEC_SOURCES
            .iter()
            .any(|s| metrics::spec_source(m, s, false).is_some())
    });
    let split: Vec<&CounterRow> = rows
        .iter()
        .filter(|r| {
            let p = r.path.to_ascii_lowercase();
            if has_spec {
                p.starts_with("spec.") && !p.starts_with("spec.step.")
            } else {
                p.contains("lookup") || p.contains("learned")
            }
        })
        .collect();
    if has_spec {
        for s in metrics::SPEC_SOURCES {
            for f in ["proposed", "accepted", "rounds"] {
                if let Some(r) = split.iter().find(|r| r.path == format!("spec.{s}.{f}")) {
                    spec.push(counter_kv(r, &format!("{s} {f}")));
                }
            }
            let a = m
                .and_then(|m| metrics::spec_source(m, s, false))
                .and_then(|c| c.acceptance());
            spec.push(Kv {
                key: format!("{s} acceptance"),
                val: a
                    .map(|a| format!("{:.1}% (since boot)", a * 100.0))
                    .unwrap_or_else(|| "n/a".into()),
                rate: None,
                style: th.ok(),
                gauge: Some(a),
            });
        }
        for s in metrics::SPEC_SOURCES {
            if let Some(c) = m.and_then(|m| metrics::spec_source(m, s, true)) {
                spec.push(kv(
                    &format!("last step {s}"),
                    format!(
                        "{:.0}/{:.0} accepted/proposed, {:.0} rounds",
                        c.accepted, c.proposed, c.rounds
                    ),
                    Style::new(),
                ));
            }
        }
    } else {
        for r in &split {
            spec.push(counter_kv(r, &r.path));
        }
    }
    for r in rows.iter().filter(|r| {
        matches!(r.path.as_str(), "draft_proposed" | "draft_accepted")
            || r.path.starts_with("spec_sampling.")
    }) {
        spec.push(counter_kv(r, &r.path));
    }
    if split.is_empty() && !has_spec {
        spec.push(kv("learned vs lookup", "n/a (no metric)".into(), th.dim()));
    }
    spec_secs.push(kv_section("speculation", spec, th));

    secs.push(kv_section(
        "queue",
        vec![
            kv(
                "depth",
                fmt_opt(n("queue.depth"), ""),
                warn_pos(n("queue.depth"), th),
            ),
            kv(
                "waiting",
                fmt_opt(n("waiting"), ""),
                warn_pos(n("waiting"), th),
            ),
            kv("in flight", fmt_opt(n("active"), ""), Style::new()),
            kv("wait p50", ms(n("queue.wait_ms_p50")), Style::new()),
            kv("wait max", ms(n("queue.wait_ms_max")), Style::new()),
        ],
        th,
    ));

    if !timing {
        secs = spec_secs;
    }
    let spark_h = if !timing {
        0
    } else if area.height >= 34 {
        10
    } else if area.height >= 24 {
        7
    } else {
        0
    };
    let [top, bottom] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(spark_h)]).areas(area);
    draw_sections(f, top, secs, app);
    if spark_h > 0 {
        let vals: Vec<Option<f64>> = app.history.iter().map(|d| d.decode_tok_s).collect();
        let n = (bottom.width.saturating_sub(2) as usize).min(vals.len());
        let span = app.interval_s * n as f64;
        let (cur, max) = crate::ui::cur_max(&vals, n);
        let present: Vec<f64> = vals.iter().rev().take(n).flatten().copied().collect();
        let mean =
            (!present.is_empty()).then(|| present.iter().sum::<f64>() / present.len() as f64);
        let title = pick(
            &[
                format!(
                    " decode tok/s · last {} · now {} · mean {} · max {} ",
                    fmt_dur(span),
                    fmt_opt(cur, ""),
                    fmt_opt(mean, ""),
                    fmt_num(max)
                ),
                format!(
                    " decode tok/s · now {} · max {} ",
                    fmt_opt(cur, ""),
                    fmt_num(max)
                ),
                " decode tok/s ".into(),
            ],
            bottom.width,
        )
        .unwrap_or_default();
        spark(f, bottom, &title, &vals, th.series("decode"), th);
    }
}

fn warn_pos(v: Option<f64>, th: Theme) -> Style {
    match v {
        Some(x) if x > 0.0 => th.warn(),
        _ => th.dim(),
    }
}

fn counter_kv(r: &CounterRow, key: &str) -> Kv {
    Kv {
        key: key.into(),
        val: if is_bytes(&r.path) {
            fmt_bytes(r.value)
        } else {
            fmt_exact(r.value)
        },
        rate: Some(r.per_s.map(fmt_num).unwrap_or_default()),
        style: Style::new(),
        gauge: None,
    }
}

// ---------------------------------------------------------------- 4 GPUs

pub fn gpus(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let gpus = match app.gpus() {
        GpuState::Ok(g) => g.clone(),
        state => {
            let mut lines = vec![match state {
                GpuState::Err(e) => Line::styled(e.clone(), th.warn()),
                _ => Line::styled(
                    "GPU sampling is off (--no-gpu, or nvidia-smi is not on PATH): no utilisation, power, clocks or temperature.",
                    th.dim(),
                ),
            }];
            // The engine's own per-device memory view (`/metrics` gpu[]), when published.
            if let Some(devs) = app
                .metrics()
                .and_then(|m| m.get("gpu"))
                .and_then(Value::as_array)
            {
                lines.push(Line::raw(""));
                lines.push(Line::styled("engine view (/metrics gpu[])", th.title()));
                crate::ui::note_label("engine view (/metrics gpu[])");
                for d in devs {
                    let idx = d.get("index").map(field_text).unwrap_or_default();
                    lines.push(gauge(
                        &format!("device {idx}"),
                        10,
                        d.get("mem_used").and_then(Value::as_f64),
                        d.get("mem_total").and_then(Value::as_f64),
                        true,
                        area.width.saturating_sub(2) as usize,
                        0.90,
                        2.0,
                        th,
                    ));
                }
            }
            f.render_widget(
                Paragraph::new(lines)
                    .wrap(Wrap { trim: false })
                    .block(panel(th, " GPUs ")),
                area,
            );
            return;
        }
    };
    let n = gpus.len().max(1);
    let ncols = n.min((area.width as usize / 48).max(1));
    let nrows = n.div_ceil(ncols);
    let rows = Layout::vertical(vec![Constraint::Ratio(1, nrows as u32); nrows]).split(area);
    for (i, g) in gpus.iter().enumerate() {
        let row = rows[i / ncols];
        let cells = Layout::horizontal(vec![Constraint::Ratio(1, ncols as u32); ncols]).split(row);
        let cell = cells[i % ncols];
        let name = g
            .name
            .replace("NVIDIA ", "")
            .replace(" Workstation Edition", "")
            .replace("GeForce ", "");
        let title = pick(
            &[
                format!(" GPU{} · {name} ", g.index),
                format!(" GPU{} ", g.index),
            ],
            cell.width,
        )
        .unwrap_or_default();
        let block = panel(th, &title);
        let inner = block.inner(cell);
        f.render_widget(block, cell);
        let w = inner.width as usize;
        let o = |v: Option<f64>, u: &str| {
            v.map(|x| format!("{x:.0}{u}"))
                .unwrap_or_else(|| "n/a".into())
        };
        let mem = (
            g.mem_used_mib.map(|u| u * 1048576.0),
            g.mem_total_mib.map(|t| t * 1048576.0),
        );
        let info = vec![
            match g.util_pct {
                Some(u) => {
                    crate::ui::bar_line("util", 8, format!("{u:>9.0} %"), u / 100.0, w, th.ok(), th)
                }
                None => Line::from(vec![
                    Span::styled(pad("util", 8, false), th.dim()),
                    Span::styled("  n/a", th.dim()),
                ]),
            },
            gauge("VRAM", 8, mem.0, mem.1, true, w, 0.90, 2.0, th),
            gauge(
                "power",
                8,
                g.power_w,
                g.power_limit_w,
                false,
                w,
                0.90,
                2.0,
                th,
            ),
            Line::from(vec![
                Span::styled(pad("clocks", 8, false), th.dim()),
                Span::raw(format!(
                    "  SM {}  memory {}",
                    o(g.sm_mhz, " MHz"),
                    o(g.mem_mhz, " MHz")
                )),
            ]),
            Line::from(vec![
                Span::styled(pad("temp", 8, false), th.dim()),
                Span::raw("  "),
                Span::styled(o(g.temp_c, " C"), temp_style(g.temp_c, th)),
            ]),
            Line::from(vec![
                Span::styled(pad("PCIe", 8, false), th.dim()),
                Span::raw(match (g.pcie_gen, g.pcie_width) {
                    (Some(a), Some(b)) => format!("  Gen {a:.0} x{b:.0} (current link)"),
                    _ => "  n/a".into(),
                }),
            ]),
            Line::from(vec![
                Span::styled(pad("uuid", 8, false), th.dim()),
                Span::styled(format!("  {}", g.uuid), th.dim()),
            ]),
        ];
        let info_h = info.len() as u16;
        let left = inner.height.saturating_sub(info_h);
        let sh = if left >= 9 { left / 3 } else { 0 };
        let [ia, s1, s2, s3] = Layout::vertical([
            Constraint::Length(info_h),
            Constraint::Length(sh),
            Constraint::Length(sh),
            Constraint::Length(sh),
        ])
        .areas(inner);
        f.render_widget(Paragraph::new(info), ia);
        if sh > 0 {
            let hist = app
                .gpu_history
                .iter()
                .find(|(i, _)| *i == g.index)
                .map(|(_, h)| h.iter().copied().collect::<Vec<_>>())
                .unwrap_or_default();
            let series: [(&str, &str, Vec<Option<f64>>, &str); 3] = [
                (
                    "util",
                    "util",
                    hist.iter().map(|p| p.util_pct).collect(),
                    "%",
                ),
                (
                    "VRAM",
                    "vram",
                    hist.iter()
                        .map(|p| p.mem_used_mib.map(|m| m / 1024.0))
                        .collect(),
                    " GiB",
                ),
                (
                    "power",
                    "power",
                    hist.iter().map(|p| p.power_w).collect(),
                    " W",
                ),
            ];
            for ((label, key, vals, unit), r) in series.into_iter().zip([s1, s2, s3]) {
                let (cur, max) = crate::ui::cur_max(&vals, r.width.saturating_sub(2) as usize);
                let title = pick(
                    &[
                        format!(
                            " {label} {} · max {max:.1}{unit} ",
                            cur.map(|c| format!("{c:.1}{unit}"))
                                .unwrap_or_else(|| "n/a".into()),
                        ),
                        format!(" {label} "),
                    ],
                    r.width,
                )
                .unwrap_or_default();
                spark(f, r, &title, &vals, th.series(key), th);
            }
        }
    }
}

// ---------------------------------------------------------------- 5 memory & prefix

/// Every counter under `prefix` (a dotted subtree) as key / value / rate rows.
fn subtree(rows: &[CounterRow], prefix: &str) -> Vec<Kv> {
    rows.iter()
        .filter_map(|r| {
            r.path
                .strip_prefix(prefix)
                .and_then(|k| k.strip_prefix('.'))
                .map(|k| counter_kv(r, k))
        })
        .collect()
}

pub fn memory(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    if no_metrics(f, area, app, " memory & prefix ") {
        return;
    }
    let m = app.metrics().unwrap();
    let n = |p: &str| metrics::num(m, p);
    let rows = app.counter_rows();
    // Subpages: 6a tiers (prefix tier, live-KV swap), 6b prefix & restores, 6c expert cache.
    let mut secs = Vec::new();
    let mut tiers = Vec::new();
    let mut expert = Vec::new();
    let missing = |title: &str, why: &str| Section {
        title: title.into(),
        lines: vec![
            Line::styled("not in /metrics", th.dim()),
            Line::styled(format!("({why})"), th.dim()),
        ],
    };

    let gw = 56;
    let mut tier = vec![
        gauge(
            "RAM",
            6,
            n("prefix_tier.ram_bytes"),
            n("prefix_tier.ram_capacity"),
            true,
            gw,
            0.90,
            2.0,
            th,
        ),
        gauge(
            "disk",
            6,
            n("prefix_tier.disk_bytes"),
            n("prefix_tier.disk_capacity"),
            true,
            gw,
            0.90,
            2.0,
            th,
        ),
    ];
    let mut t = kv_section("", subtree(&rows, "prefix_tier"), th);
    tier.append(&mut t.lines);
    tiers.push(if m.get("prefix_tier").is_some() {
        Section {
            title: "prefix tier".into(),
            lines: tier,
        }
    } else {
        missing("prefix tier", "prefix_tier")
    });

    let stores: Vec<Kv> = rows
        .iter()
        .filter(|r| r.path.starts_with("prefix_store_") || r.path == "prefix_reused_tokens")
        .map(|r| counter_kv(r, &r.path))
        .collect();
    if !stores.is_empty() {
        secs.push(kv_section("prefix stores", stores, th));
    }
    secs.push(if m.get("prefix_grid").is_some() {
        // A horizontal bar per restore kind (`restores_*`, `idle_restores_*`), against the largest of them; the
        // other counters (rows saved, gaps) stay plain.
        let mut kinds = subtree(&rows, "prefix_grid");
        let is_kind = |k: &str| k.starts_with("restores_") || k.starts_with("idle_restores_");
        let top = rows
            .iter()
            .filter_map(|r| r.path.strip_prefix("prefix_grid."))
            .filter(|k| is_kind(k))
            .filter_map(|k| rows.iter().find(|r| r.path == format!("prefix_grid.{k}")))
            .map(|r| r.value)
            .fold(0.0f64, f64::max);
        let palette = [
            ratatui::style::Color::Green,
            ratatui::style::Color::Cyan,
            ratatui::style::Color::Magenta,
            ratatui::style::Color::Yellow,
            ratatui::style::Color::LightBlue,
        ];
        for (i, k) in kinds.iter_mut().filter(|k| is_kind(&k.key)).enumerate() {
            let v = rows
                .iter()
                .find(|r| r.path == format!("prefix_grid.{}", k.key))
                .map(|r| r.value);
            k.style = th.color(palette[i % palette.len()]);
            k.gauge = Some(v.filter(|_| top > 0.0).map(|v| v / top));
        }
        kv_section("restores by kind (prefix_grid)", kinds, th)
    } else {
        missing("restores by kind", "prefix_grid")
    });
    secs.push(if m.get("prefix_share").is_some() {
        kv_section("prefix share", subtree(&rows, "prefix_share"), th)
    } else {
        missing("prefix share", "WW_PREFIX_SHARE unset")
    });
    secs.push(if m.get("own_output").is_some() {
        kv_section("own output", subtree(&rows, "own_output"), th)
    } else {
        missing(
            "own output",
            "WW_IDLE_OWN_OUTPUT / WW_PREFIX_OWN_OUTPUT_KV off",
        )
    });
    if m.get("expert_cache").is_some() {
        let mut e = subtree(&rows, "expert_cache");
        e.insert(
            0,
            kv(
                "hit ratio",
                app.derived
                    .expert_hit_ratio
                    .map(|r| format!("{:.2}%", r * 100.0))
                    .unwrap_or_else(|| "n/a".into()),
                th.good(app.derived.expert_hit_ratio),
            )
            .with_gauge(app.derived.expert_hit_ratio),
        );
        // Slots in use and the since-boot hit / cold-fill shares as gauges.
        let slots = metrics::ratio(
            n("expert_cache.resident_experts"),
            n("expert_cache.capacity"),
        );
        e.insert(
            1,
            kv(
                "slots used",
                match (
                    n("expert_cache.resident_experts"),
                    n("expert_cache.capacity"),
                ) {
                    (Some(a), Some(b)) => format!("{a:.0} of {b:.0}"),
                    _ => "n/a".into(),
                },
                th.accent(),
            )
            .with_gauge(slots),
        );
        let boot_hit = metrics::ratio(
            n("expert_cache.hits"),
            n("expert_cache.hits")
                .zip(n("expert_cache.misses"))
                .map(|(a, b)| a + b),
        );
        e.insert(
            2,
            kv(
                "hit ratio since boot",
                boot_hit
                    .map(|r| format!("{:.2}%", r * 100.0))
                    .unwrap_or_else(|| "n/a".into()),
                th.good(boot_hit),
            )
            .with_gauge(boot_hit),
        );
        let cold = metrics::ratio(
            n("expert_cache.cold_from_cache"),
            n("expert_cache.cold_from_cache")
                .zip(n("expert_cache.cold_from_host"))
                .map(|(a, b)| a + b),
        );
        e.insert(
            3,
            kv(
                "cold fills from cache",
                cold.map(|r| format!("{:.1}%", r * 100.0))
                    .unwrap_or_else(|| "n/a".into()),
                th.good(cold),
            )
            .with_gauge(cold),
        );
        expert.push(kv_section("expert cache", e, th));
    } else {
        expert.push(missing("expert cache", "expert_cache"));
    }
    let mut swap = vec![
        gauge(
            "RAM",
            6,
            n("swap.ram_bytes"),
            n("swap.ram_limit_bytes"),
            true,
            gw,
            0.90,
            0.98,
            th,
        ),
        gauge(
            "disk",
            6,
            n("swap.disk_bytes"),
            n("swap.disk_limit_bytes"),
            true,
            gw,
            0.90,
            0.98,
            th,
        ),
    ];
    let mut sk = subtree(&rows, "swap");
    for k in [
        "swapped",
        "peak_swapped",
        "rotations",
        "resumes",
        "suspend_failures",
        "resume_failures",
    ] {
        if let Some(r) = rows.iter().find(|r| r.path == k) {
            let mut x = counter_kv(r, k);
            if k.ends_with("failures") && r.value > 0.0 {
                x.style = th.err();
            }
            sk.push(x);
        }
    }
    let mut s = kv_section("", sk, th);
    swap.append(&mut s.lines);
    tiers.push(Section {
        title: "live-KV swap tier".into(),
        lines: swap,
    });
    let secs = match app.sub {
        0 => tiers,
        1 => secs,
        _ => expert,
    };
    draw_sections(f, area, secs, app);
}

// ---------------------------------------------------------------- 6 counters

pub fn counters(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let rows = app.counter_rows_filtered();
    let view = area.height.saturating_sub(3) as usize;
    app.viewport.set(view.max(1));
    let off = app.counter_scroll.min(rows.len().saturating_sub(view));
    let fmt_rate = |v: Option<f64>| v.map(fmt_num).unwrap_or_default();
    let trows: Vec<TRow> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| {
            let value = if is_bytes(&r.path) {
                fmt_bytes(r.value)
            } else {
                fmt_exact(r.value)
            };
            let moving = r.per_s.is_some_and(|x| x > 0.0);
            let err = event_level(&r.path) == Some(Level::Error) && r.value > 0.0;
            TRow {
                cells: vec![
                    // Zebra striping by foreground only: every other field name dimmed.
                    (r.path.clone(), (i % 2 == 1).then(|| th.dim())),
                    (value, if err { Some(th.err()) } else { None }),
                    (
                        fmt_rate(r.per_s),
                        Some(if moving { th.moving() } else { th.dim() }),
                    ),
                    (
                        fmt_rate(r.avg_per_s),
                        Some(if r.avg_per_s.is_some_and(|x| x > 0.0) {
                            Style::new()
                        } else {
                            th.dim()
                        }),
                    ),
                ],
                style: Style::new(),
            }
        })
        .collect();
    let cols = [
        col("field", false),
        col("value", true),
        col("/s", true),
        col("avg/s", true),
    ];
    let t = table(
        &cols,
        &trows,
        area.width.saturating_sub(2) as usize,
        1,
        0,
        None,
        th,
    );
    t.heads.iter().for_each(|h| crate::ui::note_label(h));
    let mut lines = vec![t.lines[0].clone()];
    lines.extend(t.lines.into_iter().skip(1 + off).take(view));
    if rows.is_empty() {
        lines.push(Line::styled(
            if app.counter_filter.is_empty() {
                "no counters yet"
            } else {
                "no counter matches the filter"
            },
            th.dim(),
        ));
    }
    let total = app.counter_rows().len();
    let range = if rows.is_empty() {
        "0".to_string()
    } else {
        format!("{}–{}", off + 1, (off + view).min(rows.len()))
    };
    let title = if app.counter_filter.is_empty() {
        pick(
            &[
                format!(" counters · {range} of {total} · / filter · ↑/↓ g/G "),
                format!(" counters · {range} of {total} "),
                " counters ".into(),
            ],
            area.width,
        )
    } else {
        pick(
            &[
                format!(
                    " counters · filter \"{}\" · {} of {total} · {range} ",
                    app.counter_filter,
                    rows.len()
                ),
                format!(
                    " counters · filter \"{}\" · {} of {total} ",
                    app.counter_filter,
                    rows.len()
                ),
                " counters ".into(),
            ],
            area.width,
        )
    }
    .unwrap_or_default();
    f.render_widget(Paragraph::new(lines).block(panel(th, &title)), area);
}

// ---------------------------------------------------------------- 7 flags

pub fn flags(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let Some(snapshot) = app.flags() else {
        f.render_widget(
            Paragraph::new(Line::styled(
                "no runtime flags: /metrics has no runtime_flags block and /admin/flags is off (WW_ADMIN_FLAGS=0)",
                th.dim(),
            ))
            .wrap(Wrap { trim: false })
            .block(panel(th, " runtime flags ")),
            area,
        );
        return;
    };
    let boot = app.flags_boot_known();
    let base_head = if boot { "boot" } else { "first seen" };
    let rows = app.flag_rows();
    let [ta, note] = Layout::vertical([Constraint::Min(3), Constraint::Length(1)]).areas(area);
    let view = ta.height.saturating_sub(4) as usize;
    app.viewport.set(view.max(1));
    let off = app.flag_scroll.min(rows.len().saturating_sub(view));
    // Values longer than 24 cells end in `…` so the live column stays on screen at 100-120 columns (the full
    // value is in the snapshot, `s`).
    let show = |v: &str| {
        if v.is_empty() {
            "(unset)".to_string()
        } else if v.chars().count() > 24 {
            format!("{}…", v.chars().take(23).collect::<String>())
        } else {
            v.to_string()
        }
    };
    let trows: Vec<TRow> = rows
        .iter()
        .map(|r| {
            let changed = r.changed();
            TRow {
                cells: vec![
                    (r.name.clone(), None),
                    (
                        r.base.as_deref().map(show).unwrap_or_else(|| "-".into()),
                        Some(th.dim()),
                    ),
                    (
                        show(&r.live),
                        Some(if changed {
                            th.warn().patch(th.bold())
                        } else if r.live.is_empty() {
                            th.dim()
                        } else {
                            Style::new()
                        }),
                    ),
                    (
                        if r.switchable { "yes" } else { "no" }.into(),
                        Some(th.dim()),
                    ),
                    (if changed { "changed" } else { "" }.into(), Some(th.warn())),
                ],
                // A switched flag: the whole row in yellow (both values stay visible).
                style: if changed { th.warn() } else { Style::new() },
            }
        })
        .collect();
    let cols = [
        col("flag", false),
        col(base_head, false),
        col("live", false),
        col("switchable", false),
        col("state", false),
    ];
    let t = table(
        &cols,
        &trows,
        ta.width.saturating_sub(2) as usize,
        1,
        0,
        None,
        th,
    );
    t.heads.iter().for_each(|h| crate::ui::note_label(h));
    let generation = snapshot
        .get("generation")
        .and_then(Value::as_u64)
        .map(|g| g.to_string())
        .unwrap_or_else(|| "?".into());
    let (changed, all) = app.flag_counts();
    let mut lines = vec![
        Line::from(vec![
            Span::styled(
                format!("{changed} of {all}"),
                if changed > 0 {
                    th.warn().patch(th.bold())
                } else {
                    th.ok()
                },
            ),
            Span::styled(format!(" switched since {base_head}"), th.dim()),
            Span::styled(" · generation ", th.dim()),
            Span::styled(generation.clone(), th.bold()),
        ]),
        t.lines[0].clone(),
    ];
    lines.extend(t.lines.into_iter().skip(1 + off).take(view));
    if rows.is_empty() {
        lines.push(Line::styled("no flag matches the filter", th.dim()));
    }
    let filt = if app.flag_filter.is_empty() {
        String::new()
    } else {
        format!(" · filter \"{}\"", app.flag_filter)
    };
    let title = pick(
        &[
            format!(
                " runtime flags · generation {generation} · {} shown · {changed} changed{filt} · / filter ",
                rows.len()
            ),
            format!(" runtime flags · generation {generation}{filt} "),
            " runtime flags ".into(),
        ],
        ta.width,
    )
    .unwrap_or_default();
    f.render_widget(Paragraph::new(lines).block(panel(th, &title)), ta);
    let n = if boot {
        "boot = the engine's boot values (runtime_flags.boot)"
    } else {
        "first seen = the value when ww-top first saw this engine boot (/metrics publishes no boot values)"
    };
    let n = if tw(n) <= note.width as usize { n } else { "" };
    f.render_widget(Paragraph::new(Line::styled(n, th.dim())), note);
}

// ---------------------------------------------------------------- 8 errors & events

pub fn errors(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let mut health = Vec::new();
    health.push(kv(
        "status",
        app.status().label(),
        match app.status() {
            crate::client::Status::Ok => th.ok(),
            _ => th.err(),
        },
    ));
    match app.health() {
        Some(h) => health.push(kv(
            "GET /health",
            h.label(),
            if h.ok() { th.ok() } else { th.err() },
        )),
        None => health.push(kv(
            "GET /health",
            "not probed (engine unreachable)".into(),
            th.dim(),
        )),
    }
    if let Some(u) = app.uptime_s() {
        health.push(kv("uptime", fmt_dur(u), Style::new()));
    }
    if let Some(at) = app.last.as_ref().map(|s| s.unix_ms) {
        let l = crate::ui::local_time(at);
        health.push(kv(
            "last sample",
            format!("{} ({})", l.hms_zone(), l.offset()),
            th.dim(),
        ));
    }
    let req_errors = app
        .metrics()
        .and_then(|m| crate::metrics::num(m, "request_errors.total"));
    health.push(kv(
        "request errors",
        req_errors
            .map(|v| format!("{v:.0}"))
            .unwrap_or_else(|| "n/a".into()),
        match req_errors {
            Some(e) if e > 0.0 => th.err(),
            _ => th.ok(),
        },
    ));
    health.push(match crate::overview::last_error_text(app, 48) {
        Some(t) => kv("last error", t, th.err()),
        None => kv("last error", "none this session".into(), th.ok()),
    });
    let rows = app.counter_rows();
    let errs: Vec<Kv> = rows
        .iter()
        .filter(|r| matches!(event_level(&r.path), Some(Level::Error | Level::Warn)))
        .map(|r| {
            let mut k = counter_kv(r, &r.path);
            k.style = match (event_level(&r.path), r.value > 0.0) {
                (Some(Level::Error), true) => th.err(),
                (Some(Level::Warn), true) => th.warn(),
                _ => th.dim(),
            };
            k
        })
        .collect();
    let health_s = kv_section("health", health, th);
    let errs_s = if errs.is_empty() {
        Section {
            title: "error counters".into(),
            lines: vec![Line::styled("none in /metrics", th.dim())],
        }
    } else {
        kv_section("error counters", errs, th)
    };
    let left_w = health_s.width().max(errs_s.width()) as u16;
    let side = area.width >= left_w + 40;
    let (la, ra) = if side {
        let [a, b] =
            Layout::horizontal([Constraint::Length(left_w + 2), Constraint::Min(20)]).areas(area);
        (a, b)
    } else {
        let [a, b] =
            Layout::vertical([Constraint::Percentage(55), Constraint::Percentage(45)]).areas(area);
        (a, b)
    };
    draw_sections(f, la, vec![health_s, errs_s], app);

    let ev: Vec<Line> = app
        .events
        .iter()
        .rev()
        .map(|e| {
            let (lvl, st) = match e.level {
                Level::Error => ("ERROR", th.err()),
                Level::Warn => ("WARN ", th.warn()),
                Level::Info => ("info ", th.dim()),
            };
            // Restarts, captures, Xid and flag changes in red, whatever their level.
            let t = e.text.to_ascii_lowercase();
            let loud = ["restart", "capture", "xid", "flag"]
                .iter()
                .any(|k| t.contains(k));
            Line::from(vec![
                Span::styled(format!("{} ", fmt_hms(e.unix_ms)), th.dim()),
                Span::styled(format!("{lvl} "), st),
                Span::styled(e.text.clone(), if loud { th.err() } else { Style::new() }),
            ])
        })
        .collect();
    let empty = ev.is_empty();
    let zone = crate::ui::local_offset_note(
        app.last
            .as_ref()
            .map(|s| s.unix_ms)
            .or_else(|| app.events.back().map(|e| e.unix_ms))
            .unwrap_or(0),
    );
    let title = pick(
        &[
            format!(
                " events · {} this session, newest first ({zone}) · restarts, flag changes, error counters, /health ",
                app.events.len()
            ),
            format!(" events · {} ({zone}) ", app.events.len()),
            format!(" events ({zone}) "),
            " events ".into(),
        ],
        ra.width,
    )
    .unwrap_or_default();
    let body = if empty {
        vec![Line::styled(
            "no events yet (times are local; events are derived from consecutive samples)",
            th.dim(),
        )]
    } else {
        ev
    };
    let _ = line_w;
    f.render_widget(
        Paragraph::new(body)
            .wrap(Wrap { trim: false })
            .block(panel(th, &title)),
        ra,
    );
}
