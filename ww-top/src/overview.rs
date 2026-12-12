//! Page 1, the user overview (docs/dashboard.md, "Two audiences"): plain-language answers to "how fast is it,
//! what is it doing, is it healthy". Seven blocks top to bottom: header, speed right now, trends, requests,
//! efficiency, hardware, totals. From 120 columns every block is drawn in full; below that (or when the
//! terminal is short) trends, efficiency and hardware collapse into one summary line each and the requests
//! show three rows. Pages 2–9 hold the detail.
use crate::app::App;
use crate::client::GpuState;
use crate::metrics;
use crate::theme::Theme;
use crate::ui::{
    Col, TRow, col, decode_style, flow_gap, fmt_bytes, fmt_dur, fmt_hms, fmt_num, fmt_rate, item,
    line_w, note_label, now_s, pad, table, tw,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Sparkline};
use serde_json::Value;

/// Width from which every block is drawn in full.
pub const FULL_WIDTH: usize = 120;
/// Requests considered "recent" for medians, cache share and averages.
const RECENT: usize = 20;
/// The trends window.
const TREND_S: f64 = 300.0;
const GAP: usize = 3;

// ---------------------------------------------------------------- data

fn num(r: &Value, k: &str) -> Option<f64> {
    r.get(k).and_then(Value::as_f64)
}

/// `requests[]`, newest first.
fn rows_newest(app: &App) -> Vec<Value> {
    let mut rows = app
        .metrics()
        .and_then(metrics::requests)
        .cloned()
        .unwrap_or_default();
    rows.sort_by(|a, b| {
        num(b, "started_at")
            .unwrap_or(0.0)
            .partial_cmp(&num(a, "started_at").unwrap_or(0.0))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    rows
}

fn recent(app: &App) -> Vec<Value> {
    let mut r = rows_newest(app);
    r.truncate(RECENT);
    r
}

/// Requests generating right now: the `decoding` gauge, else the decode rows.
pub fn generating(app: &App) -> usize {
    let m = app.metrics();
    if let Some(n) = m.and_then(|m| metrics::num(m, "decoding")) {
        return n as usize;
    }
    m.and_then(metrics::requests)
        .map(|r| {
            r.iter()
                .filter(|r| r.get("phase").and_then(Value::as_str) == Some("decode"))
                .count()
        })
        .unwrap_or(0)
}

fn percentile(mut v: Vec<f64>, q: f64) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let i = ((v.len() - 1) as f64 * q).round() as usize;
    Some(v[i])
}

/// `(min, mean, max)`.
fn min_avg_max(v: &[f64]) -> Option<(f64, f64, f64)> {
    if v.is_empty() {
        return None;
    }
    let min = v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some((min, v.iter().sum::<f64>() / v.len() as f64, max))
}

fn fmt_ms(ms: f64) -> String {
    if ms >= 10_000.0 {
        format!("{:.1} s", ms / 1000.0)
    } else {
        format!("{ms:.0} ms")
    }
}

/// Tokens as `622.4k`, `37,944` stays `37.9k`, small counts whole.
fn fmt_tok(v: f64) -> String {
    if v.abs() >= 1000.0 && v.abs() < 1e4 {
        format!("{:.1}k", v / 1e3)
    } else {
        fmt_num(v.round())
    }
}

/// Time to first token colour: green below 500 ms, yellow below 1500 ms, red above.
pub fn ttft_style(ms: Option<f64>, th: Theme) -> Style {
    match ms {
        Some(v) if v < 500.0 => th.ok(),
        Some(v) if v < 1500.0 => th.warn(),
        Some(_) => th.err(),
        None => th.dim(),
    }
}

/// The plain phase name of a request row.
pub fn plain_phase(p: &str) -> &str {
    match p {
        "prefill" => "reading prompt",
        "decode" => "generating",
        "done" => "done",
        "queued" | "waiting" => "waiting",
        other => other,
    }
}

/// The newest request that computed at least 1k new prompt tokens: (new tokens, seconds, tok/s).
pub fn last_big_prompt(app: &App) -> Option<(f64, f64, f64)> {
    rows_newest(app).iter().find_map(|r| {
        let new = num(r, "prompt_tokens")? - num(r, "restored_prefix_tokens").unwrap_or(0.0);
        let s = num(r, "ttft_ms")? / 1000.0;
        (new >= 1000.0 && s > 0.0).then(|| (new, s, new / s))
    })
}

/// Generated tokens per model pass per generating request: this interval, else the generating rows' lifetime.
fn tokens_per_step(app: &App) -> Option<f64> {
    let d = &app.derived;
    let n = generating(app).max(1) as f64;
    if let (Some(t), Some(s)) = (d.decode_tok_s, d.steps_per_s)
        && s > 0.0
        && t > 0.0
    {
        return Some(t / s / n);
    }
    let rows: Vec<Value> = rows_newest(app)
        .into_iter()
        .filter(|r| r.get("phase").and_then(Value::as_str) == Some("decode"))
        .collect();
    let g: f64 = rows.iter().filter_map(|r| num(r, "generated_tokens")).sum();
    let s: f64 = rows.iter().filter_map(|r| num(r, "steps")).sum();
    (s > 0.0).then(|| g / s)
}

/// Seconds a request has been generating (after its first token).
fn gen_seconds(r: &Value, now: Option<f64>) -> Option<f64> {
    let start = num(r, "started_at")? / 1000.0;
    let end = num(r, "finished_at").map(|e| e / 1000.0).or(now)?;
    Some((end - start - num(r, "ttft_ms").unwrap_or(0.0) / 1000.0).max(0.0))
}

/// Trend columns: the last 5 minutes of `vals` (one per sample) in `width` buckets; `pick` folds a bucket.
fn buckets(vals: &[Option<f64>], per_bucket: usize, width: usize, max: bool) -> Vec<Option<f64>> {
    let per = per_bucket.max(1);
    let n = (per * width).min(vals.len());
    let tail = &vals[vals.len() - n..];
    tail.chunks(per)
        .map(|c| {
            let v: Vec<f64> = c.iter().flatten().copied().collect();
            if v.is_empty() {
                None
            } else if max {
                Some(v.iter().copied().fold(0.0, f64::max))
            } else {
                Some(v.iter().sum::<f64>() / v.len() as f64)
            }
        })
        .collect()
}

fn trend_samples(app: &App) -> usize {
    (TREND_S / app.interval_s.max(0.1)).round() as usize
}

/// Generation tok/s samples of the last 5 minutes while generating, and TTFT samples (ms).
fn trend_values(app: &App) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
    let n = trend_samples(app);
    let h: Vec<_> = app.history.iter().rev().take(n).rev().collect();
    (
        h.iter().map(|d| d.decode_tok_s).collect(),
        h.iter().map(|d| d.ttft_new_ms).collect(),
    )
}

fn gen_stats(vals: &[Option<f64>]) -> Option<(f64, f64, f64)> {
    let v: Vec<f64> = vals
        .iter()
        .flatten()
        .copied()
        .filter(|x| *x > 0.0)
        .collect();
    min_avg_max(&v)
}

fn ttft_stats(vals: &[Option<f64>]) -> Option<(f64, f64, f64)> {
    let v: Vec<f64> = vals.iter().flatten().copied().collect();
    min_avg_max(&v)
}

// ---------------------------------------------------------------- blocks

/// A block heading: `── Title ────`.
fn heading(title: &str, width: usize, th: Theme) -> Line<'static> {
    note_label(title);
    let rest = width.saturating_sub(tw(title) + 4);
    Line::from(vec![
        Span::styled("── ", th.dim()),
        Span::styled(title.to_string(), th.title()),
        Span::styled(format!(" {}", "─".repeat(rest)), th.dim()),
    ])
}

/// A label padded to `lw` followed by its value spans, as one unbreakable item.
fn labelled(label: &str, lw: usize, value: Vec<Span<'static>>, th: Theme) -> Vec<Span<'static>> {
    let mut v = vec![Span::styled(
        format!("{} ", pad(label, lw, false)),
        th.dim(),
    )];
    v.extend(value);
    v
}

fn header(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let model = app
        .cur_ok
        .as_ref()
        .and_then(|s| s.model.clone())
        .unwrap_or_else(|| "?".into());
    let mut items = vec![vec![Span::styled(
        crate::ui::engine_name(app),
        th.bold().patch(th.accent()),
    )]];
    if let Some(v) = crate::ui::version(app) {
        items.push(vec![Span::raw(v)]);
    }
    items.push(item("model", model, th.bold(), th));
    items.push(vec![Span::raw(match app.uptime_s() {
        Some(u) => format!("up {}", fmt_dur(u)),
        None => crate::ui::uptime(app),
    })]);
    let health = match (app.status(), app.health()) {
        (crate::client::Status::Ok, Some(h)) if h.ok() => {
            Span::styled("healthy", th.ok().add_modifier(Modifier::BOLD))
        }
        (crate::client::Status::Ok, Some(h)) => Span::styled(
            format!(
                "unhealthy (/health {})",
                h.code
                    .map(|c| c.to_string())
                    .or(h.error.clone())
                    .unwrap_or_else(|| "?".into())
            ),
            th.err(),
        ),
        _ => crate::ui::status_span(app),
    };
    items.push(vec![health]);
    let waiting = n("waiting").unwrap_or(0.0);
    items.push(vec![
        Span::styled(
            format!(
                "{} active",
                n("active")
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or("n/a".into())
            ),
            Style::new(),
        ),
        Span::styled(" · ", th.dim()),
        Span::styled(
            format!("{waiting:.0} waiting"),
            if waiting > 0.0 { th.warn() } else { th.dim() },
        ),
    ]);
    if app.paused {
        items.push(vec![Span::styled(
            "PAUSED",
            th.warn().add_modifier(Modifier::BOLD),
        )]);
    }
    let mut lines = flow_gap(items, width, GAP);
    // The generation rate, compact, on the right of the first line.
    let badge = crate::ui::decode_badge(app, "generation");
    let bw: usize = badge.iter().map(|s| tw(&s.content)).sum();
    let lw = line_w(&lines[0]);
    if lw + GAP + bw <= width {
        lines[0].spans.push(Span::raw(" ".repeat(width - lw - bw)));
        lines[0].spans.extend(badge);
    }
    lines.extend(flow_gap(
        vec![
            vec![Span::styled(app.base.clone(), th.dim())],
            vec![Span::styled(app.key_mode.clone(), th.dim())],
            vec![Span::styled(
                format!("every {:.1}s", app.interval_s),
                th.dim(),
            )],
        ],
        width,
        GAP,
    ));
    lines
}

/// "Speed right now": generation, prompt processing, time to first token, tokens per step.
pub fn speed(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let d = &app.derived;
    let n = generating(app);
    let labels = [
        "generation (decode)",
        "prompt processing (prefill)",
        "time to first token",
        "tokens per step",
    ];
    // Labels aligned when the widest label plus a value fits, else unpadded.
    let lw = if width >= 60 {
        labels.iter().map(|l| tw(l)).max().unwrap_or(0)
    } else {
        0
    };
    let mut out = Vec::new();

    let gen_v = match d.decode_tok_s {
        Some(v) => format!("{} tok/s", fmt_rate(v)),
        None => "n/a tok/s".into(),
    };
    let mut gen_items = vec![labelled(
        labels[0],
        lw,
        vec![Span::styled(
            gen_v,
            decode_style(app).add_modifier(Modifier::BOLD),
        )],
        th,
    )];
    match d.decode_tok_s {
        Some(v) if n > 1 => gen_items.push(vec![Span::raw(format!(
            "= {n} requests × {} tok/s",
            fmt_rate(v / n as f64)
        ))]),
        Some(v) if v > 0.0 => gen_items.push(vec![Span::styled("1 request", th.dim())]),
        Some(_) => gen_items.push(vec![Span::styled("idle", th.dim())]),
        None => {}
    }
    if app.decode_max > 0.0 {
        gen_items.push(vec![Span::styled(
            format!("session max {} tok/s", fmt_rate(app.decode_max.round())),
            th.dim(),
        )]);
    }
    out.extend(flow_gap(gen_items, width, GAP));

    let mut pp = vec![labelled(
        labels[1],
        lw,
        vec![Span::styled(
            format!(
                "{} tok/s now",
                d.prompt_tok_s.map(fmt_rate).unwrap_or_else(|| "n/a".into())
            ),
            Style::new(),
        )],
        th,
    )];
    pp.push(match last_big_prompt(app) {
        Some((new, s, r)) => vec![
            Span::styled("last big prompt ", th.dim()),
            Span::raw(format!("{} tok/s", fmt_num(r.round()))),
            Span::styled(
                format!(" ({} new tokens in {s:.2} s)", fmt_tok(new)),
                th.dim(),
            ),
        ],
        None => vec![Span::styled("last big prompt n/a", th.dim())],
    });
    out.extend(flow_gap(pp, width, GAP));

    let rec = recent(app);
    let last_ttft = rec.iter().find_map(|r| num(r, "ttft_ms"));
    let ttfts: Vec<f64> = rec.iter().filter_map(|r| num(r, "ttft_ms")).collect();
    let k = ttfts.len();
    let med = percentile(ttfts, 0.5);
    let ttft = vec![
        labelled(
            labels[2],
            lw,
            vec![
                Span::styled(
                    last_ttft.map(fmt_ms).unwrap_or_else(|| "n/a".into()),
                    ttft_style(last_ttft, th).add_modifier(Modifier::BOLD),
                ),
                Span::styled(" last request", th.dim()),
            ],
            th,
        ),
        vec![
            Span::styled(
                med.map(fmt_ms).unwrap_or_else(|| "n/a".into()),
                ttft_style(med, th),
            ),
            Span::styled(format!(" median of last {k}"), th.dim()),
        ],
    ];
    out.extend(flow_gap(ttft, width, GAP));

    let tps = tokens_per_step(app);
    let tps_s = tps
        .map(|v| format!("{v:.1}"))
        .unwrap_or_else(|| "n/a".into());
    let tp = vec![
        labelled(labels[3], lw, vec![Span::raw(tps_s.clone())], th),
        vec![Span::styled(
            format!("(speculative decoding: ~{tps_s} tokens accepted per model pass)"),
            th.dim(),
        )],
        item(
            "acceptance",
            d.draft_acceptance
                .map(|a| format!("{:.0} %", a * 100.0))
                .unwrap_or_else(|| "n/a".into()),
            Style::new(),
            th,
        ),
    ];
    out.extend(flow_gap(tp, width, GAP));
    out
}

/// `min a · avg b · max c <unit>`.
fn stat_text(s: Option<(f64, f64, f64)>, unit: &str) -> String {
    match s {
        Some((a, b, c)) => format!(
            "min {} · avg {} · max {} {unit}",
            fmt_rate(a),
            fmt_rate(b),
            fmt_rate(c)
        ),
        None => "no data yet".into(),
    }
}

/// `avg b <unit> (max c)`, the collapsed form.
fn stat_short(s: Option<(f64, f64, f64)>, unit: &str) -> String {
    match s {
        Some((_, b, c)) => format!("avg {} {unit} (max {})", fmt_rate(b), fmt_rate(c)),
        None => "no data yet".into(),
    }
}

/// The collapsed trends line.
fn trends_line(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let (g, t) = trend_values(app);
    flow_gap(
        vec![
            vec![Span::styled("trends, last 5 min", th.title())],
            item(
                "generation",
                stat_short(gen_stats(&g), "tok/s"),
                Style::new(),
                th,
            ),
            item(
                "first token",
                stat_short(ttft_stats(&t), "ms"),
                Style::new(),
                th,
            ),
        ],
        width,
        GAP,
    )
}

fn draw_trends(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let (g, t) = trend_values(app);
    let [a, _, b] = Layout::horizontal([
        Constraint::Fill(1),
        Constraint::Length(2),
        Constraint::Fill(1),
    ])
    .areas(area);
    let per = |w: u16| trend_samples(app).div_ceil(w.max(1) as usize);
    for (r, title, vals, max, style, stats) in [
        (
            a,
            "generation speed while generating · last 5 min",
            &g,
            false,
            th.series("decode"),
            stat_text(gen_stats(&g), "tok/s"),
        ),
        (
            b,
            "time to first token · last 5 min",
            &t,
            true,
            th.series("prompt"),
            stat_text(ttft_stats(&t), "ms"),
        ),
    ] {
        let [h, s, l] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Fill(1),
            Constraint::Length(1),
        ])
        .areas(r);
        f.render_widget(Paragraph::new(heading(title, r.width as usize, th)), h);
        let cols = buckets(vals, per(s.width), s.width as usize, max);
        let top = cols.iter().flatten().copied().fold(0.0f64, f64::max);
        let scale = if top > 0.0 { 1000.0 / top } else { 1.0 };
        let data: Vec<u64> = cols
            .iter()
            .map(|v| (v.unwrap_or(0.0) * scale).round().max(0.0) as u64)
            .collect();
        f.render_widget(Sparkline::default().data(&data).max(1000).style(style), s);
        f.render_widget(Paragraph::new(Line::styled(stats, th.dim())), l);
    }
}

/// The active-requests table (up to `max_rows`) and the "N more" line.
/// Returns the lines and the table's column headers (recorded as labels only when the block is drawn).
fn requests(app: &App, width: usize, max_rows: usize) -> (Vec<Line<'static>>, Vec<String>) {
    let th = app.theme;
    let all = app
        .metrics()
        .and_then(metrics::requests)
        .map_or(0, Vec::len);
    let now = now_s(app);
    let rows = app.top_requests(max_rows);
    if app
        .metrics()
        .is_some_and(|m| metrics::requests(m).is_none())
    {
        return (
            vec![Line::styled(
                "per-request rows not published by this engine (requests[] in /metrics)",
                th.dim(),
            )],
            Vec::new(),
        );
    }
    if rows.is_empty() {
        return (vec![Line::styled("no requests yet", th.dim())], Vec::new());
    }
    let cell = |r: &Value, c: usize| -> String {
        let n = |k: &str| num(r, k);
        match c {
            0 => r
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string(),
            1 => plain_phase(r.get("phase").and_then(Value::as_str).unwrap_or("-")).to_string(),
            2 => n("prompt_tokens")
                .map(|v| format!("{} tok", fmt_tok(v)))
                .unwrap_or("-".into()),
            3 => n("generated_tokens")
                .map(|v| format!("{} tok", fmt_tok(v)))
                .unwrap_or("-".into()),
            4 => match (r.get("phase").and_then(Value::as_str), n("tok_s_recent")) {
                (Some("decode"), Some(v)) => format!("{} tok/s", fmt_rate(v)),
                _ => match (n("generated_tokens"), gen_seconds(r, now)) {
                    (Some(g), Some(s)) if s > 0.0 && g > 0.0 => {
                        format!("{} tok/s", fmt_rate(g / s))
                    }
                    _ => "-".into(),
                },
            },
            5 => n("ttft_ms").map(fmt_ms).unwrap_or("-".into()),
            6 => match (
                n("started_at"),
                n("finished_at").map(|e| e / 1000.0).or(now),
            ) {
                (Some(s), Some(e)) => fmt_dur((e - s / 1000.0).max(0.0)),
                _ => "-".into(),
            },
            _ => String::new(),
        }
    };
    let heads: [(&str, bool); 7] = [
        ("request", false),
        ("phase", false),
        ("prompt", true),
        ("generated", true),
        ("speed", true),
        ("first token", true),
        ("running for", true),
    ];
    // Drop the id, then the duration, until the table fits (the details are on page 3).
    for set in [
        vec![0usize, 1, 2, 3, 4, 5, 6],
        vec![1, 2, 3, 4, 5, 6],
        vec![1, 2, 3, 4, 5],
        vec![1, 2, 3, 4],
    ] {
        let cols: Vec<Col> = set.iter().map(|i| col(heads[*i].0, heads[*i].1)).collect();
        let trows: Vec<TRow> = rows
            .iter()
            .map(|r| {
                let phase = r.get("phase").and_then(Value::as_str).unwrap_or("");
                TRow {
                    cells: set
                        .iter()
                        .map(|i| {
                            let st = if *i == 5 {
                                Some(ttft_style(num(r, "ttft_ms"), th))
                            } else {
                                None
                            };
                            (cell(r, *i), st)
                        })
                        .collect(),
                    style: th.phase(phase),
                }
            })
            .collect();
        let t = table(&cols, &trows, width, 0, 0, None, th);
        if t.hidden_right == 0 || set.len() == 4 {
            let mut lines = t.lines;
            let more = all.saturating_sub(rows.len());
            lines.push(Line::styled(
                if more > 0 {
                    format!("{more} more on page 3 (requests)")
                } else {
                    "all shown; details on page 3 (requests)".into()
                },
                th.dim(),
            ));
            return (lines, t.heads);
        }
    }
    unreachable!()
}

fn efficiency(app: &App, width: usize, collapsed: bool) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let rec = recent(app);
    let prompt: f64 = rec.iter().filter_map(|r| num(r, "prompt_tokens")).sum();
    let cached: f64 = rec
        .iter()
        .filter_map(|r| num(r, "restored_prefix_tokens"))
        .sum();
    let share = (prompt > 0.0).then(|| cached / prompt * 100.0);
    let pct = |v: Option<f64>| {
        v.map(|x| format!("{x:.0} %"))
            .unwrap_or_else(|| "n/a".into())
    };
    let accept = metrics::ratio(n("draft_accepted"), n("draft_proposed")).map(|r| r * 100.0);
    let slots = match (n("active"), n("max_seqs")) {
        (Some(a), Some(c)) => format!("{a:.0} of {c:.0}"),
        (Some(a), None) => format!("{a:.0}"),
        _ => "n/a".into(),
    };
    if collapsed {
        return flow_gap(
            vec![
                vec![Span::styled("efficiency", th.title())],
                item("prompt cache", pct(share), Style::new(), th),
                item("drafts accepted", pct(accept), Style::new(), th),
                item("request slots busy", slots, Style::new(), th),
            ],
            width,
            GAP,
        );
    }
    let lw = if width >= 60 {
        tw("speculative decoding")
    } else {
        0
    };
    let mut out = Vec::new();
    out.extend(flow_gap(
        vec![
            labelled(
                "prompt cache",
                lw,
                vec![
                    Span::styled(pct(share), th.bold()),
                    Span::styled(
                        format!(
                            " of prompt tokens served from cache (last {} requests)",
                            rec.len()
                        ),
                        th.dim(),
                    ),
                ],
                th,
            ),
            item(
                "tokens saved",
                n("prefix_reused_tokens")
                    .map(|v| format!("{} since start", fmt_tok(v)))
                    .unwrap_or_else(|| "n/a".into()),
                Style::new(),
                th,
            ),
        ],
        width,
        GAP,
    ));
    out.extend(flow_gap(
        vec![
            labelled(
                "speculative decoding",
                lw,
                vec![
                    Span::styled(pct(accept), th.bold()),
                    Span::styled(" of drafted tokens accepted since start", th.dim()),
                ],
                th,
            ),
            item(
                "now",
                pct(app.derived.draft_acceptance.map(|a| a * 100.0)),
                Style::new(),
                th,
            ),
        ],
        width,
        GAP,
    ));
    let mut conc = vec![labelled(
        "concurrency",
        lw,
        vec![
            Span::styled(slots, th.bold()),
            Span::styled(" request slots busy", th.dim()),
        ],
        th,
    )];
    if let Some(p) = n("peak_active") {
        conc.push(item("peak", format!("{p:.0}"), Style::new(), th));
    }
    if let (Some(l), Some(c)) = (n("logical_active"), n("max_live_seqs")) {
        conc.push(vec![
            Span::raw(format!("{l:.0} of {c:.0}")),
            Span::styled(" conversations held", th.dim()),
        ]);
    }
    out.extend(flow_gap(conc, width, GAP));
    out
}

fn hardware(app: &App, width: usize, collapsed: bool) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let pair = |u: Option<f64>, c: Option<f64>| match (u, c) {
        (Some(u), Some(c)) => {
            let (a, b) = (fmt_bytes(u), fmt_bytes(c));
            // `6.0 / 6.4 GiB` when both share a unit.
            Some(match (a.split_once(' '), b.split_once(' ')) {
                (Some((x, ua)), Some((y, ub))) if ua == ub => format!("{x} / {y} {ua}"),
                _ => format!("{a} / {b}"),
            })
        }
        (Some(u), None) => Some(fmt_bytes(u)),
        _ => None,
    };
    let prefix_ram = pair(n("prefix_tier.ram_bytes"), n("prefix_tier.ram_capacity"));
    let prefix_disk = pair(n("prefix_tier.disk_bytes"), n("prefix_tier.disk_capacity"));
    let swap_ram = pair(n("swap.ram_bytes"), n("swap.ram_limit_bytes"));
    let swap_disk = pair(n("swap.disk_bytes"), n("swap.disk_limit_bytes"));
    let mem_style = |r: Option<f64>| match r {
        Some(r) if r > 0.90 => th.warn(),
        _ => Style::new(),
    };
    let mut gpu_items: Vec<Vec<Vec<Span<'static>>>> = Vec::new();
    let mut note = None;
    match app.gpus() {
        GpuState::Ok(g) => {
            for g in g {
                let mem = match (g.mem_used_mib, g.mem_total_mib) {
                    (Some(u), Some(t)) => format!("{:.1} / {:.1} GiB", u / 1024.0, t / 1024.0),
                    _ => "n/a".into(),
                };
                let busy = g
                    .util_pct
                    .map(|u| format!("{u:.0} %"))
                    .unwrap_or_else(|| "n/a".into());
                gpu_items.push(if collapsed {
                    vec![vec![
                        Span::styled(format!("GPU {} ", g.index), th.bold()),
                        Span::raw(format!("{busy} ")),
                        Span::styled(mem.replace(" / ", "/"), mem_style(g.mem_ratio())),
                    ]]
                } else {
                    vec![
                        vec![Span::styled(format!("GPU {:<2}", g.index), th.bold())],
                        item("busy", busy, Style::new(), th),
                        item("memory", mem, mem_style(g.mem_ratio()), th),
                        item(
                            "power",
                            g.power_w
                                .map(|p| format!("{p:.0} W"))
                                .unwrap_or_else(|| "n/a".into()),
                            Style::new(),
                            th,
                        ),
                        vec![Span::styled(
                            g.temp_c
                                .map(|t| format!("{t:.0} C"))
                                .unwrap_or_else(|| "n/a C".into()),
                            crate::ui::temp_style(g.temp_c, th),
                        )],
                    ]
                });
            }
        }
        GpuState::Err(e) => note = Some(Span::styled(e.clone(), th.warn())),
        GpuState::Disabled => {
            note = Some(Span::styled(
                "GPU sampling off (--no-gpu or no nvidia-smi); page 5 shows the engine's view",
                th.dim(),
            ))
        }
    }
    let na = || "n/a".to_string();
    if collapsed {
        let mut items = vec![vec![Span::styled("hardware", th.title())]];
        for g in gpu_items {
            items.extend(g);
        }
        if note.is_some() {
            items.push(vec![Span::styled("GPU sampling off", th.dim())]);
        }
        items.push(item(
            "prefix cache",
            prefix_ram.unwrap_or_else(na).replace(" / ", "/") + " RAM",
            Style::new(),
            th,
        ));
        return flow_gap(items, width, GAP);
    }
    let mut out = Vec::new();
    for g in gpu_items {
        out.extend(flow_gap(g, width, GAP));
    }
    if let Some(s) = note {
        out.push(Line::from(s));
    }
    out.extend(flow_gap(
        vec![
            vec![Span::styled("cache tiers", th.bold())],
            item(
                "prompt (prefix) cache",
                format!(
                    "{} RAM · {} disk",
                    prefix_ram.unwrap_or_else(na),
                    prefix_disk.unwrap_or_else(na)
                ),
                Style::new(),
                th,
            ),
            item(
                "paused-conversation swap",
                format!(
                    "{} RAM · {} disk",
                    swap_ram.unwrap_or_else(na),
                    swap_disk.unwrap_or_else(na)
                ),
                Style::new(),
                th,
            ),
        ],
        width,
        GAP,
    ));
    out
}

fn totals(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let now = now_s(app);
    let rec = recent(app);
    // Finished requests only: generated tokens over the time from first token to finish.
    let done: Vec<(f64, f64)> = rec
        .iter()
        .filter(|r| num(r, "finished_at").is_some())
        .filter(|r| num(r, "generated_tokens").unwrap_or(0.0) > 0.0)
        .filter_map(|r| Some((num(r, "generated_tokens")?, gen_seconds(r, now)?)))
        .collect();
    let (g, s) = done
        .iter()
        .fold((0.0, 0.0), |(a, b), (g, s)| (a + g, b + s));
    let avg_speed = (s > 0.0).then(|| g / s);
    let ttft_avg = metrics::ratio(
        m.and_then(|m| metrics::first(m, &metrics::TTFT_SUM)),
        m.and_then(|m| metrics::first(m, &metrics::TTFT_COUNT)),
    );
    let ttfts: Vec<f64> = rec.iter().filter_map(|r| num(r, "ttft_ms")).collect();
    let k = ttfts.len();
    let p95 = percentile(ttfts, 0.95);
    let errors = n("request_errors.total");
    let mut out = Vec::new();
    out.extend(flow_gap(
        vec![
            item(
                "requests served",
                n("requests_completed")
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "n/a".into()),
                th.bold(),
                th,
            ),
            item(
                "tokens generated",
                m.and_then(|m| metrics::first(m, &metrics::GENERATED_TOKENS))
                    .map(fmt_tok)
                    .unwrap_or_else(|| "n/a".into()),
                th.bold(),
                th,
            ),
            item(
                "avg generation speed",
                avg_speed
                    .map(|v| {
                        format!(
                            "{} tok/s per request (last {} finished)",
                            fmt_rate(v),
                            done.len()
                        )
                    })
                    .unwrap_or_else(|| "n/a".into()),
                Style::new(),
                th,
            ),
        ],
        width,
        GAP,
    ));
    out.extend(flow_gap(
        vec![
            item(
                "first token avg",
                match (ttft_avg, n("ttft_count")) {
                    (Some(a), Some(c)) => format!("{} (all {c:.0})", fmt_ms(a)),
                    (Some(a), None) => fmt_ms(a),
                    _ => "n/a".into(),
                },
                ttft_style(ttft_avg, th),
                th,
            ),
            item(
                "p95",
                p95.map(|v| format!("{} (last {k})", fmt_ms(v)))
                    .unwrap_or_else(|| "n/a".into()),
                ttft_style(p95, th),
                th,
            ),
        ],
        width,
        GAP,
    ));
    let last = match app.last_error() {
        Some(e) => vec![
            Span::styled("last error ", th.dim()),
            Span::styled(format!("{} UTC ", fmt_hms(e.unix_ms)), th.dim()),
            Span::styled(e.text.clone(), th.err()),
        ],
        None => vec![
            Span::styled("last error ", th.dim()),
            Span::styled("none", th.ok()),
        ],
    };
    out.extend(flow_gap(
        vec![
            item(
                "errors",
                errors
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "n/a".into()),
                match errors {
                    Some(e) if e > 0.0 => th.err(),
                    _ => th.ok(),
                },
                th,
            ),
            last,
        ],
        width,
        GAP,
    ));
    out
}

// ---------------------------------------------------------------- layout

/// Optional blocks, dropped in this order when even the collapsed layout does not fit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Block {
    Requests,
    Hardware,
    Efficiency,
    Trends,
}

pub const DROP_ORDER: [Block; 4] = [
    Block::Hardware,
    Block::Efficiency,
    Block::Trends,
    Block::Requests,
];

pub fn draw(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let w = area.width as usize;
    let tw_ = w.saturating_sub(1);
    let head = header(app, tw_);
    let spd = speed(app, tw_);
    let tot = totals(app, tw_);
    // Fixed: header, the speed block and the totals with their headings.
    let fixed = head.len() + 1 + spd.len() + 1 + tot.len();
    let h = area.height as usize;

    // Full layout: every block expanded.
    let full_eff = efficiency(app, tw_, false);
    let full_hw = hardware(app, tw_, false);
    let (full_req, full_heads) = requests(app, tw_, 5);
    let full_need = fixed + 1 + full_req.len() + 1 + full_eff.len() + 1 + full_hw.len() + 5;
    let full = w >= FULL_WIDTH && full_need <= h;

    let (req, eff, hw, trend_h, trend_line, req_heads);
    let mut hidden: Vec<&str> = Vec::new();
    if full {
        req = full_req;
        req_heads = full_heads;
        eff = full_eff;
        hw = full_hw;
        trend_h = 5 + (h - full_need);
        trend_line = Vec::new();
    } else {
        let (mut r, heads) = requests(app, tw_, 3);
        req_heads = heads;
        let mut e = efficiency(app, tw_, true);
        let mut g = hardware(app, tw_, true);
        let mut t = trends_line(app, tw_);
        let need = |r: &Vec<Line>, e: &Vec<Line>, g: &Vec<Line>, t: &Vec<Line>| {
            fixed + if r.is_empty() { 0 } else { 1 + r.len() } + e.len() + g.len() + t.len()
        };
        for b in DROP_ORDER {
            if need(&r, &e, &g, &t) <= h {
                break;
            }
            let (v, name) = match b {
                Block::Requests => (&mut r, "requests"),
                Block::Hardware => (&mut g, "hardware"),
                Block::Efficiency => (&mut e, "efficiency"),
                Block::Trends => (&mut t, "trends"),
            };
            v.clear();
            hidden.push(name);
        }
        req = r;
        eff = e;
        hw = g;
        trend_h = 0;
        trend_line = t;
    }
    let hd = |title: &str| heading(title, w, th);
    let mut constraints = vec![Constraint::Length(head.len() as u16)];
    let mut parts: Vec<Option<Vec<Line<'static>>>> = vec![Some(head)];
    fn push(
        parts: &mut Vec<Option<Vec<Line<'static>>>>,
        c: &mut Vec<Constraint>,
        lines: Vec<Line<'static>>,
    ) {
        c.push(Constraint::Length(lines.len() as u16));
        parts.push(Some(lines));
    }
    let mut speed_block = vec![hd("Speed right now")];
    speed_block.extend(spd);
    push(&mut parts, &mut constraints, speed_block);
    let trends_at = parts.len();
    if full {
        constraints.push(Constraint::Length(trend_h as u16));
        parts.push(None);
    } else if !trend_line.is_empty() {
        push(&mut parts, &mut constraints, trend_line);
    }
    if !req.is_empty() {
        let n_act = app
            .metrics()
            .and_then(|m| metrics::num(m, "active"))
            .unwrap_or(0.0);
        let mut b = vec![hd(&format!("Requests · {n_act:.0} active"))];
        b.extend(req);
        req_heads.iter().for_each(|h| note_label(h));
        push(&mut parts, &mut constraints, b);
    }
    if full {
        let mut b = vec![hd("Efficiency")];
        b.extend(eff);
        push(&mut parts, &mut constraints, b);
        let mut b = vec![hd("Hardware")];
        b.extend(hw);
        push(&mut parts, &mut constraints, b);
    } else {
        if !eff.is_empty() {
            push(&mut parts, &mut constraints, eff);
        }
        if !hw.is_empty() {
            push(&mut parts, &mut constraints, hw);
        }
    }
    let up = app
        .uptime_s()
        .map(|u| format!("Totals since the engine started ({} ago)", fmt_dur(u)))
        .unwrap_or_else(|| "Totals since the engine started".into());
    let mut b = vec![hd(&up)];
    let mut tot = tot;
    if !hidden.is_empty()
        && let Some(last) = tot.last_mut()
    {
        let note = format!("   hidden at this size: {}", hidden.join(", "));
        if line_w(last) + tw(&note) <= tw_ {
            last.spans.push(Span::styled(note, th.dim()));
        }
    }
    b.extend(tot);
    push(&mut parts, &mut constraints, b);
    constraints.push(Constraint::Min(0));
    let areas = Layout::vertical(constraints).split(area);
    for (i, p) in parts.into_iter().enumerate() {
        let r = areas[i];
        match p {
            Some(lines) => {
                // One space of left margin except the headings, which start at column 0.
                let lines: Vec<Line> = lines
                    .into_iter()
                    .map(|mut l| {
                        let is_heading = l.spans.first().is_some_and(|s| s.content == "── ");
                        if !is_heading {
                            l.spans.insert(0, Span::raw(" "));
                        }
                        l
                    })
                    .collect();
                f.render_widget(Paragraph::new(lines), r);
            }
            None if i == trends_at => draw_trends(f, r, app),
            None => {}
        }
    }
}
