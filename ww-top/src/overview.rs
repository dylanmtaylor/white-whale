//! Page 1, the user overview (docs/dashboard.md, "Two audiences"): plain-language answers to "how fast is it,
//! what is it doing, is it healthy". From 120 columns (and enough rows) a panel layout: header, status strip,
//! generation (block-digit hero number) beside first token & prompt processing, the two trend sparklines,
//! requests, efficiency gauges, hardware gauges. Below that (or when the terminal is short) the compact text
//! layout: trends, efficiency and hardware collapse into one summary line each and the requests show three rows.
//! Gauges are text (`[####....]`), so colour on and off render the same characters. Pages 2–9 hold the detail
//! (session totals: page 2; errors: page 9).
//!
//! Layout rule of this page: nothing moves when the numbers change. Every value is drawn in a fixed-width,
//! right-aligned field (`n/a` padded the same way), every block has a constant height (the request table
//! always reserves its rows, the trend sparklines have a fixed height), so wrapping and block placement depend
//! only on the terminal size.
use crate::app::App;
use crate::client::GpuState;
use crate::metrics;
use crate::theme::Theme;
use crate::ui::{
    Kv, decode_style, flow_gap, fmt_bytes, fmt_dur, fmt_num, fmt_rate, gauge_spans, item,
    kv, note_label, now_s, pad, tw,
};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block as Panel, BorderType, Padding, Paragraph, Sparkline, SparklineBar};
use serde_json::Value;

/// Width from which every block is drawn in full.
pub const FULL_WIDTH: usize = 100;
/// Requests considered "recent" for medians, cache share and averages.
const RECENT: usize = 20;
/// The trends window.
const TREND_S: f64 = 300.0;
const GAP: usize = 3;
/// Request rows of the compact layout.
const REQ_ROWS_SHORT: usize = 3;
/// GPU rows reserved in the hardware block (TP2: two cards).
const GPU_ROWS: usize = 2;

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
    app.metrics().map_or(0, metrics::generating)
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

// ---------------------------------------------------------------- fixed-width fields

/// `v` with `prec` decimals right-aligned in `w` cells; `n/a` in the same width.
fn fx(v: Option<f64>, w: usize, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:>w$.prec$}"),
        _ => format!("{:>w$}", "n/a"),
    }
}

/// A tok/s rate in a 6-cell field: one decimal below 1,000 (` 139.8`), whole from 1,000 (` 13034`); fixed up
/// to 99,999 (`   n/a` when unknown).
pub fn f_rate(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() && x.abs() < 999.95 => format!("{x:>6.1}"),
        Some(x) if x.is_finite() => format!("{x:>6.0}"),
        _ => format!("{:>6}", "n/a"),
    }
}

/// A min / avg / max value: tok/s as [`f_rate`], milliseconds whole in 7 cells.
fn f_stat(v: Option<f64>, unit: &str) -> String {
    if unit == "tok/s" {
        f_rate(v)
    } else {
        fx(v, 7, 0)
    }
}

/// A percentage of a ratio (0..1) in a 3-cell field plus ` %`.
fn f_pct(r: Option<f64>) -> String {
    format!("{} %", fx(r.map(|r| r * 100.0), 3, 0))
}

/// Milliseconds in an 8-cell field: `   98 ms`, `  12.3 s` from 10 s.
fn f_ms(v: Option<f64>) -> String {
    match v {
        Some(ms) if ms >= 10_000.0 => format!("{:>6.1} s", ms / 1000.0),
        Some(ms) => format!("{ms:>5.0} ms"),
        None => format!("{:>8}", "n/a"),
    }
}

/// A token count in a 7-cell field (`  37.9k`, `  12.42M`).
fn f_tok(v: Option<f64>) -> String {
    format!("{:>7}", v.map(fmt_tok).unwrap_or_else(|| "n/a".into()))
}

/// A duration in a 6-cell field (`1h09m`, `3d04h`).
fn f_dur(v: Option<f64>) -> String {
    format!("{:>6}", v.map(fmt_dur).unwrap_or_else(|| "n/a".into()))
}

/// A whole count in `w` cells.
fn f_int(v: Option<f64>, w: usize) -> String {
    fx(v, w, 0)
}

/// `s` cut or padded to exactly `w` cells.
fn fit(s: &str, w: usize, right: bool) -> String {
    let cut: String = s.chars().take(w).collect();
    pad(&cut, w, right)
}

/// Tokens as `622.4k`, `37,944` stays `37.9k`, small counts whole.
fn fmt_tok(v: f64) -> String {
    if v.abs() >= 1000.0 && v.abs() < 1e4 {
        format!("{:.1}k", v / 1e3)
    } else {
        fmt_num(v.round())
    }
}

/// A token count in at most 4 cells (`999`, `9.9k`, `143k`, `2.4M`) for the `done/total` prompt cell.
fn fmt_short(v: f64) -> String {
    let a = v.abs();
    if a >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if a >= 1e4 {
        format!("{:.0}k", v / 1e3)
    } else if a >= 1e3 {
        format!("{:.1}k", v / 1e3)
    } else {
        format!("{}", v.round())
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

/// Prompt tokens computed so far and to compute, summed over the requests reading a prompt (restored prefix
/// tokens excluded on both sides): `(done, total)`; `None` when no request is reading or the rows lack the
/// fields.
pub fn prompt_progress(app: &App) -> Option<(f64, f64)> {
    let rows = app.metrics().and_then(metrics::requests)?;
    let mut done = 0.0;
    let mut total = 0.0;
    let mut any = false;
    for r in rows.iter().filter(|r| r.get("phase").and_then(Value::as_str) == Some("prefill")) {
        let restored = num(r, "restored_prefix_tokens").unwrap_or(0.0);
        let (Some(p), Some(d)) = (num(r, "prompt_tokens"), num(r, "prompt_tokens_done")) else {
            continue;
        };
        total += (p - restored).max(0.0);
        done += (d - restored).max(0.0).min((p - restored).max(0.0));
        any = true;
    }
    (any && total > 0.0).then_some((done, total))
}

/// The rate a request's prompt is being read at: new prompt tokens done (restored prefix excluded) over the
/// time since it started, minus its preparation; `None` until something has been computed.
fn prefill_rate(r: &Value, now: Option<f64>) -> Option<f64> {
    let done = num(r, "prompt_tokens_done")? - num(r, "restored_prefix_tokens").unwrap_or(0.0);
    let secs = now? - num(r, "started_at")? / 1000.0 - num(r, "prepare_ms").unwrap_or(0.0) / 1000.0;
    (done > 0.0 && secs > 0.0).then(|| done / secs)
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

/// Width of the health field in the header (`unhealthy (/health 503)` fits; longer states are cut).
const HEALTH_W: usize = 24;

/// The header: the 3-row whale (when `whale`; terminals under 20 rows get none) in its fixed `whale::field_w`
/// field in place of a title, then
/// revision, model, uptime and health (the generation rate is in the panel right below, not repeated here).
/// Every header row starts with the field (blank below the whale), so the title column never moves.
fn header(app: &App, width: usize, whale: bool) -> Vec<Line<'static>> {
    let th = app.theme;
    if !whale {
        return header_text(app, width);
    }
    let fw = crate::whale::field_w(app.whale);
    let whale = crate::whale::frame_parts(app.whale, app.anim_tick);
    let mut text = header_text(app, width.saturating_sub(fw + 1));
    // As many rows as the whale is tall (the extra rows hold only the whale).
    while text.len() < whale.len() {
        text.push(Line::raw(""));
    }
    text.into_iter()
        .enumerate()
        .map(|(i, mut l)| {
            let cell = match whale.get(i) {
                Some(w) => whale_spans(w, th),
                None => vec![Span::raw(" ".repeat(fw))],
            };
            let mut spans = cell;
            spans.push(Span::raw(" "));
            spans.extend(l.spans);
            l.spans = spans;
            l
        })
        .collect()
}

/// One whale row on the default background (no fill, palettes vary): the body bold white, the eye in the accent,
/// the spout light blue.
fn whale_spans(row: &[(char, crate::whale::Part)], th: Theme) -> Vec<Span<'static>> {
    use crate::whale::Part;
    let style = |p: Part| match p {
        Part::Eye => th.accent().add_modifier(Modifier::BOLD),
        Part::Spout => th.color(Color::LightBlue).add_modifier(Modifier::BOLD),
        Part::Blank => Style::new(),
        Part::Body => th.color(Color::White).add_modifier(Modifier::BOLD),
    };
    let mut out: Vec<Span<'static>> = Vec::new();
    let mut run = String::new();
    let mut cur: Option<Style> = None;
    for (c, p) in row {
        let st = style(*p);
        if cur.is_some_and(|x| x != st) {
            out.push(Span::styled(std::mem::take(&mut run), cur.unwrap()));
        }
        cur = Some(st);
        run.push(*c);
    }
    if let Some(st) = cur {
        out.push(Span::styled(run, st));
    }
    out
}

fn header_text(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let model = app
        .cur_ok
        .as_ref()
        .and_then(|s| s.model.clone())
        .unwrap_or_else(|| "?".into());
    // No title text: the whale in front of the header stands for it (the name is in the footer).
    let mut items = Vec::new();
    if let Some(v) = crate::ui::version(app) {
        items.push(vec![Span::raw(v)]);
    }
    // The model name without a label, so the generation rate still fits beside the whale at 120 columns.
    items.push(vec![Span::styled(model, th.bold())]);
    items.push(item("up", f_dur(app.uptime_s()), Style::new(), th));
    let health = match (app.status(), app.health()) {
        (crate::client::Status::Ok, Some(h)) if h.ok() => Span::styled(
            fit("healthy", HEALTH_W, false),
            th.ok().add_modifier(Modifier::BOLD),
        ),
        (crate::client::Status::Ok, Some(h)) => Span::styled(
            fit(
                &format!(
                    "unhealthy (/health {})",
                    h.code
                        .map(|c| c.to_string())
                        .or(h.error.clone())
                        .unwrap_or_else(|| "?".into())
                ),
                HEALTH_W,
                false,
            ),
            th.err(),
        ),
        _ => {
            let s = crate::ui::status_span(app);
            Span::styled(fit(&s.content, HEALTH_W, false), s.style)
        }
    };
    items.push(vec![health]);
    let mut lines = flow_gap(items, width, GAP);
    lines.extend(flow_gap(
        vec![
            vec![Span::styled(app.base.clone(), th.dim())],
            // Reserved so pausing never reflows the line.
            vec![Span::styled(
                if app.paused { "PAUSED" } else { "      " },
                th.warn().add_modifier(Modifier::BOLD),
            )],
        ],
        width,
        GAP,
    ));
    lines
}

/// "Speed right now": generation, prompt processing, time to first token (one line each from 120 columns).
pub fn speed(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let d = &app.derived;
    let n = generating(app);
    let labels = [
        "generation (decode)",
        "prompt processing (prefill)",
        "time to first token",
    ];
    // Labels aligned when the widest label plus a value fits, else unpadded.
    let lw = if width >= 60 {
        labels.iter().map(|l| tw(l)).max().unwrap_or(0)
    } else {
        0
    };
    let mut out = Vec::new();

    let per_req = d
        .decode_tok_s
        .filter(|v| *v > 0.0 && n > 0)
        .map(|v| v / n as f64);
    out.extend(flow_gap(
        vec![
            labelled(
                labels[0],
                lw,
                vec![Span::styled(
                    format!("{} tok/s", f_rate(d.decode_tok_s)),
                    decode_style(app).add_modifier(Modifier::BOLD),
                )],
                th,
            ),
            vec![
                Span::raw(f_int(Some(n as f64), 2)),
                Span::styled(" generating × ", th.dim()),
                Span::raw(f_rate(per_req)),
                Span::styled(" tok/s each", th.dim()),
            ],
            vec![
                Span::styled("max seen ", th.dim()),
                Span::raw(f_rate((app.decode_max > 0.0).then_some(app.decode_max))),
                Span::styled(" tok/s", th.dim()),
            ],
        ],
        width,
        GAP,
    ));

    let big = last_big_prompt(app);
    out.extend(flow_gap(
        vec![
            labelled(
                labels[1],
                lw,
                vec![
                    Span::raw(format!("{} tok/s", f_rate(app.prompt_tok_s_recent()))),
                    Span::styled(" now", th.dim()),
                ],
                th,
            ),
            vec![
                Span::styled("last big prompt ", th.dim()),
                Span::raw(format!("{} tok/s", f_rate(big.map(|b| b.2)))),
                Span::styled(" (", th.dim()),
                Span::raw(f_tok(big.map(|b| b.0))),
                Span::styled(" new tokens in ", th.dim()),
                Span::raw(fx(big.map(|b| b.1), 6, 2)),
                Span::styled(" s)", th.dim()),
            ],
        ],
        width,
        GAP,
    ));

    let rec = recent(app);
    let last_ttft = rec.iter().find_map(|r| num(r, "ttft_ms"));
    let ttfts: Vec<f64> = rec.iter().filter_map(|r| num(r, "ttft_ms")).collect();
    let k = ttfts.len();
    let med = percentile(ttfts, 0.5);
    out.extend(flow_gap(
        vec![
            labelled(
                labels[2],
                lw,
                vec![
                    Span::styled(
                        f_ms(last_ttft),
                        ttft_style(last_ttft, th).add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(" last request", th.dim()),
                ],
                th,
            ),
            vec![
                Span::styled(f_ms(med), ttft_style(med, th)),
                Span::styled(" median of last ", th.dim()),
                Span::raw(f_int(Some(k as f64), 2)),
            ],
        ],
        width,
        GAP,
    ));
    out
}

/// `avg b <unit> (max c)`, the collapsed form.
fn stat_short(s: Option<(f64, f64, f64)>, unit: &str) -> String {
    format!(
        "avg last 5 min {} {unit} (max {})",
        f_stat(s.map(|s| s.1), unit),
        f_stat(s.map(|s| s.2), unit)
    )
}

/// The collapsed trends line.
fn trends_line(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let (g, t) = trend_values(app);
    flow_gap(
        vec![
            vec![Span::styled("trends", th.title())],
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

/// Request table columns: header, cell width, right-aligned.
const REQ_COLS: [(&str, usize, bool); 7] = [
    ("request", 18, false),
    ("phase", 14, false),
    ("prompt", 10, true),
    ("generated", 10, true),
    ("speed", 13, true),
    ("first token", 11, true),
    ("running for", 11, true),
];

/// The column set shown at `width` (the width only): drop the id, then the duration, until the table fits
/// (the details are on page 3).
fn req_set(width: usize) -> Vec<usize> {
    let sets = [
        vec![0usize, 1, 2, 3, 4, 5, 6],
        vec![1, 2, 3, 4, 5, 6],
        vec![1, 2, 3, 4, 5],
        vec![1, 2, 3, 4],
    ];
    let w = |s: &Vec<usize>| s.iter().map(|i| REQ_COLS[*i].1).sum::<usize>() + 2 * (s.len() - 1);
    sets.iter()
        .find(|s| w(s) <= width)
        .unwrap_or(&sets[3])
        .clone()
}

/// The requests block title with the in-flight counts in fixed-width fields (the header has no separate
/// active / waiting line): generating, reading prompt, waiting. Shorter wording when `width` is narrow.
pub fn requests_title(app: &App, width: usize) -> String {
    let m = app.metrics();
    let rows = m.and_then(metrics::requests);
    let gen_ = Some(generating(app) as f64);
    let prefill = rows.map(|r| {
        r.iter()
            .filter(|r| r.get("phase").and_then(Value::as_str) == Some("prefill"))
            .count() as f64
    });
    let waiting = m.and_then(|m| metrics::num(m, "waiting"));
    let (g, p, w) = (f_int(gen_, 2), f_int(prefill, 2), f_int(waiting, 2));
    [
        format!("Active requests · {g} generating · {p} reading prompt · {w} waiting"),
        format!("Active requests · {g} generating · {p} prompt · {w} waiting"),
        format!("Active · {g} gen · {p} prompt · {w} wait"),
    ]
    .into_iter()
    .find(|t| tw(t) + 4 <= width)
    .unwrap_or_else(|| format!("Active · {g} gen · {p} prompt · {w} wait"))
}

/// A request's speed: the recent decode rate while generating, else generated tokens over generating time.
fn row_speed(app: &App, r: &Value, now: Option<f64>) -> Option<f64> {
    app.request_speed(r, now)
}

/// A speed against the best steady rate seen (the top per-concurrency maximum): green from 90 %, yellow below 50 %.
fn speed_style(v: Option<f64>, max: f64, th: Theme) -> Style {
    match v {
        Some(v) if max > 0.0 && v >= 0.9 * max => th.ok(),
        Some(v) if max > 0.0 && v < 0.5 * max => th.warn(),
        _ => Style::new(),
    }
}

/// The active-requests table: the column header, exactly `max_rows` rows (blank when there are fewer requests)
/// and the "N more" line. Returns the lines and the column headers. Column widths are fixed (`REQ_COLS`); the
/// phase is a coloured badge, speed and first token are coloured, the newest request is bold, done rows dim.
fn requests(app: &App, width: usize, max_rows: usize) -> (Vec<Line<'static>>, Vec<String>) {
    let th = app.theme;
    let all = app
        .metrics()
        .and_then(metrics::requests)
        .map_or(0, Vec::len);
    let now = now_s(app);
    let rows = app.top_requests(max_rows);
    let published = !app
        .metrics()
        .is_some_and(|m| metrics::requests(m).is_none());
    let cell = |r: &Value, c: usize| -> String {
        let n = |k: &str| num(r, k);
        match c {
            0 => r
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("-")
                .to_string(),
            1 => plain_phase(r.get("phase").and_then(Value::as_str).unwrap_or("-")).to_string(),
            // A request reading its prompt: tokens done of total (restored rows count as done at once), and
            // the rate it is being read at; the first token is still pending.
            2 => match (r.get("phase").and_then(Value::as_str), n("prompt_tokens"), n("prompt_tokens_done")) {
                (Some("prefill"), Some(p), Some(d)) => format!("{}/{}", fmt_short(d.min(p)), fmt_short(p)),
                (_, Some(v), _) => format!("{} tok", fmt_tok(v)),
                _ => "-".into(),
            },
            3 => n("generated_tokens")
                .map(|v| format!("{} tok", fmt_tok(v)))
                .unwrap_or("-".into()),
            4 => if r.get("phase").and_then(Value::as_str) == Some("prefill") {
                prefill_rate(r, now)
            } else {
                row_speed(app, r, now)
            }
            .map(|v| format!("{} tok/s", f_rate(Some(v))))
            .unwrap_or("-".into()),
            5 => n("ttft_ms").map(|v| f_ms(Some(v))).unwrap_or("-".into()),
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
    let set = req_set(width);
    let mut head: Vec<Span<'static>> = Vec::new();
    for (k, i) in set.iter().enumerate() {
        let (h, w, right) = REQ_COLS[*i];
        if k > 0 {
            head.push(Span::raw("  "));
        }
        head.push(Span::styled(fit(h, w, right), th.header()));
    }
    let mut lines = vec![Line::from(head)];
    let started = |r: &Value| num(r, "started_at").unwrap_or(0.0);
    let newest = rows
        .iter()
        .enumerate()
        .max_by(|a, b| {
            started(a.1)
                .partial_cmp(&started(b.1))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i);
    for (ri, r) in rows.iter().enumerate() {
        let phase = r.get("phase").and_then(Value::as_str).unwrap_or("");
        let mut base = if phase == "done" {
            th.dim()
        } else {
            Style::new()
        };
        if newest == Some(ri) {
            base = base.add_modifier(Modifier::BOLD);
        }
        let mut spans: Vec<Span<'static>> = Vec::new();
        for (k, i) in set.iter().enumerate() {
            let (_, w, right) = REQ_COLS[*i];
            if k > 0 {
                spans.push(Span::raw("  "));
            }
            let text = fit(cell(r, *i).trim(), w, right);
            match *i {
                1 => {
                    // The phase word as a badge, the padding plain.
                    let word = text.trim_end().to_string();
                    let rest = w - tw(&word);
                    spans.push(Span::styled(word, th.badge(phase)));
                    spans.push(Span::raw(" ".repeat(rest)));
                }
                // A reading request's speed is a prompt rate: prompt colour, never judged against the
                // generation maximum (a 2k tok/s read is not a fast decode).
                4 if phase == "prefill" => spans.push(Span::styled(
                    text,
                    base.patch(th.color(Color::LightBlue)),
                )),
                4 => spans.push(Span::styled(
                    text,
                    base.patch(speed_style(row_speed(app, r, now), app.decode_max, th)),
                )),
                5 => spans.push(Span::styled(
                    text,
                    base.patch(ttft_style(num(r, "ttft_ms"), th)),
                )),
                _ => spans.push(Span::styled(text, base)),
            }
        }
        lines.push(Line::from(spans));
    }
    while lines.len() < max_rows + 1 {
        lines.push(Line::raw(""));
    }
    // An empty table says why in its first (otherwise blank) row.
    if rows.is_empty() && max_rows > 0 {
        let msg = if published {
            "no requests yet"
        } else {
            "per-request rows not published by this engine (requests[] in /metrics)"
        };
        lines[1] = Line::styled(msg, th.dim());
    }
    lines.push(Line::from(vec![
        Span::raw(f_int(Some(all.saturating_sub(rows.len()) as f64), 3)),
        Span::styled(" more on page 3 (requests)", th.dim()),
    ]));
    let heads = set.iter().map(|i| REQ_COLS[*i].0.to_string()).collect();
    (lines, heads)
}

/// The collapsed efficiency line.
fn efficiency(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let rec = recent(app);
    let prompt: f64 = rec.iter().filter_map(|r| num(r, "prompt_tokens")).sum();
    let cached: f64 = rec
        .iter()
        .filter_map(|r| num(r, "restored_prefix_tokens"))
        .sum();
    let share = (prompt > 0.0).then(|| cached / prompt);
    let accept = metrics::ratio(n("draft_accepted"), n("draft_proposed"));
    let slots = format!("{} of {}", f_int(n("active"), 2), f_int(n("max_seqs"), 2));
    flow_gap(
        vec![
            vec![Span::styled("efficiency", th.title())],
            item("prompt cache", f_pct(share), Style::new(), th),
            item("drafts accepted", f_pct(accept), Style::new(), th),
            item("request slots busy", slots, Style::new(), th),
        ],
        width,
        GAP,
    )
}

/// `used / capacity` in a fixed field (`6.0 / 6.0 GiB`, `512.0 MiB / 6.0 GiB`): 19 cells, 13 compact.
fn f_pair(u: Option<f64>, c: Option<f64>, compact: bool) -> String {
    let s = match (u, c) {
        (Some(u), Some(c)) => {
            let (a, b) = (fmt_bytes(u), fmt_bytes(c));
            // `6.0 / 6.4 GiB` when both share a unit.
            match (a.split_once(' '), b.split_once(' ')) {
                (Some((x, ua)), Some((y, ub))) if ua == ub => format!("{x} / {y} {ua}"),
                _ => format!("{a} / {b}"),
            }
        }
        (Some(u), None) => fmt_bytes(u),
        _ => "n/a".into(),
    };
    if compact {
        format!("{:>13}", s.replace(" / ", "/"))
    } else {
        format!("{s:>19}")
    }
}

/// The collapsed hardware line: per GPU busy and memory, the prompt cache RAM.
fn hardware(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let mut items = vec![vec![Span::styled("hardware", th.title())]];
    match app.gpus() {
        GpuState::Ok(g) => {
            for g in g {
                // The used field is as wide as the card's (constant) total, so it never moves.
                let total = fx(g.mem_total_mib.map(|t| t / 1024.0), 0, 1);
                let mem = format!(
                    "{}/{total} GiB",
                    fx(g.mem_used_mib.map(|u| u / 1024.0), tw(&total), 1)
                );
                items.push(vec![
                    Span::styled(format!("GPU {} ", g.index), th.bold()),
                    Span::raw(format!("{} % ", f_int(g.util_pct, 3))),
                    Span::styled(
                        mem,
                        match g.mem_ratio() {
                            Some(r) if r > 0.90 => th.warn(),
                            _ => Style::new(),
                        },
                    ),
                ]);
            }
        }
        _ => items.push(vec![Span::styled("GPU sampling off", th.dim())]),
    }
    items.push(vec![
        Span::styled("prefix cache ", th.dim()),
        Span::raw(f_pair(
            n("prefix_tier.ram_bytes"),
            n("prefix_tier.ram_capacity"),
            true,
        )),
        Span::styled(" RAM", th.dim()),
    ]);
    flow_gap(items, width, GAP)
}

/// Session totals (page 2; they used to close the overview): requests, tokens, average speed, first token
/// average and p95, errors.
pub fn session_totals(app: &App) -> Vec<Kv> {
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
    let na = || "n/a".to_string();
    vec![
        kv(
            "requests served",
            n("requests_completed")
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(na),
            th.bold(),
        ),
        kv(
            "tokens generated",
            m.and_then(|m| metrics::first(m, &metrics::GENERATED_TOKENS))
                .map(fmt_tok)
                .unwrap_or_else(na),
            th.bold(),
        ),
        kv(
            "tok/s per request",
            avg_speed
                .map(|v| format!("{} (last {})", fmt_rate(v), done.len()))
                .unwrap_or_else(na),
            Style::new(),
        ),
        kv(
            "first token avg",
            match (ttft_avg, n("ttft_count")) {
                (Some(a), Some(c)) => format!("{} (all {c:.0})", fmt_ms(a)),
                (Some(a), None) => fmt_ms(a),
                _ => na(),
            },
            ttft_style(ttft_avg, th),
        ),
        kv(
            "first token p95",
            p95.map(|v| format!("{} (last {k})", fmt_ms(v)))
                .unwrap_or_else(na),
            ttft_style(p95, th),
        ),
        kv(
            "errors",
            errors.map(|v| format!("{v:.0}")).unwrap_or_else(na),
            match errors {
                Some(e) if e > 0.0 => th.err(),
                _ => th.ok(),
            },
        ),
    ]
}

/// The newest error event as `HH:MM:SS PST text` (local time), cut to `w` cells (page 9).
pub fn last_error_text(app: &App, w: usize) -> Option<String> {
    app.last_error().map(|e| {
        let t = crate::ui::local_time(e.unix_ms).hms_zone();
        fit(&format!("{t} {}", e.text), w, false)
            .trim_end()
            .to_string()
    })
}

// ---------------------------------------------------------------- full layout: panels, gauges, hero number

/// Gauge cells inside the brackets: efficiency and cache tiers, GPUs, the hero's share of the session max.
const GAUGE_W: usize = 12;

/// Efficiency and cache-tier gauge cells at panel inner `width`: narrower gauges below 112 columns, so each row
/// still fits on one line.
fn gauge_w(width: usize) -> usize {
    if width >= 112 { GAUGE_W } else { 7 }
}
const GPU_GAUGE_W: usize = 10;
/// The first-token gauge: 0 to `TTFT_SCALE_MS`, `TTFT_GAUGE_W` cells.
pub const TTFT_SCALE_MS: f64 = 2000.0;
const TTFT_GAUGE_W: usize = 30;
/// Width of the generation panel when the two top panels cannot split evenly (its hero row plus borders).
const HERO_W: usize = 60;
/// Inner width from which the first-token panel uses its long wording.
const LATENCY_WIDE: usize = 54;
/// Panel heights (borders included).
const HERO_H: usize = 2 + 5;

/// A rounded panel with a dim-accent border and a bold coloured title (recorded as a label).
fn rpanel(th: Theme, title: Vec<Span<'static>>, padded: bool) -> Panel<'static> {
    let text: String = title.iter().map(|s| s.content.to_string()).collect();
    note_label(&text);
    let mut spans = vec![Span::raw(" ")];
    spans.extend(title);
    spans.push(Span::raw(" "));
    let b = Panel::bordered()
        .border_type(BorderType::Rounded)
        .border_style(th.border())
        .title(Line::from(spans));
    if padded {
        b.padding(Padding::horizontal(1))
    } else {
        b
    }
}

fn title_spans(t: &str, th: Theme) -> Vec<Span<'static>> {
    vec![Span::styled(t.to_string(), th.title())]
}

/// 3-row block-digit glyphs (3 cells wide; the decimal point 1).
fn glyph(c: char) -> [&'static str; 3] {
    match c {
        '0' => ["█▀█", "█ █", "▀▀▀"],
        '1' => [" ▀█", "  █", "  ▀"],
        '2' => ["▀▀█", "█▀▀", "▀▀▀"],
        '3' => ["▀▀█", " ▀█", "▀▀▀"],
        '4' => ["█ █", "▀▀█", "  ▀"],
        '5' => ["█▀▀", "▀▀█", "▀▀▀"],
        '6' => ["█▀▀", "█▀█", "▀▀▀"],
        '7' => ["▀▀█", "  █", "  ▀"],
        '8' => ["█▀█", "█▀█", "▀▀▀"],
        '9' => ["█▀█", "▀▀█", "▀▀▀"],
        '.' => [" ", " ", "▀"],
        '-' => ["   ", "▀▀▀", "   "],
        _ => ["   ", "   ", "   "],
    }
}

/// Cells of [`big_rate`]: six 3-cell characters and five gaps.
pub const BIG_W: usize = 23;

/// A rate in 3-row block digits from its [`f_rate`] field (one decimal below 1,000, whole from 1,000; `-`
/// when unknown), left-aligned in `BIG_W` cells so the big numbers of the two top panels start on the same
/// column whatever their digit counts (a right-aligned `0.0` beside a right-aligned `14093` looked misaligned).
pub fn big_rate(v: Option<f64>) -> [String; 3] {
    let s = match v {
        Some(_) => f_rate(v).trim_start().to_string(),
        None => "-".to_string(),
    };
    let mut rows = [String::new(), String::new(), String::new()];
    for (i, c) in s.chars().enumerate() {
        let g = glyph(c);
        for (r, row) in rows.iter_mut().enumerate() {
            if i > 0 {
                row.push(' ');
            }
            row.push_str(g[r]);
        }
    }
    rows.map(|r| format!("{r:<BIG_W$}"))
}

/// Mean generation tok/s over the last minute of samples (while generating).
fn minute_avg(app: &App) -> Option<f64> {
    let n = (60.0 / app.interval_s.max(0.1)).round().max(1.0) as usize;
    let v: Vec<f64> = app
        .history
        .iter()
        .rev()
        .take(n)
        .filter_map(|d| d.decode_tok_s)
        .filter(|x| *x > 0.0)
        .collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// `↑` (green) above the 1-minute average by more than 5 %, `↓` (red) below it by more than 5 %, else `→`.
fn trend_arrow(cur: Option<f64>, avg: Option<f64>, th: Theme) -> Span<'static> {
    match (cur, avg) {
        (Some(c), Some(a)) if a > 0.0 && c > 1.05 * a => Span::styled("↑", th.ok()),
        (Some(c), Some(a)) if a > 0.0 && c < 0.95 * a => Span::styled("↓", th.err()),
        _ => Span::styled("→", th.dim()),
    }
}

/// `[gauge]  NN %` for a ratio.
fn gauge_pct(r: Option<f64>, w: usize, style: Style, th: Theme) -> Vec<Span<'static>> {
    let mut v = gauge_spans(r, w, None, style, th);
    v.push(Span::styled(format!(" {}", f_pct(r)), style));
    v
}

fn labelled_gauge(
    label: &str,
    r: Option<f64>,
    w: usize,
    style: Style,
    th: Theme,
) -> Vec<Span<'static>> {
    let mut v = vec![Span::styled(format!("{label} "), th.dim())];
    v.extend(gauge_pct(r, w, style, th));
    v
}

/// The single-request session maximum as a hero-column row (18-cell label, the rate field, the unit):
/// `1 request max       168.5 tok/s`.
pub fn c1_max_spans(app: &App) -> Vec<Span<'static>> {
    let th = app.theme;
    vec![
        Span::styled("1 request max     ", th.dim()),
        Span::raw(f_rate(app.decode_max_at(1))),
        Span::styled(" tok/s", th.dim()),
    ]
}

/// The best multi-request session maximum in one fixed-width line: the count it occurred at (`2+` before
/// any), the aggregate rate and the rate per request. ` 4 requests max   764.0 tok/s,  191.0 each`.
pub fn concurrency_max_spans(app: &App) -> Vec<Span<'static>> {
    let th = app.theme;
    let multi = app.decode_max_multi();
    let n = multi.map_or_else(|| "2+".to_string(), |(n, _)| format!("{n:>2}"));
    vec![
        Span::raw(n),
        Span::styled(" requests max ", th.dim()),
        Span::raw(f_rate(multi.map(|m| m.1))),
        Span::styled(" tok/s,", th.dim()),
        Span::raw(f_rate(multi.map(|(n, v)| v / n as f64))),
        Span::styled(" each", th.dim()),
    ]
}

/// Generation panel: the hero number, per-request rate, trend vs the 1-minute average, the per-concurrency
/// maxima (the single-request maximum in the hero column, the best multi-request one below) and the share of
/// the best steady rate seen. (A separate "session max" row was dropped 2026-12-13: it equals the best of the
/// per-concurrency maxima, so it only repeated one of them.)
fn hero_lines(app: &App) -> Vec<Line<'static>> {
    let th = app.theme;
    let d = &app.derived;
    let n = generating(app);
    let per_req = d
        .decode_tok_s
        .filter(|v| *v > 0.0 && n > 0)
        .map(|v| v / n as f64);
    let max = (app.decode_max > 0.0).then_some(app.decode_max);
    let avg = minute_avg(app);
    let big = big_rate(d.decode_tok_s);
    let hero = th.accent().add_modifier(Modifier::BOLD);
    let right: [Vec<Span<'static>>; 3] = [
        vec![
            Span::raw(f_int(Some(n as f64), 2)),
            Span::styled(" generating, each", th.dim()),
            Span::raw(f_rate(per_req)),
            Span::styled(" tok/s", th.dim()),
        ],
        vec![
            trend_arrow(d.decode_tok_s, avg, th),
            Span::styled(" 1-min avg       ", th.dim()),
            Span::raw(f_rate(avg)),
            Span::styled(" tok/s", th.dim()),
        ],
        c1_max_spans(app),
    ];
    let mut out: Vec<Line<'static>> = big
        .into_iter()
        .zip(right)
        .map(|(b, r)| {
            let mut s = vec![Span::styled(b, hero), Span::raw(" ")];
            s.extend(r);
            Line::from(s)
        })
        .collect();
    out.push(Line::from(concurrency_max_spans(app)));
    let share = d.decode_tok_s.zip(max).map(|(c, m)| c / m);
    let style = match share {
        Some(r) if r >= 0.9 => th.ok(),
        Some(r) if r < 0.5 => th.warn(),
        Some(_) => th.accent(),
        None => th.dim(),
    };
    let mut g = vec![Span::styled("of max seen    ", th.dim())];
    g.extend(gauge_pct(share, 20, style, th));
    out.push(Line::from(g));
    out
}

/// First token and prompt panel: the first-token gauge (last request filled, median marked `|`), the two
/// first-token values, prompt processing now and on the last big prompt.
fn latency_lines(app: &App, inner: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let wide = inner >= LATENCY_WIDE;
    let gw = if wide {
        TTFT_GAUGE_W
    } else {
        inner.saturating_sub(20).max(8)
    };
    let rec = recent(app);
    let last = rec.iter().find_map(|r| num(r, "ttft_ms"));
    let ttfts: Vec<f64> = rec.iter().filter_map(|r| num(r, "ttft_ms")).collect();
    let k = ttfts.len();
    let med = percentile(ttfts, 0.5);
    let mut g = vec![Span::styled("first token ", th.dim())];
    g.extend(gauge_spans(
        last.map(|v| v / TTFT_SCALE_MS),
        gw,
        med.map(|v| v / TTFT_SCALE_MS),
        ttft_style(last, th),
        th,
    ));
    g.push(Span::styled(" 0-2 s", th.dim()));
    let big = last_big_prompt(app);
    // Prompt processing first (rows 1-3, so its block digits sit level with the generation panel's), the
    // first-token gauge and values last (rows 4-5); the same order idle and reading, so no label moves.
    let first_token = [
        Line::from(g),
        Line::from(vec![
            Span::styled(
                f_ms(last),
                ttft_style(last, th).add_modifier(Modifier::BOLD),
            ),
            Span::styled(if wide { " last request   " } else { " last  " }, th.dim()),
            Span::styled(f_ms(med), ttft_style(med, th)),
            Span::styled(
                if wide {
                    " median of last "
                } else {
                    " median of "
                },
                th.dim(),
            ),
            Span::raw(f_int(Some(k as f64), 2)),
        ]),
    ];
    let mut out = Vec::new();
    let reading = app.metrics().and_then(metrics::requests).map_or(0, |r| {
        r.iter()
            .filter(|r| r.get("phase").and_then(Value::as_str) == Some("prefill"))
            .count()
    });
    let blue = th.color(Color::LightBlue);
    // The highest prompt-processing rate seen, like the generation session max.
    let pmax = (app.prompt_max > 0.0).then_some(app.prompt_max);
    let rate = app.prompt_tok_s_recent();
    if reading > 0 {
        // A prompt is being read: prompt processing as the big number (3 rows). Until a big prompt has
        // finished, the third row shows how far the prompts being read have got instead of `last n/a`.
        let progress = prompt_progress(app);
        let third = match (big, progress) {
            (Some(b), _) => vec![
                Span::styled(if wide { "last big " } else { "last " }, th.dim()),
                Span::styled(f_rate(Some(b.2)), blue),
                Span::styled(" tok/s", th.dim()),
            ],
            (None, Some((done, total))) => vec![
                Span::styled(if wide { "read so far " } else { "read " }, th.dim()),
                Span::styled(format!("{:>5}", fmt_short(done)), blue),
                Span::styled(if wide { " of " } else { "/" }, th.dim()),
                Span::raw(format!("{:>5}", fmt_short(total))),
            ],
            (None, None) => vec![
                Span::styled(if wide { "last big " } else { "last " }, th.dim()),
                Span::styled(f_rate(None), blue),
                Span::styled(" tok/s", th.dim()),
            ],
        };
        let right: [Vec<Span<'static>>; 3] = [
            vec![
                Span::raw(f_int(Some(reading as f64), 2)),
                Span::styled(
                    if wide {
                        " reading · prompt tok/s"
                    } else {
                        " reading"
                    },
                    th.dim(),
                ),
            ],
            vec![
                Span::styled(if wide { "session max " } else { "max  " }, th.dim()),
                Span::styled(f_rate(pmax), blue),
                Span::styled(" tok/s", th.dim()),
            ],
            third,
        ];
        let hero = th.accent().add_modifier(Modifier::BOLD);
        for (b, r) in big_rate(rate).into_iter().zip(right) {
            let mut s = vec![
                Span::styled(b, hero),
                Span::raw(if wide { "  " } else { " " }),
            ];
            s.extend(r);
            out.push(Line::from(s));
        }
    } else {
        out.push(Line::from(vec![
            Span::styled("prompt processing ", th.dim()),
            Span::styled(f_rate(rate), blue.add_modifier(Modifier::BOLD)),
            Span::styled(" tok/s now", th.dim()),
        ]));
        let mut lb = vec![
            Span::styled("last big prompt ", th.dim()),
            Span::styled(f_rate(big.map(|b| b.2)), blue),
        ];
        if wide {
            lb.extend([
                Span::styled(" tok/s (", th.dim()),
                Span::raw(f_tok(big.map(|b| b.0))),
                Span::styled(" new in ", th.dim()),
                Span::raw(fx(big.map(|b| b.1), 6, 2)),
                Span::styled(" s)", th.dim()),
            ]);
        } else {
            lb.push(Span::styled(" tok/s", th.dim()));
        }
        out.push(Line::from(lb));
        // The third reserved row: the session max (the panel height never changes).
        out.push(Line::from(vec![
            Span::styled("session max       ", th.dim()),
            Span::styled(f_rate(pmax), blue),
            Span::styled(" tok/s", th.dim()),
        ]));
    }
    out.extend(first_token);
    out
}

/// A trend panel: a filled sparkline in `style`, its maximum bar in `max_style`, min / avg / max under it,
/// the current value in the title.
#[allow(clippy::too_many_arguments)]
fn trend_panel(
    f: &mut Frame,
    area: Rect,
    app: &App,
    name: &str,
    cur: String,
    vals: &[Option<f64>],
    use_max: bool,
    style: Style,
    max_style: Style,
    stats: Option<(f64, f64, f64)>,
    unit: &str,
    spark_h: usize,
) {
    let th = app.theme;
    let mut title = title_spans(&format!("{name} · last 5 min · "), th);
    title.push(Span::styled(cur, style.add_modifier(Modifier::BOLD)));
    let block = rpanel(th, title, false);
    let inner = block.inner(area);
    f.render_widget(block, area);
    let [s, l] =
        Layout::vertical([Constraint::Length(spark_h as u16), Constraint::Length(1)]).areas(inner);
    let per = trend_samples(app).div_ceil(s.width.max(1) as usize);
    let cols = buckets(vals, per, s.width as usize, use_max);
    let top = cols.iter().flatten().copied().fold(0.0f64, f64::max);
    let scale = if top > 0.0 { 1000.0 / top } else { 1.0 };
    let imax = cols
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|v| (i, v)))
        .fold(None, |acc: Option<(usize, f64)>, (i, v)| match acc {
            Some((_, m)) if m >= v => acc,
            _ => Some((i, v)),
        })
        .map(|(i, _)| i);
    let data: Vec<SparklineBar> = cols
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let b = SparklineBar::from((v.unwrap_or(0.0) * scale).round().max(0.0) as u64);
            if Some(i) == imax {
                b.style(Some(max_style))
            } else {
                b
            }
        })
        .collect();
    f.render_widget(Sparkline::default().data(data).max(1000).style(style), s);
    let (a, b, c) = match stats {
        Some((a, b, c)) => (Some(a), Some(b), Some(c)),
        None => (None, None, None),
    };
    f.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" min ", th.dim()),
            Span::raw(f_stat(a, unit)),
            Span::styled(" · avg ", th.dim()),
            Span::raw(f_stat(b, unit)),
            Span::styled(" · max ", th.dim()),
            Span::styled(f_stat(c, unit), max_style.add_modifier(Modifier::BOLD)),
            Span::styled(format!(" {unit}"), th.dim()),
        ])),
        l,
    );
}

/// Efficiency panel: three gauges (drafts accepted, prompt cache share, request slots), then the totals.
fn efficiency_panel(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let gw = gauge_w(width);
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let rec = recent(app);
    let prompt: f64 = rec.iter().filter_map(|r| num(r, "prompt_tokens")).sum();
    let cached: f64 = rec
        .iter()
        .filter_map(|r| num(r, "restored_prefix_tokens"))
        .sum();
    let share = (prompt > 0.0).then(|| cached / prompt);
    let accept = metrics::ratio(n("draft_accepted"), n("draft_proposed"));
    let slots = metrics::ratio(n("active"), n("max_seqs"));
    let mut sl = vec![Span::styled("request slots ", th.dim())];
    let slot_style = th.ratio(slots.unwrap_or(0.0), 0.9, 2.0);
    sl.extend(gauge_spans(slots, gw, None, slot_style, th));
    sl.push(Span::styled(
        format!(" {} of {}", f_int(n("active"), 2), f_int(n("max_seqs"), 2)),
        slot_style,
    ));
    let mut out = flow_gap(
        vec![
            labelled_gauge("drafts accepted", accept, gw, th.good(accept), th),
            labelled_gauge("prompt cache", share, gw, th.good(share), th),
            sl,
        ],
        width,
        GAP,
    );
    out.extend(flow_gap(
        vec![
            vec![
                Span::styled("tokens saved ", th.dim()),
                Span::raw(f_tok(n("prefix_reused_tokens"))),
                Span::styled(" since start", th.dim()),
            ],
            item(
                "accepted now",
                f_pct(app.derived.draft_acceptance),
                th.good(app.derived.draft_acceptance),
                th,
            ),
            item("peak slots", f_int(n("peak_active"), 2), Style::new(), th),
            vec![
                Span::raw(format!(
                    "{} of {}",
                    f_int(n("logical_active"), 3),
                    f_int(n("max_live_seqs"), 3)
                )),
                Span::styled(" conversations held", th.dim()),
            ],
        ],
        width,
        GAP,
    ));
    out
}

/// Hardware panel: one gauge row per GPU (busy, memory, power, temperature), then the cache tiers.
fn hardware_panel(app: &App, width: usize, tiers: bool) -> Vec<Line<'static>> {
    let th = app.theme;
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let mut out = Vec::new();
    match app.gpus() {
        GpuState::Ok(g) => {
            for g in g {
                let total = fx(g.mem_total_mib.map(|t| t / 1024.0), 0, 1);
                let mem = format!(
                    "{}/{total} GiB",
                    fx(g.mem_used_mib.map(|u| u / 1024.0), tw(&total), 1)
                );
                let busy = g.util_pct.map(|u| u / 100.0);
                let power = metrics::ratio(g.power_w, g.power_limit_w);
                let mut memg =
                    labelled_gauge("memory", g.mem_ratio(), GPU_GAUGE_W, th.accent(), th);
                // The used / total GiB text only where the row has room for it.
                if width >= 108 {
                    memg.push(Span::raw(format!(" {mem}")));
                }
                out.extend(flow_gap(
                    vec![
                        vec![Span::styled(format!("GPU {:<2}", g.index), th.bold())],
                        labelled_gauge("busy", busy, GPU_GAUGE_W, th.ok(), th),
                        memg,
                        labelled_gauge(
                            "power",
                            power,
                            GPU_GAUGE_W,
                            th.ratio(power.unwrap_or(0.0), 0.9, 2.0),
                            th,
                        ),
                        vec![Span::styled(
                            format!("{} C", f_int(g.temp_c, 3)),
                            crate::ui::temp_style(g.temp_c, th).add_modifier(Modifier::BOLD),
                        )],
                    ],
                    width,
                    GAP,
                ));
            }
        }
        GpuState::Err(e) => out.push(Line::styled(e.clone(), th.warn())),
        GpuState::Disabled => out.push(Line::styled(
            "GPU sampling off (--no-gpu or no nvidia-smi); page 5 shows the engine's view",
            th.dim(),
        )),
    }
    while out.len() < GPU_ROWS {
        out.push(Line::raw(""));
    }
    if !tiers {
        return out;
    }
    let tier = |label: &str,
                ram: (&str, &str),
                disk: (&str, &str),
                style: &dyn Fn(Option<f64>) -> Style| {
        let part = |name: &str, (u, c): (&str, &str)| {
            let (u, c) = (n(u), n(c));
            let r = metrics::ratio(u, c);
            let mut v = labelled_gauge(name, r, gauge_w(width), style(r), th);
            v.push(Span::raw(format!(" {}", f_pair(u, c, true))));
            v
        };
        flow_gap(
            vec![
                vec![Span::styled(pad(label, 24, false), th.dim())],
                part("RAM", ram),
                part("disk", disk),
            ],
            width,
            GAP,
        )
    };
    // A full prompt cache is normal (it evicts); the swap tier warns above 90 %.
    out.extend(tier(
        "prompt (prefix) cache",
        ("prefix_tier.ram_bytes", "prefix_tier.ram_capacity"),
        ("prefix_tier.disk_bytes", "prefix_tier.disk_capacity"),
        &|_| th.accent(),
    ));
    out.extend(tier(
        "paused-conversation swap",
        ("swap.ram_bytes", "swap.ram_limit_bytes"),
        ("swap.disk_bytes", "swap.disk_limit_bytes"),
        &|r| th.ratio(r.unwrap_or(0.0), 0.9, 2.0),
    ));
    out
}

/// Cells of the status strip's reason field (`first token 180 s +2`); longer reasons are cut.
pub const REASON_W: usize = 28;

/// Overall state for the status strip, with the reason: `DOWN` (red; not connected or `/health` failing), else
/// `DEGRADED` (yellow) when any of these holds, the most severe first and `+N` for the rest: requests waiting,
/// request slots above 90 %, last first token from 500 ms, a GPU at 75 C or more, a GPU above 90 % of its power
/// limit; else `OK` (green, no reason).
pub fn overall_state(app: &App) -> (&'static str, String, Style) {
    use crate::client::Status;
    let th = app.theme;
    // The first part of an error, lower case, without the parenthesised detail.
    let short = |e: &str| {
        let e = e.split(" (").next().unwrap_or(e).trim();
        e.to_lowercase()
    };
    let down = match app.status() {
        Status::Ok => match app.health() {
            Some(h) if h.ok() => None,
            Some(h) => Some(match (h.code, &h.error) {
                (Some(c), _) => format!("health {c}"),
                (None, Some(e)) => format!("health {}", short(e)),
                (None, None) => "health unreachable".into(),
            }),
            None => Some("health not checked yet".into()),
        },
        Status::Unauthorized => Some("unauthorized".into()),
        Status::Disconnected(e) | Status::Error(e) => Some(short(&e)),
    };
    if let Some(r) = down {
        return ("DOWN", r, th.err());
    }
    let m = app.metrics();
    let n = |k: &str| m.and_then(|m| metrics::num(m, k));
    let mut reasons: Vec<String> = Vec::new();
    if let Some(w) = n("waiting").filter(|w| *w > 0.0) {
        reasons.push(format!("{w:.0} waiting"));
    }
    if metrics::ratio(n("active"), n("max_seqs")).is_some_and(|r| r > 0.9) {
        reasons.push(format!(
            "slots {:.0} of {:.0}",
            n("active").unwrap_or(0.0),
            n("max_seqs").unwrap_or(0.0)
        ));
    }
    if let Some(v) = recent(app)
        .iter()
        .find_map(|r| num(r, "ttft_ms"))
        .filter(|v| *v >= 500.0)
    {
        let t = if v >= 10_000.0 {
            format!("{:.0} s", v / 1000.0)
        } else {
            format!("{v:.0} ms")
        };
        reasons.push(format!("first token {t}"));
    }
    if let GpuState::Ok(g) = app.gpus() {
        for g in g {
            if let Some(t) = g.temp_c.filter(|t| *t >= 75.0) {
                reasons.push(format!("GPU {} {t:.0} °C", g.index));
            }
        }
        for g in g {
            if let Some(r) = metrics::ratio(g.power_w, g.power_limit_w).filter(|r| *r > 0.9) {
                reasons.push(format!("GPU {} power {:.0} %", g.index, r * 100.0));
            }
        }
    }
    match reasons.len() {
        0 => ("OK", String::new(), th.ok()),
        1 => ("DEGRADED", reasons.remove(0), th.warn()),
        k => ("DEGRADED", format!("{} +{}", reasons[0], k - 1), th.warn()),
    }
}

/// `━━ OK ━━━…`, or `━━ DEGRADED · <reason>   ━━━…` with the reason in a `REASON_W` field, so the strip never
/// shifts between refreshes.
pub fn strip_text(word: &str, reason: &str, width: usize) -> String {
    let head = if reason.is_empty() {
        format!("━━ {word} ")
    } else {
        format!("━━ {word:<8} · {} ", fit(reason, REASON_W, false))
    };
    let rest = width.saturating_sub(tw(&head));
    format!("{head}{}", "━".repeat(rest))
}

fn status_strip(app: &App, width: usize) -> Line<'static> {
    let (word, reason, style) = overall_state(app);
    Line::from(Span::styled(
        strip_text(word, &reason, width),
        style.add_modifier(Modifier::BOLD),
    ))
}

/// The header with the status strip (both layouts): the strip runs beside the whale on the header's third row
/// when the header text leaves that row free, else on its own row after the header. No margin.
fn head_with_strip(app: &App, w: usize, whale: bool) -> Vec<Line<'static>> {
    let width = w.saturating_sub(1);
    let fw = crate::whale::field_w(app.whale);
    let text_rows = if whale {
        header_text(app, width.saturating_sub(fw + 1)).len()
    } else {
        usize::MAX
    };
    let mut head = header(app, width, whale);
    if text_rows < head.len() {
        let last = head.len() - 1;
        let strip = status_strip(app, width.saturating_sub(fw + 1));
        head[last].spans.retain(|s| !s.content.is_empty());
        head[last].spans.extend(strip.spans);
    } else {
        head.push(status_strip(app, width));
    }
    head
}

/// The whale shows from 18 body rows (20 terminal rows); below that the header has no whale.
pub const WHALE_MIN_ROWS: usize = 18;

/// A size variant of the panel layout. Chosen from the terminal size only, so nothing moves between refreshes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    /// Sparkline rows of the trend panels (`None`: no trend panels).
    pub trends: Option<usize>,
    /// Request table rows.
    pub req: usize,
    /// Efficiency panel lines (2: gauges and totals; 1: gauges only).
    pub eff: usize,
    /// Cache-tier lines in the hardware panel.
    pub tiers: bool,
}

/// Most request rows the table grows to when the terminal has rows to spare.
pub const REQ_ROWS_MAX: usize = 8;

/// The variants, fullest first; each step shrinks one thing: sparklines 4 -> 2, requests 5 -> 3, no cache-tier
/// lines, no trend panels, efficiency gauges only. The smallest needs 24 body rows (26 terminal rows).
pub const VARIANTS: [Variant; 6] = [
    Variant {
        trends: Some(4),
        req: 5,
        eff: 2,
        tiers: true,
    },
    Variant {
        trends: Some(2),
        req: 5,
        eff: 2,
        tiers: true,
    },
    Variant {
        trends: Some(2),
        req: 3,
        eff: 2,
        tiers: true,
    },
    Variant {
        trends: Some(2),
        req: 3,
        eff: 2,
        tiers: false,
    },
    Variant {
        trends: None,
        req: 3,
        eff: 2,
        tiers: false,
    },
    Variant {
        trends: None,
        req: 3,
        eff: 1,
        tiers: false,
    },
];

/// Rows of the panel layout in variant `v` at width `w`.
fn variant_height(app: &App, w: usize, v: Variant) -> usize {
    let inner = w.saturating_sub(4);
    let head = head_with_strip(app, w, true).len();
    let eff = efficiency_panel(app, inner).len().min(v.eff);
    let hw = hardware_panel(app, inner, v.tiers).len();
    head + HERO_H + v.trends.map_or(0, |s| 2 + s + 1) + (2 + 1 + v.req + 1) + (2 + eff) + (2 + hw)
}

/// The panel-layout variant for a `w` x `h` body, or `None` below 120 columns or when even the smallest does
/// not fit (the compact text layout then). The fullest variant grows the request table into spare rows.
pub fn pick_variant(app: &App, w: usize, h: usize) -> Option<Variant> {
    if w < FULL_WIDTH {
        return None;
    }
    let mut v = *VARIANTS.iter().find(|v| variant_height(app, w, **v) <= h)?;
    // Fill the spare rows (heights are exact for this width): first the trend panels (2-row sparklines) when
    // they were dropped, then request rows up to `REQ_ROWS_MAX`, then taller sparklines (up to 4 rows).
    let fits = |v: Variant| variant_height(app, w, v) <= h;
    if v.trends.is_none()
        && fits(Variant {
            trends: Some(2),
            ..v
        })
    {
        v.trends = Some(2);
    }
    while v.req < REQ_ROWS_MAX
        && fits(Variant {
            req: v.req + 1,
            ..v
        })
    {
        v.req += 1;
    }
    while let Some(s) = v.trends.filter(|s| *s < 4) {
        if !fits(Variant {
            trends: Some(s + 1),
            ..v
        }) {
            break;
        }
        v.trends = Some(s + 1);
    }
    Some(v)
}

fn draw_full(f: &mut Frame, area: Rect, app: &App, v: Variant) {
    let th = app.theme;
    let w = area.width as usize;
    let inner = w.saturating_sub(4);
    let head: Vec<Line<'static>> = head_with_strip(app, w, true)
        .into_iter()
        .map(|mut l| {
            l.spans.insert(0, Span::raw(" "));
            l
        })
        .collect();
    let mut eff = efficiency_panel(app, inner);
    eff.truncate(v.eff);
    let hw = hardware_panel(app, inner, v.tiers);
    let (req, heads) = requests(app, inner, v.req);
    heads.iter().for_each(|h| note_label(h));
    let req_title = requests_title(app, w.saturating_sub(2));
    let [h, top, mid, rq, ef, hwr, _] = Layout::vertical([
        Constraint::Length(head.len() as u16),
        Constraint::Length(HERO_H as u16),
        Constraint::Length(v.trends.map_or(0, |s| 2 + s + 1) as u16),
        Constraint::Length(req.len() as u16 + 2),
        Constraint::Length(eff.len() as u16 + 2),
        Constraint::Length(hw.len() as u16 + 2),
        Constraint::Min(0),
    ])
    .areas(area);
    f.render_widget(Paragraph::new(head), h);
    // Two equal panels from 120 columns; narrower, the generation panel keeps the width its hero row needs.
    let split = if w >= 2 * HERO_W {
        [Constraint::Fill(1), Constraint::Fill(1)]
    } else {
        [Constraint::Length(HERO_W as u16), Constraint::Fill(1)]
    };
    let [a, b] = Layout::horizontal(split).areas(top);
    f.render_widget(
        Paragraph::new(hero_lines(app)).block(rpanel(
            th,
            title_spans("Generation (decode) · tok/s", th),
            true,
        )),
        a,
    );
    f.render_widget(
        Paragraph::new(latency_lines(app, (b.width as usize).saturating_sub(4))).block(rpanel(
            th,
            title_spans("Prompt processing & first token", th),
            true,
        )),
        b,
    );
    if v.trends.is_some() {
        let [a, b] = Layout::horizontal([Constraint::Fill(1), Constraint::Fill(1)]).areas(mid);
        let (g, t) = trend_values(app);
        trend_panel(
            f,
            a,
            app,
            "Generation",
            format!("{} tok/s", f_rate(app.derived.decode_tok_s)),
            &g,
            false,
            th.color(Color::Green),
            th.color(Color::Cyan),
            gen_stats(&g),
            "tok/s",
            v.trends.unwrap_or(0),
        );
        let last = recent(app).iter().find_map(|r| num(r, "ttft_ms"));
        trend_panel(
            f,
            b,
            app,
            "First token",
            f_ms(last),
            &t,
            true,
            th.color(Color::Magenta),
            th.color(Color::Yellow),
            ttft_stats(&t),
            "ms",
            v.trends.unwrap_or(0),
        );
    }
    f.render_widget(
        Paragraph::new(req).block(rpanel(th, title_spans(&req_title, th), true)),
        rq,
    );
    f.render_widget(
        Paragraph::new(eff).block(rpanel(th, title_spans("Efficiency", th), true)),
        ef,
    );
    f.render_widget(
        Paragraph::new(hw).block(rpanel(th, title_spans("Hardware", th), true)),
        hwr,
    );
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

/// One vertical part of the page.
enum Part {
    Lines(Vec<Line<'static>>),
    /// The blank line between blocks.
    Gap,
}

impl Part {
    fn height(&self) -> usize {
        match self {
            Part::Lines(l) => l.len(),
            Part::Gap => 1,
        }
    }
}

pub fn draw(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let w = area.width as usize;
    let tw_ = w.saturating_sub(1);
    let h = area.height as usize;
    if let Some(v) = pick_variant(app, w, h) {
        return draw_full(f, area, app, v);
    }
    let titled = |title: &str, body: Vec<Line<'static>>| {
        let mut b = vec![heading(title, w, th)];
        b.extend(body);
        b
    };
    let head = head_with_strip(app, w, h >= WHALE_MIN_ROWS);
    let speed_block = titled("Speed right now", speed(app, tw_));
    let req_title = requests_title(app, w);
    // Below the speed block: each block after one blank line; every height depends on the size only.
    // Bodies first (titles are added once a block is kept, so only drawn headings are recorded as labels):
    // (block, part, heading or "").
    let need = |bs: &[(Block, Part, String)]| {
        head.len()
            + 1
            + speed_block.len()
            + bs.iter()
                .map(|(_, p, t)| 1 + p.height() + usize::from(!t.is_empty()))
                .sum::<usize>()
    };
    let mut hidden: Vec<&str> = Vec::new();
    let (blocks, req_heads) = {
        let (r, heads) = requests(app, tw_, REQ_ROWS_SHORT);
        let mut bs = vec![
            (
                Block::Trends,
                Part::Lines(trends_line(app, tw_)),
                String::new(),
            ),
            (Block::Requests, Part::Lines(r), req_title.clone()),
            (
                Block::Efficiency,
                Part::Lines(efficiency(app, tw_)),
                String::new(),
            ),
            (
                Block::Hardware,
                Part::Lines(hardware(app, tw_)),
                String::new(),
            ),
        ];
        for b in DROP_ORDER {
            // Once a block is hidden, one more row carries the "hidden at this size" note.
            if need(&bs) + usize::from(!hidden.is_empty()) <= h {
                break;
            }
            bs.retain(|(k, _, _)| *k != b);
            hidden.push(match b {
                Block::Requests => "requests",
                Block::Hardware => "hardware",
                Block::Efficiency => "efficiency",
                Block::Trends => "trends",
            });
        }
        (bs, heads)
    };
    if blocks.iter().any(|(b, _, _)| *b == Block::Requests) {
        req_heads.iter().for_each(|h| note_label(h));
    }
    let mut parts = vec![Part::Lines(head), Part::Gap, Part::Lines(speed_block)];
    for (_, p, title) in blocks {
        parts.push(Part::Gap);
        parts.push(match p {
            Part::Lines(l) if !title.is_empty() => Part::Lines(titled(&title, l)),
            p => p,
        });
    }
    if !hidden.is_empty() {
        parts.push(Part::Lines(vec![Line::styled(
            format!("hidden at this size: {}", hidden.join(", ")),
            th.dim(),
        )]));
    }
    let mut constraints: Vec<Constraint> = parts
        .iter()
        .map(|p| Constraint::Length(p.height() as u16))
        .collect();
    constraints.push(Constraint::Min(0));
    let areas = Layout::vertical(constraints).split(area);
    for (i, p) in parts.into_iter().enumerate() {
        let r = areas[i];
        match p {
            Part::Lines(lines) => {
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
            Part::Gap => {}
        }
    }
}
