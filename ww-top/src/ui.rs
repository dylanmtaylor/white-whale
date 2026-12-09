//! ratatui rendering. Every panel degrades to "n/a" when its fields are missing.
use crate::app::App;
use crate::client::{GpuState, Status};
use crate::metrics::{self, Derived};
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Bar, BarChart, BarGroup, Block, LineGauge, Paragraph, Row, Sparkline, Table,
};
use serde_json::Value;

pub fn fmt_num(v: f64) -> String {
    let a = v.abs();
    if a >= 1e12 {
        format!("{:.2}T", v / 1e12)
    } else if a >= 1e9 {
        format!("{:.2}G", v / 1e9)
    } else if a >= 1e6 {
        format!("{:.2}M", v / 1e6)
    } else if a >= 1e4 {
        format!("{:.1}k", v / 1e3)
    } else if v.fract() == 0.0 {
        format!("{v:.0}")
    } else if a >= 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

pub fn fmt_bytes(v: f64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut x = v;
    let mut i = 0;
    while x.abs() >= 1024.0 && i < U.len() - 1 {
        x /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{x:.0} B")
    } else {
        format!("{x:.1} {}", U[i])
    }
}

/// Integers in at most 4 characters plus a suffix (`65k`, `1.2M`).
pub fn fmt_short(v: f64) -> String {
    if v.abs() >= 1e6 {
        format!("{:.1}M", v / 1e6)
    } else if v.abs() >= 1e4 {
        format!("{:.0}k", v / 1e3)
    } else {
        format!("{v:.0}")
    }
}

fn fmt_opt(v: Option<f64>, unit: &str) -> String {
    v.map(|x| format!("{}{unit}", fmt_num(x)))
        .unwrap_or_else(|| "n/a".into())
}

/// Green below 80 %, yellow to 95 %, red above.
pub fn level_color(r: f64) -> Color {
    if r > 0.95 {
        Color::Red
    } else if r > 0.80 {
        Color::Yellow
    } else {
        Color::Green
    }
}

const DIM: Style = Style::new().fg(Color::DarkGray);

pub fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let gpu_rows = match app.gpus() {
        GpuState::Ok(g) if app.show_gpu => g.len() as u16 * 2,
        GpuState::Err(_) if app.show_gpu => 1,
        _ => 0,
    };
    let cap_rows = capacity_rows(app).len() as u16;
    let mid_h = (cap_rows + 2).max(gpu_rows + 2);
    // Proposed-schema panels (docs/dashboard.md): hidden until /metrics carries `requests` / `step_time_ms`.
    let m = app.metrics();
    let reqs = m.and_then(metrics::requests).map(Vec::len);
    let hist = m.is_some_and(|m| m.get("step_time_ms").is_some());
    let live_h = match (reqs, hist) {
        (None, false) => 0,
        (r, _) => (r.unwrap_or(0) as u16 + 3).clamp(8, 12),
    };
    let [header, mid, series, live, bottom, footer] = Layout::vertical([
        Constraint::Length(4),
        Constraint::Length(mid_h),
        Constraint::Length(10),
        Constraint::Length(live_h),
        Constraint::Min(5),
        Constraint::Length(1),
    ])
    .areas(area);
    draw_header(f, header, app);
    if app.show_gpu && gpu_rows > 0 {
        let [cap, gpu] =
            Layout::horizontal([Constraint::Percentage(45), Constraint::Percentage(55)]).areas(mid);
        draw_capacity(f, cap, app);
        draw_gpus(f, gpu, app);
    } else {
        draw_capacity(f, mid, app);
    }
    draw_series(f, series, app);
    match (reqs.is_some(), hist) {
        (true, true) => {
            let [r, h] =
                Layout::horizontal([Constraint::Percentage(68), Constraint::Percentage(32)])
                    .areas(live);
            draw_requests(f, r, app);
            draw_histogram(f, h, app);
        }
        (true, false) => draw_requests(f, live, app),
        (false, true) => draw_histogram(f, live, app),
        (false, false) => {}
    }
    match app.flags() {
        Some(flags) => {
            let [t, fl] =
                Layout::horizontal([Constraint::Percentage(65), Constraint::Percentage(35)])
                    .areas(bottom);
            draw_counters(f, t, app);
            draw_flags(f, fl, flags);
        }
        None => draw_counters(f, bottom, app),
    }
    draw_footer(f, footer, app);
}

fn draw_header(f: &mut Frame, area: Rect, app: &App) {
    let status = app.status();
    let st_style = match status {
        Status::Ok => Style::new().fg(Color::Green).add_modifier(Modifier::BOLD),
        Status::Unauthorized => Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        _ => Style::new().fg(Color::Red).add_modifier(Modifier::BOLD),
    };
    let m = app.metrics();
    let engine = m.and_then(|m| metrics::text(m, "engine")).unwrap_or("?");
    let version = m.and_then(|m| {
        let label = metrics::text(m, "image.label");
        let rev = metrics::text(m, "image.revision");
        match (label, rev) {
            (Some(l), Some(r)) => Some(format!("{l} @ {r}")),
            (l, r) => l.or(r).map(str::to_string),
        }
    });
    let model = app
        .cur_ok
        .as_ref()
        .and_then(|s| s.model.clone())
        .unwrap_or_else(|| "?".into());
    let uptime = match (app.uptime_s(), app.connected_since) {
        (Some(u), _) => format!("uptime {}", fmt_dur(u)),
        (None, Some(t)) => format!("watched {}", fmt_dur(t.elapsed().as_secs_f64())),
        _ => "uptime n/a".into(),
    };
    let mut l1 = vec![
        Span::styled(
            format!(" {engine}"),
            Style::new().add_modifier(Modifier::BOLD),
        ),
        Span::raw(version.map(|v| format!(" {v}")).unwrap_or_default()),
        Span::raw(format!("  model {model}  {uptime}  ")),
        Span::styled(status.label(), st_style),
    ];
    if app.paused {
        l1.push(Span::styled(
            "  PAUSED",
            Style::new().fg(Color::Yellow).add_modifier(Modifier::BOLD),
        ));
    }
    let d = &app.derived;
    let l2 = Line::from(vec![
        Span::styled(
            format!(
                " {}  {}  every {:.1}s",
                app.base, app.key_mode, app.interval_s
            ),
            DIM,
        ),
        Span::raw(format!(
            "   in flight {}  waiting {}  req/s {}  steps/s {}",
            fmt_opt(d.in_flight, ""),
            fmt_opt(d.waiting, ""),
            fmt_opt(d.requests_per_s, ""),
            fmt_opt(d.steps_per_s, "")
        )),
    ]);
    f.render_widget(
        Paragraph::new(vec![Line::from(l1), l2]).block(Block::bordered().title(" ww-top ")),
        area,
    );
}

fn fmt_dur(s: f64) -> String {
    let s = s as u64;
    if s >= 86400 {
        format!("{}d{:02}h", s / 86400, s % 86400 / 3600)
    } else if s >= 3600 {
        format!("{}h{:02}m", s / 3600, s % 3600 / 60)
    } else {
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// One capacity bar: `used / limit`; a missing field draws "n/a".
fn gauge_line(
    f: &mut Frame,
    area: Rect,
    label: &str,
    used: Option<f64>,
    limit: Option<f64>,
    bytes: bool,
) {
    let fmt = |v: f64| if bytes { fmt_bytes(v) } else { fmt_num(v) };
    match (used, limit) {
        (Some(u), Some(l)) if l > 0.0 => {
            let r = (u / l).clamp(0.0, 1.0);
            let g = LineGauge::default()
                .ratio(r)
                .label(format!("{label:<10} {:>9}/{:<9}", fmt(u), fmt(l)))
                .filled_style(Style::new().fg(level_color(r)))
                .unfilled_style(DIM);
            f.render_widget(g, area);
        }
        (Some(u), _) => f.render_widget(Paragraph::new(format!("{label:<10} {:>9}", fmt(u))), area),
        _ => f.render_widget(Paragraph::new(format!("{label:<10} n/a")).style(DIM), area),
    }
}

/// (label, used, limit, bytes). The first six exist today; the rest are proposed-schema rows shown
/// only once the engine publishes them.
fn capacity_rows(app: &App) -> Vec<(&'static str, Option<f64>, Option<f64>, bool)> {
    let Some(m) = app.metrics() else {
        return Vec::new();
    };
    let n = |p: &str| metrics::num(m, p);
    let mut rows = vec![
        ("resident", n("resident"), n("max_seqs"), false),
        ("live", n("logical_active"), n("max_live_seqs"), false),
        ("swapped", n("swapped"), n("max_live_seqs"), false),
        (
            "swap RAM",
            n("swap.ram_bytes"),
            n("swap.ram_limit_bytes"),
            true,
        ),
        (
            "swap disk",
            n("swap.disk_bytes"),
            n("swap.disk_limit_bytes"),
            true,
        ),
        (
            "arena v2",
            n("decode_arena_v2.arena_v2_high_water"),
            n("decode_arena_v2.arena_v2_bytes"),
            true,
        ),
    ];
    let proposed = [
        ("queue", n("queue.depth"), n("max_live_seqs"), false),
        (
            "prefix RAM",
            n("prefix_tier.ram_bytes"),
            n("prefix_tier.ram_capacity"),
            true,
        ),
        (
            "prefix disk",
            n("prefix_tier.disk_bytes"),
            n("prefix_tier.disk_capacity"),
            true,
        ),
        (
            "experts",
            n("expert_cache.resident_experts"),
            n("expert_cache.capacity"),
            false,
        ),
    ];
    rows.extend(proposed.into_iter().filter(|r| r.1.is_some()));
    rows
}

fn draw_capacity(f: &mut Frame, area: Rect, app: &App) {
    let block = Block::bordered().title(" capacity ");
    let inner = block.inner(area);
    f.render_widget(block, area);
    let Some(m) = app.metrics() else {
        f.render_widget(Paragraph::new("no metrics").style(DIM), inner);
        return;
    };
    let rows = capacity_rows(app);
    let _ = m;
    let lines = Layout::vertical(vec![Constraint::Length(1); rows.len()]).split(inner);
    for (i, (label, u, l, b)) in rows.into_iter().enumerate() {
        if i < lines.len() {
            gauge_line(f, lines[i], label, u, l, b);
        }
    }
}

fn draw_gpus(f: &mut Frame, area: Rect, app: &App) {
    let block = Block::bordered().title(" GPUs ");
    let inner = block.inner(area);
    f.render_widget(block, area);
    let gpus = match app.gpus() {
        GpuState::Ok(g) => g,
        GpuState::Err(e) => {
            f.render_widget(
                Paragraph::new(e.as_str()).style(Style::new().fg(Color::Yellow)),
                inner,
            );
            return;
        }
        GpuState::Disabled => return,
    };
    let mut cons = vec![Constraint::Length(1); gpus.len() * 2];
    cons.push(Constraint::Min(0));
    let lines = Layout::vertical(cons).split(inner);
    for (i, g) in gpus.iter().enumerate() {
        let util = g
            .util_pct
            .map(|u| format!("{u:>3.0}%"))
            .unwrap_or_else(|| " n/a".into());
        let power = match (g.power_w, g.power_limit_w) {
            (Some(p), Some(l)) => format!("{p:.0}/{l:.0} W"),
            (Some(p), None) => format!("{p:.0} W"),
            _ => "n/a W".into(),
        };
        let temp_style = match g.temp_c {
            Some(t) if t >= 85.0 => Style::new().fg(Color::Red),
            Some(t) if t >= 75.0 => Style::new().fg(Color::Yellow),
            _ => Style::new(),
        };
        let head = Line::from(vec![
            Span::styled(
                format!("GPU{} ", g.index),
                Style::new().add_modifier(Modifier::BOLD),
            ),
            Span::styled(short_name(&g.name), DIM),
            Span::raw(format!(
                "  util {util}  {power}  SM {}  ",
                fmt_opt(g.sm_mhz, " MHz")
            )),
            Span::styled(
                g.temp_c
                    .map(|t| format!("{t:.0}C"))
                    .unwrap_or_else(|| "n/a C".into()),
                temp_style,
            ),
        ]);
        f.render_widget(Paragraph::new(head), lines[2 * i]);
        let mem = match (g.mem_used_mib, g.mem_total_mib) {
            (Some(u), Some(t)) => (Some(u * 1048576.0), Some(t * 1048576.0)),
            (u, _) => (u.map(|u| u * 1048576.0), None),
        };
        gauge_line(f, lines[2 * i + 1], "  VRAM", mem.0, mem.1, true);
    }
}

fn short_name(name: &str) -> String {
    let n = name
        .replace("NVIDIA ", "")
        .replace(" Workstation Edition", "")
        .replace("GeForce ", "");
    n.chars().take(24).collect()
}

/// (title, value accessor, unit, scale for the integer sparkline).
type SeriesDef = (&'static str, fn(&Derived) -> Option<f64>, &'static str);

const SERIES: [SeriesDef; 8] = [
    ("decode tok/s", |d| d.decode_tok_s, ""),
    ("prompt tok/s", |d| d.prompt_tok_s, ""),
    ("context tok/s (est.)", |d| d.context_tok_s, ""),
    ("prefix reuse tok/s", |d| d.prefix_reuse_tok_s, ""),
    ("in flight", |d| d.in_flight, ""),
    ("steps/s", |d| d.steps_per_s, ""),
    ("step ms", |d| d.step_ms, " ms"),
    ("TTFT", |d| d.ttft_ms, " ms"),
];

fn draw_series(f: &mut Frame, area: Rect, app: &App) {
    let [top, bot] = Layout::vertical([Constraint::Length(5), Constraint::Length(5)]).areas(area);
    let cols = |r: Rect| Layout::horizontal([Constraint::Ratio(1, 4); 4]).split(r);
    let cells: Vec<Rect> = cols(top).iter().chain(cols(bot).iter()).copied().collect();
    for (cell, (title, get, unit)) in cells.into_iter().zip(SERIES) {
        let vals: Vec<Option<f64>> = app.history.iter().map(get).collect();
        let present = vals.iter().any(Option::is_some);
        let cur = vals.last().copied().flatten();
        let width = cell.width.saturating_sub(2) as usize;
        let tail: Vec<f64> = vals
            .iter()
            .rev()
            .take(width)
            .rev()
            .map(|v| v.unwrap_or(0.0))
            .collect();
        let max = tail.iter().copied().fold(0.0f64, f64::max);
        let title = if present {
            format!(" {title} {} (max {}) ", fmt_opt(cur, unit), fmt_num(max))
        } else {
            format!(" {title} n/a ")
        };
        let block = Block::bordered().title(title);
        if !present {
            let msg = if app.history.is_empty() {
                "waiting for 2 samples"
            } else {
                "not in /metrics"
            };
            f.render_widget(Paragraph::new(msg).style(DIM).block(block), cell);
            continue;
        }
        // Sparklines take integers: scale so the window maximum maps to 1000.
        let scale = if max > 0.0 { 1000.0 / max } else { 1.0 };
        let data: Vec<u64> = tail
            .iter()
            .map(|v| (v * scale).round().max(0.0) as u64)
            .collect();
        let sp = Sparkline::default()
            .block(block)
            .data(&data)
            .max(1000)
            .style(Style::new().fg(Color::Cyan));
        f.render_widget(sp, cell);
    }
}

fn draw_requests(f: &mut Frame, area: Rect, app: &App) {
    let Some(m) = app.metrics() else { return };
    let rows = metrics::requests(m).cloned().unwrap_or_default();
    let now = app.last.as_ref().map(|s| s.unix_ms as f64 / 1000.0);
    let n = |r: &Value, k: &str| r.get(k).and_then(Value::as_f64);
    let t = |r: &Value, k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let o = |v: Option<f64>| v.map(fmt_num).unwrap_or_else(|| "-".into());
    let body: Vec<Row> = rows
        .iter()
        .map(|r| {
            let phase = t(r, "phase");
            let style = match phase.as_str() {
                "decode" => Style::new().fg(Color::Green),
                "prefill" => Style::new().fg(Color::Cyan),
                "queued" | "draining" => Style::new().fg(Color::Yellow),
                "swapped" => Style::new().fg(Color::Magenta),
                "done" => DIM,
                _ => Style::new(),
            };
            let accept =
                metrics::ratio(n(r, "accepted_draft_tokens"), n(r, "proposed_draft_tokens"))
                    .map(|a| format!("{:.0}%", a * 100.0))
                    .unwrap_or_else(|| "-".into());
            // A finished row's age is its duration; the engine sends unix ms.
            let end = n(r, "finished_at").map(metrics::unix_s).or(now);
            let age = end
                .zip(n(r, "started_at").map(metrics::unix_s))
                .map(|(a, b)| fmt_dur((a - b).max(0.0)))
                .unwrap_or_else(|| "-".into());
            let prompt = match (n(r, "prompt_tokens_done"), n(r, "context_tokens")) {
                (Some(d), Some(c)) if phase == "prefill" => {
                    format!("{}/{}", fmt_short(d), fmt_short(c))
                }
                (_, c) => o(c),
            };
            Row::new(vec![
                t(r, "id"),
                t(r, "wire"),
                phase,
                prompt,
                o(n(r, "generated_tokens")),
                n(r, "ttft_ms")
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "-".into()),
                o(n(r, "tok_s_recent")),
                accept,
                o(n(r, "restored_prefix_tokens")),
                age,
                t(r, "client_tag"),
            ])
            .style(style)
        })
        .collect();
    let header = Row::new(vec![
        "id", "wire", "phase", "context", "gen", "TTFTms", "tok/s", "accept", "prefix", "age",
        "tag",
    ])
    .style(Style::new().add_modifier(Modifier::BOLD));
    let widths = [
        Constraint::Length(18),
        Constraint::Length(9),
        Constraint::Length(8),
        Constraint::Length(11),
        Constraint::Length(6),
        Constraint::Length(7),
        Constraint::Length(6),
        Constraint::Length(6),
        Constraint::Length(6),
        Constraint::Length(7),
        Constraint::Min(5),
    ];
    let title = format!(" requests ({}) ", rows.len());
    f.render_widget(
        Table::new(body, widths)
            .header(header)
            .block(Block::bordered().title(title)),
        area,
    );
}

fn draw_histogram(f: &mut Frame, area: Rect, app: &App) {
    let Some(m) = app.metrics() else { return };
    let prev = app.prev_ok.as_ref().and_then(|s| s.metrics.as_ref());
    let n = |p: &str| metrics::num(m, p);
    let o = |v: Option<f64>| v.map(|x| format!("{x:.1}")).unwrap_or_else(|| "-".into());
    let title = format!(
        " step ms p50 {} p95 {} max {} ",
        o(n("step_time_ms.p50")),
        o(n("step_time_ms.p95")),
        o(n("step_time_ms.max"))
    );
    let fwd = format!(
        " fwd p50 {} p95 {} ",
        o(n("step_time_ms.forward_ms_p50")),
        o(n("step_time_ms.forward_ms_p95"))
    );
    let Some((bounds, mut counts)) = metrics::histogram_delta(prev, m) else {
        let block = Block::bordered().title(title).title_bottom(fwd);
        f.render_widget(
            Paragraph::new("no histogram in step_time_ms")
                .style(DIM)
                .block(block),
            area,
        );
        return;
    };
    // No step finished in the interval (idle): show the distribution since boot instead.
    let mut window = "last interval";
    if counts.iter().all(|c| *c == 0.0)
        && let Some((_, total)) = metrics::histogram_delta(None, m)
    {
        counts = total;
        window = "since boot";
    }
    let block = Block::bordered()
        .title(title)
        .title_bottom(format!("{fwd}{window} "));
    let label = |i: usize| {
        bounds
            .get(i)
            .map(|b| format!("<{}", fmt_num(*b)))
            .unwrap_or_else(|| "more".into())
    };
    let bars: Vec<Bar> = counts
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Bar::default()
                .value(*c as u64)
                .label(Line::from(label(i)))
                .text_value(fmt_num(*c))
        })
        .collect();
    let width = (area.width.saturating_sub(2) / counts.len().max(1) as u16)
        .saturating_sub(1)
        .clamp(3, 8);
    let chart = BarChart::default()
        .block(block)
        .data(BarGroup::default().bars(&bars))
        .bar_width(width)
        .bar_gap(1)
        .bar_style(Style::new().fg(Color::Magenta));
    f.render_widget(chart, area);
}

fn draw_counters(f: &mut Frame, area: Rect, app: &App) {
    let rows = app.counter_rows();
    let visible = area.height.saturating_sub(3) as usize;
    let max_scroll = rows.len().saturating_sub(visible);
    let offset = app.scroll.min(max_scroll);
    let fmt_rate = |v: Option<f64>| v.map(fmt_num).unwrap_or_default();
    let body: Vec<Row> = rows
        .iter()
        .skip(offset)
        .take(visible)
        .map(|r| {
            let value = if r.path.ends_with("_bytes")
                || r.path.contains("bytes.")
                || r.path.contains("_bytes[")
            {
                fmt_bytes(r.value)
            } else {
                fmt_num(r.value)
            };
            let style = if r.per_s.is_some_and(|x| x > 0.0) {
                Style::new().fg(Color::Cyan)
            } else {
                Style::new()
            };
            Row::new(vec![
                r.path.clone(),
                value,
                fmt_rate(r.per_s),
                fmt_rate(r.avg_per_s),
            ])
            .style(style)
        })
        .collect();
    let title = format!(
        " counters {}-{} of {} (j/k) ",
        if rows.is_empty() { 0 } else { offset + 1 },
        (offset + visible).min(rows.len()),
        rows.len()
    );
    let t = Table::new(
        body,
        [
            Constraint::Min(30),
            Constraint::Length(12),
            Constraint::Length(10),
            Constraint::Length(10),
        ],
    )
    .header(
        Row::new(vec!["field", "value", "/s", "avg/s"])
            .style(Style::new().add_modifier(Modifier::BOLD)),
    )
    .block(Block::bordered().title(title));
    f.render_widget(t, area);
}

fn draw_flags(f: &mut Frame, area: Rect, flags: &Value) {
    let generation = flags.get("generation").and_then(Value::as_u64);
    let switchable = flags
        .get("switchable")
        .and_then(Value::as_array)
        .map(Vec::len);
    let mut lines: Vec<Line> = Vec::new();
    if let Some(map) = flags.get("flags").and_then(Value::as_object) {
        for (k, v) in map {
            let v = v
                .as_str()
                .map(str::to_string)
                .unwrap_or_else(|| v.to_string());
            let style = if v.is_empty() { DIM } else { Style::new() };
            lines.push(Line::styled(
                format!("{k}={}", if v.is_empty() { "(unset)" } else { &v }),
                style,
            ));
        }
    }
    let title = format!(
        " runtime flags gen {} ({} switchable) ",
        generation
            .map(|g| g.to_string())
            .unwrap_or_else(|| "?".into()),
        switchable
            .map(|s| s.to_string())
            .unwrap_or_else(|| "?".into())
    );
    f.render_widget(
        Paragraph::new(lines).block(Block::bordered().title(title)),
        area,
    );
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let keys = " q quit  p pause  +/- interval  j/k scroll  g GPUs  r reset rates  s snapshot ";
    let mut spans = vec![Span::styled(
        keys,
        Style::new().fg(Color::Black).bg(Color::Gray),
    )];
    if let Some((msg, at)) = &app.message
        && at.elapsed().as_secs() < 10
    {
        spans.push(Span::styled(
            format!("  {msg}"),
            Style::new().fg(Color::Yellow),
        ));
    }
    f.render_widget(Paragraph::new(Line::from(spans)), area);
}
