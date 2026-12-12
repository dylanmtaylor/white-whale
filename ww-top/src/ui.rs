//! ratatui rendering: the page dispatcher, layout helpers and the overview page (pages 2–8: `pages.rs`).
//!
//! Layout rule: nothing is cut. Tables size their columns from the content and show whole columns only
//! (the requests table scrolls sideways with `h`/`l`); titles pick the longest variant that fits; rows of
//! label/value items wrap between items; the overview drops whole panels in a fixed priority order when
//! the terminal is too small (docs/dashboard.md, "Layout"). Every header and title drawn is recorded
//! (`drawn_labels`) so tests can check that each one appears uncut.
use crate::app::{App, Page};
use crate::client::{GpuState, Status};
use crate::metrics;
use crate::pages;
use crate::theme::Theme;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Sparkline, Wrap};
use serde_json::Value;
use std::cell::RefCell;

thread_local! {
    static LABELS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Record a header or title that was drawn (tests check each appears uncut).
pub fn note_label(s: &str) {
    let t = s.trim();
    if !t.is_empty() {
        LABELS.with(|l| l.borrow_mut().push(t.to_string()));
    }
}

/// Headers and titles of the last `draw` on this thread.
pub fn drawn_labels() -> Vec<String> {
    LABELS.with(|l| l.borrow().clone())
}

// ---------------------------------------------------------------- formatting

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

/// An exact count or value for full tables: integers in full, other values with 2 decimals.
pub fn fmt_exact(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e15 {
        format!("{v:.0}")
    } else if v.abs() >= 1000.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

pub fn fmt_opt(v: Option<f64>, unit: &str) -> String {
    v.map(|x| format!("{}{unit}", fmt_num(x)))
        .unwrap_or_else(|| "n/a".into())
}

pub fn fmt_dur(s: f64) -> String {
    let s = s as u64;
    if s >= 86400 {
        format!("{}d{:02}h", s / 86400, s % 86400 / 3600)
    } else if s >= 3600 {
        format!("{}h{:02}m", s / 3600, s % 3600 / 60)
    } else {
        format!("{}m{:02}s", s / 60, s % 60)
    }
}

/// `HH:MM:SS` UTC of a unix-ms time.
pub fn fmt_hms(unix_ms: u128) -> String {
    let s = (unix_ms / 1000) as u64 % 86400;
    format!("{:02}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

/// Paths whose values are byte counts.
pub fn is_bytes(path: &str) -> bool {
    path.contains("bytes") || (path.starts_with("prefix_tier.") && path.ends_with("_capacity"))
}

/// Text width in cells (the dashboard draws only single-width characters).
pub fn tw(s: &str) -> usize {
    s.chars().count()
}

pub fn line_w(l: &Line) -> usize {
    l.spans.iter().map(|s| tw(&s.content)).sum()
}

pub fn pad(s: &str, w: usize, right: bool) -> String {
    if right {
        format!("{s:>w$}")
    } else {
        format!("{s:<w$}")
    }
}

// ---------------------------------------------------------------- layout helpers

/// A bordered panel with an accent title (recorded as a label).
pub fn panel(th: Theme, title: &str) -> Block<'static> {
    note_label(title);
    Block::bordered()
        .title(Span::styled(title.to_string(), th.title()))
        .border_style(th.dim())
}

/// The first title variant that fits a panel `width` cells wide (borders and a space each side).
pub fn pick(cands: &[String], width: u16) -> Option<String> {
    cands.iter().find(|c| tw(c) + 2 <= width as usize).cloned()
}

/// One label/value item of a flowed row.
pub fn item(label: &str, value: String, style: Style, th: Theme) -> Vec<Span<'static>> {
    let mut v = Vec::new();
    if !label.is_empty() {
        v.push(Span::styled(format!("{label} "), th.dim()));
    }
    v.push(Span::styled(value, style));
    v
}

/// Lay items out left to right, wrapping between items (never inside one).
pub fn flow(items: Vec<Vec<Span<'static>>>, width: usize) -> Vec<Line<'static>> {
    const GAP: usize = 3;
    let mut lines = Vec::new();
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0;
    for it in items {
        let iw: usize = it.iter().map(|s| tw(&s.content)).sum();
        if cur_w > 0 && cur_w + GAP + iw > width {
            lines.push(Line::from(std::mem::take(&mut cur)));
            cur_w = 0;
        }
        if cur_w > 0 {
            cur.push(Span::raw(" ".repeat(GAP)));
            cur_w += GAP;
        }
        cur_w += iw;
        cur.extend(it);
    }
    if !cur.is_empty() {
        lines.push(Line::from(cur));
    }
    lines
}

pub struct Col {
    pub head: String,
    pub right: bool,
}

pub fn col(head: &str, right: bool) -> Col {
    Col {
        head: head.into(),
        right,
    }
}

/// One table row: cells (text, optional own style) and the row style.
pub struct TRow {
    pub cells: Vec<(String, Option<Style>)>,
    pub style: Style,
}

pub struct TableOut {
    pub lines: Vec<Line<'static>>,
    /// Headers of the shown columns (callers that draw the header row record them with `note_label`).
    pub heads: Vec<String>,
    /// Scrollable columns hidden on the left / right.
    pub hidden_left: usize,
    pub hidden_right: usize,
    /// The largest useful horizontal scroll.
    pub hmax: usize,
}

/// Visible columns: the `pinned` first ones, then whole columns from `pinned + hscroll` that fit.
fn visible_cols(widths: &[usize], width: usize, pinned: usize, hscroll: usize) -> Vec<usize> {
    const GAP: usize = 2;
    let mut shown: Vec<usize> = (0..pinned.min(widths.len())).collect();
    let mut used: usize =
        shown.iter().map(|i| widths[*i]).sum::<usize>() + GAP * shown.len().saturating_sub(1);
    for (j, w) in widths.iter().enumerate().skip(pinned + hscroll) {
        let add = if shown.is_empty() { *w } else { GAP + w };
        if used + add > width && !shown.is_empty() {
            break;
        }
        used += add;
        shown.push(j);
    }
    shown
}

/// Render a table as text lines with widths from the content (headers never cut). Header row first.
pub fn table(
    cols: &[Col],
    rows: &[TRow],
    width: usize,
    pinned: usize,
    hscroll: usize,
    selected: Option<usize>,
    th: Theme,
) -> TableOut {
    let n = cols.len();
    let mut widths: Vec<usize> = cols.iter().map(|c| tw(&c.head)).collect();
    for r in rows {
        for (i, (t, _)) in r.cells.iter().enumerate().take(n) {
            widths[i] = widths[i].max(tw(t));
        }
    }
    let scrollable = n.saturating_sub(pinned);
    let hmax = (0..scrollable.max(1))
        .find(|s| visible_cols(&widths, width, pinned, *s).last() == Some(&(n - 1)))
        .unwrap_or(scrollable.saturating_sub(1));
    let hscroll = hscroll.min(hmax);
    let shown = visible_cols(&widths, width, pinned, hscroll);
    let mut lines = Vec::new();
    let mut head = Vec::new();
    let mut heads = Vec::new();
    for (k, i) in shown.iter().enumerate() {
        if k > 0 {
            head.push(Span::raw("  "));
        }
        heads.push(cols[*i].head.clone());
        head.push(Span::styled(
            pad(&cols[*i].head, widths[*i], cols[*i].right),
            th.header(),
        ));
    }
    lines.push(Line::from(head));
    let total: usize =
        shown.iter().map(|i| widths[*i]).sum::<usize>() + 2 * shown.len().saturating_sub(1);
    for (ri, r) in rows.iter().enumerate() {
        let sel = selected == Some(ri);
        let mut spans = Vec::new();
        for (k, i) in shown.iter().enumerate() {
            let (t, st) = r
                .cells
                .get(*i)
                .cloned()
                .unwrap_or_else(|| (String::new(), None));
            let mut style = st.unwrap_or(r.style);
            if sel {
                style = style.patch(th.selected());
            }
            if k > 0 {
                spans.push(Span::styled(
                    "  ",
                    if sel { th.selected() } else { Style::new() },
                ));
            }
            spans.push(Span::styled(pad(&t, widths[*i], cols[*i].right), style));
        }
        if sel && total < width {
            spans.push(Span::styled(" ".repeat(width - total), th.selected()));
        }
        lines.push(Line::from(spans));
    }
    let last = shown.last().copied().unwrap_or(0);
    TableOut {
        lines,
        heads,
        hidden_left: if shown.len() > pinned { hscroll } else { 0 },
        hidden_right: n.saturating_sub(last + 1),
        hmax,
    }
}

/// A titled block of lines for the section pages (no border: scrolling never cuts a frame).
pub struct Section {
    pub title: String,
    pub lines: Vec<Line<'static>>,
}

impl Section {
    pub fn width(&self) -> usize {
        self.lines
            .iter()
            .map(line_w)
            .chain([tw(&self.title)])
            .max()
            .unwrap_or(0)
    }
}

/// One key/value(/rate) row of a section.
pub struct Kv {
    pub key: String,
    pub val: String,
    pub rate: Option<String>,
    pub style: Style,
}

pub fn kv(key: &str, val: String, style: Style) -> Kv {
    Kv {
        key: key.into(),
        val,
        rate: None,
        style,
    }
}

/// A section of aligned key / value (/ rate) rows; a rate column gets a `value  /s` header row.
pub fn kv_section(title: &str, rows: Vec<Kv>, th: Theme) -> Section {
    let kw = rows.iter().map(|r| tw(&r.key)).max().unwrap_or(0);
    let vw = rows
        .iter()
        .map(|r| tw(&r.val))
        .chain([5])
        .max()
        .unwrap_or(5);
    let has_rate = rows.iter().any(|r| r.rate.is_some());
    let rw = rows
        .iter()
        .filter_map(|r| r.rate.as_deref().map(tw))
        .chain([2])
        .max()
        .unwrap_or(2);
    let mut lines = Vec::new();
    if has_rate {
        lines.push(Line::from(vec![
            Span::raw(" ".repeat(kw + 2)),
            Span::styled(pad("value", vw, true), th.header()),
            Span::raw("  "),
            Span::styled(pad("/s", rw, true), th.header()),
        ]));
    }
    for r in rows {
        let mut spans = vec![
            Span::styled(pad(&r.key, kw, false), th.dim()),
            Span::raw("  "),
            Span::styled(pad(&r.val, vw, true), r.style),
        ];
        if has_rate {
            let rate = r.rate.unwrap_or_default();
            let st = if rate.is_empty() || rate == "0" {
                th.dim()
            } else {
                th.moving()
            };
            spans.push(Span::raw("  "));
            spans.push(Span::styled(pad(&rate, rw, true), st));
        }
        lines.push(Line::from(spans));
    }
    Section {
        title: title.into(),
        lines,
    }
}

/// Lay sections out in as many columns as fit (each the widest section's width), shortest column first,
/// scrolled by `app.page_scroll` (`j`/`k`).
pub fn draw_sections(f: &mut Frame, area: Rect, sections: Vec<Section>, app: &App) {
    const GAP: u16 = 3;
    let th = app.theme;
    let colw = sections
        .iter()
        .map(Section::width)
        .max()
        .unwrap_or(1)
        .max(1) as u16;
    let colw = colw.min(area.width.max(1));
    let ncols = ((area.width + GAP) / (colw + GAP)).max(1) as usize;
    let mut cols: Vec<Vec<Line<'static>>> = vec![Vec::new(); ncols];
    let mut titles: Vec<Vec<(usize, String)>> = vec![Vec::new(); ncols];
    for s in sections {
        let i = (0..ncols).min_by_key(|i| cols[*i].len()).unwrap();
        if !cols[i].is_empty() {
            cols[i].push(Line::raw(""));
        }
        titles[i].push((cols[i].len(), s.title.clone()));
        cols[i].push(Line::styled(s.title, th.title()));
        cols[i].extend(s.lines);
    }
    let tallest = cols.iter().map(Vec::len).max().unwrap_or(0);
    let max = tallest.saturating_sub(area.height as usize);
    app.page_scroll_max.set(max);
    let off = app.page_scroll.min(max);
    for (i, lines) in cols.into_iter().enumerate() {
        for (y, t) in &titles[i] {
            if *y >= off && *y < off + area.height as usize {
                note_label(t);
            }
        }
        let x = area.x + i as u16 * (colw + GAP);
        if x >= area.x + area.width {
            break;
        }
        let r = Rect::new(x, area.y, colw.min(area.x + area.width - x), area.height);
        f.render_widget(Paragraph::new(lines).scroll((off as u16, 0)), r);
    }
}

/// A text gauge: `label  used / limit  ████░░░░  42%`, the fill coloured by `th.ratio(r, warn, err)`.
#[allow(clippy::too_many_arguments)]
pub fn gauge(
    label: &str,
    label_w: usize,
    used: Option<f64>,
    limit: Option<f64>,
    bytes: bool,
    width: usize,
    warn: f64,
    err: f64,
    th: Theme,
) -> Line<'static> {
    let fmt = |v: f64| if bytes { fmt_bytes(v) } else { fmt_num(v) };
    match (used, limit) {
        (Some(u), Some(l)) if l > 0.0 => {
            let r = (u / l).clamp(0.0, 1.0);
            let text = format!("{:>9} / {:<9}", fmt(u), fmt(l));
            bar_line(label, label_w, text, r, width, th.ratio(r, warn, err), th)
        }
        (Some(u), _) => Line::from(vec![
            Span::styled(pad(label, label_w, false), th.dim()),
            Span::raw(format!("  {:>9}", fmt(u))),
        ]),
        _ => Line::from(vec![
            Span::styled(pad(label, label_w, false), th.dim()),
            Span::styled("  n/a", th.dim()),
        ]),
    }
}

/// `label  text  ████░░░░  42%` for a ratio `r` in 0..=1; the bar takes what is left of `width` (4–30 cells).
pub fn bar_line(
    label: &str,
    label_w: usize,
    text: String,
    r: f64,
    width: usize,
    style: Style,
    th: Theme,
) -> Line<'static> {
    let mut spans = vec![Span::styled(pad(label, label_w, false), th.dim())];
    let text = format!("  {text}");
    let pct = format!(" {:>3.0}%", r * 100.0);
    let used_w = label_w + tw(&text) + tw(&pct) + 2;
    spans.push(Span::raw(text));
    let bar = width.saturating_sub(used_w).min(30);
    if bar >= 4 {
        let fill = ((r * bar as f64).round() as usize).min(bar);
        spans.push(Span::raw("  "));
        spans.push(Span::styled("█".repeat(fill), style));
        spans.push(Span::styled("░".repeat(bar - fill), th.dim()));
    }
    spans.push(Span::styled(pct, style));
    Line::from(spans)
}

/// A sparkline of `vals` (missing samples as 0) in `area` under `title`; the newest samples on the right.
pub fn spark(
    f: &mut Frame,
    area: Rect,
    title: &str,
    vals: &[Option<f64>],
    style: Style,
    th: Theme,
) {
    let block = panel(th, title);
    let width = area.width.saturating_sub(2) as usize;
    let tail: Vec<f64> = vals
        .iter()
        .rev()
        .take(width)
        .rev()
        .map(|v| v.unwrap_or(0.0))
        .collect();
    let max = tail.iter().copied().fold(0.0f64, f64::max);
    // Sparklines take integers: scale so the window maximum maps to 1000.
    let scale = if max > 0.0 { 1000.0 / max } else { 1.0 };
    let data: Vec<u64> = tail
        .iter()
        .map(|v| (v * scale).round().max(0.0) as u64)
        .collect();
    f.render_widget(
        Sparkline::default()
            .block(block)
            .data(&data)
            .max(1000)
            .style(style),
        area,
    );
}

/// `(current, window max)` of a series over the last `n` samples.
pub fn cur_max(vals: &[Option<f64>], n: usize) -> (Option<f64>, f64) {
    let cur = vals.last().copied().flatten();
    let max = vals
        .iter()
        .rev()
        .take(n)
        .flatten()
        .copied()
        .fold(0.0f64, f64::max);
    (cur, max)
}

// ---------------------------------------------------------------- request cells (shared with pages.rs)

/// Requests-table columns: (header, right-aligned).
pub const REQ_COLS: [(&str, bool); 13] = [
    ("id", false),
    ("wire", false),
    ("phase", false),
    ("context", true),
    ("generated", true),
    ("TTFT ms", true),
    ("tok/s", true),
    ("accepted", true),
    ("prefix rows", true),
    ("prefix kind", false),
    ("age", true),
    ("tag", false),
    ("think style", false),
];

/// The restore kind of a request row, when the engine publishes one.
pub fn restore_kind(r: &Value) -> Option<String> {
    ["restore_kind", "prefix_kind", "restore_label", "restore"]
        .iter()
        .find_map(|k| r.get(*k).and_then(Value::as_str).map(str::to_string))
}

/// Cell `i` of [`REQ_COLS`] for a request row; `now` = unix seconds of the sample.
pub fn req_cell(r: &Value, i: usize, now: Option<f64>) -> String {
    let n = |k: &str| r.get(k).and_then(Value::as_f64);
    let t = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let o = |v: Option<f64>| v.map(fmt_exact).unwrap_or_else(|| "-".into());
    match i {
        0 => t("id"),
        1 => t("wire"),
        2 => t("phase"),
        3 => match (n("prompt_tokens_done"), n("context_tokens")) {
            (Some(d), Some(c)) if t("phase") == "prefill" => format!("{d:.0}/{c:.0}"),
            (_, c) => o(c),
        },
        4 => o(n("generated_tokens")),
        5 => n("ttft_ms")
            .map(|v| format!("{v:.0}"))
            .unwrap_or_else(|| "-".into()),
        6 => n("tok_s_recent")
            .map(|v| format!("{v:.1}"))
            .unwrap_or_else(|| "-".into()),
        7 => metrics::ratio(n("accepted_draft_tokens"), n("proposed_draft_tokens"))
            .map(|a| format!("{:.0}%", a * 100.0))
            .unwrap_or_else(|| "-".into()),
        8 => o(n("restored_prefix_tokens")),
        9 => match (restore_kind(r), n("restored_prefix_tokens")) {
            (Some(k), _) => k,
            (None, Some(x)) if x > 0.0 => "n/a".into(),
            _ => "-".into(),
        },
        10 => {
            // A finished row's age is its duration; the engine sends unix ms.
            let end = n("finished_at").map(metrics::unix_s).or(now);
            end.zip(n("started_at").map(metrics::unix_s))
                .map(|(a, b)| fmt_dur((a - b).max(0.0)))
                .unwrap_or_else(|| "-".into())
        }
        11 => {
            let s = t("client_tag");
            if s.is_empty() { "-".into() } else { s }
        }
        12 => {
            let s = t("think_style");
            if s.is_empty() { "-".into() } else { s }
        }
        _ => String::new(),
    }
}

pub fn now_s(app: &App) -> Option<f64> {
    app.last.as_ref().map(|s| s.unix_ms as f64 / 1000.0)
}

// ---------------------------------------------------------------- frame

/// One frame drawn into a `TestBackend`, as text lines (trailing spaces trimmed).
pub fn render_text(app: &App, w: u16, h: u16) -> String {
    let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
    term.draw(|f| draw(f, app)).unwrap();
    let buf = term.backend().buffer();
    let mut out = String::new();
    for y in 0..h {
        let line: String = (0..w).map(|x| buf[(x, y)].symbol().to_string()).collect();
        out.push_str(line.trim_end());
        out.push('\n');
    }
    out
}

pub fn draw(f: &mut Frame, app: &App) {
    LABELS.with(|l| l.borrow_mut().clear());
    let area = f.area();
    let [top, body, footer] = Layout::vertical([
        Constraint::Length(if app.page == Page::Overview { 0 } else { 1 }),
        Constraint::Min(1),
        Constraint::Length(2),
    ])
    .areas(area);
    match app.page {
        Page::Overview => draw_overview(f, body, app),
        Page::Requests => pages::requests(f, body, app),
        Page::Steps => pages::steps(f, body, app),
        Page::Gpus => pages::gpus(f, body, app),
        Page::Memory => pages::memory(f, body, app),
        Page::Counters => pages::counters(f, body, app),
        Page::Flags => pages::flags(f, body, app),
        Page::Errors => pages::errors(f, body, app),
    }
    if app.page != Page::Overview {
        // After the page: the section pages set their scroll range while drawing.
        draw_status_bar(f, top, app);
    }
    draw_footer(f, footer, app);
    if app.help {
        // The overlay covers the page: only its own labels must be whole.
        LABELS.with(|l| l.borrow_mut().clear());
        draw_help(f, area, app);
    }
}

fn status_span(app: &App) -> Span<'static> {
    let th = app.theme;
    let st = app.status();
    let style = match st {
        Status::Ok => th.ok().add_modifier(Modifier::BOLD),
        Status::Unauthorized => th.warn().add_modifier(Modifier::BOLD),
        _ => th.err(),
    };
    Span::styled(st.label(), style)
}

fn engine_name(app: &App) -> String {
    app.metrics()
        .and_then(|m| metrics::text(m, "engine"))
        .unwrap_or("?")
        .to_string()
}

/// `label @ short revision` of the image, when published.
fn version(app: &App) -> Option<String> {
    let m = app.metrics()?;
    let label = metrics::text(m, "image.label").or_else(|| metrics::text(m, "build.image_label"));
    let rev = metrics::text(m, "image.revision")
        .or_else(|| metrics::text(m, "build.revision"))
        .map(|r| r.chars().take(7).collect::<String>());
    match (label, rev) {
        (Some(l), Some(r)) => Some(format!("{l} @ {r}")),
        (Some(l), None) => Some(l.to_string()),
        (None, Some(r)) => Some(format!("rev {r}")),
        (None, None) => None,
    }
}

fn uptime(app: &App) -> String {
    match (app.uptime_s(), app.connected_since) {
        (Some(u), _) => format!("uptime {}", fmt_dur(u)),
        (None, Some(t)) => format!("watched {}", fmt_dur(t.elapsed().as_secs_f64())),
        _ => "uptime n/a".into(),
    }
}

/// One-line context bar above pages 2–8.
fn draw_status_bar(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let mut items = vec![
        vec![Span::styled(
            format!(" {}", engine_name(app)),
            th.bold().patch(th.accent()),
        )],
        vec![status_span(app)],
        vec![Span::raw(uptime(app))],
        vec![Span::styled(app.page.title().to_string(), th.title())],
    ];
    if app.paused {
        items.push(vec![Span::styled(
            "PAUSED",
            th.warn().add_modifier(Modifier::BOLD),
        )]);
    }
    let sections = matches!(
        app.page,
        Page::Steps | Page::Gpus | Page::Memory | Page::Errors
    );
    let max = app.page_scroll_max.get();
    if sections && max > 0 {
        let at = app.page_scroll.min(max);
        let hint = if at == 0 {
            "more below: j/k"
        } else if at == max {
            "more above: k"
        } else {
            "more above and below: j/k"
        };
        items.push(vec![Span::styled(hint, th.warn())]);
    }
    let mut lines = flow(items, area.width as usize);
    lines.truncate(1);
    f.render_widget(Paragraph::new(lines), area);
}

// ---------------------------------------------------------------- overview

/// Overview sparklines: (title, series colour key, accessor).
type SeriesDef = (
    &'static str,
    &'static str,
    fn(&metrics::Derived) -> Option<f64>,
);
const SERIES: [SeriesDef; 4] = [
    ("decode tok/s", "decode", |d| d.decode_tok_s),
    ("prompt tok/s", "prompt", |d| d.prompt_tok_s),
    ("context tok/s (est.)", "context", |d| d.context_tok_s),
    ("prefix reuse tok/s", "prefix", |d| d.prefix_reuse_tok_s),
];

fn series_title(app: &App, i: usize, width: usize) -> String {
    let (label, _, get) = SERIES[i];
    let vals: Vec<Option<f64>> = app.history.iter().map(get).collect();
    if !vals.iter().any(Option::is_some) {
        return if app.history.is_empty() {
            format!(" {label} · waiting ")
        } else {
            format!(" {label} · not in /metrics ")
        };
    }
    let (cur, max) = cur_max(&vals, width);
    format!(" {label} {} · max {} ", fmt_opt(cur, ""), fmt_num(max))
}

/// The overview's panels, highest priority first (dropped from the end when space runs out).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OvPanel {
    Capacity,
    Gpus,
    Requests,
    Sparklines,
}

pub const OVERVIEW_DROP_ORDER: [OvPanel; 4] = [
    OvPanel::Sparklines,
    OvPanel::Requests,
    OvPanel::Gpus,
    OvPanel::Capacity,
];

/// (label, used, limit, bytes, red above).
type CapRow = (&'static str, Option<f64>, Option<f64>, bool, f64);

fn capacity_rows(app: &App) -> Vec<CapRow> {
    let Some(m) = app.metrics() else {
        return Vec::new();
    };
    let n = |p: &str| metrics::num(m, p);
    // (label, used, limit, bytes, red above): sequence slots full is normal (yellow only); a full swap tier
    // is red; prefix tiers fill by design (yellow only).
    let mut rows = vec![
        ("resident", n("resident"), n("max_seqs"), false, 2.0),
        ("live", n("logical_active"), n("max_live_seqs"), false, 2.0),
        (
            "swap RAM",
            n("swap.ram_bytes"),
            n("swap.ram_limit_bytes"),
            true,
            0.98,
        ),
        (
            "swap disk",
            n("swap.disk_bytes"),
            n("swap.disk_limit_bytes"),
            true,
            0.98,
        ),
    ];
    for r in [
        (
            "prefix RAM",
            n("prefix_tier.ram_bytes"),
            n("prefix_tier.ram_capacity"),
            true,
            2.0,
        ),
        (
            "prefix disk",
            n("prefix_tier.disk_bytes"),
            n("prefix_tier.disk_capacity"),
            true,
            2.0,
        ),
        (
            "experts",
            n("expert_cache.resident_experts"),
            n("expert_cache.capacity"),
            false,
            2.0,
        ),
    ] {
        if r.1.is_some() {
            rows.push(r);
        }
    }
    rows
}

fn capacity_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    capacity_rows(app)
        .into_iter()
        .map(|(l, u, lim, b, err)| gauge(l, 11, u, lim, b, width, 0.90, err, app.theme))
        .collect()
}

fn gpu_lines(app: &App) -> Vec<Line<'static>> {
    let th = app.theme;
    match app.gpus() {
        GpuState::Ok(g) => g
            .iter()
            .map(|g| {
                let vram = match (g.mem_used_mib, g.mem_total_mib) {
                    (Some(u), Some(t)) => format!("{:.1}/{:.1} GiB", u / 1024.0, t / 1024.0),
                    _ => "n/a".into(),
                };
                let vram_style = g
                    .mem_ratio()
                    .map(|r| th.ratio(r, 0.90, 2.0))
                    .unwrap_or_default();
                let power = match (g.power_w, g.power_limit_w) {
                    (Some(p), Some(l)) => format!("{p:.0}/{l:.0} W"),
                    (Some(p), None) => format!("{p:.0} W"),
                    _ => "n/a W".into(),
                };
                Line::from(vec![
                    Span::styled(format!("GPU{:<2}", g.index), th.bold()),
                    Span::styled(" util ", th.dim()),
                    Span::styled(
                        g.util_pct
                            .map(|u| format!("{u:>3.0}%"))
                            .unwrap_or_else(|| " n/a".into()),
                        if g.util_pct.unwrap_or(0.0) > 0.0 {
                            th.ok()
                        } else {
                            th.dim()
                        },
                    ),
                    Span::styled("  VRAM ", th.dim()),
                    Span::styled(vram, vram_style),
                    Span::styled("  ", th.dim()),
                    Span::raw(power),
                    Span::raw("  "),
                    Span::styled(
                        g.temp_c
                            .map(|t| format!("{t:.0} C"))
                            .unwrap_or_else(|| "n/a C".into()),
                        temp_style(g.temp_c, th),
                    ),
                ])
            })
            .collect(),
        GpuState::Err(e) => vec![Line::styled(e.clone(), th.warn())],
        GpuState::Disabled => vec![Line::styled(
            "GPU sampling off (--no-gpu or no nvidia-smi); page 4 shows the engine's view",
            th.dim(),
        )],
    }
}

pub fn temp_style(t: Option<f64>, th: Theme) -> Style {
    match t {
        Some(t) if t >= 85.0 => th.err(),
        Some(t) if t >= 75.0 => th.warn(),
        Some(_) => th.ok(),
        None => th.dim(),
    }
}

/// The overview's "now" row: in flight, waiting, rates, step time, TTFT, acceptance, errors.
fn stats_items(app: &App) -> Vec<Vec<Span<'static>>> {
    let th = app.theme;
    let d = &app.derived;
    let zero_dim = |v: Option<f64>| match v {
        Some(x) if x > 0.0 => Style::new(),
        _ => th.dim(),
    };
    let step_style = match (d.step_ms, d.step_p95_ms) {
        (Some(s), Some(p)) if s > p => th.warn(),
        (Some(_), _) => th.ok(),
        _ => th.dim(),
    };
    let mut v = vec![
        item(
            "in flight",
            fmt_opt(d.in_flight, ""),
            zero_dim(d.in_flight),
            th,
        ),
        item(
            "waiting",
            fmt_opt(d.waiting, ""),
            match d.waiting {
                Some(w) if w > 0.0 => th.warn(),
                _ => th.dim(),
            },
            th,
        ),
        item(
            "req/s",
            fmt_opt(d.requests_per_s, ""),
            zero_dim(d.requests_per_s),
            th,
        ),
        item(
            "steps/s",
            fmt_opt(d.steps_per_s, ""),
            zero_dim(d.steps_per_s),
            th,
        ),
        item("step ms p50", fmt_opt(d.step_ms, ""), step_style, th),
        item("p95", fmt_opt(d.step_p95_ms, ""), Style::new(), th),
        item("TTFT", fmt_opt(d.ttft_ms, " ms"), Style::new(), th),
        item(
            "accept",
            d.draft_acceptance
                .map(|a| format!("{:.0}%", a * 100.0))
                .unwrap_or_else(|| "n/a".into()),
            Style::new(),
            th,
        ),
    ];
    if let Some(e) = d.errors_per_s {
        v.push(item(
            "errors/s",
            fmt_num(e),
            if e > 0.0 { th.err() } else { th.dim() },
            th,
        ));
    }
    v
}

fn header_lines(app: &App, width: usize) -> Vec<Line<'static>> {
    let th = app.theme;
    let model = app
        .cur_ok
        .as_ref()
        .and_then(|s| s.model.clone())
        .unwrap_or_else(|| "?".into());
    let mut items = vec![vec![Span::styled(
        engine_name(app),
        th.bold().patch(th.accent()),
    )]];
    if let Some(v) = version(app) {
        items.push(vec![Span::raw(v)]);
    }
    items.push(item("model", model, th.bold(), th));
    items.push(vec![Span::raw(uptime(app))]);
    items.push(vec![status_span(app)]);
    if app.paused {
        items.push(vec![Span::styled(
            "PAUSED",
            th.warn().add_modifier(Modifier::BOLD),
        )]);
    }
    let mut lines = flow(items, width);
    lines.extend(flow(
        vec![
            vec![Span::styled(app.base.clone(), th.dim())],
            vec![Span::styled(app.key_mode.clone(), th.dim())],
            vec![Span::styled(
                format!("every {:.1}s", app.interval_s),
                th.dim(),
            )],
        ],
        width,
    ));
    lines
}

fn last_error_line(app: &App) -> Line<'static> {
    let th = app.theme;
    match app.last_error() {
        Some(e) => Line::from(vec![
            Span::styled("last error ", th.dim()),
            Span::styled(format!("{} UTC  ", fmt_hms(e.unix_ms)), th.dim()),
            Span::styled(e.text.clone(), th.err()),
        ]),
        None => Line::from(vec![
            Span::styled("last error ", th.dim()),
            Span::styled("none", th.ok()),
        ]),
    }
}

fn top_request_table(app: &App, width: usize) -> Option<TableOut> {
    app.metrics().and_then(metrics::requests)?;
    let idx = [0usize, 2, 3, 6, 5];
    let cols: Vec<Col> = idx
        .iter()
        .map(|i| col(REQ_COLS[*i].0, REQ_COLS[*i].1))
        .collect();
    let now = now_s(app);
    let rows: Vec<TRow> = app
        .top_requests(5)
        .iter()
        .map(|r| {
            let phase = req_cell(r, 2, now);
            TRow {
                cells: idx.iter().map(|i| (req_cell(r, *i, now), None)).collect(),
                style: app.theme.phase(&phase),
            }
        })
        .collect();
    let t = table(&cols, &rows, width, 0, 0, None, app.theme);
    (t.hidden_right == 0).then_some(t)
}

pub fn draw_overview(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let w = area.width as usize;
    let inner_w = w.saturating_sub(2);
    let header = header_lines(app, inner_w);
    let stats = flow(stats_items(app), inner_w);
    let err_line = last_error_line(app);
    let err_h = line_w(&err_line).div_ceil(w.max(1)).clamp(1, 2) as u16;
    let fixed = header.len() as u16 + 2 + stats.len() as u16 + 2 + err_h;

    // Candidate panels and their (height, fits-the-width) at this size.
    let cap = capacity_lines(app, if w >= 120 { w / 2 - 2 } else { inner_w });
    let gpus = gpu_lines(app);
    let gpu_w = gpus.iter().map(line_w).max().unwrap_or(0);
    let side_by_side = w >= 120 && gpu_w + 2 <= w - w / 2;
    let req = top_request_table(app, inner_w);
    let titles: Vec<String> = (0..4).map(|i| series_title(app, i, w / 4)).collect();
    let tmax = titles.iter().map(|t| tw(t)).max().unwrap_or(0);
    let spark_cols = if tmax + 2 <= w / 4 {
        4
    } else if tmax + 2 <= w / 2 {
        2
    } else {
        0
    };
    let mut want: Vec<(OvPanel, u16)> = Vec::new();
    if !cap.is_empty() {
        want.push((OvPanel::Capacity, cap.len() as u16 + 2));
    }
    if gpu_w + 2 <= w {
        want.push((OvPanel::Gpus, gpus.len() as u16 + 2));
    }
    if let Some(t) = &req {
        want.push((OvPanel::Requests, (t.lines.len() as u16).max(2) + 2));
    }
    if spark_cols > 0 {
        want.push((OvPanel::Sparklines, if spark_cols == 4 { 5 } else { 8 }));
    }
    // Keep panels in priority order while they fit; capacity and GPUs share rows when side by side.
    let mut budget = area.height.saturating_sub(fixed);
    let mut keep: Vec<OvPanel> = Vec::new();
    let mut req_h = 0u16;
    let (cap_h, gpu_h) = (cap.len() as u16 + 2, gpus.len() as u16 + 2);
    for p in [
        OvPanel::Capacity,
        OvPanel::Gpus,
        OvPanel::Requests,
        OvPanel::Sparklines,
    ] {
        let Some((_, h)) = want.iter().find(|(q, _)| *q == p) else {
            continue;
        };
        let cost = match p {
            // Side by side, capacity reserves the row for both panels.
            OvPanel::Capacity if side_by_side => cap_h.max(gpu_h),
            OvPanel::Gpus if side_by_side && keep.contains(&OvPanel::Capacity) => 0,
            // The requests panel shrinks to the rows that fit, down to three.
            OvPanel::Requests if *h > budget && budget >= 6 => budget,
            _ => *h,
        };
        if cost <= budget {
            budget -= cost;
            keep.push(p);
            if p == OvPanel::Requests {
                req_h = cost;
            }
        }
    }
    let has = |p: OvPanel| keep.contains(&p);
    let mid_h = match (has(OvPanel::Capacity), has(OvPanel::Gpus), side_by_side) {
        (true, true, true) => (cap.len().max(gpus.len()) + 2) as u16,
        (c, g, _) => {
            (if c { cap.len() + 2 } else { 0 } + if g { gpus.len() + 2 } else { 0 }) as u16
        }
    };
    // Spare rows go to the sparklines.
    let spark_h = if has(OvPanel::Sparklines) {
        (if spark_cols == 4 { 5 } else { 8 }) + budget
    } else {
        0
    };
    if !has(OvPanel::Requests) {
        req_h = 0;
    }
    let [h_area, mid, sp, st, rq, er] = Layout::vertical([
        Constraint::Length(header.len() as u16 + 2),
        Constraint::Length(mid_h),
        Constraint::Length(spark_h),
        Constraint::Length(stats.len() as u16 + 2),
        Constraint::Length(req_h),
        Constraint::Length(err_h),
    ])
    .areas(area);

    let title = pick(
        &[" ww-top · overview ".into(), " ww-top ".into()],
        area.width,
    )
    .unwrap_or_default();
    f.render_widget(Paragraph::new(header).block(panel(th, &title)), h_area);

    let cap_title = " capacity ";
    let gpu_title = " GPUs ";
    match (has(OvPanel::Capacity), has(OvPanel::Gpus), side_by_side) {
        (true, true, true) => {
            let [a, b] =
                Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                    .areas(mid);
            let cap = capacity_lines(app, a.width.saturating_sub(2) as usize);
            f.render_widget(Paragraph::new(cap).block(panel(th, cap_title)), a);
            f.render_widget(Paragraph::new(gpus).block(panel(th, gpu_title)), b);
        }
        (c, g, _) => {
            let [a, b] = Layout::vertical([
                Constraint::Length(if c { cap.len() as u16 + 2 } else { 0 }),
                Constraint::Length(if g { gpus.len() as u16 + 2 } else { 0 }),
            ])
            .areas(mid);
            if c {
                f.render_widget(Paragraph::new(cap).block(panel(th, cap_title)), a);
            }
            if g {
                f.render_widget(Paragraph::new(gpus).block(panel(th, gpu_title)), b);
            }
        }
    }

    if has(OvPanel::Sparklines) {
        let cells: Vec<Rect> = if spark_cols == 4 {
            Layout::horizontal([Constraint::Ratio(1, 4); 4])
                .split(sp)
                .to_vec()
        } else {
            let [t, b] = Layout::vertical([Constraint::Ratio(1, 2); 2]).areas(sp);
            let c = |r: Rect| Layout::horizontal([Constraint::Ratio(1, 2); 2]).split(r);
            c(t).iter().chain(c(b).iter()).copied().collect()
        };
        for (i, cell) in cells.into_iter().enumerate() {
            let (_, key, get) = SERIES[i];
            let vals: Vec<Option<f64>> = app.history.iter().map(get).collect();
            let title = series_title(app, i, cell.width.saturating_sub(2) as usize);
            spark(f, cell, &title, &vals, th.series(key), th);
        }
    }

    f.render_widget(Paragraph::new(stats).block(panel(th, " now ")), st);

    if let (true, Some(t)) = (has(OvPanel::Requests), req) {
        let n = app
            .metrics()
            .and_then(metrics::requests)
            .map_or(0, Vec::len);
        let shown = n.min(5).min((rq.height as usize).saturating_sub(3));
        let title = pick(
            &[
                format!(" requests · top {shown} of {n} · page 2 for all "),
                format!(" requests · top {shown} of {n} "),
                " requests ".into(),
            ],
            rq.width,
        )
        .unwrap_or_default();
        t.heads.iter().for_each(|h| note_label(h));
        let mut lines = t.lines;
        lines.truncate(1 + shown);
        if lines.len() == 1 {
            lines.push(Line::styled("no requests yet", th.dim()));
        }
        f.render_widget(Paragraph::new(lines).block(panel(th, &title)), rq);
    }

    let mut el = vec![err_line];
    let dropped: Vec<&str> = OVERVIEW_DROP_ORDER
        .iter()
        .filter(|p| !has(**p))
        .filter(|p| match p {
            OvPanel::Requests => app.metrics().and_then(metrics::requests).is_some(),
            _ => true,
        })
        .map(|p| match p {
            OvPanel::Sparklines => "sparklines",
            OvPanel::Requests => "top requests",
            OvPanel::Gpus => "GPUs",
            OvPanel::Capacity => "capacity",
        })
        .collect();
    if !dropped.is_empty() && err_h == 1 {
        let note = format!("   hidden at this size: {}", dropped.join(", "));
        if line_w(&el[0]) + tw(&note) <= w {
            el[0].spans.push(Span::styled(note, th.dim()));
        }
    }
    f.render_widget(Paragraph::new(el).wrap(Wrap { trim: false }), er);
}

// ---------------------------------------------------------------- footer and help

fn tab_spans(app: &App, compact: bool) -> Vec<Span<'static>> {
    let th = app.theme;
    let mut v = Vec::new();
    for p in Page::ALL {
        let text = if compact && p != app.page {
            format!(" {} ", p.number())
        } else {
            format!(" {} {} ", p.number(), p.name())
        };
        note_label(&text);
        v.push(Span::styled(
            text,
            if p == app.page {
                th.tab_active()
            } else {
                th.dim()
            },
        ));
    }
    v
}

/// Keys shown in the footer for the current page (the full list is in the `?` overlay).
fn footer_keys(app: &App) -> Vec<&'static str> {
    let mut k: Vec<&'static str> = match app.page {
        Page::Requests => vec![
            "↑/↓ select",
            "h/l Shift-←/→ columns",
            "s sort",
            "S snapshot",
        ],
        Page::Counters | Page::Flags => {
            vec!["/ filter", "↑/↓ scroll", "g/G top/bottom", "s snapshot"]
        }
        Page::Overview => vec!["s snapshot"],
        _ => vec!["↑/↓ scroll", "s snapshot"],
    };
    k.extend([
        "←/→ 1-8 pages",
        "? help",
        "p pause",
        "+/- interval",
        "r reset rates",
        "q quit",
    ]);
    k
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let w = area.width as usize;
    let full = tab_spans(app, false);
    let tabs = if full.iter().map(|s| tw(&s.content)).sum::<usize>() <= w {
        full
    } else {
        LABELS.with(|l| {
            let mut l = l.borrow_mut();
            let n = l.len();
            l.truncate(n - 8);
        });
        tab_spans(app, true)
    };
    let mut l2: Vec<Span<'static>> = Vec::new();
    let mut used = 0;
    if app.input {
        let filter = if app.page == Page::Flags {
            &app.flag_filter
        } else {
            &app.counter_filter
        };
        let s = format!(" filter: {filter}_   Enter keep · Esc clear ");
        used += tw(&s);
        l2.push(Span::styled(s, th.warn().add_modifier(Modifier::BOLD)));
    } else {
        for k in footer_keys(app) {
            let s = format!(" {k} ");
            if used + tw(&s) > w {
                break;
            }
            used += tw(&s);
            l2.push(Span::styled(s, th.key_bar()));
            l2.push(Span::raw(" "));
            used += 1;
        }
    }
    if let Some((msg, at)) = &app.message
        && at.elapsed().as_secs() < 10
    {
        let s = format!(" {msg}");
        if used + tw(&s) <= w {
            l2.push(Span::styled(s, th.warn()));
        }
    }
    f.render_widget(Paragraph::new(vec![Line::from(tabs), Line::from(l2)]), area);
}

/// Every key, for the `?` overlay and docs/dashboard.md.
pub const HELP_KEYS: [(&str, &str); 17] = [
    ("1-8, Tab, Shift-Tab, ← / →", "switch page"),
    ("?", "this help (Esc or ? closes)"),
    ("q, Ctrl-C", "quit (Esc too, unless a filter is set)"),
    ("p, space", "pause / resume polling"),
    ("+ / -", "double / halve the interval"),
    ("r", "reset rate baselines"),
    ("s", "save a JSON snapshot (requests page: sort)"),
    ("S", "save a JSON snapshot (every page)"),
    ("j / k, ↑ / ↓", "scroll; requests: move the selection"),
    ("PgDn / PgUp", "scroll one screen"),
    ("g / G, Home / End", "top / bottom"),
    (
        "h / l, Shift or Ctrl + ← / →",
        "requests: scroll columns sideways",
    ),
    (
        "s (requests)",
        "cycle sort: newest, context, tok/s, TTFT, phase, id",
    ),
    ("/ (counters, flags)", "filter by substring; Enter keeps"),
    ("Esc (in a filter)", "clear the filter"),
    ("wide tables", "show whole columns only; h/l for the rest"),
    (
        "small terminals",
        "overview drops sparklines, requests, GPUs",
    ),
];

fn draw_help(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    // Dim the page behind the overlay.
    if th.color {
        let buf = f.buffer_mut();
        for y in area.y..area.y + area.height {
            for x in area.x..area.x + area.width {
                let c = &mut buf[(x, y)];
                c.set_style(Style::new().fg(Color::DarkGray).bg(Color::Reset));
            }
        }
    }
    let kw = HELP_KEYS.iter().map(|(k, _)| tw(k)).max().unwrap_or(0);
    let mut lines: Vec<Line> = Vec::new();
    lines.push(Line::styled("pages", th.header()));
    for p in Page::ALL {
        lines.push(Line::from(vec![
            Span::styled(pad(&p.number().to_string(), kw, false), th.accent()),
            Span::raw("  "),
            Span::raw(p.title()),
        ]));
    }
    lines.push(Line::raw(""));
    lines.push(Line::styled("keys", th.header()));
    for (k, d) in HELP_KEYS {
        lines.push(Line::from(vec![
            Span::styled(pad(k, kw, false), th.accent()),
            Span::raw("  "),
            Span::raw(d),
        ]));
    }
    let w = (lines.iter().map(line_w).max().unwrap_or(0) + 4) as u16;
    let h = lines.len() as u16 + 2;
    let r = Rect::new(
        area.x + area.width.saturating_sub(w) / 2,
        area.y + area.height.saturating_sub(h) / 2,
        w.min(area.width),
        h.min(area.height),
    );
    f.render_widget(Clear, r);
    f.render_widget(
        Paragraph::new(lines).block(
            panel(th, " help · Esc closes ").padding(ratatui::widgets::Padding::horizontal(1)),
        ),
        r,
    );
}
