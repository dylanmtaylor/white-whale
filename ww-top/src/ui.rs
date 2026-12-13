//! ratatui rendering: the page dispatcher, layout helpers, the navigation sidebar, the status bar, footer and help
//! overlay (page 1: `overview.rs`, page 2: `tuner.rs`, pages 3–9: `pages.rs`).
//!
//! Layout rule: nothing is cut. Tables size their columns from the content and show whole columns only
//! (the requests table scrolls sideways with `h`/`l`); titles pick the longest variant that fits; rows of
//! label/value items wrap between items; the overview collapses and then drops whole blocks in a fixed order when
//! the terminal is too small (docs/dashboard.md, "Layout"). Every header and title drawn is recorded
//! (`drawn_labels`) so tests can check that each one appears uncut.
use crate::app::{App, Page};
use crate::client::Status;
use crate::metrics;
use crate::pages;
use crate::theme::Theme;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Clear, Paragraph, Sparkline};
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

/// A token rate: one decimal below 10k (`128.3`, `0`), else `fmt_num`.
pub fn fmt_rate(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if v.abs() >= 1e4 {
        fmt_num(v)
    } else {
        format!("{v:.1}")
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

/// A unix time in the machine's local time zone (the process's `TZ`, else `/etc/localtime`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalTime {
    pub hour: u32,
    pub min: u32,
    pub sec: u32,
    /// Seconds east of UTC (negative west of it).
    pub offset_s: i64,
    /// The zone abbreviation, e.g. `PST`; empty when the zone has none.
    pub abbr: String,
}

/// `unix_ms` in the local zone via `localtime_r`; UTC if the conversion fails. Dashboard times only:
/// `--json`, the `--log` CSV and snapshot file names keep unix ms.
pub fn local_time(unix_ms: u128) -> LocalTime {
    let t = (unix_ms / 1000) as libc::time_t;
    // SAFETY: `tzset` re-reads TZ (cheap when unchanged); `localtime_r` writes only into `tm`, and
    // `tm_zone` points into libc's static zone tables, which live for the whole process.
    unsafe {
        unsafe extern "C" {
            fn tzset();
        }
        tzset();
        let mut tm: libc::tm = std::mem::zeroed();
        if !libc::localtime_r(&t, &mut tm).is_null() {
            let abbr = if tm.tm_zone.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(tm.tm_zone)
                    .to_string_lossy()
                    .into_owned()
            };
            return LocalTime {
                hour: tm.tm_hour as u32,
                min: tm.tm_min as u32,
                sec: tm.tm_sec as u32,
                offset_s: tm.tm_gmtoff as i64,
                abbr,
            };
        }
    }
    let s = (unix_ms / 1000) as u64 % 86400;
    LocalTime {
        hour: (s / 3600) as u32,
        min: (s % 3600 / 60) as u32,
        sec: (s % 60) as u32,
        offset_s: 0,
        abbr: "UTC".into(),
    }
}

impl LocalTime {
    /// `UTC−08:00` (U+2212 minus), `UTC+05:30`, `UTC+00:00`.
    pub fn offset(&self) -> String {
        let a = self.offset_s.unsigned_abs();
        let sign = if self.offset_s < 0 { '\u{2212}' } else { '+' };
        format!("UTC{sign}{:02}:{:02}", a / 3600, a % 3600 / 60)
    }

    /// `HH:MM:SS PST`, or `HH:MM:SS` when the zone has no letter abbreviation (`-03` style).
    pub fn hms_zone(&self) -> String {
        let t = format!("{:02}:{:02}:{:02}", self.hour, self.min, self.sec);
        if self.abbr.is_empty() || self.abbr.starts_with(['+', '-']) {
            t
        } else {
            format!("{t} {}", self.abbr)
        }
    }
}

/// `HH:MM:SS` local time of a unix-ms time (the zone is shown once per panel, see [`local_offset_note`]).
pub fn fmt_hms(unix_ms: u128) -> String {
    let l = local_time(unix_ms);
    format!("{:02}:{:02}:{:02}", l.hour, l.min, l.sec)
}

/// `local, UTC−08:00`: the local zone at `unix_ms`, for panel titles.
pub fn local_offset_note(unix_ms: u128) -> String {
    format!("local, {}", local_time(unix_ms).offset())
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

/// A rounded panel with a dim-accent border and a bold accent title (recorded as a label), as on page 1.
pub fn panel(th: Theme, title: &str) -> Block<'static> {
    note_label(title);
    Block::bordered()
        .border_type(ratatui::widgets::BorderType::Rounded)
        .title(Span::styled(title.to_string(), th.title()))
        .border_style(th.border())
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
    flow_gap(items, width, 3)
}

/// `flow` with `gap` spaces between items.
pub fn flow_gap(items: Vec<Vec<Span<'static>>>, width: usize, gap: usize) -> Vec<Line<'static>> {
    let mut lines = Vec::new();
    let mut cur: Vec<Span<'static>> = Vec::new();
    let mut cur_w = 0;
    for it in items {
        let iw: usize = it.iter().map(|s| tw(&s.content)).sum();
        if cur_w > 0 && cur_w + gap + iw > width {
            lines.push(Line::from(std::mem::take(&mut cur)));
            cur_w = 0;
        }
        if cur_w > 0 {
            cur.push(Span::raw(" ".repeat(gap)));
            cur_w += gap;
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
    /// A gauge before the value: `Some(ratio)` (`Some(None)`: an empty gauge), drawn in the row's style.
    pub gauge: Option<Option<f64>>,
}

impl Kv {
    /// This row with a gauge of `r` (0..=1).
    pub fn with_gauge(mut self, r: Option<f64>) -> Kv {
        self.gauge = Some(r);
        self
    }
}

/// Cells inside the brackets of a section row's gauge.
pub const KV_GAUGE_W: usize = 5;

pub fn kv(key: &str, val: String, style: Style) -> Kv {
    Kv {
        key: key.into(),
        val,
        rate: None,
        style,
        gauge: None,
    }
}

/// A section of aligned key / value (/ rate) rows; a rate column gets a `value  /s` header row.
pub fn kv_section(title: &str, rows: Vec<Kv>, th: Theme) -> Section {
    let kw = rows.iter().map(|r| tw(&r.key)).max().unwrap_or(0);
    // The value area: gauge rows put `[gauge] ` before a right-aligned value; other rows right-align their
    // value in the whole area (a long `n/a (no metric)` may use the gauge's cells).
    let gauge_cells = KV_GAUGE_W + 3;
    let vw_g = rows
        .iter()
        .filter(|r| r.gauge.is_some())
        .map(|r| tw(&r.val))
        .chain([5])
        .max()
        .unwrap_or(5);
    let vw_o = rows
        .iter()
        .filter(|r| r.gauge.is_none())
        .map(|r| tw(&r.val))
        .chain([5])
        .max()
        .unwrap_or(5);
    let has_rate = rows.iter().any(|r| r.rate.is_some());
    let has_gauge = rows.iter().any(|r| r.gauge.is_some());
    let vw = if has_gauge {
        (gauge_cells + vw_g).max(vw_o)
    } else {
        vw_o
    };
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
        // `n/a` (no metric, not yet measured) is dimmed whatever the row's colour.
        let style = if r.val.starts_with("n/a") {
            th.dim()
        } else {
            r.style
        };
        let mut spans = vec![
            Span::styled(pad(&r.key, kw, false), th.dim()),
            Span::raw("  "),
        ];
        match r.gauge {
            Some(g) => {
                spans.extend(gauge_spans(g, KV_GAUGE_W, None, style, th));
                spans.push(Span::raw(" "));
                spans.push(Span::styled(pad(&r.val, vw - gauge_cells, true), style));
            }
            None => spans.push(Span::styled(pad(&r.val, vw, true), style)),
        }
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

/// A section as a rounded panel drawn in text (so whole columns of panels scroll together): `╭ title ─╮`,
/// `│line│` rows padded to `inner` cells (no inner margin: the pages stay dense), `╰──╯`. Returns the lines;
/// the title is on the first.
fn section_panel(s: Section, inner: usize, th: Theme) -> Vec<Line<'static>> {
    let w = inner + 2;
    let mut out = Vec::new();
    let mut top = vec![Span::styled("╭", th.border())];
    let mut used = 1;
    if !s.title.is_empty() {
        top.push(Span::styled(" ", th.border()));
        top.push(Span::styled(s.title.clone(), th.title()));
        top.push(Span::styled(" ", th.border()));
        used += tw(&s.title) + 2;
    }
    top.push(Span::styled(
        "─".repeat(w.saturating_sub(used + 1)),
        th.border(),
    ));
    top.push(Span::styled("╮", th.border()));
    out.push(Line::from(top));
    for l in s.lines {
        let lw = line_w(&l);
        let mut spans = vec![Span::styled("│", th.border())];
        spans.extend(l.spans);
        spans.push(Span::raw(" ".repeat(inner.saturating_sub(lw))));
        spans.push(Span::styled("│", th.border()));
        out.push(Line::from(spans));
    }
    out.push(Line::styled(
        format!("╰{}╯", "─".repeat(w.saturating_sub(2))),
        th.border(),
    ));
    out
}

/// Lay sections out as rounded panels in as many columns as fit (each the widest section's width), shortest
/// column first, scrolled by `app.page_scroll` (`j`/`k`).
pub fn draw_sections(f: &mut Frame, area: Rect, sections: Vec<Section>, app: &App) {
    const GAP: u16 = 1;
    let th = app.theme;
    let inner = sections
        .iter()
        .map(|s| s.width().max(tw(&s.title) + 2))
        .max()
        .unwrap_or(1)
        .max(1)
        .min(area.width.saturating_sub(2).max(1) as usize);
    let colw = (inner + 2) as u16;
    let ncols = ((area.width + GAP) / (colw + GAP)).max(1) as usize;
    let mut cols: Vec<Vec<Line<'static>>> = vec![Vec::new(); ncols];
    let mut titles: Vec<Vec<(usize, String)>> = vec![Vec::new(); ncols];
    for s in sections {
        let i = (0..ncols).min_by_key(|i| cols[*i].len()).unwrap();
        titles[i].push((cols[i].len(), s.title.clone()));
        cols[i].extend(section_panel(s, inner, th));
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

/// The text of a fixed-width gauge: `[#####.....]` with `w` cells inside the brackets, filled to `r` (0..=1,
/// `None` = empty), and an optional `|` marker at ratio `marker`. The same text with and without colour.
pub fn gauge_text(r: Option<f64>, w: usize, marker: Option<f64>) -> String {
    let cell = |x: f64| ((x.clamp(0.0, 1.0) * w as f64).round() as usize).min(w);
    let fill = r.map_or(0, cell);
    let m = marker.map(|x| cell(x).min(w.saturating_sub(1)));
    let mut s = String::from("[");
    for i in 0..w {
        s.push(if m == Some(i) {
            '|'
        } else if i < fill {
            '#'
        } else {
            '.'
        });
    }
    s.push(']');
    s
}

/// [`gauge_text`] as spans: filled cells solid in `style`'s colour, empty cells dim, the marker bold.
pub fn gauge_spans(
    r: Option<f64>,
    w: usize,
    marker: Option<f64>,
    style: Style,
    th: Theme,
) -> Vec<Span<'static>> {
    let text = gauge_text(r, w, marker);
    let kind = |c: char| match c {
        '#' => 1,
        '.' => 2,
        '|' => 3,
        _ => 0,
    };
    let mut out: Vec<Span<'static>> = Vec::new();
    let mut run = String::new();
    let mut cur = 0;
    let flush = |run: &mut String, k: i32, out: &mut Vec<Span<'static>>| {
        if run.is_empty() {
            return;
        }
        let st = match k {
            1 => th.solid(style),
            2 => th.dim(),
            3 => th.bold().patch(th.color(Color::White)),
            _ => th.dim(),
        };
        out.push(Span::styled(std::mem::take(run), st));
    };
    for c in text.chars() {
        let k = kind(c);
        if k != cur {
            flush(&mut run, cur, &mut out);
            cur = k;
        }
        run.push(c);
    }
    flush(&mut run, cur, &mut out);
    out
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

/// The restore kind of a request row as the requests table shows it (`grid`, `turn`, `own-exact`, `own-kv`,
/// `share`, `exact`, `-` for none), when the engine publishes one (`restore_kind`, `/metrics` v3; the other
/// names are the original proposal's).
pub fn restore_kind(r: &Value) -> Option<String> {
    ["restore_kind", "prefix_kind", "restore_label", "restore"]
        .iter()
        .find_map(|k| r.get(*k).and_then(Value::as_str))
        .map(|k| metrics::restore_short(k).to_string())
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

/// The sidebar tree's width with its one-cell gap: the whole tree (`20` cells: `  Prefix & restores` is 19) from
/// [`SIDEBAR_FULL_FROM`] columns, the numbers only (`4a`, 4 cells) from [`SIDEBAR_MIN`], none below. Constant per
/// terminal width, so nothing shifts while navigating.
pub const SIDEBAR_FULL: u16 = 20;
pub const SIDEBAR_NUMBERS: u16 = 4;
/// The full tree from this terminal width: page 1's panel layout needs `overview::FULL_WIDTH` content columns.
pub const SIDEBAR_FULL_FROM: u16 = crate::overview::FULL_WIDTH as u16 + SIDEBAR_FULL;
/// Below this width there is no sidebar; the footer carries a row of numbered tabs instead.
pub const SIDEBAR_MIN: u16 = 100;

pub fn sidebar_width(w: u16) -> u16 {
    if w >= SIDEBAR_FULL_FROM {
        SIDEBAR_FULL
    } else if w >= SIDEBAR_MIN {
        SIDEBAR_NUMBERS
    } else {
        0
    }
}

pub fn draw(f: &mut Frame, app: &App) {
    LABELS.with(|l| l.borrow_mut().clear());
    let area = f.area();
    let side_w = sidebar_width(area.width);
    let [main, footer] = Layout::vertical([
        Constraint::Min(1),
        Constraint::Length(footer_height(area.width)),
    ])
    .areas(area);
    let [side, content] =
        Layout::horizontal([Constraint::Length(side_w), Constraint::Fill(1)]).areas(main);
    let [top, body] = Layout::vertical([
        Constraint::Length(if app.page == Page::Overview { 0 } else { 1 }),
        Constraint::Min(1),
    ])
    .areas(content);
    match app.page {
        Page::Overview => crate::overview::draw(f, body, app),
        Page::Engine => crate::tuner::draw(f, body, app),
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
        draw_status_bar(f, top, app, side_w < SIDEBAR_FULL);
    }
    if side_w > 0 {
        draw_sidebar(f, side, app);
    }
    draw_footer(f, footer, app);
    if app.help {
        // The overlay covers the page: only its own labels must be whole.
        LABELS.with(|l| l.borrow_mut().clear());
        draw_help(f, area, app);
    }
}

/// The sidebar rows in tree order: `(text, item)`, `item` = `Some((page, sub))` for an openable row, `None` for the
/// heading row of a page with children (it opens its first child). `numbers`: the 3-cell form (` 4 `, ` 4a`).
pub fn sidebar_rows(numbers: bool) -> Vec<(String, Page, Option<usize>)> {
    let mut rows = Vec::new();
    for p in Page::ALL {
        let n = p.number();
        let kids = p.sub_labels();
        let text = if numbers {
            format!(" {n} ")
        } else {
            format!("{n} {}", p.label())
        };
        rows.push((text, p, kids.is_empty().then_some(0)));
        for (i, k) in kids.iter().enumerate() {
            let text = if numbers {
                format!(" {n}{}", (b'a' + i as u8) as char)
            } else {
                format!("  {k}")
            };
            rows.push((text, p, Some(i)));
        }
    }
    rows
}

/// The left navigation tree: every page and its children, always expanded; the open item in the active-tab style,
/// its parent page bold. The full form is headed by the engine name and a blank row (the status bar then leaves
/// the name out).
fn draw_sidebar(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let text_w = area.width.saturating_sub(1) as usize;
    let numbers = area.width < SIDEBAR_FULL;
    let mut lines: Vec<Line> = Vec::new();
    if !numbers {
        let name = engine_name(app);
        if tw(&name) <= text_w {
            note_label(&name);
            lines.push(Line::styled(name, th.bold().patch(th.accent())));
        } else {
            lines.push(Line::raw(""));
        }
        lines.push(Line::raw(""));
    }
    lines.extend(sidebar_rows(numbers).into_iter().map(|(text, p, item)| {
        note_label(&text);
        let open = item == Some(app.sub) && p == app.page;
        let style = if open {
            th.tab_active()
        } else if p == app.page {
            th.bold()
        } else if item.is_some() && !p.subpages().is_empty() {
            th.dim()
        } else {
            Style::new()
        };
        Line::from(Span::styled(pad(&text, text_w, false), style))
    }));
    f.render_widget(Paragraph::new(lines), area);
}

pub fn status_span(app: &App) -> Span<'static> {
    let th = app.theme;
    let st = app.status();
    let style = match st {
        Status::Ok => th.ok().add_modifier(Modifier::BOLD),
        Status::Unauthorized => th.warn().add_modifier(Modifier::BOLD),
        _ => th.err(),
    };
    Span::styled(st.label(), style)
}

pub fn engine_name(app: &App) -> String {
    app.metrics()
        .and_then(|m| metrics::text(m, "engine"))
        .unwrap_or("?")
        .to_string()
}

/// `label @ short revision` of the image, when published.
pub fn version(app: &App) -> Option<String> {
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

pub fn uptime(app: &App) -> String {
    match (app.uptime_s(), app.connected_since) {
        (Some(u), _) => format!("uptime {}", fmt_dur(u)),
        (None, Some(t)) => format!("watched {}", fmt_dur(t.elapsed().as_secs_f64())),
        _ => "uptime n/a".into(),
    }
}

/// One-line context bar above pages 2–9, the decode rate on the right. `named`: starts with the engine name (not
/// when the full sidebar shows it).
fn draw_status_bar(f: &mut Frame, area: Rect, app: &App, named: bool) {
    let th = app.theme;
    // The breadcrumb of the open item (`Steps ▸ Timing`) right after the engine name, or first when the full
    // sidebar names the engine; the items after it wrap away first.
    let crumb = app.breadcrumb();
    let mut items = if named {
        vec![
            vec![Span::styled(
                format!(" {}", engine_name(app)),
                th.bold().patch(th.accent()),
            )],
            vec![Span::styled(crumb, th.title())],
        ]
    } else {
        vec![vec![Span::styled(format!(" {crumb}"), th.title())]]
    };
    items.push(vec![status_span(app)]);
    items.push(vec![Span::raw(uptime(app))]);
    if app.paused {
        items.push(vec![Span::styled(
            "PAUSED",
            th.warn().add_modifier(Modifier::BOLD),
        )]);
    }
    let sections = matches!(
        app.page,
        Page::Engine | Page::Steps | Page::Gpus | Page::Memory | Page::Errors
    );
    let max = app.page_scroll_max.get();
    if sections && max > 0 {
        let at = app.page_scroll.min(max);
        let hint = if at == 0 {
            "more below: ↓"
        } else if at == max {
            "more above: ↑"
        } else {
            "more above and below: ↑/↓"
        };
        items.push(vec![Span::styled(hint, th.warn())]);
    }
    // The decode rate stays on the right; the other items wrap away first.
    let badge = decode_badge(app, "decode");
    let bw: usize = badge.iter().map(|s| tw(&s.content)).sum();
    let w = area.width as usize;
    let mut lines = flow(items, w.saturating_sub(bw + 3));
    lines.truncate(1);
    if let Some(l) = lines.first_mut() {
        let lw = line_w(l);
        if lw + bw < w {
            l.spans.push(Span::raw(" ".repeat(w - lw - bw)));
            l.spans.extend(badge);
        }
    }
    f.render_widget(Paragraph::new(lines), area);
}

// ---------------------------------------------------------------- shared by the overview and status bar

pub fn temp_style(t: Option<f64>, th: Theme) -> Style {
    match t {
        Some(t) if t >= 85.0 => th.err(),
        Some(t) if t >= 75.0 => th.warn(),
        Some(_) => th.ok(),
        None => th.dim(),
    }
}

/// The decode rate coloured by its trend: green within 10 % of the best steady rate seen (`decode_max`), yellow below 50 % of it.
pub fn decode_style(app: &App) -> Style {
    let th = app.theme;
    let max = app.decode_max;
    match app.derived.decode_tok_s {
        Some(v) if max > 0.0 && v >= 0.9 * max => th.ok().add_modifier(Modifier::BOLD),
        Some(v) if max > 0.0 && v < 0.5 * max => th.warn().add_modifier(Modifier::BOLD),
        Some(_) if max > 0.0 => th.bold(),
        _ => th.dim(),
    }
}

/// `<label> 128.3 tok/s`: the compact decode rate of the overview header and the status bar.
pub fn decode_badge(app: &App, label: &str) -> Vec<Span<'static>> {
    let v = app
        .derived
        .decode_tok_s
        .map(fmt_rate)
        .unwrap_or_else(|| "n/a".into());
    vec![
        Span::styled(format!("{label} "), app.theme.dim()),
        Span::styled(format!("{v} tok/s"), decode_style(app)),
    ]
}

// ---------------------------------------------------------------- footer and help

/// The narrow footer's tab row (no sidebar): `(spans, index of the active tab)`. The active tab carries the open
/// subsection (` 4 steps ▸ timing `); `compact` shows only the numbers of the other pages.
fn tab_spans(app: &App, compact: bool) -> (Vec<Span<'static>>, usize) {
    let th = app.theme;
    let mut v = Vec::new();
    let mut active = 0;
    for p in Page::ALL {
        let text = if p == app.page {
            match app.sub_label() {
                Some(sub) => format!(" {} {} ▸ {sub} ", p.number(), p.name()),
                None => format!(" {} {} ", p.number(), p.name()),
            }
        } else if compact {
            format!(" {} ", p.number())
        } else {
            format!(" {} {} ", p.number(), p.name())
        };
        note_label(&text);
        if p == app.page {
            active = v.len();
        }
        v.push(Span::styled(
            text,
            if p == app.page {
                th.tab_active()
            } else {
                th.dim()
            },
        ));
    }
    (v, active)
}

/// Footer rows: the key row, plus the tab row when the terminal is too narrow for the sidebar.
pub fn footer_height(w: u16) -> u16 {
    if sidebar_width(w) > 0 { 1 } else { 2 }
}

/// The footer key hints, the same on every page (the full list is in the `?` overlay).
pub fn footer_keys(app: &App) -> Vec<String> {
    let mut k: Vec<String> = [
        "←/→ pages & sections",
        "↑/↓ scroll",
        "1-9 jump",
        "/ filter",
        "s snapshot",
        "r reset",
        "p pause",
        "? help",
        "q quit",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    // The poll interval, named so it reads as what it is.
    k.push(format!("refresh {:.1} s (+/-)", app.interval_s));
    k
}

fn draw_footer(f: &mut Frame, area: Rect, app: &App) {
    let th = app.theme;
    let w = area.width as usize;
    let width = |v: &[Span]| v.iter().map(|s| tw(&s.content)).sum::<usize>();
    let mut lines = Vec::new();
    if sidebar_width(area.width) == 0 {
        // No sidebar: one row of numbered tabs, led by the engine name when it fits; the full names when they
        // fit, else numbers only (the open page keeps its name and subsection).
        let name = format!(" {} ·", engine_name(app));
        let full = tab_spans(app, false);
        let mut tabs = if tw(&name) + width(&full.0) <= w {
            full.0
        } else {
            LABELS.with(|l| {
                let mut l = l.borrow_mut();
                let n = l.len();
                l.truncate(n - Page::ALL.len());
            });
            tab_spans(app, true).0
        };
        if tw(&name) + width(&tabs) <= w {
            tabs.insert(0, Span::styled(name, th.bold().patch(th.accent())));
        }
        lines.push(Line::from(tabs));
    }
    let mut l2: Vec<Span<'static>> = Vec::new();
    if app.input {
        let filter = if app.page == Page::Flags {
            &app.flag_filter
        } else {
            &app.counter_filter
        };
        let s = format!(" filter: {filter}_   Enter keep · Esc clear ");
        l2.push(Span::styled(s, th.warn().add_modifier(Modifier::BOLD)));
    } else {
        // A fresh message (snapshot path, reset) takes the room of the last hints.
        let msg = app
            .message
            .as_ref()
            .filter(|(_, at)| at.elapsed().as_secs() < 10)
            .map(|(m, _)| format!("  {m}"));
        let room = w.saturating_sub(msg.as_deref().map_or(0, tw));
        let mut used = 0;
        for k in footer_keys(app) {
            let s = if used == 0 {
                format!(" {k}")
            } else {
                format!("  {k}")
            };
            if used + tw(&s) > room {
                break;
            }
            used += tw(&s);
            l2.push(Span::styled(s, th.key_bar()));
        }
        if let Some(m) = msg
            && used + tw(&m) <= w
        {
            l2.push(Span::styled(m, th.warn()));
        }
    }
    lines.push(Line::from(l2));
    f.render_widget(Paragraph::new(lines), area);
}

/// Every key, for the `?` overlay and docs/dashboard.md ("Keys"). Design rule: the arrows, Enter, Tab, Esc and plain
/// letters / digits reach everything; PgUp/PgDn/Home/End are optional extras (an iPad keyboard has none).
pub const HELP_KEYS: [(&str, &str); 19] = [
    (
        "← / →",
        "previous / next stop: pages and sections in sidebar order (wraps)",
    ),
    ("Tab / Shift-Tab", "same as → / ←"),
    ("1-9", "jump to a page, at its first section"),
    (
        "↑ / ↓, j / k",
        "scroll one row (hold to repeat); requests: move the selected row",
    ),
    (
        "Shift + ↑ / ↓, [ / ]",
        "scroll one screen (PgUp / PgDn also do)",
    ),
    ("g / G", "content top / bottom (Home / End also do)"),
    ("mouse wheel", "scroll the content"),
    (
        "Enter",
        "requests: open / close the selected request's details",
    ),
    ("/", "counters, flags: filter by substring; Enter keeps"),
    (
        "Esc",
        "clear the filter (counters, flags); close details or this help",
    ),
    ("s, S", "save a JSON snapshot"),
    (
        "o",
        "requests: sort by newest, context, tok/s, TTFT, phase, id",
    ),
    (
        "h / l, Shift or Ctrl + ← / →",
        "requests: scroll columns sideways",
    ),
    ("r", "reset rate baselines"),
    ("p, space", "pause / resume polling"),
    ("+ / -", "double / halve the refresh interval"),
    ("?", "this help (Esc or ? closes)"),
    ("q, Ctrl-C", "quit"),
    ("PgUp/PgDn/Home/End", "optional; never needed"),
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
    // The tree with each item's `--page` address: one row per item when the overlay fits, else one row per page.
    let rows = 2
        + Page::ALL.len()
        + 3
        + if app.page == Page::Engine {
            crate::tuner::GLOSSARY.len() + 1
        } else {
            HELP_KEYS.len()
        };
    let tall = rows + nav_rows_extra() <= area.height as usize;
    lines.push(Line::styled(
        "stops · ←/→ walk them in this order (wrapping), 1-9 jump to a page",
        th.header(),
    ));
    for p in Page::ALL {
        let open = |i: usize| p == app.page && app.sub == i;
        let style = |i: usize| {
            if open(i) {
                th.tab_active()
            } else {
                Style::new()
            }
        };
        if tall || p.sub_labels().is_empty() {
            let mut l = vec![
                Span::styled(pad(&p.number().to_string(), kw, false), th.accent()),
                Span::raw("  "),
                Span::styled(
                    p.label().to_string(),
                    if p.sub_labels().is_empty() {
                        style(0)
                    } else if p == app.page {
                        th.bold()
                    } else {
                        Style::new()
                    },
                ),
            ];
            if p.title() != p.label() {
                l.push(Span::styled(format!("  {}", p.title()), th.dim()));
            }
            lines.push(Line::from(l));
            for (i, s) in p.sub_labels().iter().enumerate() {
                lines.push(Line::from(vec![
                    Span::styled(
                        pad(
                            &format!("{}{}", p.number(), (b'a' + i as u8) as char),
                            kw,
                            false,
                        ),
                        th.accent(),
                    ),
                    Span::raw("    "),
                    Span::styled(s.to_string(), style(i)),
                ]));
            }
        } else {
            // Short terminals: the children on the page's row, `▸ 4a Speculation · 4b Timing`.
            let subs: Vec<String> = p
                .sub_labels()
                .iter()
                .enumerate()
                .map(|(i, s)| format!("{}{} {s}", p.number(), (b'a' + i as u8) as char))
                .collect();
            lines.push(Line::from(vec![
                Span::styled(pad(&p.number().to_string(), kw, false), th.accent()),
                Span::raw("  "),
                Span::raw(p.label()),
                Span::styled(format!("  ▸ {}", subs.join(" · ")), th.dim()),
            ]));
        }
    }
    lines.push(Line::raw(""));
    if app.page == Page::Engine {
        lines.push(Line::styled("terms on this page", th.header()));
        for (k, d) in crate::tuner::GLOSSARY {
            lines.push(Line::from(vec![
                Span::styled(pad(k, kw, false), th.accent()),
                Span::raw("  "),
                Span::raw(d),
            ]));
        }
        lines.push(Line::styled("every key: ? on any other page", th.dim()));
    } else {
        lines.push(Line::styled("keys", th.header()));
        for (k, d) in HELP_KEYS {
            lines.push(Line::from(vec![
                Span::styled(pad(k, kw, false), th.accent()),
                Span::raw("  "),
                Span::raw(d),
            ]));
        }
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

/// Tree rows the one-row-per-item help form adds over the one-row-per-page form (the children).
fn nav_rows_extra() -> usize {
    Page::ALL.iter().map(|p| p.subpages().len()).sum()
}
