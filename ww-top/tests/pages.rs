//! The paged dashboard rendered in-process from recorded `/metrics` samples: page switching, every page at
//! 120x40 and 200x60 with no header or title cut, filters, sorting, the help overlay and colour on/off.
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::style::Color;
use serde_json::Value;
use std::time::{Duration, Instant};
use ww_top::app::{Action, App, Mode, Page, SortKey};
use ww_top::client::{GpuState, Health, Sample, Status};
use ww_top::gpu::Gpu;
use ww_top::{overview, ui};

/// Production `/metrics` (2026-12-11, white-whale a4421c3): 17 requests, 336 counters, 60 runtime flags.
const LIVE_V2: &str = include_str!("fixtures/metrics-v2-live.json");
const PROPOSED: &str = include_str!("fixtures/metrics-proposed.json");
const ENGINE: &str = include_str!("fixtures/metrics-engine.json");
const OLD: &str = include_str!("fixtures/metrics-sample.json");

fn gpus() -> GpuState {
    let g = |i: &str, util: f64| Gpu {
        index: i.into(),
        uuid: format!("GPU-{i}"),
        name: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition".into(),
        util_pct: Some(util),
        mem_used_mib: Some(95_672.0),
        mem_total_mib: Some(97_887.0),
        power_w: Some(329.0),
        power_limit_w: Some(600.0),
        sm_mhz: Some(2812.0),
        temp_c: Some(43.0),
        mem_mhz: Some(13_365.0),
        pcie_gen: Some(5.0),
        pcie_width: Some(16.0),
    };
    GpuState::Ok(vec![g("1", 85.0), g("2", 93.0)])
}

fn sample(m: &Value, at: Instant, unix_ms: u128, gpu: bool) -> Sample {
    Sample {
        at,
        unix_ms,
        status: Status::Ok,
        metrics: Some(m.clone()),
        flags: None,
        model: Some("DeepSeek V4.1 Flash".into()),
        gpus: if gpu { gpus() } else { GpuState::Disabled },
        health: Some(Health {
            code: Some(200),
            ms: 0.4,
            error: None,
            via_metrics: false,
            starting: None,
        }),
    }
}

/// An app fed two samples one second apart; the first has lower counters so rates are non-zero.
fn app_with(fixture: &str, gpu: bool) -> App {
    app_delta(serde_json::from_str(fixture).unwrap(), 100.0, gpu)
}

/// `app_with` from a parsed sample, the counters `delta` apart (`delta` tok/s at one second).
fn app_delta(cur: Value, delta: f64, gpu: bool) -> App {
    let mut prev = cur.clone();
    for k in [
        "generated_tokens",
        "batch_steps",
        "draft_proposed",
        "draft_accepted",
        "prompt_tokens",
    ] {
        if let Some(v) = prev.get(k).and_then(Value::as_f64) {
            prev[k] = Value::from((v - delta).max(0.0));
        }
    }
    let mut app = App::new("http://127.0.0.1:8001".into(), "key: test".into(), 1.0, gpu);
    let t0 = Instant::now();
    app.push(sample(&prev, t0, 1_797_026_625_000, gpu));
    app.push(sample(
        &cur,
        t0 + Duration::from_secs(1),
        1_797_026_626_000,
        gpu,
    ));
    app
}

fn key(c: KeyCode) -> KeyEvent {
    KeyEvent::new(c, KeyModifiers::NONE)
}

fn ch(c: char) -> KeyEvent {
    key(KeyCode::Char(c))
}

/// Render and check every recorded header and title appears whole on one line of the frame.
fn render_checked(app: &App, w: u16, h: u16) -> String {
    let text = ui::render_text(app, w, h);
    let labels = ui::drawn_labels();
    assert!(!labels.is_empty(), "{:?} {w}x{h}: no labels", app.page);
    for l in &labels {
        assert!(
            text.lines().any(|line| line.contains(l.as_str())),
            "{:?} at {w}x{h}: label {l:?} is cut or missing\n{text}",
            app.page
        );
    }
    assert_eq!(text.lines().count(), h as usize);
    // The truncations of the single-page layout (2026-12-12 screenshot).
    for cut in ["(ma ", "conte ", "TTFTm", "accep ", "prefi ", "last i"] {
        assert!(
            !text.contains(cut),
            "{:?} {w}x{h}: {cut:?}\n{text}",
            app.page
        );
    }
    text
}

/// The terminal width that gives the page `content` columns beside the sidebar: the full tree (20 cells) from 100
/// content columns, no sidebar below.
fn term_w(content: u16) -> u16 {
    if content >= 100 {
        content + ui::SIDEBAR_FULL
    } else {
        content
    }
}

/// The page body of a `w` x `h` terminal: (columns beside the sidebar, rows above the footer).
fn body(w: u16, h: u16) -> (usize, usize) {
    (
        (w - ui::sidebar_width(w)) as usize,
        (h - ui::footer_height(w)) as usize,
    )
}

/// A frame without the sidebar columns.
fn content(t: &str, w: u16) -> String {
    let n = ui::sidebar_width(w) as usize;
    t.lines()
        .map(|l| l.chars().skip(n).collect::<String>() + "\n")
        .collect()
}

#[test]
fn page_switching_keys() {
    let mut app = app_with(LIVE_V2, true);
    assert_eq!(app.page, Page::Overview);
    for p in Page::ALL {
        let c = char::from_digit(p.number() as u32, 10).unwrap();
        assert_eq!(app.handle_key(ch(c)), Action::None);
        assert_eq!(
            (app.page, app.sub),
            (p, 0),
            "digits jump to a page's first item"
        );
    }
    // The same flat sequence in both modes; the mode only picks the start page.
    let walk = |app: &mut App| {
        app.handle_key(ch('1'));
        let mut seen = vec![(app.page, app.sub)];
        for _ in 0..11 {
            app.handle_key(key(KeyCode::Right));
            seen.push((app.page, app.sub));
        }
        seen
    };
    for m in [Mode::User, Mode::Tuner] {
        app.mode = m;
        assert_eq!(walk(&mut app), ww_top::app::nav_items(), "{m:?}");
        app.handle_key(key(KeyCode::Tab));
        assert_eq!(
            app.page,
            Page::Overview,
            "Tab (= →) wraps after the last stop"
        );
        app.handle_key(key(KeyCode::BackTab));
        assert_eq!(
            app.page,
            Page::Errors,
            "Shift-Tab (= ←) wraps before the first stop"
        );
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.page, Page::Flags, "← goes back");
    }
    assert_eq!(Mode::User.start(), Page::Overview);
    assert_eq!(Mode::Tuner.start(), Page::Engine);
    for p in Page::ALL {
        assert_eq!(p.prev().next(), p);
        assert_eq!(p.next().number(), p.number() % 9 + 1);
    }
    app.mode = Mode::User;
    for (i, p) in Page::ALL.iter().enumerate() {
        assert_eq!(Page::from_number(i + 1), Some(*p));
    }
    assert_eq!(Page::from_number(0), None);
    assert_eq!(Page::from_number(10), None);
    assert_eq!(app.handle_key(ch('q')), Action::Quit);
    assert_eq!(app.handle_key(ch('+')), Action::Interval(2.0));
    assert_eq!(app.handle_key(ch('S')), Action::Snapshot);
    assert_eq!(app.handle_key(ch('p')), Action::Pause);
    assert!(app.paused);
    app.handle_key(ch('1'));
    assert_eq!(
        app.handle_key(ch('s')),
        Action::Snapshot,
        "s is the snapshot"
    );
    app.handle_key(ch('3'));
    assert_eq!(app.handle_key(ch('s')), Action::Snapshot, "on every page");
    assert_eq!(
        app.handle_key(key(KeyCode::Esc)),
        Action::None,
        "Esc only clears filters"
    );
}

#[test]
fn every_page_renders_uncut_at_120x40_and_200x60() {
    for (name, fx) in [
        ("live-v2", LIVE_V2),
        ("proposed", PROPOSED),
        ("engine", ENGINE),
        ("old", OLD),
    ] {
        for gpu in [true, false] {
            let mut app = app_with(fx, gpu);
            for p in Page::ALL {
                app.page = p;
                for (w, h) in [(120, 40), (200, 60)] {
                    let text = render_checked(&app, w, h);
                    // The sidebar lists every page.
                    let tab = format!("{} {}", p.number(), p.label());
                    assert!(
                        text.contains(&tab),
                        "{name} {p:?} {w}x{h}: tab {tab:?}\n{text}"
                    );
                }
            }
        }
    }
}

/// Every panel of the user overview (full layout), by its labels.
/// Values sit in fixed-width, right-aligned fields, hence the inner padding.
const USER_BLOCKS: [(&str, &[&str]); 7] = [
    (
        "header",
        &[
            "White Whale",
            "rev a4421c3",
            "DeepSeek V4.1 Flash",
            "up  1h09m",
            "healthy",
            "━━ OK ━━━",
        ],
    ),
    (
        "generation",
        &[
            "Generation (decode) · tok/s",
            " 1 generating, each 100.0 tok/s",
            "→ 1-min avg        100.0 tok/s",
            "1 request max      100.0 tok/s",
            "of max seen    [####################] 100 %",
        ],
    ),
    (
        "first token",
        &[
            "Prompt processing & first token",
            "first token [#..........|..................] 0-2 s",
            "   98 ms last request     761 ms median of last 17",
            "prompt processing  100.0 tok/s now",
            "last big prompt   8964 tok/s (  17.2k new in   1.91 s)",
        ],
    ),
    (
        "trends",
        &[
            "Generation · last 5 min ·  100.0 tok/s",
            "First token · last 5 min ·    98 ms",
            "min  100.0 · avg  100.0 · max  100.0 tok/s",
        ],
    ),
    (
        "requests",
        &[
            "Active requests ·  1 generating ·  0 reading prompt ·  0 waiting",
            "request",
            "phase",
            "prompt",
            "generated",
            "speed",
            "first token",
            "running for",
            "generating",
            "37.9k tok",
            "159.6 tok/s",
            "more on page 3 (requests)",
        ],
    ),
    (
        "efficiency",
        &[
            "Efficiency",
            "drafts accepted [######......]  51 %",
            "prompt cache [##########..]  87 %",
            "request slots [##..........]  1 of  6",
            "tokens saved  12.42M since start",
            "accepted now 100 %",
            "peak slots  6",
            "  1 of  32 conversations held",
        ],
    ),
    (
        "hardware",
        &[
            "Hardware",
            "GPU 1",
            "busy [#########.]  85 %",
            "memory [##########]  98 % 93.4/95.6 GiB",
            "power [#####.....]  55 %",
            " 43 C",
            "prompt (prefix) cache      RAM [############] 100 %   6.0/6.0 GiB",
            "disk [############]  98 % 62.9/64.0 GiB",
            "paused-conversation swap   RAM [............]   0 %  0 B/48.0 GiB",
        ],
    ),
];

/// Moved off page 1 (2026-12-12): the key source, tokens per step and the session totals.
const NOT_ON_OVERVIEW: [&str; 6] = [
    "key:",
    "tokens per step",
    "speculative decoding: ~",
    "Totals since",
    "requests served",
    "last error",
];

#[test]
fn user_overview_blocks_at_120_and_170_content_columns() {
    let app = app_with(LIVE_V2, true);
    for (w, h) in [(term_w(120), 40), (term_w(170), 45)] {
        let t = render_checked(&app, w, h);
        for (block, labels) in USER_BLOCKS {
            for l in labels {
                assert!(t.contains(l), "{w}x{h} {block}: {l:?}\n{t}");
            }
        }
        assert!(!t.contains("hidden at this size"), "{t}");
        for gone in NOT_ON_OVERVIEW {
            assert!(!t.contains(gone), "{w}x{h}: {gone:?} is off page 1\n{t}");
        }
        // Plain language: none of the engine page's internal terms.
        for jargon in ["rows", "clips", "hop", "C1", "spec k", "batch_steps"] {
            assert!(!t.contains(jargon), "{w}x{h}: {jargon:?} on page 1\n{t}");
        }
        // The request table takes the spare rows (5 to 8, by terminal size only).
        let (bw, bh) = body(w, h);
        let v = overview::pick_variant(&app, bw, bh).unwrap();
        assert_eq!(v.trends, Some(4), "{w}x{h}");
        assert!((5..=overview::REQ_ROWS_MAX).contains(&v.req), "{v:?}");
        assert_eq!(
            t.lines().filter(|l| l.contains(" req_")).count(),
            v.req,
            "{t}"
        );
    }
}

/// The panels the "hidden at this size" note names, in order.
fn hidden(t: &str) -> Vec<String> {
    t.lines()
        .find_map(|l| l.split("hidden at this size: ").nth(1))
        .map(|s| s.trim().split(", ").map(str::to_string).collect())
        .unwrap_or_default()
}

/// Rows of the overview's request table (by their phase).
fn request_rows(t: &str) -> usize {
    t.lines()
        .filter(|l| {
            l.contains(" tok/s")
                && !l.contains('×')
                && (l.contains(" done ") || l.contains(" generating "))
        })
        .count()
}

#[test]
fn user_overview_collapses_below_100_columns() {
    let app = app_with(LIVE_V2, true);
    let t = render_checked(&app, 90, 30);
    // Blocks 1, 2 and 4 (three rows) in full; 3, 5 and 6 as one summary line each.
    for s in [
        "Speed right now",
        "generation (decode)",
        "Active requests ·  1 generating ·  0 reading prompt ·  0 waiting",
        " 14 more on page 3",
        "trends",
        "generation avg last 5 min  100.0 tok/s (max  100.0)",
        "first token avg last 5 min",
        "efficiency   prompt cache  87 %   drafts accepted  51 %   request slots busy  1 of  6",
        "hardware   GPU 1  85 % 93.4/95.6 GiB   GPU 2  93 % 93.4/95.6 GiB",
        "prefix cache   6.0/6.0 GiB RAM",
        "━━ OK",
    ] {
        assert!(t.contains(s), "{s:?}\n{t}");
    }
    assert_eq!(request_rows(&t), 3, "{t}");
    for full in ["Efficiency", "Hardware", "· last 5 min ─"] {
        assert!(!t.contains(full), "{full:?} is collapsed\n{t}");
    }
    assert!(hidden(&t).is_empty(), "{t}");
}

#[test]
fn user_overview_drop_order_when_short() {
    assert_eq!(
        overview::DROP_ORDER,
        [
            overview::Block::Hardware,
            overview::Block::Efficiency,
            overview::Block::Trends,
            overview::Block::Requests,
        ]
    );
    let app = app_with(LIVE_V2, true);
    // 80x22: the summary lines go first; header, speed and three requests stay.
    let t = render_checked(&app, 80, 22);
    assert_eq!(hidden(&t), ["hardware", "efficiency", "trends"], "{t}");
    assert_eq!(request_rows(&t), 3, "{t}");
    assert!(t.contains("Speed right now"), "{t}");
    // 80x24: the trends line comes back.
    let t = render_checked(&app, 80, 24);
    assert_eq!(hidden(&t), ["hardware", "efficiency"], "{t}");
    // 90x26: only the hardware line is hidden.
    let t = render_checked(&app, 90, 26);
    assert_eq!(hidden(&t), ["hardware"], "{t}");
    // 100x18: the requests go last.
    let t = render_checked(&app, 100, 18);
    assert_eq!(
        hidden(&t),
        ["hardware", "efficiency", "trends", "requests"],
        "{t}"
    );
    assert!(
        t.contains("generation (decode)") && t.contains("tok/s"),
        "{t}"
    );
}

#[test]
fn generation_speed_renders_at_every_width() {
    let app = app_with(LIVE_V2, true);
    for (w, h) in [(80, 24), (100, 30), (120, 40), (170, 45), (200, 60)] {
        let t = render_checked(&app, w, h);
        assert!(t.contains("decode") && t.contains("tok/s"), "{w}x{h}\n{t}");
        let (bw, bh) = body(w, h);
        if overview::pick_variant(&app, bw, bh).is_some() {
            // Panel layout: the hero number in block digits under the generation panel title.
            let big = overview::big_rate(Some(100.0));
            assert!(
                t.contains("Generation (decode) · tok/s") && t.contains(&big[0]),
                "{w}x{h}\n{t}"
            );
        } else {
            assert!(
                t.contains("generation (decode)          100.0 tok/s"),
                "{w}x{h}\n{t}"
            );
        }
    }
    // Page 1's header does not repeat the rate (the generation panel is right below it).
    let t = render_checked(&app, 170, 45);
    assert!(!t.lines().next().unwrap().contains("tok/s"), "{t}");
    // Pages 2-9: the status bar keeps the decode rate on the right.
    let mut app = app;
    for p in Page::ALL.into_iter().skip(1) {
        app.page = p;
        let t = render_checked(&app, 100, 30);
        assert!(
            t.lines().next().unwrap().ends_with("decode 100.0 tok/s"),
            "{p:?}\n{t}"
        );
    }
}

#[test]
fn generation_per_request_and_colours() {
    // Three generating requests: the total is split per request.
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    v["decoding"] = Value::from(3);
    let app = app_with(&v.to_string(), true);
    let t = render_checked(&app, 120, 40);
    assert!(t.contains(" 3 generating, each  33.3 tok/s"), "{t}");
    // Trend: at the session max green, below half of it yellow; monochrome keeps the text.
    let mut app = app_with(LIVE_V2, true);
    assert_eq!(ui::decode_style(&app).fg, Some(Color::Green));
    app.decode_max = 1000.0;
    assert_eq!(ui::decode_style(&app).fg, Some(Color::Yellow));
    for (w, h) in [(100, 30), (80, 24), (120, 40)] {
        let on = ui::render_text(&app, w, h);
        app.theme.color = false;
        let off = ui::render_text(&app, w, h);
        app.theme.color = true;
        assert_eq!(on, off, "{w}x{h}");
        // The best steady rate seen: the text layout prints it, the panel layout gauges 100 of 1000 against it.
        assert!(
            (on.contains("max seen") && on.contains(" 1000 tok/s")) || on.contains("of max seen    [##"),
            "{on}"
        );
    }
    // First-token thresholds.
    let th = app.theme;
    assert_eq!(overview::ttft_style(Some(499.0), th).fg, Some(Color::Green));
    assert_eq!(
        overview::ttft_style(Some(1499.0), th).fg,
        Some(Color::Yellow)
    );
    assert_eq!(overview::ttft_style(Some(1500.0), th).fg, Some(Color::Red));
    assert_eq!(overview::plain_phase("prefill"), "reading prompt");
    assert_eq!(overview::plain_phase("decode"), "generating");
}

#[test]
fn engine_page_labels_at_120_and_170_columns() {
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Engine;
    // Tall enough for every section (at 40 rows the bookkeeping sections at the end scroll into view with ↑/↓).
    for (w, h) in [(120, 80), (170, 60)] {
        let t = render_checked(&app, w, h);
        for l in [
            "Engine   CONNECTED",
            "revision   a4421c335b8c",
            "uptime",
            "decode step",
            "] 17.76 ms",
            "p95",
            "max",
            "forward / step",
            "draft / step",
            "finish / step",
            "rows / step",
            "tokens / step",
            "speculation",
            "proposed / round",
            "accepted / round",
            "learned / lookup",
            "n/a (no metric)",
            "gate truncations",
            "expert cache (per step)",
            "hits",
            "misses",
            "fills",
            "evictions",
            "cold from cache",
            "cold from host",
            "prefix restores / min",
            "grid",
            "turn",
            "own output",
            "share",
            "turn clips",
            "prefill",
            "last prompt tok/s",
            "prompt chunk",
            "ctx tok/s (est.)",
            "hop / peer waits",
            "tp / wait",
            "GPUs",
            "both busy",
            "runtime flags",
            // No runtime_flags.boot in this sample: the first-seen fallback, labelled.
            "changed since first seen",
            "errors",
            "Xid",
            "api key",
            "session totals",
            "requests served                  243",
            "tokens generated              622.4k",
            "first token avg",
        ] {
            assert!(t.contains(l), "{w}x{h}: {l:?}\n{t}");
        }
    }
    // The ? overlay explains the page's terms.
    app.help = true;
    let t = render_checked(&app, 120, 40);
    assert!(
        t.contains("terms on this page") && t.contains("both busy") && t.contains("hop wait"),
        "{t}"
    );
}

#[test]
fn requests_sort_cycle_and_details() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('3'));
    assert_eq!(app.req_sort, SortKey::Newest);
    // Live rows stay on top in every sort; the sort orders each group (the fixture has one live row).
    let done_rows = |a: &App| -> Vec<Value> {
        let rows = a.request_rows();
        let live = rows.iter().take_while(|r| r["phase"] != "done").count();
        assert!(
            rows[live..].iter().all(|r| r["phase"] == "done"),
            "live first"
        );
        rows[live..].to_vec()
    };
    assert_eq!(
        app.request_rows()[0]["phase"],
        "decode",
        "the generating row pins to the top"
    );
    let ctx = |a: &App| -> Vec<f64> {
        done_rows(a)
            .iter()
            .map(|r| r["context_tokens"].as_f64().unwrap())
            .collect()
    };
    let started: Vec<f64> = done_rows(&app)
        .iter()
        .map(|r| r["started_at"].as_f64().unwrap())
        .collect();
    assert!(started.windows(2).all(|w| w[0] >= w[1]), "newest first");
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::Context);
    let c = ctx(&app);
    assert!(c.windows(2).all(|w| w[0] >= w[1]), "context desc: {c:?}");
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::TokS);
    let ts: Vec<f64> = done_rows(&app)
        .iter()
        .map(|r| r["tok_s_recent"].as_f64().unwrap())
        .collect();
    assert!(ts.windows(2).all(|w| w[0] >= w[1]));
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::Ttft);
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::Phase);
    assert_eq!(app.request_rows()[0]["phase"], "decode");
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::Id);
    app.handle_key(ch('o'));
    assert_eq!(app.req_sort, SortKey::Newest);

    let t = render_checked(&app, 200, 60);
    for h in ui::REQ_COLS.iter().map(|(h, _)| *h) {
        assert!(t.contains(h), "header {h:?}\n{t}");
    }
    assert!(t.contains("sort newest first (o)"), "{t}");
    // Details of the selected row: every field, the derived acceptance.
    for f in [
        "prepare_ms",
        "draft accepted/proposed",
        "restored_prefix_tokens",
        "think_style",
    ] {
        assert!(t.contains(f), "{f}\n{t}");
    }
    app.handle_key(ch('j'));
    assert_eq!(app.req_sel, 1);
    app.handle_key(ch('G'));
    assert_eq!(app.req_sel, 16);
    app.handle_key(ch('j'));
    assert_eq!(app.req_sel, 16, "clamped at the last row");
    app.handle_key(ch('g'));
    assert_eq!(app.req_sel, 0);
}

#[test]
fn requests_scroll_sideways_instead_of_cutting() {
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Requests;
    let t = render_checked(&app, 90, 30);
    assert!(t.contains("h/l columns (0 left"), "{t}");
    assert!(
        !t.contains("think style"),
        "the last column is off to the right\n{t}"
    );
    for _ in 0..20 {
        app.handle_key(ch('l'));
    }
    let t = render_checked(&app, 90, 30);
    assert!(
        t.contains("think style") && t.contains("req_6b1c7082000718"),
        "id stays pinned\n{t}"
    );
    assert!(app.req_hscroll > 0 && app.req_hscroll <= app.req_hscroll_max.get());
    app.handle_key(ch('h'));
    assert!(app.req_hscroll < app.req_hscroll_max.get());
}

#[test]
fn counters_filter_and_scroll() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('7'));
    let all = app.counter_rows_filtered().len();
    assert_eq!(all, app.counter_rows().len());
    assert!(all > 300);
    app.handle_key(ch('/'));
    assert!(app.input);
    for c in "SWAP.".chars() {
        app.handle_key(ch(c));
    }
    app.handle_key(key(KeyCode::Enter));
    assert!(!app.input);
    let rows = app.counter_rows_filtered();
    assert!(!rows.is_empty() && rows.len() < all);
    assert!(
        rows.iter().all(|r| r.path.to_lowercase().contains("swap.")),
        "case-insensitive substring"
    );
    let t = render_checked(&app, 120, 40);
    assert!(
        t.contains("filter \"SWAP.\"")
            && t.contains("swap.ram_limit_bytes")
            && !t.contains("max_seqs"),
        "{t}"
    );
    // Esc clears the filter first, then quits.
    assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
    assert!(app.counter_filter.is_empty());
    render_checked(&app, 120, 40);
    app.handle_key(ch('G'));
    let bottom = app.counter_scroll;
    assert_eq!(bottom, all - app.viewport.get());
    let t = render_checked(&app, 120, 40);
    assert!(t.contains(&format!("of {all}")), "{t}");
    app.handle_key(ch('g'));
    assert_eq!(app.counter_scroll, 0);
    // Typing in the filter does not trigger other keys.
    app.handle_key(ch('/'));
    app.handle_key(ch('q'));
    assert!(app.input && app.counter_filter == "q");
    app.handle_key(key(KeyCode::Backspace));
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.input && app.counter_filter.is_empty());
}

#[test]
fn flags_filter_and_changed_values() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('8'));
    assert_eq!(app.flag_rows().len(), 60);
    app.handle_key(ch('/'));
    for c in "attn".chars() {
        app.handle_key(ch(c));
    }
    app.handle_key(key(KeyCode::Enter));
    let rows = app.flag_rows();
    assert!(
        rows.len() >= 3
            && rows
                .iter()
                .all(|r| r.name.contains("ATTN") || r.live.contains("attn"))
    );
    let t = render_checked(&app, 120, 40);
    assert!(
        t.contains("WW_FAST_ATTN_V3") && !t.contains("WW_SPLIT_ARGMAX"),
        "{t}"
    );
    assert!(t.contains("first seen") && t.contains("0 changed"), "{t}");
    // A live change (POST /admin/flags) shows against the first-seen value.
    let mut m: Value = serde_json::from_str(LIVE_V2).unwrap();
    m["runtime_flags"]["flags"]["WW_FAST_ATTN_V3"] = "0".into();
    m["runtime_flags"]["generation"] = 38.into();
    app.push(sample(
        &m,
        Instant::now() + Duration::from_secs(2),
        1_797_026_627_000,
        true,
    ));
    let changed: Vec<_> = app
        .flag_rows()
        .into_iter()
        .filter(|r| r.changed())
        .collect();
    assert_eq!(changed.len(), 1);
    assert_eq!(changed[0].name, "WW_FAST_ATTN_V3");
    let t = render_checked(&app, 120, 40);
    assert!(t.contains("1 changed") && t.contains("changed"), "{t}");
    assert!(
        app.events.iter().any(|e| e.text.contains("generation 34 -> 38") && e.text.contains("WW_FAST_ATTN_V3=0")),
        "{:?}",
        app.events
    );
}

#[test]
fn help_overlay_lists_pages_and_keys() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('?'));
    assert!(app.help);
    let t = render_checked(&app, 120, 40);
    assert!(t.contains("help · Esc closes"), "{t}");
    for p in Page::ALL {
        assert!(t.contains(p.title()), "{}\n{t}", p.title());
    }
    for (k, _) in ui::HELP_KEYS {
        assert!(t.contains(k), "{k}\n{t}");
    }
    // Keys other than close and quit are ignored while help is open.
    app.handle_key(ch('4'));
    assert_eq!(app.page, Page::Overview);
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.help);
    app.handle_key(ch('?'));
    app.handle_key(ch('?'));
    assert!(!app.help);
}

#[test]
fn colour_on_and_off_render_the_same_text() {
    for p in Page::ALL {
        let mut app = app_with(LIVE_V2, true);
        app.page = p;
        for help in [false, true] {
            app.help = help;
            app.theme.color = true;
            let on = ui::render_text(&app, 160, 48);
            app.theme.color = false;
            let off = ui::render_text(&app, 160, 48);
            assert_eq!(on, off, "{p:?} help={help}");
        }
        // Colour mode really colours, monochrome only uses bold / reverse.
        let colours = |color: bool| {
            let mut a = app_with(LIVE_V2, true);
            a.page = p;
            a.theme.color = color;
            let mut term =
                ratatui::Terminal::new(ratatui::backend::TestBackend::new(160, 48)).unwrap();
            term.draw(|f| ui::draw(f, &a)).unwrap();
            let buf = term.backend().buffer().clone();
            buf.content()
                .iter()
                .filter(|c| {
                    c.fg != ratatui::style::Color::Reset || c.bg != ratatui::style::Color::Reset
                })
                .count()
        };
        assert!(colours(true) > 0, "{p:?}");
        assert_eq!(colours(false), 0, "{p:?}");
    }
}

#[test]
fn steps_page_histogram_labels_one_per_bucket() {
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Steps;
    app.sub = 1; // 4b timing
    let t = render_checked(&app, 170, 45);
    for b in [
        "< 5 ms",
        "5–10 ms",
        "10–20 ms",
        "20–50 ms",
        "50–100 ms",
        "100–200 ms",
        "200–500 ms",
        ">= 500 ms",
    ] {
        assert_eq!(t.matches(b).count(), 1, "{b}\n{t}");
    }
    assert!(
        t.contains("p50") && t.contains("p95") && t.contains("decode tok/s ·"),
        "{t}"
    );
    // 4a speculation: tokens and the speculation counters.
    app.sub = 0;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.contains("tokens per step") && t.contains("learned vs lookup"),
        "{t}"
    );
}

#[test]
fn errors_page_events_and_health() {
    let mut app = app_with(LIVE_V2, true);
    let mut m: Value = serde_json::from_str(LIVE_V2).unwrap();
    m["request_errors"]["total"] = 3.into();
    m["uptime_s"] = 5.0.into();
    let mut s = sample(
        &m,
        Instant::now() + Duration::from_secs(2),
        1_797_026_627_000,
        true,
    );
    s.health = Some(Health {
        code: None,
        ms: 3000.0,
        error: Some("connection refused".into()),
        via_metrics: false,
        starting: None,
    });
    app.push(s);
    app.page = Page::Errors;
    let t = render_checked(&app, 170, 45);
    assert!(t.contains("request_errors.total +3"), "{t}");
    assert!(t.contains("engine restarted"), "{t}");
    assert!(t.contains("unreachable (connection refused)"), "{t}");
    assert!(
        app.last_error()
            .unwrap()
            .text
            .starts_with("request_errors.total +3")
    );
    // The error count and the newest error (they left page 1 on 2026-12-12).
    assert!(t.contains("request errors"), "{t}");
    assert!(t.contains("last error"), "{t}");
    assert!(
        t.lines()
            .any(|l| l.contains("last error") && l.contains(" request_errors.total +3")),
        "{t}"
    );
    // Page 2 holds the session totals, error count included.
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    for s in [
        "session totals",
        "requests served",
        "tokens generated",
        "tok/s per request",
        "first token avg",
        "first token p95",
    ] {
        assert!(t.contains(s), "{s:?}\n{t}");
    }
    assert!(
        t.lines().any(|l| l.contains("errors") && l.contains(" 3")),
        "{t}"
    );
}

/// `(row, column)` of the first occurrence of `label` in a rendered frame, in characters.
fn label_at(t: &str, label: &str) -> Option<(usize, usize)> {
    t.lines()
        .enumerate()
        .find_map(|(y, l)| l.find(label).map(|b| (y, l[..b].chars().count())))
}

/// A sample with small numbers and no requests, and one with large numbers and five shown requests.
fn small_and_large() -> (App, App) {
    let mut small: Value = serde_json::from_str(LIVE_V2).unwrap();
    small["requests"] = Value::Array(Vec::new());
    for k in [
        "active",
        "waiting",
        "decoding",
        "peak_active",
        "logical_active",
    ] {
        small[k] = 0.into();
    }
    small["prefix_reused_tokens"] = 0.into();
    let mut large: Value = serde_json::from_str(LIVE_V2).unwrap();
    for (k, v) in [
        ("active", 5),
        ("waiting", 12),
        ("decoding", 5),
        ("peak_active", 6),
        ("logical_active", 31),
    ] {
        large[k] = v.into();
    }
    large["prefix_reused_tokens"] = 987_654_321.0.into();
    if let Some(rows) = large["requests"].as_array_mut() {
        for (i, r) in rows.iter_mut().enumerate() {
            r["phase"] = if i < 5 { "decode" } else { "done" }.into();
            r["prompt_tokens"] = 456_789.into();
            r["generated_tokens"] = 98_765.into();
            r["ttft_ms"] = 45_678.9.into();
            r["tok_s_recent"] = 1234.5.into();
        }
    }
    let mut large = app_delta(large, 12_345.6, true);
    // Five-digit maxima and a two-digit request count: the per-concurrency line keeps its width.
    large.decode_max_by_n = vec![1.0; 12];
    large.decode_max_by_n[0] = 12_345.6;
    large.decode_max_by_n[11] = 99_999.0;
    (app_delta(small, 1.0, true), large)
}

/// Labels of page 1 that must not move when the numbers change.
const FIXED_LABELS: [&str; 47] = [
    "DeepSeek V4.1 Flash",
    "━━",
    "Generation (decode) · tok/s",
    "generating, each",
    "1-min avg",
    "1 request max",
    "requests max",
    "of max seen",
    "Prompt processing & first token",
    "first token [",
    "0-2 s",
    "last request",
    "median of last",
    "prompt processing",
    "tok/s now",
    "last big prompt",
    "new in",
    "Generation · last 5 min",
    "First token · last 5 min",
    " min ",
    "· avg",
    "· max",
    "Active requests ·",
    "generating ·",
    "reading prompt ·",
    "waiting ─",
    "phase",
    "generated",
    "running for",
    "more on page 3 (requests)",
    "Efficiency",
    "drafts accepted",
    "prompt cache",
    "request slots",
    "tokens saved",
    "since start",
    "accepted now",
    "peak slots",
    "conversations held",
    "Hardware",
    "GPU 1",
    "GPU 2",
    "busy",
    "memory",
    "power",
    "prompt (prefix) cache",
    "paused-conversation swap",
];

/// Labels the panel layout leaves out at 100 content columns and 39 body rows: the short first-token field
/// variants, and the efficiency panel's second row (its first row wraps there, so the panel shows one row).
const NARROW_ONLY_MISSING: [&str; 8] = [
    "last request",
    "median of last",
    "new in",
    "tokens saved",
    "since start",
    "accepted now",
    "peak slots",
    "conversations held",
];

#[test]
fn user_overview_labels_never_move() {
    // A 120x40 terminal (100 columns beside the full sidebar, the panel layout's narrowest width) and 140x40
    // (120 content columns).
    labels_never_move_at(120, 40);
    labels_never_move_at(term_w(120), 40);
}

fn labels_never_move_at(w: u16, h: u16) {
    let (small, large) = small_and_large();
    let a = render_checked(&small, w, h);
    let la = ui::drawn_labels();
    let b = render_checked(&large, w, h);
    let lb = ui::drawn_labels();
    // The snapshots really differ: no requests vs five, small vs large rates.
    assert!(a.contains("no requests yet") && !a.contains(" req_"), "{a}");
    let (bw, bh) = body(w, h);
    let rows = overview::pick_variant(&large, bw, bh).unwrap().req;
    // (At 100 columns the id column of the large snapshot is one of the hidden whole columns.)
    assert_eq!(
        b.lines()
            .filter(|l| {
                l.contains(" req_") || l.contains("│ generating ") || l.contains("│ done ")
            })
            .count(),
        rows,
        "{b}"
    );
    assert!(b.contains("12346 tok/s") && b.contains("12 waiting"), "{b}");
    let mut missing = Vec::new();
    for l in FIXED_LABELS {
        let (pa, pb) = (label_at(&a, l), label_at(&b, l));
        if pa.is_none() {
            missing.push(l);
        }
        assert_eq!(pa, pb, "{l:?} moved\n{a}\n{b}");
    }
    let allowed: &[&str] = if bw < 120 { &NARROW_ONLY_MISSING } else { &[] };
    assert_eq!(missing, allowed, "labels missing at {w}x{h}\n{a}");
    // The per-concurrency line ends at the same column with `n/a` and with five-digit maxima at 12 requests.
    let cn_line = |t: &str| -> String {
        t.lines()
            .find(|l| l.contains("requests max"))
            .unwrap()
            .to_string()
    };
    let (ca, cb) = (cn_line(&a), cn_line(&b));
    assert!(ca.contains("2+ requests max    n/a tok/s,   n/a each"), "{ca}");
    assert!(cb.contains("12 requests max  99999 tok/s,  8333 each"), "{cb}");
    assert_eq!(ca.find(" each"), cb.find(" each"), "{ca}\n{cb}");
    let c1_line = |t: &str| -> String {
        t.lines()
            .find(|l| l.contains("1 request max"))
            .unwrap()
            .to_string()
    };
    assert!(c1_line(&a).contains("1 request max        n/a tok/s"), "{a}");
    assert!(c1_line(&b).contains("1 request max      12346 tok/s"), "{b}");
    // A third snapshot reading a prompt at 13,034 tok/s: prompt processing becomes the big number; the idle
    // text lines of that panel give way, everything else stays put.
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    if let Some(rows) = v["requests"].as_array_mut() {
        rows[0]["phase"] = "prefill".into();
    }
    let pre = app_delta(v, 13_034.0, true);
    let c = render_checked(&pre, w, h);
    let big = overview::big_rate(Some(13_034.0));
    // (At 100 columns the panel uses its short labels.)
    // (The session max is the best per-request rate of the fixture, 8,964 tok/s, not the smoothed 13,034.)
    let (reading, max) = if bw >= 120 {
        (" 1 reading · prompt tok/s", "session max   8964 tok/s")
    } else {
        (" 1 reading", "max    8964")
    };
    assert!(
        c.contains(&big[0]) && c.contains(reading) && c.contains(max),
        "{c}"
    );
    let idle_only = [
        "prompt processing",
        "tok/s now",
        "last big prompt",
        "new in",
    ];
    for l in FIXED_LABELS.iter().filter(|l| !idle_only.contains(l)) {
        assert_eq!(label_at(&a, l), label_at(&c, l), "{l:?} moved\n{a}\n{c}");
    }
    assert_eq!(a.lines().count(), c.lines().count());
    // Two animation ticks: the whale moves (tail, spout, bob) but no label does.
    for tick in [3u64, 6, 9] {
        let (mut s2, _) = small_and_large();
        s2.anim_tick = tick;
        let d = render_checked(&s2, w, h);
        assert_ne!(
            a.lines().next(),
            d.lines().next(),
            "tick {tick}: the whale did not move"
        );
        let head = [
            "rev a4421c3",
            "DeepSeek V4.1 Flash",
            "up ",
            "healthy",
            "http://",
            "White Whale",
        ];
        for l in FIXED_LABELS.iter().chain(head.iter()) {
            assert_eq!(
                label_at(&a, l),
                label_at(&d, l),
                "{l:?} moved at tick {tick}\n{a}\n{d}"
            );
        }
    }
    // Every heading and column header drawn in both frames sits in the same place.
    for l in la.iter().filter(|l| lb.contains(l)) {
        assert_eq!(label_at(&a, l), label_at(&b, l), "{l:?} moved\n{a}\n{b}");
    }
    // Constant block heights: the same rows are blank in both frames.
    let blank = |t: &str| -> Vec<usize> {
        t.lines()
            .enumerate()
            .filter(|(_, l)| l.trim().is_empty())
            .map(|(y, _)| y)
            .collect()
    };
    let (ba, bb) = (blank(&a), blank(&b));
    // The small frame's empty table rows and sparkline rows are blank too; the large frame's blank rows are a
    // subset of them (block separators and the spare rows at the bottom).
    assert!(bb.iter().all(|y| ba.contains(y)), "{a}\n{b}");
}

#[test]
fn gpu_page_and_no_gpu_note() {
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Gpus;
    let t = render_checked(&app, 170, 45);
    for s in [
        "GPU1 · RTX PRO 6000 Blackwell",
        "Gen 5 x16",
        "SM 2812 MHz",
        "memory 13365 MHz",
        " util 85.0% ",
    ] {
        assert!(t.contains(s), "{s}\n{t}");
    }
    let mut app = app_with(LIVE_V2, false);
    app.page = Page::Gpus;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.contains("GPU sampling is off") && t.contains("engine view (/metrics gpu[])"),
        "{t}"
    );
}

fn key_mod(c: KeyCode, m: KeyModifiers) -> KeyEvent {
    KeyEvent::new(c, m)
}

#[test]
fn left_right_arrows_visit_all_twelve_stops_in_order_and_wrap() {
    let mut app = app_with(LIVE_V2, true);
    let want: Vec<(Page, usize)> = vec![
        (Page::Overview, 0),
        (Page::Engine, 0),
        (Page::Requests, 0),
        (Page::Steps, 0),
        (Page::Steps, 1),
        (Page::Gpus, 0),
        (Page::Memory, 0),
        (Page::Memory, 1),
        (Page::Memory, 2),
        (Page::Counters, 0),
        (Page::Flags, 0),
        (Page::Errors, 0),
    ];
    assert_eq!(
        ww_top::app::nav_items(),
        want,
        "the 12 stops in sidebar order"
    );
    for (i, it) in want.iter().enumerate().skip(1) {
        assert_eq!(app.handle_key(key(KeyCode::Right)), Action::None);
        assert_eq!((app.page, app.sub), *it, "→ step {i}");
        assert_eq!(app.nav_index(), i);
        render_checked(&app, 120, 40);
    }
    app.handle_key(key(KeyCode::Right));
    assert_eq!(
        (app.page, app.sub),
        (Page::Overview, 0),
        "→ wraps after Errors"
    );
    app.handle_key(key(KeyCode::Left));
    assert_eq!(
        (app.page, app.sub),
        (Page::Errors, 0),
        "← wraps before Overview"
    );
    for it in want.iter().rev().skip(1) {
        app.handle_key(key(KeyCode::Left));
        assert_eq!((app.page, app.sub), *it, "←");
    }
    // On the requests page the plain arrows walk too (sideways scroll needs Shift or Ctrl, or h/l).
    app.handle_key(ch('3'));
    app.handle_key(key(KeyCode::Right));
    assert_eq!((app.page, app.sub), (Page::Steps, 0));
    app.handle_key(key(KeyCode::Left));
    app.handle_key(key(KeyCode::Left));
    assert_eq!(app.page, Page::Engine);
    // Shift + ←/→ outside the requests page still walk.
    app.handle_key(key_mod(KeyCode::Right, KeyModifiers::SHIFT));
    assert_eq!(app.page, Page::Requests);
}

#[test]
fn up_down_scroll_every_list_without_changing_the_stop() {
    use crossterm::event::MouseEventKind;
    let shift = |c| key_mod(c, KeyModifiers::SHIFT);
    // Requests: the selection.
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('3'));
    render_checked(&app, 120, 40);
    app.handle_key(key(KeyCode::Down));
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.req_sel, 2, "↓");
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.req_sel, 1, "↑");
    app.handle_key(ch('j'));
    assert_eq!(app.req_sel, 2, "j = ↓");
    app.handle_key(ch('k'));
    assert_eq!(app.req_sel, 1, "k = ↑");
    app.handle_key(ch('G'));
    assert_eq!(app.req_sel, 16, "G");
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.req_sel, 16, "clamped at the last row");
    app.handle_key(ch('g'));
    assert_eq!(app.req_sel, 0, "g");
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.req_sel, 0, "clamped at the first row");
    app.handle_key(shift(KeyCode::Down));
    assert!(app.req_sel > 1, "Shift+↓ moves one screen");
    app.handle_key(shift(KeyCode::Up));
    assert_eq!(app.req_sel, 0, "Shift+↑");
    app.handle_key(ch(']'));
    assert!(app.req_sel > 1, "] moves one screen");
    app.handle_key(ch('['));
    assert_eq!(app.req_sel, 0, "[");
    app.handle_mouse(MouseEventKind::ScrollDown);
    assert_eq!(app.req_sel, ww_top::app::WHEEL_ROWS as usize, "wheel");
    app.handle_mouse(MouseEventKind::ScrollUp);
    assert_eq!(app.req_sel, 0);
    assert_eq!(
        (app.page, app.sub),
        (Page::Requests, 0),
        "never changes the stop"
    );

    // Counters and flags: the scroll offset.
    for (page, n) in [(Page::Counters, '7'), (Page::Flags, '8')] {
        let mut app = app_with(LIVE_V2, true);
        app.handle_key(ch(n));
        assert_eq!(app.page, page);
        render_checked(&app, 120, 20);
        let pos = |a: &App| match page {
            Page::Counters => a.counter_scroll,
            _ => a.flag_scroll,
        };
        app.handle_key(key(KeyCode::Down));
        assert_eq!(pos(&app), 1, "{page:?}: ↓");
        app.handle_key(key(KeyCode::Up));
        assert_eq!(pos(&app), 0, "{page:?}: ↑");
        app.handle_key(ch('G'));
        let bottom = pos(&app);
        assert!(bottom > 1, "{page:?}: G");
        app.handle_key(ch('g'));
        assert_eq!(pos(&app), 0, "{page:?}: g");
        app.handle_key(shift(KeyCode::Down));
        assert_eq!(pos(&app), app.viewport.get(), "{page:?}: Shift+↓");
        app.handle_key(shift(KeyCode::Up));
        assert_eq!(pos(&app), 0, "{page:?}: Shift+↑");
        app.handle_key(ch(']'));
        assert_eq!(pos(&app), app.viewport.get(), "{page:?}: ]");
        app.handle_key(ch('['));
        assert_eq!(pos(&app), 0, "{page:?}: [");
        assert_eq!(app.page, page, "scrolling never changes the stop");
    }

    // Section pages (steps / timing): the page scroll, its range set while drawing.
    let mut app = app_with(LIVE_V2, true);
    app.open(Page::Steps, 1);
    render_checked(&app, 120, 20);
    assert!(
        app.page_scroll_max.get() > 1,
        "steps page scrolls at 120x20"
    );
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.page_scroll, 1);
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.page_scroll, 0);
    app.handle_key(shift(KeyCode::Down));
    assert!(app.page_scroll > 1, "Shift+↓");
    app.handle_key(shift(KeyCode::Up));
    assert_eq!(app.page_scroll, 0, "Shift+↑");
    for _ in 0..200 {
        app.handle_key(key(KeyCode::Down));
    }
    assert_eq!(
        app.page_scroll,
        app.page_scroll_max.get(),
        "held ↓ reaches the bottom"
    );
    app.handle_mouse(MouseEventKind::ScrollUp);
    assert_eq!(
        app.page_scroll,
        app.page_scroll_max.get().saturating_sub(3),
        "wheel up"
    );
    app.handle_key(ch('g'));
    assert_eq!(app.page_scroll, 0);
    assert_eq!((app.page, app.sub), (Page::Steps, 1), "stop unchanged");
    // → opens the next stop and starts it at the top.
    app.handle_key(ch('G'));
    app.handle_key(key(KeyCode::Right));
    assert_eq!((app.page, app.sub, app.page_scroll), (Page::Gpus, 0, 0));
}

#[test]
fn optional_page_keys_only_duplicate_letter_keys() {
    // Grep the key map: every arm naming PgUp/PgDn/Home/End also names a plain character, so none of them is
    // the only way to do anything (iPad keyboards have none of the four).
    let src = include_str!("../src/app.rs");
    let mut arms = 0;
    for l in src.lines() {
        if [
            "KeyCode::PageUp",
            "KeyCode::PageDown",
            "KeyCode::Home",
            "KeyCode::End",
        ]
        .iter()
        .any(|k| l.contains(k))
        {
            arms += 1;
            assert!(l.contains("KeyCode::Char("), "PgUp/PgDn/Home/End only: {l}");
        }
    }
    assert_eq!(arms, 4, "the four optional keys are still bound");
    // And they behave exactly like their letter twins.
    for (extra, twin) in [
        (KeyCode::PageDown, ']'),
        (KeyCode::PageUp, '['),
        (KeyCode::End, 'G'),
        (KeyCode::Home, 'g'),
    ] {
        for (n, page) in [('3', Page::Requests), ('7', Page::Counters)] {
            let mut a = app_with(LIVE_V2, true);
            let mut b = app_with(LIVE_V2, true);
            for x in [&mut a, &mut b] {
                x.handle_key(ch(n));
                render_checked(x, 120, 20);
                x.handle_key(ch(']'));
            }
            a.handle_key(key(extra));
            b.handle_key(ch(twin));
            assert_eq!(
                (a.req_sel, a.counter_scroll, a.page, a.sub),
                (b.req_sel, b.counter_scroll, b.page, b.sub),
                "{extra:?} = {twin} on {page:?}"
            );
        }
    }
    // The help overlay and the footer never need them.
    for (k, _) in ui::HELP_KEYS {
        if k.contains("PgUp") || k.contains("Home") {
            assert_eq!(
                k, "PgUp/PgDn/Home/End",
                "only the optional-extras row names them"
            );
        }
    }
    let app = app_with(LIVE_V2, true);
    for k in ui::footer_keys(&app) {
        assert!(
            !k.contains("PgUp") && !k.contains("Home") && !k.contains("End"),
            "{k}"
        );
    }
}

#[test]
fn shift_or_ctrl_arrows_scroll_requests_sideways() {
    for m in [KeyModifiers::SHIFT, KeyModifiers::CONTROL] {
        let mut app = app_with(LIVE_V2, true);
        app.page = Page::Requests;
        render_checked(&app, 90, 30);
        assert!(app.req_hscroll_max.get() > 1);
        app.handle_key(key_mod(KeyCode::Right, m));
        app.handle_key(key_mod(KeyCode::Right, m));
        assert_eq!(app.page, Page::Requests, "{m:?}: stays on the page");
        assert_eq!(app.req_hscroll, 2, "{m:?}+Right = l");
        app.handle_key(key_mod(KeyCode::Left, m));
        assert_eq!(app.req_hscroll, 1, "{m:?}+Left = h");
        for _ in 0..50 {
            app.handle_key(key_mod(KeyCode::Right, m));
        }
        assert_eq!(app.req_hscroll, app.req_hscroll_max.get(), "clamped");
        for _ in 0..50 {
            app.handle_key(key_mod(KeyCode::Left, m));
        }
        assert_eq!(app.req_hscroll, 0);
        assert_eq!(app.page, Page::Requests);
    }
}

#[test]
fn footer_and_help_name_the_arrow_keys() {
    let mut app = app_with(LIVE_V2, true);
    // One key row, the same on every stop and terminal size from 120 columns.
    let want = " ←/→ pages & sections  ↑/↓ scroll  1-9 jump  / filter  s snapshot  r reset  p pause  ? help  q quit  refresh 1.0 s (+/-)";
    for (p, s) in ww_top::app::nav_items() {
        app.open(p, s);
        for (w, h) in [(120u16, 40u16), (180, 50)] {
            let t = render_checked(&app, w, h);
            assert_eq!(t.lines().last().unwrap(), want, "{p:?}{s} {w}x{h}");
        }
    }
    app.open(Page::Steps, 0);
    app.handle_key(ch('?'));
    let t = render_checked(&app, 120, 40);
    for s in [
        "← / →",
        "↑ / ↓, j / k",
        "1-9",
        "Shift + ↑ / ↓, [ / ]",
        "Tab / Shift-Tab",
        "Enter",
        "mouse wheel",
        "Shift or Ctrl + ← / →",
        "stops · ←/→ walk them in this order",
    ] {
        assert!(t.contains(s), "{s}\n{t}");
    }
    // The overlay lists the 12 stops in walk order (pages with their sections).
    let mut at = 0;
    for (p, s) in ww_top::app::nav_items() {
        let label = p.sub_labels().get(s).copied().unwrap_or(p.label());
        let i = t[at..]
            .find(label)
            .unwrap_or_else(|| panic!("{label} missing or out of order\n{t}"));
        at += i;
    }
    // Arrows do nothing while help is open; Esc still closes it.
    app.handle_key(key(KeyCode::Right));
    app.handle_key(key(KeyCode::Down));
    assert_eq!((app.page, app.sub), (Page::Steps, 0));
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.help);
    assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
    // Enter does nothing outside the requests page.
    app.handle_key(key(KeyCode::Enter));
    assert_eq!(
        (app.page, app.sub, app.help, app.req_open),
        (Page::Steps, 0, false, false)
    );
}

#[test]
fn enter_opens_the_selected_request_and_esc_closes_it() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('3'));
    app.handle_key(key(KeyCode::Down));
    let closed = render_checked(&app, 120, 40);
    assert!(closed.contains("all fields · Enter opens"), "{closed}");
    app.handle_key(key(KeyCode::Enter));
    assert!(app.req_open);
    let open = render_checked(&app, 120, 40);
    assert!(open.contains("all fields · Esc closes"), "{open}");
    // ↓ still moves the selection; the details follow it.
    app.handle_key(key(KeyCode::Down));
    assert_eq!((app.req_sel, app.req_open), (2, true));
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.req_open, "Esc closes");
    app.handle_key(key(KeyCode::Enter));
    app.handle_key(key(KeyCode::Enter));
    assert!(!app.req_open, "Enter toggles");
    app.handle_key(key(KeyCode::Enter));
    app.handle_key(key(KeyCode::Right));
    assert_eq!(app.page, Page::Steps);
    assert!(!app.req_open, "leaving the page closes the details");
}

/// The footer's tab row (second-to-last line of the frame).
fn tab_row(app: &App, w: u16) -> String {
    let t = ui::render_text(app, w, 40);
    let lines: Vec<&str> = t.lines().collect();
    lines[lines.len() - 2].to_string()
}

#[test]
fn narrow_footer_lists_pages_in_numeric_order_in_both_modes() {
    for m in [Mode::User, Mode::Tuner] {
        for p in [Page::Overview, Page::Engine, Page::Gpus, Page::Errors] {
            let mut app = app_with(LIVE_V2, true);
            app.mode = m;
            app.page = p;
            // Below 100 columns: numbers, the open page named, the engine name first.
            let row = tab_row(&app, 99);
            assert!(row.starts_with(" White Whale · 1"), "{m:?} {p:?}: {row}");
            let mut at = 0;
            for q in Page::ALL {
                let i = row[at..]
                    .find(&q.number().to_string())
                    .unwrap_or_else(|| panic!("{q:?} out of order: {row}"));
                at += i;
            }
            assert!(
                row.contains(&format!("{} {}", p.number(), p.name())),
                "{row}"
            );
        }
    }
}

#[test]
fn whale_replaces_the_title_and_the_name_appears_once() {
    let app = app_with(LIVE_V2, true);
    // The name heads the full sidebar (120) or leads the footer tabs (80); the content starts with the whale.
    for (w, h) in [(120u16, 40), (80, 24)] {
        let t = ui::render_text(&app, w, h);
        let first = t.lines().next().unwrap();
        let side = ui::sidebar_width(w) as usize;
        let content: String = first.chars().skip(side).collect();
        let whale = ww_top::whale::frame(ww_top::whale::Style::Braille, 0);
        assert!(content.starts_with(&format!(" {}", whale[0])), "{t}");
        assert!(!content.contains("White Whale"), "{t}");
        assert_eq!(t.matches("White Whale").count(), 1, "{w}x{h}\n{t}");
    }
    // The header has no rate (whale, rev, model, up, health only).
    let t = ui::render_text(&app, 120, 40);
    assert!(!t.lines().next().unwrap().contains("generation"), "{t}");
}

#[test]
fn footer_shows_numbers_only_at_80_columns() {
    for m in [Mode::User, Mode::Tuner] {
        let mut app = app_with(LIVE_V2, true);
        app.mode = m;
        app.page = Page::Overview;
        assert_eq!(
            tab_row(&app, 80),
            " White Whale · 1 overview  2  3  4  5  6  7  8  9",
            "{m:?}"
        );
        app.page = Page::Gpus;
        assert_eq!(
            tab_row(&app, 80),
            " White Whale · 1  2  3  4  5 GPUs  6  7  8  9",
            "{m:?}"
        );
        app.page = Page::Errors;
        assert_eq!(
            tab_row(&app, 80),
            " White Whale · 1  2  3  4  5  6  7  8  9 errors",
            "{m:?}"
        );
    }
}

#[test]
fn help_overlay_lists_pages_in_numeric_order() {
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Requests;
    app.handle_key(ch('?'));
    let t = ui::render_text(&app, 120, 40);
    let mut at = 0;
    for p in Page::ALL {
        let i = t[at..]
            .find(p.title())
            .unwrap_or_else(|| panic!("{p:?} missing or out of order\n{t}"));
        at += i;
    }
}

#[test]
fn overview_header_has_no_counts_or_interval_and_footer_names_the_refresh() {
    let app = app_with(LIVE_V2, true);
    let t = ui::render_text(&app, 120, 40);
    let lines: Vec<&str> = t.lines().collect();
    // Header: rows 0-1; no active / waiting line and no bare interval.
    for l in &lines[..2] {
        assert!(
            !l.contains("active") && !l.contains("waiting") && !l.contains("every"),
            "{l}"
        );
    }
    assert!(!t.contains("every 1.0s"), "{t}");
    // The counts are in the requests title, the interval in the footer key row.
    assert!(t.contains("╭ Active requests ·  1 generating ·"), "{t}");
    let keys = lines[lines.len() - 1];
    assert!(keys.ends_with("  refresh 1.0 s (+/-)"), "{keys}");
    // Narrow frames shorten the title instead of cutting it.
    let n = ui::render_text(&app, 60, 40);
    assert!(
        n.contains("── Active requests ·  1 generating ·  0 prompt ·  0 waiting"),
        "{n}"
    );
    let n = ui::render_text(&app, 50, 40);
    assert!(
        n.contains("── Active ·  1 gen ·  0 prompt ·  0 wait"),
        "{n}"
    );
}

/// Cell styles of a rendered frame: `(symbol, style)` by row.
fn styled_cells(app: &App, w: u16, h: u16) -> Vec<Vec<(String, ratatui::style::Style)>> {
    let mut term = ratatui::Terminal::new(ratatui::backend::TestBackend::new(w, h)).unwrap();
    term.draw(|f| ui::draw(f, app)).unwrap();
    let buf = term.backend().buffer();
    (0..h)
        .map(|y| {
            (0..w)
                .map(|x| {
                    let c = &buf[(x, y)];
                    (c.symbol().to_string(), c.style())
                })
                .collect()
        })
        .collect()
}

/// The style of the first cell of `needle` in the frame.
fn style_at(cells: &[Vec<(String, ratatui::style::Style)>], needle: &str) -> ratatui::style::Style {
    for row in cells {
        let text: String = row.iter().map(|c| c.0.as_str()).collect();
        if let Some(b) = text.find(needle) {
            return row[text[..b].chars().count()].1;
        }
    }
    panic!("{needle:?} not drawn");
}

#[test]
fn overview_gauges_and_colours_keep_the_text() {
    let mut app = app_with(LIVE_V2, true);
    // Colour on and off give the same text at every full-layout size, gauges included.
    for (w, h) in [(120, 40), (170, 45), (200, 60)] {
        let w = term_w(w);
        let on = ui::render_text(&app, w, h);
        app.theme.color = false;
        let off = ui::render_text(&app, w, h);
        app.theme.color = true;
        assert_eq!(on, off, "{w}x{h}");
        assert!(on.contains("drafts accepted [######......]  51 %"), "{on}");
    }
    let cells = styled_cells(&app, term_w(120), 40);
    // Hero number in the accent colour; gauge fills solid (background = foreground); phase badges.
    let big = overview::big_rate(Some(100.0));
    let hero = style_at(&cells, big[0].trim());
    assert_eq!(hero.fg, Some(Color::Cyan));
    let row = cells
        .iter()
        .find(|r| {
            r.iter()
                .map(|c| c.0.as_str())
                .collect::<String>()
                .contains("drafts accepted [")
        })
        .unwrap();
    let hash = row.iter().find(|c| c.0 == "#").unwrap().1;
    assert_eq!(hash.fg, Some(Color::Green));
    assert_eq!(hash.bg, Some(Color::Green));
    let badge = style_at(&cells, "generating  ");
    assert_eq!(badge.fg, Some(Color::Green));
    assert!(matches!(badge.bg, None | Some(Color::Reset)), "{badge:?}");
    // The whale and every other header cell sit on the default background; body white, eye in the accent.
    let plain_bg = |c: Option<Color>| matches!(c, None | Some(Color::Reset));
    for row in &cells[..3] {
        for (_, st) in row.iter().skip(ui::SIDEBAR_FULL as usize) {
            assert!(plain_bg(st.bg), "header cell {st:?}");
        }
    }
    let whale = ww_top::whale::frame(ww_top::whale::Style::Braille, 0);
    assert_eq!(style_at(&cells, whale[1].trim()).fg, Some(Color::White));
    // Eye and spout cells by their part (the header starts after a 1-cell margin).
    let parts = ww_top::whale::frame_parts(ww_top::whale::Style::Braille, 0);
    let x0 = ui::SIDEBAR_FULL as usize + 1;
    for (y, row) in parts.iter().enumerate() {
        for (x, (_, p)) in row.iter().enumerate() {
            let fg = cells[y][x0 + x].1.fg;
            match p {
                ww_top::whale::Part::Eye => assert_eq!(fg, Some(Color::Cyan)),
                ww_top::whale::Part::Spout => assert_eq!(fg, Some(Color::LightBlue)),
                ww_top::whale::Part::Body => assert_eq!(fg, Some(Color::White)),
                ww_top::whale::Part::Blank => {}
            }
        }
    }
    // Footer key hints have no background either; the open sidebar item has the inverted accent.
    assert!(plain_bg(style_at(&cells, "? help").bg));
    let tab = style_at(&cells, "1 Overview");
    assert_eq!(tab.bg, Some(Color::Cyan));
    assert!(tab.add_modifier.contains(ratatui::style::Modifier::BOLD));
    assert_eq!(style_at(&cells, "━━ OK").fg, Some(Color::Green));
    assert_eq!(style_at(&cells, "╭ Efficiency").fg, Some(Color::Cyan));
    // Without colour: no colours anywhere on the page.
    app.theme.color = false;
    for row in styled_cells(&app, 120, 40) {
        for (_, st) in row {
            let plain = |c: Option<Color>| matches!(c, None | Some(Color::Reset));
            assert!(plain(st.fg) && plain(st.bg), "{st:?}");
        }
    }
    // Status strip: requests waiting make it DEGRADED, a down engine DOWN.
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    v["waiting"] = Value::from(2);
    let app = app_with(&v.to_string(), true);
    assert_eq!(overview::overall_state(&app).0, "DEGRADED");
    assert!(ui::render_text(&app, 120, 40).contains("━━ DEGRADED · 2 waiting "));
    assert_eq!(overview::overall_state(&app_with(LIVE_V2, true)).0, "OK");
}

#[test]
fn gauge_text_is_fixed_width() {
    assert_eq!(ui::gauge_text(Some(0.52), 10, None), "[#####.....]");
    assert_eq!(ui::gauge_text(None, 4, None), "[....]");
    assert_eq!(ui::gauge_text(Some(2.0), 4, None), "[####]");
    assert_eq!(ui::gauge_text(Some(0.2), 10, Some(0.5)), "[##...|....]");
    assert_eq!(ui::gauge_text(Some(1.0), 10, Some(1.0)), "[#########|]");
    for v in [
        None,
        Some(0.0),
        Some(7.3),
        Some(100.0),
        Some(999.9),
        Some(9999.9),
        Some(13_034.0),
        Some(99_999.0),
    ] {
        let b = overview::big_rate(v);
        for r in &b {
            assert_eq!(r.chars().count(), overview::BIG_W, "{v:?} {b:?}");
        }
        assert_eq!(overview::f_rate(v).chars().count(), 6, "{v:?}");
    }
    assert_eq!(overview::f_rate(Some(139.8)), " 139.8");
    assert_eq!(overview::f_rate(Some(999.9)), " 999.9");
    assert_eq!(overview::f_rate(Some(13_034.0)), " 13034");
    assert_eq!(overview::f_rate(None), "   n/a");
}

#[test]
fn panel_layout_adapts_to_the_rows() {
    let app = app_with(LIVE_V2, true);
    // From 25 terminal rows (24 body rows) at 120 content columns and wider: the panel layout, shrinking step by
    // step.
    let mut last = None;
    for rows in (25..=60).rev() {
        for cw in [120u16, 185] {
            let w = term_w(cw);
            let (bw, bh) = body(w, rows as u16);
            let v = overview::pick_variant(&app, bw, bh);
            assert!(v.is_some(), "{w}x{rows}");
            let t = render_checked(&app, w, rows as u16);
            assert!(
                t.contains("╭ Generation (decode) · tok/s"),
                "{w}x{rows}\n{t}"
            );
            assert!(!t.contains("Speed right now"), "{w}x{rows}");
            // No blank space left at the bottom beyond one row.
            let body: Vec<&str> = t.lines().collect();
            let used = body[..bh]
                .iter()
                .rposition(|l| !l.trim().is_empty())
                .unwrap()
                + 1;
            if v.unwrap().req < overview::REQ_ROWS_MAX {
                assert!(bh - used <= 4, "{w}x{rows}: {used} rows used\n{t}");
            }
        }
        // Fewer rows never give a fuller variant: count the shrink steps taken (one footer row).
        let v = overview::pick_variant(&app, 120, rows - 1).unwrap();
        let steps = usize::from(v.trends != Some(4))
            + usize::from(v.req < 5)
            + usize::from(!v.tiers)
            + usize::from(v.trends.is_none())
            + usize::from(v.eff < 2);
        if let Some(prev) = last {
            assert!(steps >= prev, "{rows} rows: {v:?}");
        }
        last = Some(steps);
    }
    assert_eq!(
        overview::pick_variant(&app, 120, 23),
        None,
        "24 rows: compact"
    );
    assert_eq!(
        overview::pick_variant(&app, 99, 60),
        None,
        "below 100 columns: compact"
    );
    // The steps, in order.
    assert_eq!(
        overview::pick_variant(&app, 120, 24),
        Some(overview::VARIANTS[5])
    );
    let v = overview::pick_variant(&app, 185, 30).unwrap();
    assert_eq!(
        v,
        overview::VARIANTS[3],
        "185x32: sparklines 2, 3 requests, no cache tiers"
    );
    let v = overview::pick_variant(&app, 120, 58).unwrap();
    assert_eq!(
        (v.trends, v.req, v.tiers),
        (Some(4), overview::REQ_ROWS_MAX, true)
    );
}

#[test]
fn compact_header_has_no_background() {
    let app = app_with(LIVE_V2, true);
    let cells = styled_cells(&app, 80, 24);
    let row: String = cells[0].iter().map(|c| c.0.as_str()).collect();
    assert!(
        row.starts_with(&format!(
            " {}",
            ww_top::whale::frame(ww_top::whale::Style::Braille, 0)[0]
        )),
        "{row}"
    );
    for row in &cells[..3] {
        for (_, st) in row {
            assert!(matches!(st.bg, None | Some(Color::Reset)), "{st:?}");
        }
    }
}

#[test]
fn docs_list_the_whale_frames_from_the_code() {
    let docs = include_str!("../../docs/dashboard.md");
    for style in [ww_top::whale::Style::Braille, ww_top::whale::Style::Ascii] {
        let listing = ww_top::whale::listing(style);
        assert!(
            docs.contains(&format!("```\n{listing}```")),
            "docs/dashboard.md has a stale {style:?} whale listing; it should be:\n{listing}"
        );
    }
}

#[test]
fn ascii_whale_style() {
    let mut app = app_with(LIVE_V2, true);
    app.whale = ww_top::whale::Style::Ascii;
    let t = content(&ui::render_text(&app, 120, 40), 120);
    let whale = ww_top::whale::frame(ww_top::whale::Style::Ascii, 0);
    for (l, w) in t.lines().zip(&whale) {
        assert!(l.starts_with(&format!(" {w}")), "{t}");
    }
    assert!(t.lines().next().unwrap().contains("rev a4421c3"), "{t}");
}

#[test]
fn whale_in_every_layout_from_20_rows() {
    let app = app_with(LIVE_V2, true);
    let whale = ww_top::whale::frame(ww_top::whale::Style::Braille, 0);
    let has_whale = |t: &str| {
        t.lines()
            .zip(&whale)
            .all(|(l, w)| l.starts_with(&format!(" {w}")))
    };
    // 110x30: the panel layout (106 columns beside the numbers sidebar) with the 3-row whale.
    let t = content(&render_checked(&app, 110, 30), 110);
    let (bw, bh) = body(110, 30);
    assert_eq!(bw, 106);
    assert!(overview::pick_variant(&app, bw, bh).is_some());
    assert!(
        has_whale(&t) && t.contains("╭ Generation (decode) · tok/s"),
        "{t}"
    );
    assert!(t.contains("drafts accepted ["), "{t}");
    // 90x30: the compact layout with the 3-row whale and the status strip.
    let t = render_checked(&app, 90, 30);
    assert!(overview::pick_variant(&app, 90, 28).is_none());
    assert!(
        has_whale(&t) && t.contains("Speed right now") && t.contains("━━ OK"),
        "{t}"
    );
    // 100x18: no whale; the header text starts the page.
    let t = content(&render_checked(&app, 100, 18), 100);
    assert!(!has_whale(&t), "{t}");
    assert!(t.lines().next().unwrap().starts_with(" rev a4421c3"), "{t}");
    assert!(!t.contains('\u{2800}'), "{t}");
}

#[test]
fn top_panels_fit_from_100_content_columns() {
    let app = app_with(LIVE_V2, true);
    // Content widths 100-130 beside the full tree, and 104-119 terminal columns beside the numbers sidebar.
    for w in (100..=130u16).map(term_w).chain(104..=119) {
        let t = render_checked(&app, w, 40);
        for s in [
            " 1 generating, each 100.0 tok/s",
            "1 request max      100.0 tok/s",
            "] 0-2 s",
            " tok/s now",
            "last big prompt   8964 tok/s",
            "drafts accepted [",
            "request slots [",
        ] {
            assert!(t.contains(s), "{w}: {s:?}\n{t}");
        }
    }
}

#[test]
fn panels_fill_the_rows() {
    let app = app_with(LIVE_V2, true);
    // 110x30: the spare rows become the trend panels or request rows, not blank space.
    let v = overview::pick_variant(&app, 110, 28).unwrap();
    assert!(v.trends.is_some() || v.req > 3, "{v:?}");
    for (w, h) in [(110u16, 30u16), (185, 32), (100, 26), (120, 30), (140, 34)] {
        let t = render_checked(&app, w, h);
        let lines: Vec<&str> = t.lines().collect();
        let last_body = lines[body(w, h).1 - 1];
        assert!(
            !last_body.trim().is_empty(),
            "{w}x{h}: blank last body row\n{t}"
        );
    }
}

#[test]
fn status_strip_says_why() {
    let set = |f: &dyn Fn(&mut Value)| {
        let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
        f(&mut v);
        app_with(&v.to_string(), true)
    };
    let reason = |app: &App| {
        let (w, r, _) = overview::overall_state(app);
        (w, r)
    };
    // OK alone.
    let app = app_with(LIVE_V2, true);
    assert_eq!(reason(&app), ("OK", String::new()));
    assert!(overview::strip_text("OK", "", 30).starts_with("━━ OK ━━"));
    // Each DEGRADED reason on its own.
    let app = set(&|v| v["waiting"] = 2.into());
    assert_eq!(reason(&app), ("DEGRADED", "2 waiting".to_string()));
    let app = set(&|v| v["active"] = 6.into());
    assert_eq!(reason(&app), ("DEGRADED", "slots 6 of 6".to_string()));
    let app = set(&|v| {
        let rows = v["requests"].as_array_mut().unwrap();
        for r in rows.iter_mut() {
            r["ttft_ms"] = 180_000.0.into();
        }
    });
    assert_eq!(reason(&app), ("DEGRADED", "first token 180 s".to_string()));
    let app = set(&|v| {
        let rows = v["requests"].as_array_mut().unwrap();
        for r in rows.iter_mut() {
            r["ttft_ms"] = 750.0.into();
        }
    });
    assert_eq!(reason(&app), ("DEGRADED", "first token 750 ms".to_string()));
    // GPU temperature and power: from the nvidia-smi sample.
    let gpu_app = |temp: f64, power: f64| {
        let mut app = app_with(LIVE_V2, true);
        if let Some(s) = app.last.as_mut() {
            if let ww_top::client::GpuState::Ok(g) = &mut s.gpus {
                g[1].temp_c = Some(temp);
                g[0].power_w = Some(power);
            }
        }
        app
    };
    assert_eq!(
        reason(&gpu_app(78.0, 300.0)),
        ("DEGRADED", "GPU 2 78 °C".to_string())
    );
    assert_eq!(
        reason(&gpu_app(43.0, 552.0)),
        ("DEGRADED", "GPU 1 power 92 %".to_string())
    );
    // DOWN: the health code, or the connection error's first part.
    let mut app = app_with(LIVE_V2, true);
    if let Some(s) = app.last.as_mut() {
        s.health = Some(ww_top::client::Health {
            code: Some(503),
            ms: 1.0,
            error: None,
            via_metrics: false,
            starting: None,
        });
    }
    assert_eq!(reason(&app), ("DOWN", "health 503".to_string()));
    if let Some(s) = app.last.as_mut() {
        s.status =
            ww_top::client::Status::Disconnected("io: Connection refused (os error 111)".into());
    }
    assert_eq!(reason(&app), ("DOWN", "io: connection refused".to_string()));
    assert!(
        ui::render_text(&app, 120, 40).contains("━━ DOWN     · io: connection refused       ━━"),
        "{}",
        ui::render_text(&app, 120, 40)
    );
    // STARTING: `/health` 503 `starting` with the boot progress (the `/metrics` 503 is no DOWN then).
    let body = serde_json::json!({"status":"starting","phase":"loading","progress":35,"step":"hot set"});
    let starting = ww_top::client::Starting::from_body(&body).unwrap();
    assert_eq!((starting.short(), starting.detail()), ("starting 35%".into(), "35% hot set".into()));
    let old = serde_json::json!({"status":"starting","phase":"warming"});
    assert_eq!(ww_top::client::Starting::from_body(&old).unwrap().detail(), "warming");
    assert!(ww_top::client::Starting::from_body(&serde_json::json!({"status":"down"})).is_none());
    if let Some(s) = app.last.as_mut() {
        s.status = ww_top::client::Status::Error("/metrics: HTTP 503".into());
        s.health = Some(ww_top::client::Health {
            code: Some(503),
            ms: 1.0,
            error: None,
            via_metrics: false,
            starting: Some(starting),
        });
    }
    assert_eq!(reason(&app), ("STARTING", "35% hot set".to_string()));
    let t = ui::render_text(&app, 120, 40);
    assert!(t.contains("━━ STARTING · 35% hot set") && t.contains("starting 35%"), "{t}");
    // Several: the most severe first, +N for the rest.
    let app = set(&|v| {
        v["waiting"] = 2.into();
        v["active"] = 6.into();
    });
    assert_eq!(reason(&app), ("DEGRADED", "2 waiting +1".to_string()));
    // The reason field has a fixed width: the strip's ━ fill starts at the same column for every reason.
    let at = |r: &str| overview::strip_text("DEGRADED", r, 80).find(" ━").unwrap();
    assert_eq!(at("2 waiting"), at("first token 180 s +3"));
    assert_eq!(
        overview::strip_text("DEGRADED", "2 waiting", 60),
        format!("━━ DEGRADED · {:<28} {}", "2 waiting", "━".repeat(60 - 43))
    );
}

#[test]
fn every_item_renders_whole_with_its_breadcrumb_colour_on_and_off() {
    let mut app = app_with(LIVE_V2, true);
    // Every item renders whole at 90 (no sidebar), 100 and 110 (numbers), 120 and 170 columns (full tree), the same
    // text with colour on and off; the status bar (pages 2-9) names the open item as a breadcrumb.
    for (p, sub) in ww_top::app::nav_items() {
        app.open(p, sub);
        for (w, h) in [(90u16, 30u16), (100, 30), (110, 36), (120, 40), (170, 45)] {
            let on = render_checked(&app, w, h);
            app.theme.color = false;
            let off = ui::render_text(&app, w, h);
            app.theme.color = true;
            assert_eq!(on, off, "{p:?}{sub} {w}x{h}");
            if p != Page::Overview {
                let crumb = app.breadcrumb();
                assert!(on.lines().next().unwrap().contains(&crumb), "{crumb}\n{on}");
            }
        }
    }
    app.open(Page::Steps, 1);
    assert_eq!(app.breadcrumb(), "Steps ▸ Timing");
    app.open(Page::Memory, 1);
    assert_eq!(app.breadcrumb(), "Memory ▸ Prefix & restores");
    app.open(Page::Gpus, 0);
    assert_eq!(app.breadcrumb(), "GPUs");
}

/// The sidebar column of a frame: the first `ui::sidebar_width(w) - 1` cells of each row, trimmed.
fn sidebar(t: &str, w: u16) -> Vec<String> {
    let n = ui::sidebar_width(w).saturating_sub(1) as usize;
    t.lines()
        .map(|l| l.chars().take(n).collect::<String>().trim_end().to_string())
        .collect()
}

#[test]
fn sidebar_full_numbers_or_hidden_by_width() {
    let mut app = app_with(LIVE_V2, true);
    app.open(Page::Steps, 1);
    let tree = [
        "1 Overview",
        "2 Engine",
        "3 Requests",
        "4 Steps",
        "  Speculation",
        "  Timing",
        "5 GPUs",
        "6 Memory",
        "  Tiers",
        "  Prefix & restores",
        "  Expert cache",
        "7 Counters",
        "8 Flags",
        "9 Errors",
    ];
    // The full tree from 120 columns, under the engine name and a blank row; constant width per terminal size.
    for w in [120u16, 180] {
        assert_eq!(ui::sidebar_width(w), ui::SIDEBAR_FULL);
        let t = ui::render_text(&app, w, 40);
        let side = sidebar(&t, w);
        assert_eq!(side[0], "White Whale", "{t}");
        assert_eq!(side[1], "");
        assert_eq!(side[2..2 + tree.len()], tree, "{t}");
        // The footer is the key row only.
        assert!(
            t.lines()
                .last()
                .unwrap()
                .starts_with(" ←/→ pages & sections"),
            "{t}"
        );
        assert!(!t.contains("1 overview"), "no tab row\n{t}");
    }
    // Numbers only from 100 to 119 columns.
    let nums = [
        "1", "2", "3", "4", "4a", "4b", "5", "6", "6a", "6b", "6c", "7", "8", "9",
    ];
    for w in [100u16, 110, 115, 119] {
        assert_eq!(ui::sidebar_width(w), ui::SIDEBAR_NUMBERS, "{w}");
        let t = ui::render_text(&app, w, 40);
        let side: Vec<String> = sidebar(&t, w)
            .iter()
            .map(|s| s.trim().to_string())
            .collect();
        assert_eq!(side[..nums.len()], nums, "{w}\n{t}");
        assert!(
            t.lines()
                .last()
                .unwrap()
                .starts_with(" ←/→ pages & sections"),
            "{t}"
        );
    }
    // Hidden at 90: the footer carries the numbered tabs, the open one with its subsection.
    assert_eq!(ui::sidebar_width(90), 0);
    let t = ui::render_text(&app, 90, 30);
    let lines: Vec<&str> = t.lines().collect();
    assert!(lines[28].contains("4 steps ▸ timing"), "{t}");
    assert!(
        lines[28].starts_with(" White Whale · 1  2  3  4 steps"),
        "{t}"
    );
    assert!(lines[29].starts_with(" ←/→ pages & sections"), "{t}");
    assert!(
        lines[0].starts_with(" White Whale "),
        "status bar names the engine\n{t}"
    );
    assert!(lines[0].contains("Steps ▸ Timing"), "{t}");
}

#[test]
fn sidebar_highlights_the_item_and_bolds_its_parent() {
    let mut app = app_with(LIVE_V2, true);
    app.open(Page::Memory, 2);
    let cells = styled_cells(&app, 120, 40);
    let row = |text: &str| {
        cells
            .iter()
            .position(|r| {
                let s: String = r.iter().take(19).map(|(c, _)| c.as_str()).collect();
                s.trim_end() == text
            })
            .unwrap_or_else(|| panic!("{text}"))
    };
    let open = cells[row("  Expert cache")][0].1;
    assert_eq!(open.bg, Some(Color::Cyan), "inverted accent");
    // The highlight spans the whole sidebar text width.
    assert_eq!(cells[row("  Expert cache")][18].1.bg, Some(Color::Cyan));
    let parent = cells[row("6 Memory")][0].1;
    assert!(parent.add_modifier.contains(ratatui::style::Modifier::BOLD));
    assert_ne!(parent.bg, Some(Color::Cyan));
    assert_ne!(cells[row("  Tiers")][2].1.bg, Some(Color::Cyan));
    // The sidebar's width does not depend on the open item: the content starts at the same column.
    for (p, s) in ww_top::app::nav_items() {
        app.open(p, s);
        let t = ui::render_text(&app, 140, 40);
        for l in t.lines().take(16) {
            let c: Vec<char> = l.chars().collect();
            assert!(c.len() <= 19 || c[19] == ' ', "{p:?}{s}: {l}");
        }
    }
}

#[test]
fn page_argument_by_number_letter_or_name() {
    use ww_top::cli::parse_page;
    assert_eq!(parse_page("4"), Ok((Page::Steps, 0)));
    assert_eq!(parse_page("4b"), Ok((Page::Steps, 1)));
    assert_eq!(parse_page("steps/timing"), Ok((Page::Steps, 1)));
    assert_eq!(parse_page("6c"), Ok((Page::Memory, 2)));
    assert_eq!(parse_page("6A"), Ok((Page::Memory, 0)));
    assert_eq!(parse_page("steps/speculation"), Ok((Page::Steps, 0)));
    assert_eq!(parse_page("memory/expert"), Ok((Page::Memory, 2)));
    assert_eq!(parse_page("flags"), Ok((Page::Flags, 0)));
    for bad in ["4c", "1a", "10", "0", "steps/cache", "nope", ""] {
        assert!(parse_page(bad).is_err(), "{bad:?}");
    }
}

#[test]
fn letter_keys_do_nothing() {
    let mut app = app_with(LIVE_V2, true);
    for p in ['1', '2', '3', '4', '5', '6', '7', '8', '9'] {
        app.handle_key(ch(p));
        let before = (app.page, app.sub);
        for k in ['a', 'b', 'c', ']', '['] {
            assert_eq!(app.handle_key(ch(k)), Action::None);
            assert_eq!((app.page, app.sub), before, "{p}{k}");
        }
    }
}

#[test]
fn sidebar_highlight_follows_left_right() {
    let mut app = app_with(LIVE_V2, true);
    // Exactly one sidebar row is lit (inverted accent): the open stop, so it shows where ←/→ go next.
    for (i, (p, s)) in ww_top::app::nav_items().into_iter().enumerate() {
        if i > 0 {
            app.handle_key(key(KeyCode::Right));
        }
        assert_eq!((app.page, app.sub), (p, s));
        let want = match p.sub_labels().get(s) {
            Some(l) => format!("  {l}"),
            None => format!("{} {}", p.number(), p.label()),
        };
        let cells = styled_cells(&app, 120, 40);
        let lit: Vec<String> = cells
            .iter()
            .filter(|r| r[0].1.bg == Some(Color::Cyan))
            .map(|r| {
                r.iter()
                    .take(19)
                    .map(|(c, _)| c.as_str())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect();
        assert_eq!(lit, vec![want], "{p:?}{s}");
        // ↑/↓ leave the highlight where it is.
        app.handle_key(key(KeyCode::Down));
        assert_eq!((app.page, app.sub), (p, s));
        app.handle_key(key(KeyCode::Up));
    }
}

#[test]
fn numbers_jump_to_a_page_at_its_first_item() {
    let mut app = app_with(LIVE_V2, true);
    app.open(Page::Steps, 1);
    app.handle_key(key(KeyCode::Right));
    assert_eq!((app.page, app.sub), (Page::Gpus, 0));
    app.handle_key(key(KeyCode::Right));
    assert_eq!((app.page, app.sub), (Page::Memory, 0), "first section");
    app.handle_key(key(KeyCode::Right));
    app.handle_key(key(KeyCode::Right));
    assert_eq!((app.page, app.sub), (Page::Memory, 2));
    app.handle_key(key(KeyCode::Left));
    assert_eq!(
        (app.page, app.sub),
        (Page::Memory, 1),
        "← steps back one section"
    );
    // Numbers: the page at its first item, also when a section of it is open.
    app.open(Page::Memory, 2);
    app.handle_key(ch('6'));
    assert_eq!((app.page, app.sub), (Page::Memory, 0));
    app.handle_key(ch('4'));
    assert_eq!((app.page, app.sub), (Page::Steps, 0));
    app.handle_key(ch('9'));
    assert_eq!((app.page, app.sub), (Page::Errors, 0));
    // Keys go to the help overlay while it is open.
    app.handle_key(ch('?'));
    app.handle_key(key(KeyCode::Up));
    app.handle_key(ch('1'));
    assert_eq!((app.page, app.sub), (Page::Errors, 0));
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.help);
}

#[test]
fn esc_clears_filters_only() {
    let mut app = app_with(LIVE_V2, true);
    for (n, page) in [('7', Page::Counters), ('8', Page::Flags)] {
        app.handle_key(ch(n));
        app.handle_key(ch('/'));
        for c in "pre".chars() {
            app.handle_key(ch(c));
        }
        app.handle_key(key(KeyCode::Enter));
        let f = |a: &App| match page {
            Page::Counters => a.counter_filter.clone(),
            _ => a.flag_filter.clone(),
        };
        assert_eq!(f(&app), "pre");
        assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
        assert_eq!(f(&app), "", "{page:?}");
        assert_eq!(app.page, page);
    }
    app.handle_key(ch('1'));
    assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::None);
    assert_eq!(app.page, Page::Overview);
}

#[test]
fn engine_page_shows_decode_first_and_errors_last() {
    let mut app = app_with(LIVE_V2, true);
    app.open(Page::Engine, 0);
    let titles: Vec<String> = ww_top::tuner::sections(&app)
        .into_iter()
        .map(|s| s.title)
        .collect();
    assert_eq!(
        titles,
        ww_top::tuner::ORDER,
        "decode, prefill, speculation, ..., errors"
    );
    assert_eq!(titles[0], "decode by concurrency");
    assert_eq!(titles[1], "decode step");
    assert_eq!(titles[2], "prefill");
    assert_eq!(titles[3], "speculation");
    assert_eq!(titles.last().unwrap(), "errors");
    // The first panel is top-left, under the status bar, at 120 and 180 columns.
    for w in [120u16, 180] {
        let t = render_checked(&app, w, 40);
        let row = t.lines().nth(1).unwrap();
        let side = ui::sidebar_width(w) as usize;
        let content: String = row.chars().skip(side).collect();
        assert!(content.starts_with("╭ decode by concurrency "), "{w}\n{t}");
        assert!(t.contains("C1 max"), "decode visible without a scroll\n{t}");
    }
}
#[test]
fn done_requests_keep_their_average_speed() {
    // A done row with timings: 2000 tokens over 11 s from start, 1 s to the first token = 200.0 tok/s.
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    {
        let r = &mut v["requests"].as_array_mut().unwrap()[1];
        r["phase"] = "done".into();
        r["started_at"] = 1_797_026_000_000u64.into();
        r["finished_at"] = 1_797_026_011_000u64.into();
        r["ttft_ms"] = 1000.0.into();
        r["generated_tokens"] = 2000.into();
        r["tok_s_recent"] = 0.0.into();
    }
    let row = v["requests"][1].clone();
    assert_eq!(ww_top::app::request_avg_tok_s(&row, None), Some(200.0));
    let mut app = app_with(&v.to_string(), true);
    assert_eq!(app.request_speed(&row, None), Some(200.0));
    app.page = Page::Requests;
    let id = row["id"].as_str().unwrap().to_string();
    let t = ui::render_text(&app, 200, 40);
    let line = t.lines().find(|l| l.contains(&id)).unwrap();
    assert!(line.contains("200.0"), "{line}");
    app.page = Page::Overview;
    let t = ui::render_text(&app, 120, 40);
    assert!(t.contains("200.0 tok/s"), "{t}");

    // `decode_ms` (`/metrics` v3) wins over the wall-clock formula: 2000 tokens in 8 s resident = 250.0 tok/s;
    // a null or zero `decode_ms` falls back to it.
    let mut row3 = row.clone();
    row3["decode_ms"] = 8000.0.into();
    assert_eq!(ww_top::app::request_avg_tok_s(&row3, None), Some(250.0));
    assert_eq!(app.request_speed(&row3, None), Some(250.0));
    row3["decode_ms"] = Value::Null;
    assert_eq!(ww_top::app::request_avg_tok_s(&row3, None), Some(200.0));
    row3["decode_ms"] = 0.0.into();
    assert_eq!(ww_top::app::request_avg_tok_s(&row3, None), Some(200.0));

    // A done row without timings keeps the last recent rate seen while it was generating (never 0 or -).
    let mut a: Value = serde_json::from_str(LIVE_V2).unwrap();
    let mut b = a.clone();
    {
        let r = &mut a["requests"].as_array_mut().unwrap()[1];
        r["phase"] = "decode".into();
        r["tok_s_recent"] = 123.4.into();
        r.as_object_mut().unwrap().remove("finished_at");
    }
    {
        let r = &mut b["requests"].as_array_mut().unwrap()[1];
        r["phase"] = "done".into();
        r["tok_s_recent"] = 0.0.into();
        r.as_object_mut().unwrap().remove("finished_at");
    }
    let mut app = App::new(
        "http://127.0.0.1:8001".into(),
        "key: test".into(),
        1.0,
        true,
    );
    let t0 = Instant::now();
    app.push(sample(&a, t0, 1_797_026_625_000, true));
    app.push(sample(
        &b,
        t0 + Duration::from_secs(1),
        1_797_026_626_000,
        true,
    ));
    let row = b["requests"][1].clone();
    assert_eq!(app.request_speed(&row, None), Some(123.4));
    app.page = Page::Requests;
    let id = row["id"].as_str().unwrap().to_string();
    let t = ui::render_text(&app, 200, 40);
    let line = t.lines().find(|l| l.contains(&id)).unwrap();
    assert!(line.contains("123.4"), "{line}");
}

#[test]
fn prompt_processing_session_max() {
    // Idle: the third reserved row of the first-token panel carries the prompt session max.
    // The max is on the same basis as "last big prompt" (new prompt tokens over the first-token time of a
    // request with >= 1k new tokens): in the fixture the best row is 17,157 new tokens in 1.914 s = 8,964 tok/s,
    // whatever the smoothed counter rate of the sample (100 tok/s here, 13,034 below).
    let app = app_with(LIVE_V2, true);
    assert!((app.prompt_max - 8964.0).abs() < 0.5, "{}", app.prompt_max);
    let t = ui::render_text(&app, term_w(120), 40);
    assert!(t.contains("│ session max") && t.contains("8964 tok/s"), "{t}");
    let big = overview::last_big_prompt(&app).unwrap().2;
    assert!(big <= app.prompt_max, "last big prompt {big} above the session max {}", app.prompt_max);
    // Reading a prompt: next to the big number; the smoothed rate (13,034 tok/s) is the big number, not the max.
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    v["requests"].as_array_mut().unwrap()[0]["phase"] = "prefill".into();
    let pre = app_delta(v, 13_034.0, true);
    let t = ui::render_text(&pre, term_w(120), 40);
    assert!(t.contains("session max") && t.contains("8964 tok/s") && !t.contains("session max  13034"), "{t}");
    // Page 2 prefill section and page 4a tokens.
    let mut app = app_delta(serde_json::from_str(LIVE_V2).unwrap(), 13_034.0, true);
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    assert!(t.contains("session max") && t.contains("8964"), "{t}");
    app.page = Page::Steps;
    app.sub = 0;
    let t = render_checked(&app, 170, 45);
    assert!(t.contains("prompt session max"), "{t}");
    // `r` resets it with the generation max.
    app.reset_baseline();
    assert_eq!(app.prompt_max, 0.0);
}

// ---------------------------------------------------------------- /metrics v3 cells

/// Page 3 prefix kind: `restore_kind` in short labels; an older engine's restored row `n/a`, no restore `-`.
#[test]
fn prefix_kind_column_from_restore_kind() {
    let row = |kind: Option<&str>, restored: u64| {
        let mut r = serde_json::json!({"restored_prefix_tokens": restored});
        if let Some(k) = kind {
            r["restore_kind"] = k.into();
        }
        ui::req_cell(&r, 9, None)
    };
    for (kind, want) in [
        ("grid", "grid"),
        ("turn", "turn"),
        ("own-output-exact", "own-exact"),
        ("own-output-kv", "own-kv"),
        ("share", "share"),
        ("exact", "exact"),
        ("none", "-"),
    ] {
        assert_eq!(row(Some(kind), 4096), want, "{kind}");
    }
    // Without the field (engines before /metrics v3).
    assert_eq!(row(None, 4096), "n/a");
    assert_eq!(row(None, 0), "-");

    // The engine serializer's rows (grid restore, 2 rows saved): the column and the details pane.
    let mut app = app_with(ENGINE, true);
    app.page = Page::Requests;
    let t = render_checked(&app, 200, 60);
    assert!(
        t.lines()
            .any(|l| l.contains("req_live") && l.contains(" grid ")),
        "{t}"
    );
    for f in ["restore_kind", "restore_label", "restore_rows"] {
        assert!(t.contains(f), "{f}\n{t}");
    }
    assert!(!t.contains("n/a (no metric)"), "{t}");
    // An older engine (production 2026-12-11): restored rows show n/a, the details pane says why.
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Requests;
    let t = render_checked(&app, 200, 60);
    assert!(
        t.lines().any(|l| l.contains("req_") && l.contains(" n/a ")),
        "{t}"
    );
    assert!(
        t.contains("restore_kind") && t.contains("n/a (no metric)"),
        "{t}"
    );
}

/// Page 2 speculation: learned and lookup since boot (accepted / proposed, acceptance) and the last step's split
/// from `spec`; an older engine keeps `n/a (no metric)`.
#[test]
fn engine_page_learned_lookup_from_spec() {
    let mut app = app_with(ENGINE, true);
    app.page = Page::Engine;
    for (w, h) in [(120, 40), (170, 45)] {
        let t = render_checked(&app, w, h);
        // Fixture: learned 12/18, lookup 3/6 since boot; last step learned 2/3, lookup 1/2.
        for l in [
            "learned (boot)",
            "12/18 67 %",
            "lookup (boot)",
            "3/6 50 %",
            "last step",
            "learned 2/3 · lookup 1/2",
        ] {
            assert!(t.contains(l), "{w}x{h}: {l:?}\n{t}");
        }
        assert!(!t.contains("learned / lookup"), "{w}x{h}\n{t}");
    }
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.lines()
            .any(|l| l.contains("learned / lookup") && l.contains("n/a (no metric)")),
        "{t}"
    );
}

/// Page 4a speculation: per source proposed / accepted / rounds with their rates, acceptance gauges and the last
/// step's split; an older engine: `learned vs lookup n/a (no metric)`.
#[test]
fn speculation_subpage_splits_learned_and_lookup() {
    let mut app = app_with(ENGINE, true);
    app.page = Page::Steps;
    app.sub = 0;
    let t = render_checked(&app, 170, 45);
    for l in [
        "learned proposed",
        "learned accepted",
        "learned rounds",
        "learned acceptance",
        "66.7% (since boot)",
        "lookup proposed",
        "lookup acceptance",
        "50.0% (since boot)",
        "last step learned",
        "2/3 accepted/proposed, 1 rounds",
        "last step lookup",
        "1/2 accepted/proposed, 1 rounds",
    ] {
        assert!(t.contains(l), "{l:?}\n{t}");
    }
    assert!(!t.contains("learned vs lookup"), "{t}");
    assert!(
        !t.contains("spec.step."),
        "the step split is not listed as counters\n{t}"
    );
    let mut app = app_with(LIVE_V2, true);
    app.page = Page::Steps;
    app.sub = 0;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.lines()
            .any(|l| l.contains("learned vs lookup") && l.contains("n/a (no metric)")),
        "{t}"
    );
}

/// Page 8 (and page 2's flags section): `runtime_flags.boot` is the reference, so a flag switched before ww-top
/// started counts as switched; without `boot` the first-seen fallback is labelled.
#[test]
fn flags_boot_column_from_runtime_flags_boot() {
    let mut m: Value = serde_json::from_str(ENGINE).unwrap();
    // Switched before ww-top's first sample: the first-seen value equals the live one.
    m["runtime_flags"]["boot"]["WW_FAST_ATTN_V3"] = "1".into();
    m["runtime_flags"]["flags"]["WW_FAST_ATTN_V3"] = "0".into();
    let mut app = app_delta(m.clone(), 100.0, true);
    assert!(app.flags_boot_known());
    let changed: Vec<_> = app
        .flag_rows()
        .into_iter()
        .filter(|r| r.changed())
        .collect();
    assert_eq!(changed.len(), 1);
    assert_eq!(
        (
            changed[0].name.as_str(),
            changed[0].base.as_deref(),
            changed[0].live.as_str()
        ),
        ("WW_FAST_ATTN_V3", Some("1"), "0")
    );
    app.page = Page::Flags;
    let t = render_checked(&app, 120, 40);
    assert!(t.contains("1 of 75 switched since boot"), "{t}");
    assert!(!t.contains("first seen"), "{t}");
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.contains("changed since boot") && t.contains("WW_FAST_ATTN_V3"),
        "{t}"
    );

    // The same engine without `boot` (before /metrics v3): first seen = live, nothing counts as switched.
    m["runtime_flags"].as_object_mut().unwrap().remove("boot");
    let mut app = app_delta(m, 100.0, true);
    assert!(!app.flags_boot_known());
    assert_eq!(app.flag_counts(), (0, 75));
    app.page = Page::Flags;
    let t = render_checked(&app, 120, 40);
    assert!(t.contains("0 of 75 switched since first seen"), "{t}");
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    assert!(t.contains("changed since first seen"), "{t}");
}

/// Per-concurrency session maxima: a sample counts for n only when both ends of its interval had n requests
/// generating (1 -> 3 -> 1 here); page 1 shows C1 and the best Cn, page 2 the C1..C6 table; `r` resets them.
#[test]
fn concurrency_session_maxima() {
    let base: Value = serde_json::from_str(LIVE_V2).unwrap();
    let mut app = App::new(
        "http://127.0.0.1:8001".into(),
        "key: test".into(),
        1.0,
        true,
    );
    let t0 = Instant::now();
    // (generating, generated_tokens) one second apart: rates 150 (1->1), 450 (1->3, skipped), 600 and 500
    // (3->3), 900 (3->1, skipped: it would inflate C1 and the session max), 170 (1->1).
    let seq = [
        (1, 0.0),
        (1, 150.0),
        (3, 600.0),
        (3, 1200.0),
        (3, 1700.0),
        (1, 2600.0),
        (1, 2770.0),
    ];
    for (i, (n, tok)) in seq.iter().enumerate() {
        let mut m = base.clone();
        m["decoding"] = (*n).into();
        m["generated_tokens"] = (1_000_000.0 + tok).into();
        app.push(sample(
            &m,
            t0 + Duration::from_secs(i as u64),
            1_797_026_625_000 + 1000 * i as u128,
            true,
        ));
    }
    // The session max is the best steady interval, never the 900 measured across the 3 -> 1 change.
    assert_eq!(app.decode_max, 600.0);
    assert_eq!(app.decode_max_at(1), Some(170.0));
    // One request generating at both ends, but three short requests came and went inside the interval
    // (requests_started / requests_completed moved): their 900 tokens are not a C1 rate.
    {
        let mut m = base.clone();
        m["decoding"] = 1.into();
        m["generated_tokens"] = (1_000_000.0 + 2470.0 + 1070.0).into();
        m["requests_started"] = (base["requests_started"].as_f64().unwrap_or(0.0) + 3.0).into();
        m["requests_completed"] = (base["requests_completed"].as_f64().unwrap_or(0.0) + 3.0).into();
        app.push(sample(&m, t0 + Duration::from_secs(7), 1_797_026_625_000 + 7000, true));
        assert_eq!(app.decode_max_at(1), Some(170.0), "burst interval skipped");
        assert_eq!(app.decode_max, 600.0);
    }
    assert_eq!(app.decode_max_at(2), None);
    assert_eq!(app.decode_max_at(3), Some(600.0));
    assert_eq!(app.decode_max_multi(), Some((3, 600.0)));
    let t = render_checked(&app, term_w(120), 40);
    assert!(t.contains("1 request max      170.0 tok/s"), "{t}");
    assert!(t.contains(" 3 requests max  600.0 tok/s, 200.0 each"), "{t}");
    let t = render_checked(&app, term_w(100), 40);
    assert!(t.contains("│  3 requests max  600.0 tok/s, 200.0 each"), "{t}");
    app.page = Page::Engine;
    let t = render_checked(&app, 170, 45);
    for want in ["decode by concurrency", "C1 max", "C6 max", "200.0 each"] {
        assert!(t.contains(want), "{want:?}\n{t}");
    }
    assert!(
        t.lines()
            .any(|l| l.contains("C3 max") && l.contains("600.0 (200.0 each)")),
        "{t}"
    );
    assert!(
        t.lines().any(|l| l.contains("C2 max") && l.contains("n/a")),
        "{t}"
    );
    // `r` clears them with the other session maxima.
    app.reset_baseline();
    assert_eq!(app.decode_max_at(1), None);
    assert_eq!(app.decode_max_multi(), None);
    app.page = Page::Overview;
    let t = render_checked(&app, 120, 40);
    assert!(t.contains("1 request max        n/a tok/s"), "{t}");
    assert!(t.contains("2+ requests max    n/a tok/s,   n/a each"), "{t}");
}

/// A request reading a 404k prompt, 143k tokens in after 60 s: the requests table shows done/total and the
/// read rate; the first-token panel shows the 5-second prompt rate and, with no big prompt finished yet, how
/// far the read has got instead of `last n/a`.
#[test]
fn prompt_reading_progress() {
    let mut v: Value = serde_json::from_str(LIVE_V2).unwrap();
    let now_ms = 1_797_026_625_000_i64;
    {
        let r = &mut v["requests"].as_array_mut().unwrap()[0];
        r["phase"] = "prefill".into();
        r["prompt_tokens"] = 404_000.into();
        r["prompt_tokens_done"] = 143_000.into();
        r["restored_prefix_tokens"] = 0.into();
        r["ttft_ms"] = Value::Null;
        r["started_at"] = (now_ms - 60_000).into();
        r["prepare_ms"] = 500.0.into();
        r["generated_tokens"] = 0.into();
    }
    let app = app_delta(v.clone(), 13_034.0, true);
    assert_eq!(overview::prompt_progress(&app), Some((143_000.0, 404_000.0)));
    let t = render_checked(&app, term_w(120), 40);
    assert!(t.contains("143k/404k"), "{t}");
    // 143,000 new tokens over the 61 s since it started (two samples a second apart) minus 0.5 s preparation.
    assert!(t.contains("2364 tok/s"), "{t}");
    // Other rows finished big prompts, so the third row keeps the last big prompt.
    assert!(t.contains("last big "), "{t}");
    // Page 3 shows the same read rate for that row (pages share App::request_speed).
    let mut p3 = app_delta(v.clone(), 13_034.0, true);
    p3.page = Page::Requests;
    let t3 = render_checked(&p3, 170, 45);
    let row = t3.lines().find(|l| l.contains("req_6b1c7082000718")).unwrap();
    assert!(row.contains("2363.") || row.contains("2364."), "{row}");
    // A one-token request (a prime) has no average speed: not tens of thousands of tok/s.
    let mut one = v["requests"].as_array().unwrap()[1].clone();
    one["generated_tokens"] = 1.into();
    one["decode_ms"] = 0.036.into();
    assert_eq!(app.request_speed(&one, None), None, "{one}");
    one["generated_tokens"] = 14.into();
    one["decode_ms"] = 98.5.into();
    assert_eq!(app.request_speed(&one, None).map(|v| v.round()), Some(142.0));
    // Only the reading request: progress instead of `last n/a`.
    let only = v["requests"].as_array().unwrap()[0].clone();
    v["requests"] = Value::Array(vec![only]);
    let app = app_delta(v, 13_034.0, true);
    let t = render_checked(&app, term_w(120), 40);
    assert!(t.contains("read so far  143k of  404k"), "{t}");
    assert!(!t.contains("last big "), "{t}");
}
