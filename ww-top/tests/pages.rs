//! The paged dashboard rendered in-process from recorded `/metrics` samples: page switching, every page at
//! 120x40 and 200x60 with no header or title cut, filters, sorting, the help overlay and colour on/off.
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use serde_json::Value;
use std::time::{Duration, Instant};
use ww_top::app::{Action, App, Page, SortKey};
use ww_top::client::{GpuState, Health, Sample, Status};
use ww_top::gpu::Gpu;
use ww_top::ui;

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
        }),
    }
}

/// An app fed two samples one second apart; the first has lower counters so rates are non-zero.
fn app_with(fixture: &str, gpu: bool) -> App {
    let cur: Value = serde_json::from_str(fixture).unwrap();
    let mut prev = cur.clone();
    for k in [
        "generated_tokens",
        "batch_steps",
        "draft_proposed",
        "draft_accepted",
        "prompt_tokens",
    ] {
        if let Some(v) = prev.get(k).and_then(Value::as_f64) {
            prev[k] = Value::from((v - 100.0).max(0.0));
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

#[test]
fn page_switching_keys() {
    let mut app = app_with(LIVE_V2, true);
    assert_eq!(app.page, Page::Overview);
    for p in Page::ALL {
        let c = char::from_digit(p.number() as u32, 10).unwrap();
        assert_eq!(app.handle_key(ch(c)), Action::None);
        assert_eq!(app.page, p);
    }
    app.handle_key(key(KeyCode::Tab));
    assert_eq!(app.page, Page::Overview, "Tab wraps after page 8");
    app.handle_key(key(KeyCode::BackTab));
    assert_eq!(app.page, Page::Errors, "Shift-Tab wraps before page 1");
    app.handle_key(key(KeyCode::BackTab));
    assert_eq!(app.page, Page::Flags);
    for (i, p) in Page::ALL.iter().enumerate() {
        assert_eq!(Page::from_number(i + 1), Some(*p));
        assert_eq!(p.next().prev(), *p);
    }
    assert_eq!(Page::from_number(0), None);
    assert_eq!(Page::from_number(9), None);
    assert_eq!(app.handle_key(ch('q')), Action::Quit);
    assert_eq!(app.handle_key(ch('+')), Action::Interval(2.0));
    assert_eq!(app.handle_key(ch('S')), Action::Snapshot);
    assert_eq!(app.handle_key(ch('p')), Action::Pause);
    assert!(app.paused);
    app.handle_key(ch('1'));
    assert_eq!(
        app.handle_key(ch('s')),
        Action::Snapshot,
        "s is the snapshot outside the requests page"
    );
    assert_eq!(app.handle_key(key(KeyCode::Esc)), Action::Quit);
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
                    let tab = format!(" {} {}", p.number(), p.name());
                    assert!(
                        text.contains(&tab),
                        "{name} {p:?} {w}x{h}: tab {tab:?}\n{text}"
                    );
                }
            }
        }
    }
}

#[test]
fn overview_content_and_full_sparkline_titles() {
    let app = app_with(LIVE_V2, true);
    let t = render_checked(&app, 170, 45);
    for s in [
        "White Whale",
        "rev a4421c3",
        "model DeepSeek V4.1 Flash",
        "uptime 1h09m",
        "CONNECTED",
        "key: test",
        "every 1.0s",
        " capacity ",
        "prefix RAM",
        "swap disk",
        "GPU1",
        "VRAM 93.4/95.6 GiB",
        " decode tok/s 100 · max 100 ",
        " prompt tok/s 100 · max 100 ",
        " context tok/s (est.) 0 · max 0 ",
        " prefix reuse tok/s 0 · max 0 ",
        "in flight 1",
        "TTFT",
        " requests · top 5 of 17",
        "last error none",
    ] {
        assert!(t.contains(s), "{s:?}\n{t}");
    }
    // The top-5 table: header plus five rows, the decoding row first.
    let rows: Vec<&str> = t.lines().filter(|l| l.contains("│req_")).collect();
    assert_eq!(rows.len(), 5, "{t}");
    assert!(rows[0].contains("decode"), "{t}");
}

#[test]
fn overview_drops_panels_in_priority_order_when_small() {
    let app = app_with(LIVE_V2, true);
    let t = render_checked(&app, 80, 24);
    assert!(t.contains("hidden at this size"), "{t}");
    assert!(t.contains("sparklines"), "sparklines go first\n{t}");
    assert!(t.contains(" now ") && t.contains("last error"), "{t}");
    let big = render_checked(&app, 170, 45);
    assert!(!big.contains("hidden at this size"), "{big}");
}

#[test]
fn requests_sort_cycle_and_details() {
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('2'));
    assert_eq!(app.req_sort, SortKey::Newest);
    let ctx = |a: &App| -> Vec<f64> {
        a.request_rows()
            .iter()
            .map(|r| r["context_tokens"].as_f64().unwrap())
            .collect()
    };
    let started: Vec<f64> = app
        .request_rows()
        .iter()
        .map(|r| r["started_at"].as_f64().unwrap())
        .collect();
    assert!(started.windows(2).all(|w| w[0] >= w[1]), "newest first");
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::Context);
    let c = ctx(&app);
    assert!(c.windows(2).all(|w| w[0] >= w[1]), "context desc: {c:?}");
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::TokS);
    let ts: Vec<f64> = app
        .request_rows()
        .iter()
        .map(|r| r["tok_s_recent"].as_f64().unwrap())
        .collect();
    assert!(ts.windows(2).all(|w| w[0] >= w[1]));
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::Ttft);
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::Phase);
    assert_eq!(app.request_rows()[0]["phase"], "decode");
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::Id);
    app.handle_key(ch('s'));
    assert_eq!(app.req_sort, SortKey::Newest);

    let t = render_checked(&app, 200, 60);
    for h in ui::REQ_COLS.iter().map(|(h, _)| *h) {
        assert!(t.contains(h), "header {h:?}\n{t}");
    }
    assert!(t.contains("sort newest first (s)"), "{t}");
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
    app.handle_key(ch('6'));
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
    app.handle_key(ch('7'));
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
    app.handle_key(ch('3'));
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
    app.page = Page::Overview;
    let t = render_checked(&app, 170, 45);
    assert!(
        t.contains("last error") && t.contains("request_errors.total +3"),
        "{t}"
    );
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
fn left_right_arrows_switch_pages_like_tab() {
    let mut app = app_with(LIVE_V2, true);
    for p in Page::ALL.iter().skip(1) {
        app.handle_key(key(KeyCode::Right));
        assert_eq!(app.page, *p, "Right = Tab");
    }
    app.handle_key(key(KeyCode::Right));
    assert_eq!(app.page, Page::Overview, "Right wraps after page 8");
    app.handle_key(key(KeyCode::Left));
    assert_eq!(app.page, Page::Errors, "Left wraps before page 1");
    app.handle_key(key(KeyCode::Left));
    assert_eq!(app.page, Page::Flags, "Left = Shift-Tab");
    // On the requests page the plain arrows switch pages too (sideways scroll needs Shift or Ctrl).
    app.handle_key(ch('2'));
    app.handle_key(key(KeyCode::Right));
    assert_eq!(app.page, Page::Steps);
    app.handle_key(key(KeyCode::Left));
    app.handle_key(key(KeyCode::Left));
    assert_eq!(app.page, Page::Overview);
    // Shift/Ctrl + arrows outside the requests page still switch pages.
    app.handle_key(key_mod(KeyCode::Right, KeyModifiers::SHIFT));
    assert_eq!(app.page, Page::Requests);
}

#[test]
fn up_down_home_end_page_keys_scroll_every_list() {
    // Requests: the selection.
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('2'));
    render_checked(&app, 120, 40);
    app.handle_key(key(KeyCode::Down));
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.req_sel, 2, "Down = j");
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.req_sel, 1, "Up = k");
    app.handle_key(key(KeyCode::End));
    assert_eq!(app.req_sel, 16, "End = G");
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.req_sel, 16, "clamped at the last row");
    app.handle_key(key(KeyCode::Home));
    assert_eq!(app.req_sel, 0, "Home = g");
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.req_sel, 0, "clamped at the first row");
    app.handle_key(key(KeyCode::PageDown));
    assert!(app.req_sel > 1, "PgDn moves one screen");
    app.handle_key(key(KeyCode::PageUp));
    assert_eq!(app.req_sel, 0);

    // Counters and flags: the scroll offset.
    for (page, n) in [(Page::Counters, '6'), (Page::Flags, '7')] {
        let mut app = app_with(LIVE_V2, true);
        app.handle_key(ch(n));
        assert_eq!(app.page, page);
        render_checked(&app, 120, 20);
        let pos = |a: &App| match page {
            Page::Counters => a.counter_scroll,
            _ => a.flag_scroll,
        };
        app.handle_key(key(KeyCode::Down));
        assert_eq!(pos(&app), 1, "{page:?}: Down");
        app.handle_key(key(KeyCode::Up));
        assert_eq!(pos(&app), 0, "{page:?}: Up");
        app.handle_key(key(KeyCode::End));
        let bottom = pos(&app);
        assert!(bottom > 1, "{page:?}: End");
        app.handle_key(ch('g'));
        app.handle_key(ch('G'));
        assert_eq!(pos(&app), bottom, "{page:?}: End = G");
        app.handle_key(key(KeyCode::Home));
        assert_eq!(pos(&app), 0, "{page:?}: Home");
        app.handle_key(key(KeyCode::PageDown));
        assert_eq!(pos(&app), app.viewport.get(), "{page:?}: PgDn");
        app.handle_key(key(KeyCode::PageUp));
        assert_eq!(pos(&app), 0, "{page:?}: PgUp");
    }

    // Section pages (steps): the page scroll, its range set while drawing.
    let mut app = app_with(LIVE_V2, true);
    app.handle_key(ch('3'));
    render_checked(&app, 120, 20);
    assert!(
        app.page_scroll_max.get() > 1,
        "steps page scrolls at 120x20"
    );
    app.handle_key(key(KeyCode::Down));
    assert_eq!(app.page_scroll, 1);
    app.handle_key(key(KeyCode::Up));
    assert_eq!(app.page_scroll, 0);
    app.handle_key(key(KeyCode::End));
    assert_eq!(app.page_scroll, app.page_scroll_max.get());
    app.handle_key(key(KeyCode::Home));
    assert_eq!(app.page_scroll, 0);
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
    app.page = Page::Requests;
    let t = render_checked(&app, 200, 60);
    for s in ["↑/↓ select", "Shift-←/→ columns", "←/→ 1-8 pages"] {
        assert!(t.contains(s), "{s}\n{t}");
    }
    app.page = Page::Steps;
    let t = render_checked(&app, 200, 60);
    assert!(
        t.contains("↑/↓ scroll") && t.contains("←/→ 1-8 pages"),
        "{t}"
    );
    app.handle_key(ch('?'));
    let t = render_checked(&app, 120, 40);
    for s in [
        "Tab, Shift-Tab, ← / →",
        "j / k, ↑ / ↓",
        "Shift or Ctrl + ← / →",
    ] {
        assert!(t.contains(s), "{s}\n{t}");
    }
    // Arrows do nothing while help is open; Esc still closes it.
    app.handle_key(key(KeyCode::Right));
    assert_eq!(app.page, Page::Steps);
    app.handle_key(key(KeyCode::Esc));
    assert!(!app.help);
    assert_eq!(
        app.handle_key(key(KeyCode::Esc)),
        Action::Quit,
        "Esc keeps its meaning"
    );
}
