//! Dashboard wall-clock times in the machine's local zone (`TZ`, else `/etc/localtime`), the offset shown in
//! page 9's events title and "last sample"; `--json` keeps unix ms. One test: it changes `TZ` for the whole
//! process, so it lives in its own test binary and runs the zones one after the other.
use serde_json::Value;
use std::time::{Duration, Instant};
use ww_top::app::{App, Page};
use ww_top::client::{GpuState, Health, Sample, Status};
use ww_top::ui;

const LIVE_V2: &str = include_str!("fixtures/metrics-v2-live.json");

/// 2026-12-12 08:32:10 UTC.
const AT: u128 = 1_797_064_330_000;

fn sample(m: &Value, at: Instant, unix_ms: u128) -> Sample {
    Sample {
        at,
        unix_ms,
        status: Status::Ok,
        metrics: Some(m.clone()),
        flags: None,
        model: Some("DeepSeek V4.1 Flash".into()),
        gpus: GpuState::Disabled,
        health: Some(Health {
            code: Some(200),
            ms: 0.4,
            error: None,
            via_metrics: false,
            starting: None,
        }),
    }
}

/// Page 9 with one error event at `AT`.
fn errors_page() -> String {
    let m: Value = serde_json::from_str(LIVE_V2).unwrap();
    let mut app = App::new("http://127.0.0.1:8001".into(), "key: test".into(), 1.0, false);
    let t0 = Instant::now();
    app.push(sample(&m, t0, AT - 1000));
    let mut m2 = m.clone();
    let errs = m2["request_errors"]["total"].as_f64().unwrap_or(0.0);
    m2["request_errors"]["total"] = (errs + 3.0).into();
    app.push(sample(&m2, t0 + Duration::from_secs(1), AT));
    app.page = Page::Errors;
    ui::render_text(&app, 170, 45)
}

fn set_tz(tz: &str) {
    // SAFETY: the only test in this binary; nothing else reads the environment concurrently.
    unsafe { std::env::set_var("TZ", tz) };
}

#[test]
fn local_times_follow_tz() {
    set_tz("America/Los_Angeles");
    let l = ui::local_time(AT);
    assert_eq!((l.hour, l.min, l.sec), (0, 32, 10));
    assert_eq!(l.offset(), "UTC\u{2212}08:00");
    assert_eq!(l.abbr, "PST");
    assert_eq!(l.hms_zone(), "00:32:10 PST");
    assert_eq!(ui::fmt_hms(AT), "00:32:10");
    let t = errors_page();
    assert!(t.contains("(local, UTC\u{2212}08:00)"), "{t}");
    assert!(
        t.lines()
            .any(|l| l.contains("last sample") && l.contains("00:32:10 PST (UTC\u{2212}08:00)")),
        "{t}"
    );
    assert!(
        t.lines().any(|l| l.contains("last error") && l.contains("00:32:10 PST request_errors")),
        "{t}"
    );
    assert!(t.contains("00:32:10 ERROR"), "events timeline: {t}");
    assert!(!t.contains("08:32:10"), "no UTC clock: {t}");
    // Summer time: the offset follows the date, not the process start.
    assert_eq!(ui::local_time(AT - 180 * 86_400_000).offset(), "UTC\u{2212}07:00");

    set_tz("UTC");
    let l = ui::local_time(AT);
    assert_eq!((l.hour, l.min, l.sec), (8, 32, 10));
    assert_eq!(l.offset(), "UTC+00:00");
    let t = errors_page();
    assert!(t.contains("(local, UTC+00:00)"), "{t}");
    assert!(t.contains("08:32:10 UTC (UTC+00:00)"), "{t}");
    assert!(t.contains("08:32:10 ERROR"), "{t}");

    // A half-hour zone.
    set_tz("Asia/Kolkata");
    assert_eq!(ui::local_time(AT).offset(), "UTC+05:30");
    assert_eq!(ui::fmt_hms(AT), "14:02:10");

    // Machine-readable output keeps unix ms whatever the zone.
    let m: Value = serde_json::from_str(LIVE_V2).unwrap();
    let mut app = App::new("http://127.0.0.1:8001".into(), "key: test".into(), 1.0, false);
    app.push(sample(&m, Instant::now(), AT));
    assert_eq!(app.snapshot()["unix_ms"], AT as u64);
    assert!(ww_top::app::csv_row(&app).starts_with(&format!("{AT},")));
}
