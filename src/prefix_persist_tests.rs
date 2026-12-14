//! The persist pool (src/prefix_persist.rs, review P6). CPU only.
use super::*;
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(120);
    while !cond() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A persist that blocks until its sender sends (or drops), then reports its id.
fn gated(id: usize, ran: mpsc::Sender<usize>) -> (mpsc::Sender<()>, impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel::<()>();
    (tx, move || {
        let _ = rx.recv();
        let _ = ran.send(id);
    })
}

const L: Limits = Limits { threads: 2, queue: 3, bytes: 1000 };

/// The queue bound and the byte budget are respected, a refused persist is
/// counted, and each finished persist releases its count and bytes.
#[test]
fn the_persist_queue_and_budget_are_bounded_and_released() {
    let mut p = Persister::default();
    let (ran_tx, ran) = mpsc::channel();
    let refused = stats::refused();
    let mut gates = vec![];
    for id in 0..3 {
        let (go, job) = gated(id, ran_tx.clone());
        assert!(p.submit(300, L, job).is_some(), "persist {id} fits");
        gates.push(go);
    }
    assert_eq!(p.counts().0, 3);
    assert_eq!(p.counts().1, 900);
    assert!(p.counts().2 <= L.threads, "at most {} workers", L.threads);
    // The queue is full: refused and counted, never run.
    assert!(p.submit(1, L, || panic!("a refused persist ran")).is_none());
    assert!(stats::refused() >= refused + 1);
    // One finishes: its count and bytes are released.
    gates.remove(0).send(()).unwrap();
    assert_eq!(ran.recv_timeout(Duration::from_secs(120)).unwrap(), 0);
    until("the first persist's release", || p.counts().0 == 2);
    assert_eq!(p.counts().1, 600);
    // The byte budget: 600 + 500 > 1000 is refused; 600 + 400 fits.
    assert!(p.submit(500, L, || panic!("an over-budget persist ran")).is_none());
    assert!(stats::refused() >= refused + 2);
    let (go, job) = gated(3, ran_tx.clone());
    assert!(p.submit(400, L, job).is_some());
    gates.push(go);
    assert_eq!(p.counts().1, 1000);
    for g in gates {
        g.send(()).unwrap();
    }
    p.finish();
    assert_eq!(p.counts(), (0, 0, 0));
    let mut ids: Vec<usize> = ran.try_iter().collect();
    ids.sort();
    assert_eq!(ids, [1, 2, 3]);
}

/// One image larger than the whole budget is accepted when nothing else is
/// pending (never refused for good); a panicking persist releases its
/// accounting and the pool keeps working.
#[test]
fn a_large_image_alone_is_accepted_and_a_panic_releases_its_slot() {
    let mut p = Persister::default();
    let done = p.submit(5000, L, || {}).expect("alone, over the budget");
    let _ = done.recv_timeout(Duration::from_secs(120));
    until("the large persist", || p.counts().0 == 0);
    let done = p.submit(10, L, || panic!("injected persist panic")).expect("accepted");
    let _ = done.recv_timeout(Duration::from_secs(120));
    until("the panicked persist's release", || p.counts().0 == 0);
    assert_eq!(p.counts().1, 0);
    let (tx, rx) = mpsc::channel();
    p.submit(10, L, move || tx.send(7).unwrap()).expect("accepted after a panic");
    assert_eq!(rx.recv_timeout(Duration::from_secs(120)).unwrap(), 7);
    p.finish();
}

/// The parsers behind the three persist bounds and `WW_PREFIX_DISK_TOUCH_S`.
#[test]
fn persist_flags_parse_strictly() {
    assert_eq!(parse_threads(None).unwrap(), 2);
    assert_eq!(parse_queue(Some("")).unwrap(), 8);
    assert_eq!(parse_mib(None).unwrap(), 2048);
    assert_eq!(parse_touch_s(None).unwrap(), 60);
    assert_eq!(parse_touch_s(Some("0")).unwrap(), 0);
    assert_eq!(parse_threads(Some("8")).unwrap(), 8);
    for bad in ["0", "9", "02", "+1", "x", "-1"] {
        assert!(parse_threads(Some(bad)).is_err() && !valid_threads(bad), "{bad}");
    }
    for bad in ["0", "65", "08"] {
        assert!(parse_queue(Some(bad)).is_err() && !valid_queue(bad), "{bad}");
    }
    for bad in ["0", "1048577", "1.5"] {
        assert!(parse_mib(Some(bad)).is_err() && !valid_mib(bad), "{bad}");
    }
    for bad in ["86401", "00", "on"] {
        assert!(parse_touch_s(Some(bad)).is_err() && !valid_touch_s(bad), "{bad}");
    }
    assert!(valid_touch_s("0") && valid_mib("4097") && valid_queue("64"));
}
