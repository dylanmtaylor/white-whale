//! Boot progress: how far the boot is, as a percentage of the expected boot time.
//!
//! - The boot is a fixed sequence of steps ([`Step`]); each carries a weight, its share of a
//!   production boot's wall time (measured 2026-12-16 on the workstation, 1214 pack: 86 s from the
//!   bind to serving), so the percentage moves roughly linearly in time.
//! - Steps with work units (experts, tokens) advance inside the step; a step the boot does not run
//!   (no cold plan, no hot pin, no warm-up) is skipped and its weight leaves the total, so the
//!   percentage only ever moves forward.
//! - The log gets one `boot: N% (...)` line per 5 %, at most one every 2 s, plus the first line and
//!   the 100 % line. `GET /health` while starting carries the same number (`progress`, `step`).
//! - Only a serving boot arms the tracker ([`start`]); every call is a no-op otherwise (`infer`,
//!   `bench`, GPU tests that open the model).

use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The boot steps, in boot order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// Pack check, tokenizer, weight mapping and the runtime settings, up to the cold plan.
    Weights,
    /// `WW_COLD_PLAN`: pinned host copies of the cold experts.
    ColdPlan,
    /// `WW_HOT_PIN`: every other expert uploaded into its device slots.
    HotSet,
    /// Dense contexts, hop fusion, embedding table, prefix tier, serve settings.
    Runtime,
    /// `WW_WARMUP`: the synthetic boot prompt.
    WarmPrompt,
    /// `WW_WARMUP_DECODE`: the single-session decode and the concurrent wave.
    WarmDecode,
}

const STEPS: [Step; 6] =
    [Step::Weights, Step::ColdPlan, Step::HotSet, Step::Runtime, Step::WarmPrompt, Step::WarmDecode];

impl Step {
    /// The name in the log line and in `/health` `step`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::ColdPlan => "cold plan",
            Self::HotSet => "hot set",
            Self::Runtime => "runtime",
            Self::WarmPrompt => "warm-up prompt",
            Self::WarmDecode => "warm-up decode",
        }
    }
    /// Share of the boot in percent (sums to 100). Production boot of 2026-12-16 (86.2 s from the
    /// bind to serving): weights 2.9 s, cold plan 22.0 s (4,900 experts), hot set 39.5 s (10,460
    /// experts), runtime 0.9 s, warm-up prompt 16.4 s (24,776 tokens), warm-up decode 4.4 s.
    fn weight(self) -> u32 {
        match self {
            Self::Weights => 3,
            Self::ColdPlan => 26,
            Self::HotSet => 46,
            Self::Runtime => 1,
            Self::WarmPrompt => 19,
            Self::WarmDecode => 5,
        }
    }
    /// The unit of the step's count in the log line; empty = no count shown.
    fn unit(self) -> &'static str {
        match self {
            Self::ColdPlan | Self::HotSet => "experts",
            Self::WarmPrompt => "tokens",
            _ => "",
        }
    }
    fn index(self) -> usize {
        STEPS.iter().position(|&s| s == self).expect("listed")
    }
}

/// A log line every 5 %.
const LOG_STEP: u32 = 5;
/// At most one log line per this interval (the first and the 100 % line excepted).
const LOG_MIN_GAP: Duration = Duration::from_secs(2);

/// The progress accounting; the clock is passed in, so tests drive it.
#[derive(Debug)]
pub struct Tracker {
    started: Instant,
    current: usize,
    skipped: [bool; STEPS.len()],
    done: u64,
    total: u64,
    /// The highest fraction reported so far (the percentage never moves back).
    reached: f64,
    last_log: Option<(u32, Instant)>,
    finished: bool,
}

impl Tracker {
    /// A boot starting at `now` in the first step.
    pub fn new(now: Instant) -> Self {
        Self {
            started: now,
            current: 0,
            skipped: [false; STEPS.len()],
            done: 0,
            total: 0,
            reached: 0.0,
            last_log: None,
            finished: false,
        }
    }

    fn fraction_now(&self) -> f64 {
        if self.finished {
            return 1.0;
        }
        let live = |i: usize| !self.skipped[i];
        let total: u32 = (0..STEPS.len()).filter(|&i| live(i)).map(|i| STEPS[i].weight()).sum();
        let before: u32 = (0..self.current).filter(|&i| live(i)).map(|i| STEPS[i].weight()).sum();
        let within = if self.total == 0 { 0.0 } else { (self.done.min(self.total) as f64) / self.total as f64 };
        let f = (f64::from(before) + f64::from(STEPS[self.current].weight()) * within) / f64::from(total.max(1));
        f.clamp(0.0, 1.0)
    }

    /// Progress in [0, 1]; below 1 until `finish`.
    pub fn fraction(&self) -> f64 {
        self.reached
    }

    /// Progress as a whole percentage: 0–99 while booting, 100 once finished.
    pub fn percent(&self) -> u32 {
        if self.finished {
            100
        } else {
            ((self.reached * 100.0).floor() as u32).min(99)
        }
    }

    /// The current step's name (`ready` once finished).
    pub fn step(&self) -> &'static str {
        if self.finished {
            "ready"
        } else {
            STEPS[self.current].name()
        }
    }

    fn update(&mut self) {
        self.reached = self.reached.max(self.fraction_now());
    }

    /// Enter `step` with `total` work units (0 = no count). Steps between the current one and
    /// `step` were not run and are skipped. A step before the current one is ignored (no going
    /// back). Returns the log line, if one is due.
    pub fn begin(&mut self, step: Step, total: u64, now: Instant) -> Option<String> {
        let i = step.index();
        if self.finished || i <= self.current {
            return None;
        }
        for s in self.current + 1..i {
            self.skipped[s] = true;
        }
        self.current = i;
        self.done = 0;
        self.total = total;
        self.update();
        self.line_if_due(now)
    }

    /// `done` of the current step's work units are finished (ignored for another step and when
    /// smaller than before). Returns the log line, if one is due.
    pub fn set(&mut self, step: Step, done: u64, now: Instant) -> Option<String> {
        if self.finished || step.index() != self.current || done <= self.done {
            return None;
        }
        self.done = done;
        self.update();
        self.line_if_due(now)
    }

    /// The boot is done: the 100 % line (once).
    pub fn finish(&mut self, now: Instant) -> Option<String> {
        if self.finished {
            return None;
        }
        self.finished = true;
        self.reached = 1.0;
        self.last_log = Some((100, now));
        Some(format!("boot: 100% (ready, {} s)", secs(now.saturating_duration_since(self.started))))
    }

    /// The first line (at `start`), and then one per 5 % at most every 2 s.
    fn line_if_due(&mut self, now: Instant) -> Option<String> {
        let p = self.percent();
        let due = match self.last_log {
            None => true,
            Some((last, at)) => p / LOG_STEP > last / LOG_STEP && now.saturating_duration_since(at) >= LOG_MIN_GAP,
        };
        if !due {
            return None;
        }
        self.last_log = Some((p, now));
        Some(self.line(now))
    }

    /// `boot: 35% (hot set 3,680/10,460 experts, 41 s, about 70 s left)`.
    pub fn line(&self, now: Instant) -> String {
        let step = STEPS[self.current];
        let mut detail = step.name().to_string();
        if self.total > 0 && !step.unit().is_empty() {
            detail = format!("{detail} {}/{} {}", thousands(self.done.min(self.total)), thousands(self.total), step.unit());
        }
        let elapsed = now.saturating_duration_since(self.started);
        let f = self.fraction();
        let eta = if f >= 0.01 {
            let left = elapsed.as_secs_f64() * (1.0 - f) / f;
            format!(", about {} s left", left.round() as u64)
        } else {
            String::new()
        };
        format!("boot: {}% ({detail}, {} s{eta})", self.percent(), secs(elapsed))
    }
}

fn secs(d: Duration) -> u64 {
    d.as_secs_f64().round() as u64
}

/// `10460` -> `10,460`.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

static GLOBAL: Mutex<Option<Tracker>> = Mutex::new(None);

fn with(f: impl FnOnce(&mut Tracker, Instant) -> Option<String>) {
    let line = {
        let mut g = GLOBAL.lock().unwrap_or_else(PoisonError::into_inner);
        match g.as_mut() {
            Some(t) => f(t, Instant::now()),
            None => None,
        }
    };
    if let Some(line) = line {
        eprintln!("{line}");
    }
}

/// Arm the tracker for a serving boot (the first step begins now) and log the first line.
pub fn start() {
    let now = Instant::now();
    let mut t = Tracker::new(now);
    let line = t.line_if_due(now);
    *GLOBAL.lock().unwrap_or_else(PoisonError::into_inner) = Some(t);
    if let Some(line) = line {
        eprintln!("{line}");
    }
}

/// Enter `step` with `total` work units (no-op unless armed).
pub fn begin(step: Step, total: u64) {
    with(|t, now| t.begin(step, total, now));
}

/// `done` work units of `step` are finished (no-op unless armed).
pub fn set(step: Step, done: u64) {
    with(|t, now| t.set(step, done, now));
}

/// The boot is done: the 100 % line (no-op unless armed).
pub fn finish() {
    with(|t, now| t.finish(now));
}

/// `(percent, step)` for `GET /health` while starting; `None` when no serving boot armed it.
pub fn snapshot() -> Option<(u32, &'static str)> {
    GLOBAL.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(|t| (t.percent(), t.step()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(t0: Instant, s: f64) -> Instant {
        t0 + Duration::from_secs_f64(s)
    }

    #[test]
    fn weights_sum_to_100() {
        assert_eq!(STEPS.iter().map(|s| s.weight()).sum::<u32>(), 100);
    }

    /// The production boot's shape: a log line per 5 %, never two within 2 s, monotonic, 100 at the end.
    #[test]
    fn a_simulated_production_boot_logs_every_5_percent_and_reaches_100() {
        let t0 = Instant::now();
        let mut t = Tracker::new(t0);
        let mut lines = vec![t.line_if_due(t0).expect("first line")];
        let mut times = vec![0.0];
        let mut last = 0;
        let mut push = |line: Option<String>, s: f64, t: &Tracker| {
            assert!(t.percent() >= last, "monotonic");
            last = t.percent();
            if let Some(l) = line {
                lines.push(l);
                times.push(s);
            }
        };
        push(t.begin(Step::ColdPlan, 4900, at(t0, 3.0)), 3.0, &t);
        for layer in 1..=40u64 {
            let s = 3.0 + 22.0 * layer as f64 / 40.0;
            push(t.set(Step::ColdPlan, layer * 4900 / 40, at(t0, s)), s, &t);
        }
        push(t.begin(Step::HotSet, 10460, at(t0, 25.0)), 25.0, &t);
        for e in 1..=10460u64 {
            let s = 25.0 + 39.5 * e as f64 / 10460.0;
            push(t.set(Step::HotSet, e, at(t0, s)), s, &t);
        }
        push(t.begin(Step::Runtime, 0, at(t0, 64.5)), 64.5, &t);
        push(t.begin(Step::WarmPrompt, 24776, at(t0, 65.4)), 65.4, &t);
        for (done, s) in [(12288, 76.0), (24576, 80.5), (24776, 81.8)] {
            push(t.set(Step::WarmPrompt, done, at(t0, s)), s, &t);
        }
        push(t.begin(Step::WarmDecode, 5, at(t0, 81.8)), 81.8, &t);
        push(t.set(Step::WarmDecode, 1, at(t0, 82.8)), 82.8, &t);
        push(t.set(Step::WarmDecode, 5, at(t0, 86.2)), 86.2, &t);
        push(t.finish(at(t0, 86.2)), 86.2, &t);
        // `cargo test boot_progress -- --nocapture` shows the simulated boot's log.
        eprintln!("{}", lines.join("\n"));
        assert_eq!(lines.first().unwrap(), "boot: 0% (weights, 0 s)");
        assert_eq!(lines.last().unwrap(), "boot: 100% (ready, 86 s)");
        for w in times.windows(2).take(times.len() - 2) {
            assert!(w[1] - w[0] >= 2.0, "{times:?}");
        }
        // Weighted by time: the percentage tracks wall time within a few points.
        for l in &lines[1..lines.len() - 1] {
            let p: f64 = l["boot: ".len()..l.find('%').unwrap()].parse().unwrap();
            let s: f64 = l.split(", ").nth(1).unwrap().trim_end_matches(" s").parse().unwrap();
            assert!((p - 100.0 * s / 86.2).abs() < 6.0, "{l}");
        }
        assert!(lines.iter().any(|l| l.starts_with("boot: 35% (hot set ") && l.contains("/10,460 experts, ")), "{lines:#?}");
        assert!(lines.len() >= 18 && lines.len() <= 22, "{lines:#?}");
        assert_eq!((t.percent(), t.step()), (100, "ready"));
    }

    /// 5 % crossed twice within 2 s: one line; the next due line comes once 2 s passed.
    #[test]
    fn lines_are_throttled_to_one_per_2_s() {
        let t0 = Instant::now();
        let mut t = Tracker::new(t0);
        assert!(t.line_if_due(t0).is_some());
        assert!(t.begin(Step::ColdPlan, 100, at(t0, 0.5)).is_none(), "3 %: no 5 % crossed");
        assert!(t.set(Step::ColdPlan, 50, at(t0, 1.0)).is_none(), "16 % within 2 s of the first line");
        let l = t.set(Step::ColdPlan, 60, at(t0, 3.0)).expect("2 s passed, 5 % crossed");
        assert_eq!(l, "boot: 18% (cold plan 60/100 experts, 3 s, about 13 s left)");
        assert!(t.set(Step::ColdPlan, 80, at(t0, 3.5)).is_none(), "within 2 s");
        assert!(t.set(Step::ColdPlan, 81, at(t0, 5.1)).is_some());
        assert!(t.set(Step::ColdPlan, 82, at(t0, 7.6)).is_none(), "no new 5 % step");
    }

    /// Skipped steps leave the total: the percentage jumps forward, never back; an earlier step
    /// (a second `Model::open`) and a stale count are ignored.
    #[test]
    fn skipped_steps_move_forward_and_late_calls_are_ignored() {
        let t0 = Instant::now();
        let mut t = Tracker::new(t0);
        t.begin(Step::Runtime, 0, at(t0, 3.0));
        // No cold plan, no hot set: weights 3 of 28 remaining.
        assert_eq!(t.percent(), 10);
        assert_eq!(t.step(), "runtime");
        let before = t.percent();
        assert!(t.begin(Step::ColdPlan, 4900, at(t0, 4.0)).is_none());
        assert!(t.set(Step::HotSet, 5, at(t0, 4.0)).is_none());
        assert_eq!((t.percent(), t.step()), (before, "runtime"));
        t.begin(Step::WarmPrompt, 100, at(t0, 5.0));
        t.set(Step::WarmPrompt, 50, at(t0, 6.0));
        let p = t.percent();
        assert!(t.set(Step::WarmPrompt, 40, at(t0, 7.0)).is_none());
        assert_eq!(t.percent(), p);
        // No warm-up decode: finish from the prompt step.
        assert_eq!(t.finish(at(t0, 8.0)).as_deref(), Some("boot: 100% (ready, 8 s)"));
        assert!(t.finish(at(t0, 9.0)).is_none());
        assert!(t.begin(Step::WarmDecode, 5, at(t0, 9.0)).is_none());
        assert_eq!(t.percent(), 100);
    }

    #[test]
    fn counts_beyond_the_total_stay_below_100_until_finish() {
        let t0 = Instant::now();
        let mut t = Tracker::new(t0);
        t.begin(Step::WarmDecode, 5, at(t0, 1.0));
        t.set(Step::WarmDecode, 50, at(t0, 2.0));
        assert_eq!(t.percent(), 99);
        assert_eq!(t.finish(at(t0, 3.0)).as_deref(), Some("boot: 100% (ready, 3 s)"));
    }

    #[test]
    fn thousands_separators() {
        assert_eq!(thousands(0), "0");
        assert_eq!(thousands(999), "999");
        assert_eq!(thousands(10460), "10,460");
        assert_eq!(thousands(1234567), "1,234,567");
    }
}
