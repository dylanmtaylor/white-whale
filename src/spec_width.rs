//! `DS4_SPEC_K_SOLO`: a learned-drafter width that depends on how many
//! sessions verify in a decode step (docs/spec-k-by-sessions-2026-12-06.md).
//!
//! `DS4_SPEC_K` (the configured width `K`) applies whenever two or more
//! sessions verify in the step. With `DS4_SPEC_K_SOLO=<k>` set, a step whose
//! batch holds exactly one verifying session drafts up to `k` positions
//! instead. Unset or `0` keeps `K` for every step, and nothing here prints,
//! counts or reports anything. Greedy verification is exact, so the width
//! changes only how many tokens a step commits, never which tokens.
use anyhow::{bail, Context, Result};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The drafter's proposal limit (`draft::propose_many`, the confidence head).
pub(crate) const MAX_WIDTH: usize = crate::draft::MAX_DRAFT_WIDTH;

/// The learned drafter's width rule for one boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpecWidth {
    /// `DS4_SPEC_K` (0 = no learned drafter).
    pub multi: usize,
    /// `DS4_SPEC_K_SOLO`; `None` when unset, `0`, or without a learned drafter.
    pub solo: Option<usize>,
}

impl SpecWidth {
    /// Parse `DS4_SPEC_K_SOLO` against the resolved `DS4_SPEC_K`.
    pub(crate) fn parse(multi: usize, solo: Option<&str>) -> Result<Self> {
        let solo = match solo {
            None => None,
            Some(text) => {
                let value = text
                    .trim()
                    .parse::<usize>()
                    .with_context(|| format!("invalid DS4_SPEC_K_SOLO {text:?}"))?;
                if value > MAX_WIDTH {
                    bail!("DS4_SPEC_K_SOLO must be 0 (off) or in 1..={MAX_WIDTH}");
                }
                // `DS4_DRAFTER=none`: no learned proposals to widen.
                (value > 0 && multi > 0).then_some(value)
            }
        };
        Ok(Self { multi, solo })
    }

    pub(crate) fn configured(multi: usize) -> Result<Self> {
        match std::env::var("DS4_SPEC_K_SOLO") {
            Ok(text) => Self::parse(multi, Some(&text)),
            Err(std::env::VarError::NotPresent) => Self::parse(multi, None),
            Err(e) => Err(e).context("invalid DS4_SPEC_K_SOLO"),
        }
    }

    /// The width for a step in which `verifying` sessions decode (sessions
    /// mid-prompt, suspended or finished are not counted).
    pub(crate) fn for_step(&self, verifying: usize) -> usize {
        match self.solo {
            Some(solo) if self.solo_step(verifying) => solo,
            _ => self.multi,
        }
    }

    /// Whether `for_step(verifying)` came from the solo rule.
    pub(crate) fn solo_step(&self, verifying: usize) -> bool {
        // Never widen a boot (or a test) without a learned drafter.
        self.solo.is_some() && self.multi > 0 && verifying == 1
    }

    /// The widest proposal this boot can draft: anything sized by the drafter
    /// width must hold this many positions.
    pub(crate) fn max(&self) -> usize {
        self.multi.max(self.solo.unwrap_or(0))
    }

    /// The boot line; `None` when the flag is off (the boot log is unchanged).
    pub(crate) fn boot_line(&self, requested: Option<&str>) -> Option<String> {
        match (self.solo, requested) {
            (Some(solo), _) => Some(format!(
                "speculation width: DS4_SPEC_K_SOLO={solo} when one session verifies in a step, \
                 DS4_SPEC_K={} when two or more do (drafter width up to {})",
                self.multi,
                self.max()
            )),
            (None, Some(text)) if text.trim() != "0" && self.multi == 0 => Some(format!(
                "speculation width: DS4_SPEC_K_SOLO={} ignored, no learned drafter",
                text.trim()
            )),
            _ => None,
        }
    }
}

/// The configured solo width (0 = off), published once at `Model::open`.
static SOLO_WIDTH: AtomicUsize = AtomicUsize::new(0);
static MULTI_WIDTH: AtomicUsize = AtomicUsize::new(0);
static SOLO_STEPS: AtomicU64 = AtomicU64::new(0);
static MULTI_STEPS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn publish(width: &SpecWidth) {
    SOLO_WIDTH.store(width.solo.unwrap_or(0), Relaxed);
    MULTI_WIDTH.store(width.multi, Relaxed);
}

/// The configured solo width, if the flag is on.
pub(crate) fn solo_width() -> Option<usize> {
    Some(SOLO_WIDTH.load(Relaxed)).filter(|&w| w > 0)
}

/// Count one decode step with `verifying` sessions (only with the flag on).
pub(crate) fn count_step(width: &SpecWidth, verifying: usize) {
    if !width.solo_step(1) || verifying == 0 {
        return;
    }
    if verifying == 1 {
        &SOLO_STEPS
    } else {
        &MULTI_STEPS
    }
    .fetch_add(1, Relaxed);
}

/// Drop the boot warm-up's steps.
pub(crate) fn reset() {
    SOLO_STEPS.store(0, Relaxed);
    MULTI_STEPS.store(0, Relaxed);
}

/// `/metrics` fields (flattened); present only with `DS4_SPEC_K_SOLO` on.
#[derive(Clone, Default, Debug, serde::Serialize)]
pub(crate) struct Stats {
    pub(crate) spec_k: usize,
    pub(crate) spec_k_solo: usize,
    /// Decode steps with one verifying session (the width was `spec_k_solo`;
    /// includes lookup-only and no-proposal steps).
    pub(crate) spec_k_solo_steps: u64,
    /// Decode steps with two or more verifying sessions (the width was `spec_k`).
    pub(crate) spec_k_multi_steps: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    solo_width().map(|solo| Stats {
        spec_k: MULTI_WIDTH.load(Relaxed),
        spec_k_solo: solo,
        spec_k_solo_steps: SOLO_STEPS.load(Relaxed),
        spec_k_multi_steps: MULTI_STEPS.load(Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_or_zero_keeps_k_for_every_step() {
        for raw in [None, Some("0"), Some(" 0 ")] {
            let w = SpecWidth::parse(7, raw).unwrap();
            assert_eq!(
                w,
                SpecWidth {
                    multi: 7,
                    solo: None
                }
            );
            for verifying in 0..=6 {
                assert_eq!(w.for_step(verifying), 7, "{raw:?} at {verifying}");
                assert!(!w.solo_step(verifying));
            }
            assert_eq!(w.max(), 7);
            assert_eq!(w.boot_line(raw), None);
        }
    }

    #[test]
    fn one_verifying_session_gets_the_solo_width() {
        let w = SpecWidth::parse(7, Some("9")).unwrap();
        assert_eq!(w.for_step(1), 9);
        assert!(w.solo_step(1));
        for verifying in [0, 2, 3, 6, 32] {
            assert_eq!(w.for_step(verifying), 7, "{verifying} sessions");
            assert!(!w.solo_step(verifying));
        }
        // A narrower solo width is allowed too.
        let narrow = SpecWidth::parse(7, Some("5")).unwrap();
        assert_eq!((narrow.for_step(1), narrow.for_step(2)), (5, 7));
    }

    #[test]
    fn sizing_covers_the_wider_of_the_two_widths() {
        assert_eq!(SpecWidth::parse(7, Some("9")).unwrap().max(), 9);
        assert_eq!(SpecWidth::parse(7, Some("5")).unwrap().max(), 7);
        assert_eq!(SpecWidth::parse(5, Some("16")).unwrap().max(), MAX_WIDTH);
        for solo in 1..=MAX_WIDTH {
            let w = SpecWidth::parse(7, Some(&solo.to_string())).unwrap();
            assert!(w.max() >= w.for_step(1) && w.max() >= w.for_step(2));
            assert!(w.max() <= MAX_WIDTH);
        }
    }

    #[test]
    fn the_rule_follows_the_current_spec_k() {
        // `Model` keeps only the solo width and rebuilds the rule from its
        // current `spec_k` every step (a test may lower `spec_k`).
        let solo = SpecWidth::parse(7, Some("9")).unwrap().solo;
        let lowered = SpecWidth { multi: 4, solo };
        assert_eq!((lowered.for_step(1), lowered.for_step(2)), (9, 4));
        let off = SpecWidth { multi: 0, solo };
        assert_eq!((off.for_step(1), off.for_step(2)), (0, 0));
        assert!(!off.solo_step(1));
    }

    #[test]
    fn parser_rejects_bad_values() {
        for bad in ["17", "100", "-1", "nine", "", "9.0", "0x9"] {
            assert!(SpecWidth::parse(7, Some(bad)).is_err(), "{bad:?} accepted");
        }
    }

    #[test]
    fn no_learned_drafter_ignores_the_solo_width() {
        let w = SpecWidth::parse(0, Some("9")).unwrap();
        assert_eq!(
            w,
            SpecWidth {
                multi: 0,
                solo: None
            }
        );
        assert_eq!((w.for_step(1), w.for_step(2)), (0, 0));
        assert!(w.boot_line(Some("9")).unwrap().contains("ignored"));
    }

    #[test]
    fn boot_line_names_both_widths() {
        let line = SpecWidth::parse(7, Some("9"))
            .unwrap()
            .boot_line(Some("9"))
            .unwrap();
        assert!(
            line.contains("DS4_SPEC_K_SOLO=9") && line.contains("DS4_SPEC_K=7"),
            "{line}"
        );
    }
}
