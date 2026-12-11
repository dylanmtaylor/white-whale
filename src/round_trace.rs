//! `WW_CONFIDENCE_TRACE=1`: one `draft-confidence` line per verified decode
//! round (learned, lookup or target-only), attributed to its session, step
//! and round so a multi-session trace can be replayed per session on the CPU
//! (`benchmarks/harness/analysis/confidence_replay.py`). Off by default: no
//! counter moves and nothing prints. Every field is a host value the decode
//! path already holds (the confidence curve is the gate's own read-back), so
//! tracing adds log output but no device synchronisation.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

pub(crate) fn enabled() -> bool {
    // A runtime override (`POST /admin/flags`; idle engines only, so every
    // session admitted after it gets a trace id) wins over the boot value.
    if let Some(on) = crate::runtime_flags::CONFIDENCE_TRACE.flag() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::env::var_os("WW_CONFIDENCE_TRACE").is_some_and(|v| v == "1"))
}

/// Trace id of a new session (1, 2, ...; 0 when tracing is off).
pub(super) fn next_session() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    if enabled() {
        NEXT.fetch_add(1, Relaxed)
    } else {
        0
    }
}

/// Index of a decode step that verifies at least one session (0, 1, ...).
pub(super) fn next_step() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    NEXT.fetch_add(1, Relaxed)
}

/// What the step planner knows about a round (`DecodePlan::trace`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StepInfo {
    pub step: u64,
    /// Sessions verifying in this step (1 = solo width and solo threshold).
    pub sessions: usize,
    /// Learned width in force for this session this step (`min(K, remaining)`);
    /// the width the DSpark block was drafted at for learned rounds.
    pub width: usize,
    pub solo: bool,
}

/// The fields after `scores=` (`session` .. `committed`).
pub(super) struct Round<'a> {
    pub session: u64,
    pub round: u64,
    pub source: &'a str,
    pub pos: usize,
    pub prompt: usize,
    pub committed: &'a [u32],
}

/// The trace line. The first three fields keep the pre-2026-12-07 layout
/// (`kept`, `accepted`, `scores`), so older parsers still read it; lookup and
/// target rounds print `scores=[]`. With `WW_CONFIDENCE_POLICY[_SOLO]` set,
/// ` policy=SOLO/MULTI` (replay notation) follows `committed`; without it the
/// line is unchanged.
pub(super) fn line(
    kept: usize,
    accepted: usize,
    scores: Option<&[f32]>,
    info: &StepInfo,
    round: &Round<'_>,
    policy: Option<&str>,
) -> String {
    let mut text = format!(
        "draft-confidence kept={kept} accepted={accepted} scores={:?} session={} step={} round={} source={} width={} sessions={} solo={} pos={} prompt={} committed={:?}",
        scores.unwrap_or(&[]),
        round.session,
        info.step,
        round.round,
        round.source,
        info.width,
        info.sessions,
        u8::from(info.solo),
        round.pos,
        round.prompt,
        round.committed,
    );
    if let Some(policy) = policy {
        text.push_str(" policy=");
        text.push_str(policy);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_keeps_the_legacy_prefix_and_appends_attribution() {
        let info = StepInfo {
            step: 41,
            sessions: 6,
            width: 7,
            solo: false,
        };
        let round = Round {
            session: 3,
            round: 17,
            source: "learned",
            pos: 404_200,
            prompt: 404_151,
            committed: &[11, 12, 13],
        };
        let scores = [0.9_f32, 0.75, 0.125, 0.5, 0.3, 0.2, 0.1];
        let text = line(7, 2, Some(&scores), &info, &round, None);
        assert_eq!(
            text,
            "draft-confidence kept=7 accepted=2 scores=[0.9, 0.75, 0.125, 0.5, 0.3, 0.2, 0.1] session=3 step=41 round=17 source=learned width=7 sessions=6 solo=0 pos=404200 prompt=404151 committed=[11, 12, 13]"
        );
        // The pre-2026-12-07 line, as `DraftState::report_confidence` printed it.
        let legacy = format!(
            "draft-confidence kept=7 accepted=2 scores={:?}",
            scores.to_vec()
        );
        assert!(text.starts_with(&legacy));
        let lookup = Round {
            source: "lookup",
            ..round
        };
        let info = StepInfo {
            solo: true,
            sessions: 1,
            ..info
        };
        assert_eq!(
            line(48, 39, None, &info, &lookup, None),
            "draft-confidence kept=48 accepted=39 scores=[] session=3 step=41 round=17 source=lookup width=7 sessions=1 solo=1 pos=404200 prompt=404151 committed=[11, 12, 13]"
        );
    }

    #[test]
    fn policy_name_follows_committed() {
        let info = StepInfo {
            step: 2,
            sessions: 1,
            width: 2,
            solo: true,
        };
        let round = Round {
            session: 1,
            round: 0,
            source: "learned",
            pos: 10,
            prompt: 8,
            committed: &[5],
        };
        assert_eq!(
            line(1, 0, Some(&[0.6, 0.3]), &info, &round, Some("survival:0.25/fixed:0.5")),
            "draft-confidence kept=1 accepted=0 scores=[0.6, 0.3] session=1 step=2 round=0 source=learned width=2 sessions=1 solo=1 pos=10 prompt=8 committed=[5] policy=survival:0.25/fixed:0.5"
        );
    }

    #[test]
    fn counters_stay_at_zero_when_off() {
        // The test environment never sets WW_CONFIDENCE_TRACE (the lock keeps
        // the runtime flag tests' overrides out).
        let _g = crate::runtime_flags::test_lock();
        if !enabled() {
            assert_eq!(next_session(), 0);
            assert_eq!(next_session(), 0);
        }
    }
}
