use super::*;
use anyhow::Result;

const ON: Option<SkipConfig> = Some(SkipConfig { after: 4, probe_every: 8 });

#[test]
fn parsers_accept_the_documented_values_only() {
    assert_eq!(parse_min_chain(None), Ok(0));
    assert_eq!(parse_min_chain(Some("")), Ok(0));
    assert_eq!(parse_min_chain(Some("0")), Ok(0));
    assert_eq!(parse_min_chain(Some("2")), Ok(2));
    for bad in ["3", "-1", " 1", "1.0", "one"] {
        assert!(parse_min_chain(Some(bad)).is_err(), "{bad:?}");
    }
    assert_eq!(parse_count("X", None, 4), Ok(4));
    assert_eq!(parse_count("X", Some("64"), 4), Ok(64));
    assert_eq!(parse_count("X", Some("1"), 4), Ok(1));
    for bad in ["0", "65", "+1", "01x", "100", " 4", "4097"] {
        assert!(parse_count("X", Some(bad), 4).is_err(), "{bad:?}");
    }
    assert_eq!(parse_switch("X", Some("1")), Ok(true));
    assert_eq!(parse_switch("X", Some("0")), Ok(false));
    assert!(parse_switch("X", Some("2")).is_err());
}

/// The shared hook: the min chain applies only to solo rounds the gate
/// emptied, never when the tree fires, and never widens past the draft.
#[test]
fn gated_action_is_exclusive_between_tree_and_min_chain() {
    for keep in 0..3 {
        for width in 0..4 {
            for solo in [false, true] {
                for tree in [false, true] {
                    for n in 0..=MAX_MIN_CHAIN {
                        let a = gated_action(keep, width, solo, tree, n);
                        let gated_empty = keep == 0 && solo && width > 0;
                        match a {
                            GatedAction::Keep(k) => {
                                assert_eq!(k, keep);
                                assert!(!gated_empty || (!tree && n == 0));
                            }
                            GatedAction::MinChain(m) => {
                                assert!(gated_empty && !tree && n > 0);
                                assert_eq!(m, n.min(width));
                            }
                            GatedAction::Tree => assert!(gated_empty && tree),
                        }
                    }
                }
            }
        }
    }
    // No tree on this branch.
    assert!(!tree_fires());
}

#[test]
fn skip_starts_after_k_empty_solo_rounds_and_probes_every_m() {
    let mut s = SkipState::default();
    let empty = Outcome::Learned { accepted: 0, solo: true };
    for _ in 0..3 {
        assert_eq!(s.decide(ON, true), Decision::Draft);
        assert!(!s.observe(ON, empty));
    }
    assert!(!s.skipping());
    assert_eq!(s.decide(ON, true), Decision::Draft);
    s.observe(ON, empty);
    assert!(s.skipping());
    // Seven skips, then the probe, repeatedly while the probes stay empty.
    for _ in 0..3 {
        for _ in 0..7 {
            assert_eq!(s.decide(ON, true), Decision::Skip);
            assert!(!s.observe(ON, Outcome::Target));
        }
        assert_eq!(s.decide(ON, true), Decision::Probe);
        assert!(!s.observe(ON, empty));
        assert!(s.skipping());
    }
    // Multi-session steps always draft and do not advance the probe count.
    assert_eq!(s.decide(ON, false), Decision::Draft);
    assert!(!s.observe(ON, Outcome::Learned { accepted: 0, solo: false }));
    assert!(s.skipping());
    // A probe that accepts ends the skip.
    for _ in 0..7 {
        assert_eq!(s.decide(ON, true), Decision::Skip);
    }
    assert_eq!(s.decide(ON, true), Decision::Probe);
    assert!(s.observe(ON, Outcome::Learned { accepted: 2, solo: true }));
    assert_eq!(s, SkipState::default());
    assert_eq!(s.decide(ON, true), Decision::Draft);
}

#[test]
fn skip_recovers_on_lookup_hits_and_any_accepted_learned_round() {
    let empty = Outcome::Learned { accepted: 0, solo: true };
    let skipping = || {
        let mut s = SkipState::default();
        for _ in 0..4 {
            s.observe(ON, empty);
        }
        assert!(s.skipping());
        s
    };
    let mut s = skipping();
    assert!(!s.observe(ON, Outcome::Lookup { accepted: 0 }), "a lookup miss is not a recovery");
    assert!(s.observe(ON, Outcome::Lookup { accepted: 3 }));
    assert!(!s.skipping());
    let mut s = skipping();
    assert!(s.observe(ON, Outcome::Learned { accepted: 1, solo: false }), "a multi-step hit recovers too");
    // An accepted round in the run resets the count.
    let mut s = SkipState::default();
    for _ in 0..3 {
        s.observe(ON, empty);
    }
    assert!(!s.observe(ON, Outcome::Learned { accepted: 1, solo: true }), "not skipping: no recovery");
    for _ in 0..3 {
        s.observe(ON, empty);
    }
    assert!(!s.skipping());
    // Multi-session empty rounds do not count towards k.
    for _ in 0..10 {
        s.observe(ON, Outcome::Learned { accepted: 0, solo: false });
    }
    assert!(!s.skipping());
}

#[test]
fn switching_skip_off_forgets_the_state_and_parameters_apply_live() {
    let empty = Outcome::Learned { accepted: 0, solo: true };
    let mut s = SkipState::default();
    for _ in 0..4 {
        s.observe(ON, empty);
    }
    assert!(s.skipping());
    assert_eq!(s.decide(None, true), Decision::Draft);
    assert_eq!(s, SkipState::default());
    // k = 1, m = 1: skip after one empty round; every eligible step probes.
    let tight = Some(SkipConfig { after: 1, probe_every: 1 });
    s.observe(tight, empty);
    assert!(s.skipping());
    for _ in 0..5 {
        assert_eq!(s.decide(tight, true), Decision::Probe);
        s.observe(tight, empty);
    }
    // Raising m mid-skip takes effect at the next decision.
    assert_eq!(s.decide(Some(SkipConfig { after: 1, probe_every: 3 }), true), Decision::Skip);
}

#[test]
fn counters_suffix_and_trace_fields() {
    let mut c = Counts::default();
    assert_eq!(c.suffix(), "");
    c.min_chain(1, 1);
    c.min_chain(1, 0);
    assert_eq!(c.suffix(), " min_chain_steps=2 min_chain_verified=2 min_chain_accepted=1");
    c.decision(Decision::Skip);
    c.decision(Decision::Skip);
    c.decision(Decision::Probe);
    c.decision(Decision::Draft);
    c.recovery();
    assert!(c.suffix().ends_with(" draft_skip_skipped=2 draft_skip_probes=1 draft_skip_recoveries=1"));
    assert_eq!(trace_suffix(0, Decision::Draft), "");
    assert_eq!(trace_suffix(1, Decision::Probe), " min_chain=1 draft_skip=probe");
    assert_eq!(trace_suffix(0, Decision::Skip), " draft_skip=skip");
    let json = serde_json::to_value(&c.min_chain).unwrap();
    assert_eq!(json, serde_json::json!({"steps": 2, "verified": 2, "accepted": 1}));
    let json = serde_json::to_value(&c.skip).unwrap();
    assert_eq!(json, serde_json::json!({"steps_skipped": 2, "probe_steps": 1, "recoveries": 1}));
}

/// A fake engine: greedy target = a fixed token sequence; the drafter's
/// chain matches it per position with a random accuracy that drops in long
/// "thinking" stretches, the confidence scores follow the accuracy, and the
/// gate is a `fixed:0.4` policy side. Every step runs the step planner's
/// decisions (lookup, skip, gate, min chain) and `verify_proposals`.
/// Committed tokens must be identical with the levers on or off, over 1,000
/// steps per configuration, and the counters must match the script.
#[test]
fn levers_keep_committed_tokens_identical_over_random_steps() -> Result<()> {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |m: u64| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (x >> 33) % m
    };
    let target: Vec<u32> = (0..40_000).map(|_| 2 + next(500) as u32).collect();
    // Per position: the drafter's guess, its confidence score, and whether a
    // lookup proposal starts here (rare).
    let mut guess = Vec::with_capacity(target.len());
    let mut score = Vec::with_capacity(target.len());
    let mut lookup = Vec::with_capacity(target.len());
    let mut hard = false;
    for &t in &target {
        if next(64) == 0 {
            hard = !hard; // stretches of planning text vs easy text
        }
        let p_right = if hard { 15 } else { 70 };
        let right = next(100) < p_right;
        guess.push(if right { t } else { t ^ 1 });
        let s = if right { 0.3 + next(70) as f64 / 100. } else { next(60) as f64 / 100. };
        score.push(s);
        lookup.push(next(50) == 0);
    }
    let side = crate::draft::confidence::policy::Side::parse("fixed:0.4")?;
    let width = 9;
    let steps = 1000;
    struct Run {
        committed: Vec<u32>,
        counts: Counts,
        forced: (u64, u64, u64),
        skipped: u64,
        probes: u64,
    }
    let run = |min_chain: usize, skip: Option<SkipConfig>| -> Result<Run> {
        let mut pos = 0;
        let mut committed = Vec::new();
        let mut levers = SessionLevers::default();
        let mut forced = (0, 0, 0);
        let (mut skipped, mut probes) = (0, 0);
        for _ in 0..steps {
            let solo = true;
            // Lookup first (as `step_batch`): a hit proposes the true next 3.
            let tokens: Vec<u32> = if lookup[pos] { target[pos + 1..pos + 4].to_vec() } else { vec![] };
            let decision = if tokens.is_empty() { levers.skip.decide(skip, solo) } else { Decision::Draft };
            levers.counts.decision(decision);
            skipped += (decision == Decision::Skip) as u64;
            probes += (decision == Decision::Probe) as u64;
            let (proposal, outcome_kind, n_forced) = if !tokens.is_empty() {
                (tokens, 1, 0)
            } else if decision == Decision::Skip {
                (vec![], 2, 0)
            } else {
                let chain: Vec<u32> = guess[pos + 1..pos + 1 + width].to_vec();
                let scores = &score[pos + 1..pos + 1 + width];
                let keep = side.keep(scores);
                let (keep, n) = match gated_action(keep, width, solo, false, min_chain) {
                    GatedAction::MinChain(n) => (n, n),
                    GatedAction::Keep(k) => (k, 0),
                    GatedAction::Tree => unreachable!(),
                };
                (chain[..keep].to_vec(), 0, n)
            };
            let (accepted, tok) = super::super::verify_proposals(&proposal, |row| Ok(target[pos + 1 + row]))?;
            if n_forced > 0 {
                forced.0 += 1;
                forced.1 += proposal.len() as u64;
                forced.2 += accepted as u64;
                levers.counts.min_chain(proposal.len(), accepted);
            }
            let outcome = match outcome_kind {
                0 => Outcome::Learned { accepted, solo },
                1 => Outcome::Lookup { accepted },
                _ => Outcome::Target,
            };
            if levers.skip.observe(skip, outcome) {
                levers.counts.recovery();
            }
            committed.extend_from_slice(&proposal[..accepted]);
            committed.push(tok);
            pos += accepted + 1;
        }
        Ok(Run { committed, counts: levers.counts, forced, skipped, probes })
    };
    let off = run(0, None)?;
    assert_eq!(off.committed, target[1..=off.committed.len()].to_vec(), "greedy commits the target");
    assert_eq!(off.counts, Counts::default());
    for (n, skip) in [
        (1, None),
        (2, None),
        (0, ON),
        (1, ON),
        (2, Some(SkipConfig { after: 1, probe_every: 2 })),
    ] {
        let on = run(n, skip)?;
        let len = off.committed.len().min(on.committed.len());
        assert!(len > 1000);
        assert_eq!(on.committed[..len], off.committed[..len], "min_chain={n} skip={skip:?} changed tokens");
        let c = &on.counts;
        assert_eq!((c.min_chain.steps, c.min_chain.verified, c.min_chain.accepted), on.forced);
        assert_eq!((c.skip.steps_skipped, c.skip.probe_steps), (on.skipped, on.probes));
        if n > 0 {
            assert!(c.min_chain.steps > 50, "min_chain={n}: {c:?}");
            assert!(c.min_chain.accepted > 0 && c.min_chain.accepted < c.min_chain.verified);
        }
        if skip.is_some() {
            assert!(c.skip.steps_skipped > 20 && c.skip.recoveries > 0, "{c:?}");
            assert!(c.skip.probe_steps > 0);
        } else {
            assert_eq!(c.skip, SkipCounts::default());
        }
        // With the min chain on, gated rounds are never empty, so the skip
        // (which needs empty rounds) only starts on rejected forced drafts.
    }
    Ok(())
}
