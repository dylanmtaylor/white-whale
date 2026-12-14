//! `WW_THINKING_TEMPERATURE`: parsing, the runtime-cell encoding, the
//! per-step selection and the `WW_SPEC_SAMPLING` gate on the effective value.
use super::*;

#[test]
fn parse_accepts_off_and_numbers_in_range_only() {
    assert_eq!(parse(None), Ok(None));
    assert_eq!(parse(Some("")), Ok(None));
    // Review F2's greedy floor also covers the flag: below 1e-6 is 0.
    for (s, v) in [("0", 0.), ("0.3", 0.3), ("1", 1.), ("1.5", 1.5), ("2", 2.), ("0.60", 0.6), ("0.0000001", 0.),
        ("0.000001", 1e-6)]
    {
        assert_eq!(parse(Some(s)), Ok(Some(v)), "{s}");
    }
    for s in ["-1", "2.01", "3", "NaN", "inf", "on", " 1", "+1", "1e0", "0x1", "true", "."] {
        assert!(parse(Some(s)).is_err(), "{s:?} accepted");
    }
}

#[test]
fn encoding_round_trips_and_off_is_distinct_from_zero() {
    assert_eq!(decode(encode(None)), None);
    assert_eq!(decode(encode(Some(""))), None);
    assert_eq!(decode(encode(Some("0"))), Some(0.));
    assert_eq!(decode(encode(Some("0.3"))), Some(0.3));
    assert_eq!(decode(encode(Some("2"))), Some(2.));
    assert_ne!(encode(Some("0")), encode(None));
    // Never the runtime cell's "follow the environment" code.
    assert_ne!(encode(None), u64::MAX);
}

const CLOSE: Option<u32> = Some(9);

#[test]
fn the_thinking_value_applies_only_inside_the_reasoning_segment() {
    let t = |s: &mut Sampling, reasoning, flag| s.step(reasoning, flag, CLOSE).temperature;
    // Off: every step at the request temperature, no boundary cut (identity).
    let mut off = Sampling::new(1., None, true, None);
    assert_eq!(off.step(true, None, CLOSE), Step { temperature: 1., boundary: None, thinking: None });
    assert_eq!((t(&mut off, false, None), off.resolved), (1., None));
    // The flag: the thinking value and the cut inside, the request value after.
    let mut s = Sampling::new(1., None, true, Some(0.3));
    assert_eq!(s.resolved, Some(0.3));
    assert_eq!(s.step(true, Some(0.3), CLOSE), Step { temperature: 0.3, boundary: CLOSE, thinking: Some(0.3) });
    assert_eq!(s.step(false, Some(0.3), CLOSE), Step { temperature: 1., boundary: None, thinking: Some(0.3) });
    // The request field wins over the flag, also over a flag set to 0.
    let mut r = Sampling::new(0.7, Some(0.), true, Some(0.6));
    assert_eq!((t(&mut r, true, Some(0.6)), t(&mut r, false, Some(0.6)), r.resolved), (0., 0.7, Some(0.)));
    // A thinking value equal to the request's: nothing to cut.
    let mut same = Sampling::new(1., Some(1.), true, None);
    assert_eq!(same.step(true, None, CLOSE).boundary, None);
    // A request without thinking never uses it and reports none.
    let mut n = Sampling::new(1., Some(0.), false, Some(0.3));
    assert_eq!((n.step(true, Some(0.3), CLOSE), n.resolved), (Step { temperature: 1., boundary: None, thinking: None }, None));
    // A runtime change is picked up at the next step.
    let mut c = Sampling::new(1., None, true, None);
    assert_eq!(t(&mut c, true, None), 1.);
    assert_eq!((t(&mut c, true, Some(0.)), c.resolved), (0., Some(0.)));
    assert_eq!((t(&mut c, true, None), c.resolved), (1., None));
}

/// `WW_SPEC_SAMPLING` decides per round from the temperature it is given:
/// with the effective one, a thinking step at 0 draws the greedy chain (no
/// request, no seed drawn) and a visible step at the request temperature
/// samples at that temperature times the draft multiplier.
#[test]
fn spec_sampling_is_gated_on_the_effective_temperature() {
    use crate::model::spec_sampling::request;
    let mut s = Sampling::new(1., None, true, Some(0.));
    let mut draws = 0;
    let think = s.step(true, Some(0.), CLOSE).temperature;
    assert_eq!(request(true, 0.5, think, || { draws += 1; 7 }), None);
    assert_eq!(draws, 0, "a greedy thinking step draws no seed");
    let visible = s.step(false, Some(0.), CLOSE).temperature;
    let r = request(true, 0.5, visible, || { draws += 1; 7 }).unwrap();
    assert_eq!((r.temperature, r.rng, draws), (0.5, 7, 1));
    // A cooler but sampled thinking step samples its chain at that temperature.
    let mut warm = Sampling::new(1., Some(0.3), true, None);
    let r = request(true, 0.5, warm.step(true, None, CLOSE).temperature, || 9).unwrap();
    assert_eq!(r.temperature, 0.3 * 0.5);
    // Flag off: unchanged.
    assert_eq!(request(false, 1., think, || 1), None);
}
