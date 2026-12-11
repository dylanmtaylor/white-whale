//! `WW_CONFIDENCE_POLICY` / `WW_CONFIDENCE_POLICY_SOLO`: the gate policy
//! family `benchmarks/harness/analysis/confidence_replay.py` replays, as an
//! engine rule. Same grammar and the same arithmetic as the replay's
//! `Policy.parse` / `Policy.keep` (`tests/confidence_policy_cases.json` holds
//! cases the Python tool computed; both test suites assert against it):
//!
//! - a side is `none` or components joined by `+`: `fixed:T`, `depth:T1,T2,...`
//!   (the last threshold repeats), `ramp:T0,D` (threshold `T0 + D * j` at
//!   position j), `survival:C` (stop at the first position where the running
//!   product of scores drops below C), `cap:L`;
//! - every component gives the index of the first position it rejects (the
//!   proposal length it keeps); combined, the shortest wins (all must pass);
//! - `SOLO/MULTI`: the solo side applies when one session verifies in the step
//!   (`sessions == 1`), the multi side otherwise; without `/` one side serves both.
//!
//! The gate only truncates a proposal the Markov chain already drafted, so
//! greedy outputs never change (docs/notes/confidence-gate-policy-2026-12-07.md).
use anyhow::{bail, ensure, Context, Result};
use std::sync::OnceLock;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Rule {
    Fixed(f64),
    Depth(Vec<f64>),
    Ramp(f64, f64),
    Survival(f64),
    Cap(usize),
}

impl Rule {
    /// Kept length: the index of the first rejected position (`len` if none).
    /// Comparisons and products in f64, in the order the Python tool does them.
    pub(crate) fn stop(&self, scores: &[f64]) -> usize {
        let first = |reject: &dyn Fn(usize, f64) -> bool| {
            scores
                .iter()
                .enumerate()
                .position(|(j, &s)| reject(j, s))
                .unwrap_or(scores.len())
        };
        match self {
            Rule::Fixed(t) => first(&|_, s| s < *t),
            Rule::Depth(ts) => first(&|j, s| s < ts[j.min(ts.len() - 1)]),
            Rule::Ramp(t0, d) => first(&|j, s| s < t0 + d * j as f64),
            Rule::Survival(c) => {
                let mut p = 1.0f64;
                for (j, &s) in scores.iter().enumerate() {
                    p *= s;
                    if p < *c {
                        return j;
                    }
                }
                scores.len()
            }
            Rule::Cap(n) => (*n).min(scores.len()),
        }
    }

    fn name(&self) -> String {
        let list = |v: &[f64]| v.iter().map(|x| format!("{x}")).collect::<Vec<_>>().join(",");
        match self {
            Rule::Fixed(t) => format!("fixed:{t}"),
            Rule::Depth(ts) => format!("depth:{}", list(ts)),
            Rule::Ramp(t0, d) => format!("ramp:{t0},{d}"),
            Rule::Survival(c) => format!("survival:{c}"),
            Rule::Cap(n) => format!("cap:{n}"),
        }
    }
}

/// One side: `none` (empty) or components joined by `+`.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Side(pub Vec<Rule>);

impl Side {
    pub(crate) fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        if text.is_empty() || text == "none" {
            return Ok(Self::default());
        }
        let num = |x: &str| -> Result<f64> {
            let v = x.trim().parse::<f64>().with_context(|| format!("invalid number {x:?}"))?;
            ensure!(v.is_finite(), "non-finite number {x:?}");
            Ok(v)
        };
        let mut rules = Vec::new();
        for comp in text.split('+') {
            let comp = comp.trim();
            let (kind, arg) = comp.split_once(':').unwrap_or((comp, ""));
            rules.push(match kind {
                "fixed" => Rule::Fixed(num(arg)?),
                "depth" => Rule::Depth(arg.split(',').map(num).collect::<Result<_>>()?),
                "ramp" => {
                    let (t0, d) = arg.split_once(',').with_context(|| format!("ramp needs T0,D in {comp:?}"))?;
                    ensure!(!d.contains(','), "ramp needs exactly T0,D in {comp:?}");
                    Rule::Ramp(num(t0)?, num(d)?)
                }
                "survival" => Rule::Survival(num(arg)?),
                "cap" => Rule::Cap(arg.trim().parse().with_context(|| format!("invalid cap in {comp:?}"))?),
                _ => bail!("unknown policy component {comp:?}"),
            });
        }
        Ok(Self(rules))
    }

    /// `Policy.keep`: the minimum over the components, `len` when none.
    pub(crate) fn keep(&self, scores: &[f64]) -> usize {
        self.0.iter().map(|r| r.stop(scores)).min().unwrap_or(scores.len())
    }

    pub(crate) fn is_none(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn name(&self) -> String {
        if self.0.is_empty() {
            "none".into()
        } else {
            self.0.iter().map(Rule::name).collect::<Vec<_>>().join("+")
        }
    }
}

/// `SOLO[/MULTI]`, as `confidence_replay.py`'s `Policy.parse`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Policy {
    pub solo: Side,
    pub multi: Side,
}

impl Policy {
    pub(crate) fn parse(spec: &str) -> Result<Self> {
        let (solo, multi) = split_spec(spec);
        let solo = Side::parse(solo)?;
        let multi = match multi {
            Some(m) if !m.is_empty() => Side::parse(m)?,
            _ => solo.clone(),
        };
        Ok(Self { solo, multi })
    }

    #[cfg(test)]
    pub(crate) fn keep(&self, scores: &[f64], solo: bool) -> usize {
        if solo { &self.solo } else { &self.multi }.keep(scores)
    }
}

fn split_spec(spec: &str) -> (&str, Option<&str>) {
    match spec.split_once('/') {
        Some((a, b)) => (a, Some(b)),
        None => (spec, None),
    }
}

/// The engine's score as the replay sees it: the decimal `WW_CONFIDENCE_TRACE`
/// prints (`{:?}` of the f32 sigmoid), read as an f64, which is what Python's
/// `float()` makes of that text. Shortest round-trip decimals are strictly
/// monotone in the f32 value, so ordering against an f32 threshold is unchanged.
pub(crate) fn as_traced(score: f32) -> f64 {
    format!("{score:?}").parse::<f64>().expect("f32 debug text parses as f64")
}

/// The boot configuration. `multi: None` = the multi side keeps the legacy
/// `WW_CONFIDENCE_THRESHOLD` + `WW_CONFIDENCE_BATCH_DELTA` rule (only
/// `WW_CONFIDENCE_POLICY_SOLO` set).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Configured {
    pub solo: Side,
    pub multi: Option<Side>,
    /// `SOLO/MULTI` in replay notation, for the trace line and the boot line.
    pub name: String,
}

impl Configured {
    /// `policy` = `WW_CONFIDENCE_POLICY`, `solo` = `WW_CONFIDENCE_POLICY_SOLO`
    /// (empty = unset), `legacy_multi` = the threshold the legacy rule applies
    /// when two or more sessions verify (0 = no gate). `None` when both unset.
    pub(crate) fn from_env_values(
        policy: Option<&str>,
        solo: Option<&str>,
        legacy_multi: f32,
    ) -> Result<Option<Self>> {
        let policy = policy.filter(|v| !v.trim().is_empty());
        let solo = solo.filter(|v| !v.trim().is_empty());
        let (solo_side, multi) = match (policy, solo) {
            (None, None) => return Ok(None),
            (Some(p), s) => {
                let parsed = Policy::parse(p).context("invalid WW_CONFIDENCE_POLICY")?;
                let solo_side = match s {
                    Some(s) => Side::parse(s).context("invalid WW_CONFIDENCE_POLICY_SOLO")?,
                    None => parsed.solo,
                };
                (solo_side, Some(parsed.multi))
            }
            (None, Some(s)) => {
                ensure!(
                    !s.contains('/'),
                    "WW_CONFIDENCE_POLICY_SOLO takes one side (no '/')"
                );
                (Side::parse(s).context("invalid WW_CONFIDENCE_POLICY_SOLO")?, None)
            }
        };
        if let Some(s) = solo {
            ensure!(!s.contains('/'), "WW_CONFIDENCE_POLICY_SOLO takes one side (no '/')");
        }
        let multi_name = match &multi {
            Some(m) => m.name(),
            // The legacy f32 rule `s < t` equals `fixed:{t:?}` on `as_traced` scores.
            None if legacy_multi > 0. => format!("fixed:{legacy_multi:?}"),
            None => "none".into(),
        };
        let name = format!("{}/{multi_name}", solo_side.name());
        Ok(Some(Self { solo: solo_side, multi, name }))
    }

    /// The side for a step with `concurrent_sessions` verifying sessions;
    /// `None` = the legacy threshold rule.
    pub(crate) fn side(&self, concurrent_sessions: usize) -> Option<&Side> {
        if concurrent_sessions <= 1 {
            Some(&self.solo)
        } else {
            self.multi.as_ref()
        }
    }

    pub(crate) fn boot_line(&self) -> String {
        let multi = match &self.multi {
            Some(m) => format!("{} (replaces WW_CONFIDENCE_THRESHOLD + WW_CONFIDENCE_BATCH_DELTA)", m.name()),
            None => "legacy WW_CONFIDENCE_THRESHOLD + WW_CONFIDENCE_BATCH_DELTA".into(),
        };
        format!(
            "confidence policy: {} (solo steps: {}; multi-session steps: {multi}); traced as policy={}",
            self.name,
            self.solo.name(),
            self.name
        )
    }
}

fn env(name: &str) -> Result<Option<String>> {
    match crate::env::var(name) {
        Ok(v) => Ok(Some(v)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("invalid {name}")),
    }
}

/// The boot configuration is parsed once per process (first call, at
/// `Model::open`); an error is kept and returned to every caller. A runtime
/// change of either flag (`POST /admin/flags`, docs/notes/runtime-flags-2026-12-11.md)
/// publishes a policy parsed from the merged values ([`republish`]), read from
/// the next draft call on (`Gate::configured`, once per step).
pub(crate) fn configured() -> Result<Option<&'static Configured>> {
    let published = RUNTIME.load(std::sync::atomic::Ordering::Acquire);
    if !published.is_null() {
        // SAFETY: every published pointer is a leaked `Box` (never freed).
        return Ok(unsafe { &*published }.as_ref());
    }
    static CONFIG: OnceLock<std::result::Result<Option<Configured>, String>> = OnceLock::new();
    let config = CONFIG.get_or_init(|| load().map_err(|e| format!("{e:#}")));
    match config {
        Ok(c) => Ok(c.as_ref()),
        Err(e) => bail!("{e}"),
    }
}

/// The runtime policy: null = the boot configuration. Each publication leaks
/// one small `Option<Configured>` (a step may still hold the previous
/// `&'static`); a flip is an operator action, so the total stays tiny.
static RUNTIME: std::sync::atomic::AtomicPtr<Option<Configured>> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());

/// `/admin/flags` validation of `WW_CONFIDENCE_POLICY` (a non-empty value).
pub(crate) fn valid_policy(v: &str) -> bool {
    Policy::parse(v).is_ok()
}

/// `/admin/flags` validation of `WW_CONFIDENCE_POLICY_SOLO`: one side.
pub(crate) fn valid_side(v: &str) -> bool {
    !v.contains('/') && Side::parse(v).is_ok()
}

/// The policy for the values in effect: `policy` / `solo` as the boot
/// reads them (`None` = unset), the legacy multi threshold from the boot
/// environment (as at boot, it only names the legacy side in the trace).
pub(crate) fn resolve(policy: Option<&str>, solo: Option<&str>) -> Result<Option<Configured>> {
    let policy = policy.filter(|v| !v.trim().is_empty());
    let solo = solo.filter(|v| !v.trim().is_empty());
    if policy.is_none() && solo.is_none() {
        return Ok(None);
    }
    let legacy = super::legacy_thresholds()?;
    Configured::from_env_values(policy, solo, legacy.multi)
}

/// Called by the runtime flag store (on the inference thread, between engine
/// calls) after either cell changed: publish the merged policy, or return to
/// the boot configuration once neither cell is overridden.
pub(crate) fn republish() {
    use crate::runtime_flags::{text_value, CONFIDENCE_POLICY, CONFIDENCE_POLICY_SOLO};
    use std::sync::atomic::Ordering::Release;
    if CONFIDENCE_POLICY.get().is_none() && CONFIDENCE_POLICY_SOLO.get().is_none() {
        RUNTIME.store(std::ptr::null_mut(), Release);
        return;
    }
    let env = |name: &str| crate::env::var(name).ok();
    let policy = text_value(&CONFIDENCE_POLICY, "WW_CONFIDENCE_POLICY", env);
    let solo = text_value(&CONFIDENCE_POLICY_SOLO, "WW_CONFIDENCE_POLICY_SOLO", env);
    // Both values passed `valid_policy` / `valid_side` (or the boot), so this
    // parses; should it not, the gate keeps the legacy rule (logged).
    let config = resolve(policy.as_deref(), solo.as_deref()).unwrap_or_else(|e| {
        eprintln!("runtime flags: confidence policy not applied ({e:#}); legacy threshold rule");
        None
    });
    match &config {
        Some(c) => eprintln!("{} (runtime)", c.boot_line()),
        None => eprintln!("confidence policy: none (runtime; legacy WW_CONFIDENCE_THRESHOLD + WW_CONFIDENCE_BATCH_DELTA)"),
    }
    RUNTIME.store(Box::into_raw(Box::new(config)), Release);
}

fn load() -> Result<Option<Configured>> {
    let policy = env("WW_CONFIDENCE_POLICY")?;
    let solo = env("WW_CONFIDENCE_POLICY_SOLO")?;
    // The same parse a runtime change publishes (`republish`).
    let config = resolve(policy.as_deref(), solo.as_deref())?;
    if config.is_some() {
        let adaptive = env("WW_ADAPTIVE_DRAFT_BUDGET")?.is_some_and(|v| v == "1");
        let budget = env("WW_BATCH_DRAFT_BUDGET_PER_REQUEST")?.is_some_and(|v| !v.is_empty());
        ensure!(
            !adaptive && !budget,
            "WW_CONFIDENCE_POLICY / WW_CONFIDENCE_POLICY_SOLO cannot be combined with \
             WW_ADAPTIVE_DRAFT_BUDGET or WW_BATCH_DRAFT_BUDGET_PER_REQUEST"
        );
    }
    Ok(config)
}

/// The `policy=` trace name, when a policy is configured.
pub(crate) fn trace_name() -> Option<&'static str> {
    configured().ok().flatten().map(|c| c.name.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn keep(spec: &str, scores: &[f64], solo: bool) -> usize {
        Policy::parse(spec).unwrap().keep(scores, solo)
    }

    #[test]
    fn parser_accepts_the_replay_grammar() -> Result<()> {
        assert_eq!(Side::parse("none")?, Side::default());
        assert_eq!(Side::parse("  ")?, Side::default());
        assert_eq!(Side::parse("fixed:0.4")?.0, [Rule::Fixed(0.4)]);
        assert_eq!(
            Side::parse(" fixed:0.4 + survival:0.2 ")?.0,
            [Rule::Fixed(0.4), Rule::Survival(0.2)]
        );
        assert_eq!(Side::parse("depth:0.3,0.85")?.0, [Rule::Depth(vec![0.3, 0.85])]);
        assert_eq!(Side::parse("ramp:0.3,0.02")?.0, [Rule::Ramp(0.3, 0.02)]);
        assert_eq!(Side::parse("cap:5")?.0, [Rule::Cap(5)]);
        let p = Policy::parse("survival:0.25/fixed:0.5")?;
        assert_eq!(p.solo.0, [Rule::Survival(0.25)]);
        assert_eq!(p.multi.0, [Rule::Fixed(0.5)]);
        let both = Policy::parse("fixed:0.55")?;
        assert_eq!(both.solo, both.multi);
        // `a/` keeps `a` on both sides, as Python's `multi if multi else solo`.
        assert_eq!(Policy::parse("cap:3/")?.multi.0, [Rule::Cap(3)]);
        assert_eq!(Policy::parse("none/fixed:0.5")?.solo, Side::default());
        for bad in [
            "fixed", "fixed:", "fixed:x", "fixed:nan", "fixed:inf", "survival:", "ramp:0.3",
            "ramp:0.3,0.1,0.2", "cap:-1", "cap:1.5", "depth:", "depth:0.3,", "bogus:1", "fixed:0.4+",
        ] {
            assert!(Side::parse(bad).is_err(), "{bad:?} parsed");
        }
        Ok(())
    }

    #[test]
    fn names_round_trip_through_the_parser() -> Result<()> {
        for spec in [
            "survival:0.25/fixed:0.5",
            "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2",
            "fixed:0.55/fixed:0.55",
            "depth:0.3,0.85,0.9/ramp:0.4,0.02",
            "fixed:0.4+cap:6/none",
        ] {
            let p = Policy::parse(spec)?;
            let name = format!("{}/{}", p.solo.name(), p.multi.name());
            assert_eq!(name, spec);
            assert_eq!(Policy::parse(&name)?, p);
        }
        Ok(())
    }

    #[test]
    fn evaluator_edge_cases() {
        // Empty scores: nothing to keep.
        for spec in ["none", "fixed:0.4", "survival:0.25", "cap:3", "depth:0.5", "ramp:0.3,0.1"] {
            assert_eq!(keep(spec, &[], true), 0, "{spec}");
        }
        let high = [0.99, 0.98, 0.97, 0.96];
        let low = [0.1, 0.2, 0.1, 0.05];
        assert_eq!(keep("fixed:0.5", &high, true), 4);
        assert_eq!(keep("fixed:0.5", &low, true), 0);
        assert_eq!(keep("none", &low, true), 4);
        // K = 1.
        assert_eq!(keep("fixed:0.5", &[0.6], true), 1);
        assert_eq!(keep("fixed:0.5", &[0.4], true), 0);
        assert_eq!(keep("survival:0.5", &[0.5], true), 1); // 0.5 < 0.5 is false
        assert_eq!(keep("cap:0", &[0.9], true), 0);
        // Equality passes (strict `<`), as in Python.
        assert_eq!(keep("fixed:0.5", &[0.5, 0.5, 0.49], true), 2);
        // Survival with 0 and 1 confidences.
        assert_eq!(keep("survival:0.25", &[1.0, 1.0, 1.0], true), 3);
        assert_eq!(keep("survival:0.25", &[1.0, 0.0, 1.0], true), 1);
        assert_eq!(keep("survival:0", &[0.0, 0.0], true), 2); // 0 < 0 is false
        assert_eq!(keep("survival:1", &[1.0, 1.0], true), 2);
        assert_eq!(keep("survival:1", &[1.0, 0.999], true), 1);
        assert_eq!(keep("survival:0.25", &[0.9, 0.6, 0.5, 0.9], true), 3); // 0.9, 0.54, 0.27, 0.243
        // Combined: the shortest wins; sides by session count.
        assert_eq!(keep("fixed:0.4+survival:0.5/cap:1", &[0.9, 0.6, 0.9], true), 2); // 0.9, 0.54, 0.486
        assert_eq!(keep("fixed:0.4+survival:0.5/cap:1", &[0.9, 0.9, 0.9], false), 1);
        assert_eq!(keep("depth:0.3,0.85", &[0.9, 0.8, 0.3, 0.2], true), 1);
        assert_eq!(keep("ramp:0.3,0.3", &[0.35, 0.9, 0.9, 0.9], true), 3);
    }

    #[test]
    fn env_values_define_sides_and_name() -> Result<()> {
        assert_eq!(Configured::from_env_values(None, None, 0.5)?, None);
        assert_eq!(Configured::from_env_values(Some(""), Some(" "), 0.5)?, None);
        let solo_only = Configured::from_env_values(None, Some("survival:0.25"), 0.5)?.unwrap();
        assert_eq!(solo_only.name, "survival:0.25/fixed:0.5");
        assert!(solo_only.side(2).is_none());
        assert_eq!(solo_only.side(1).unwrap().0, [Rule::Survival(0.25)]);
        assert_eq!(
            Configured::from_env_values(None, Some("survival:0.25"), 0.)?.unwrap().name,
            "survival:0.25/none"
        );
        let both = Configured::from_env_values(Some("fixed:0.55"), None, 0.5)?.unwrap();
        assert_eq!(both.name, "fixed:0.55/fixed:0.55");
        assert_eq!(both.side(1), both.side(6));
        let split = Configured::from_env_values(Some("survival:0.25/fixed:0.5"), None, 0.5)?.unwrap();
        assert_eq!(split.name, "survival:0.25/fixed:0.5");
        let overridden =
            Configured::from_env_values(Some("fixed:0.5+survival:0.2"), Some("fixed:0.4+survival:0.2"), 0.5)?
                .unwrap();
        assert_eq!(overridden.name, "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2");
        assert!(Configured::from_env_values(None, Some("a/b"), 0.5).is_err());
        assert!(Configured::from_env_values(Some("fixed:0.5"), Some("cap:2/cap:3"), 0.5).is_err());
        assert!(Configured::from_env_values(Some("fixed:"), None, 0.5).is_err());
        assert!(solo_only.boot_line().contains("legacy WW_CONFIDENCE_THRESHOLD"));
        Ok(())
    }

    #[test]
    fn traced_scores_are_the_printed_decimal() {
        assert_eq!(as_traced(0.4), 0.4);
        assert_eq!(as_traced(0.5), 0.5);
        assert_eq!(as_traced(1.0), 1.0);
        assert_eq!(as_traced(0.0), 0.0);
        assert_eq!(as_traced(1e-7), 1e-7);
        assert_eq!(as_traced(0.399_999_98), 0.399_999_98);
    }

    /// Cases `tests/gen_confidence_policy_cases.py` computed with
    /// `confidence_replay.Policy` (scores as text, parsed with Rust's correctly
    /// rounded f64 parser, as Python's `float()`).
    #[test]
    fn matches_the_python_replay_fixture() {
        let cases: serde_json::Value =
            serde_json::from_str(include_str!("../tests/confidence_policy_cases.json")).unwrap();
        let cases = cases["cases"].as_array().unwrap();
        assert!(cases.len() >= 300, "fixture has {} cases", cases.len());
        let mut f32_cases = 0;
        for (i, case) in cases.iter().enumerate() {
            let spec = case["policy"].as_str().unwrap();
            let solo = case["solo"].as_bool().unwrap();
            let expected = case["keep"].as_u64().unwrap() as usize;
            let text: Vec<&str> =
                case["scores"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            let scores: Vec<f64> = text.iter().map(|s| s.parse().unwrap()).collect();
            let p = Policy::parse(spec).unwrap_or_else(|e| panic!("case {i} {spec:?}: {e:#}"));
            assert_eq!(p.keep(&scores, solo), expected, "case {i}: {spec} {text:?} solo={solo}");
            if case["f32"].as_bool().unwrap_or(false) {
                // Engine path: f32 scores through `as_traced` give the same values.
                f32_cases += 1;
                let traced: Vec<f64> =
                    text.iter().map(|s| as_traced(s.parse::<f32>().unwrap())).collect();
                assert_eq!(traced, scores, "case {i}");
                assert_eq!(p.keep(&traced, solo), expected, "case {i}");
            }
        }
        assert!(f32_cases >= 100, "fixture has {f32_cases} f32 cases");
    }
}
