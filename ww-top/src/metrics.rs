//! `/metrics` JSON handling: flattening to numeric leaves, counter rates and the derived series.
//! Every field is optional: a missing or non-numeric field yields `None`, never a panic.
use serde_json::{Map, Value};

/// Subtrees with their own panels: the runtime-flag snapshot and the per-request rows.
const SKIP: [&str; 2] = ["runtime_flags", "requests"];

/// Numeric leaves of a `/metrics` sample as `(path, value)` in document order. Booleans become 0/1.
/// Array elements are keyed by their `class`, `device` or `name` field when present, else by index:
/// `decode_arena_v2.classes[attention].allocs`, `decode_arena_v2.devices[1].steps`, `meminfo_cache.real_by_reason[3]`.
pub fn flatten(v: &Value) -> Vec<(String, f64)> {
    let mut out = Vec::new();
    if let Value::Object(m) = v {
        for (k, x) in m {
            if !SKIP.contains(&k.as_str()) {
                walk(k, x, &mut out);
            }
        }
    }
    out
}

fn walk(path: &str, v: &Value, out: &mut Vec<(String, f64)>) {
    match v {
        Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                out.push((path.to_string(), f));
            }
        }
        Value::Bool(b) => out.push((path.to_string(), if *b { 1.0 } else { 0.0 })),
        Value::Object(m) => {
            for (k, x) in m {
                walk(&format!("{path}.{k}"), x, out);
            }
        }
        Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                walk(
                    &format!(
                        "{path}[{}]",
                        element_key(x).unwrap_or_else(|| i.to_string())
                    ),
                    x,
                    out,
                );
            }
        }
        _ => {}
    }
}

fn element_key(v: &Value) -> Option<String> {
    let m = v.as_object()?;
    ["class", "device", "name"]
        .iter()
        .find_map(|k| match m.get(*k)? {
            Value::String(s) => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        })
}

/// A dotted path (`swap.ram_bytes`) as a number; booleans as 0/1.
pub fn num(v: &Value, path: &str) -> Option<f64> {
    let mut cur = v;
    for part in path.split('.') {
        cur = cur.as_object()?.get(part)?;
    }
    match cur {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// The first present path of `paths`.
pub fn first(v: &Value, paths: &[&str]) -> Option<f64> {
    paths.iter().find_map(|p| num(v, p))
}

pub fn text<'a>(v: &'a Value, path: &str) -> Option<&'a str> {
    let mut cur = v;
    for part in path.split('.') {
        cur = cur.as_object()?.get(part)?;
    }
    cur.as_str()
}

/// Non-negative counter delta: a counter that went backwards (engine restart, reset) counts as 0.
pub fn delta(prev: Option<f64>, cur: Option<f64>) -> Option<f64> {
    Some((cur? - prev?).max(0.0))
}

/// Per-second rate of a counter between two samples `dt` seconds apart; `None` when either side is
/// missing or `dt` is not positive; a reset clamps to 0.
pub fn rate(prev: Option<f64>, cur: Option<f64>, dt: f64) -> Option<f64> {
    if dt <= 0.0 || !dt.is_finite() {
        return None;
    }
    delta(prev, cur).map(|d| d / dt)
}

/// `num / den` of two deltas; `None` when the denominator did not move.
pub fn ratio(num: Option<f64>, den: Option<f64>) -> Option<f64> {
    match (num, den) {
        (Some(n), Some(d)) if d > 0.0 => Some(n / d),
        _ => None,
    }
}

/// Candidate names for metrics the engine does not expose yet (docs/dashboard.md, "Missing metrics").
/// The first present name is used, so the dashboard picks them up once `/metrics` grows them.
pub const GENERATED_TOKENS: [&str; 3] = ["generated_tokens", "decode_tokens", "completion_tokens"];
pub const PROMPT_TOKENS: [&str; 3] = ["prompt_tokens", "prefill_tokens", "prompt_tokens_processed"];
pub const DRAFT_PROPOSED: [&str; 2] = ["draft_proposed", "drafter.proposed"];
pub const DRAFT_ACCEPTED: [&str; 2] = ["draft_accepted", "drafter.accepted"];
pub const TTFT_SUM: [&str; 2] = ["ttft_ms_sum", "ttft.ms_sum"];
pub const TTFT_COUNT: [&str; 2] = ["ttft_count", "ttft.count"];
pub const UPTIME: [&str; 2] = ["uptime_s", "uptime_seconds"];

/// A unix timestamp in seconds: the engine sends `started_at` / `finished_at` in unix ms (values
/// above 1e11, i.e. after 1973 in ms), the original proposal in seconds; both are accepted.
pub fn unix_s(v: f64) -> f64 {
    if v > 1e11 { v / 1000.0 } else { v }
}

/// `requests[]` rows of the proposed schema (docs/dashboard.md); every field optional.
pub fn requests(v: &Value) -> Option<&Vec<Value>> {
    v.get("requests")?.as_array()
}

/// A request that computed at least 1k new prompt tokens: `(new tokens, first-token seconds, tok/s)`; the
/// restored prefix is excluded from the tokens, the first-token time covers the whole read. The basis of the
/// overview's "last big prompt" and of the prompt session max (the max of this over the requests seen).
pub fn big_prompt(r: &Value) -> Option<(f64, f64, f64)> {
    let new = num(r, "prompt_tokens")? - num(r, "restored_prefix_tokens").unwrap_or(0.0);
    let s = num(r, "ttft_ms")? / 1000.0;
    (new >= 1000.0 && s > 0.0).then(|| (new, s, new / s))
}

/// Requests generating in one sample: the `decoding` gauge, else the `requests[]` rows in the decode phase.
pub fn generating(v: &Value) -> usize {
    if let Some(n) = num(v, "decoding") {
        return n as usize;
    }
    requests(v).map_or(0, |r| {
        r.iter()
            .filter(|r| r.get("phase").and_then(Value::as_str) == Some("decode"))
            .count()
    })
}

/// The two speculative proposal sources of `/metrics` `spec` (v3): the learned drafter and the n-gram lookup.
pub const SPEC_SOURCES: [&str; 2] = ["learned", "lookup"];

/// One proposal source's draft counts (`spec.learned`, `spec.lookup`, `spec.step.<source>`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceCounts {
    pub proposed: f64,
    pub accepted: f64,
    pub rounds: f64,
}

impl SourceCounts {
    /// `accepted / proposed`; `None` before the first proposal.
    pub fn acceptance(&self) -> Option<f64> {
        ratio(Some(self.accepted), Some(self.proposed))
    }
}

/// `spec.<source>` since boot (`step = false`) or `spec.step.<source>` for the last engine step; `None` for an
/// engine without the `spec` block (before `/metrics` v3).
pub fn spec_source(v: &Value, source: &str, step: bool) -> Option<SourceCounts> {
    let base = if step {
        format!("spec.step.{source}")
    } else {
        format!("spec.{source}")
    };
    let f = |k: &str| num(v, &format!("{base}.{k}"));
    Some(SourceCounts {
        proposed: f("proposed")?,
        accepted: f("accepted")?,
        rounds: f("rounds").unwrap_or(0.0),
    })
}

/// Short label of a request's `restore_kind` for the requests table: `own-output-*` shortened, `none` as `-`;
/// an unknown kind as it is.
pub fn restore_short(kind: &str) -> &str {
    match kind {
        "none" | "" => "-",
        "own-output-exact" => "own-exact",
        "own-output-kv" => "own-kv",
        k => k,
    }
}

/// A finished request row: `done`, or `cancelled` (its client went away; engines since 2026-12-13).
pub fn finished_phase(phase: &str) -> bool {
    matches!(phase, "done" | "cancelled")
}

/// Sum of `f` over the request rows (None when no row has it).
pub fn sum_requests(v: &Value, f: &str, phase: Option<&str>) -> Option<f64> {
    let rows = requests(v)?;
    let vals: Vec<f64> = rows
        .iter()
        .filter(|r| phase.is_none_or(|p| r.get("phase").and_then(Value::as_str) == Some(p)))
        .filter_map(|r| r.get(f)?.as_f64())
        .collect();
    (!vals.is_empty() || !rows.is_empty()).then(|| vals.iter().sum())
}

/// Mean of `f` over the rows that carry it.
pub fn mean_requests(v: &Value, f: &str) -> Option<f64> {
    let vals: Vec<f64> = requests(v)?
        .iter()
        .filter_map(|r| r.get(f)?.as_f64())
        .collect();
    (!vals.is_empty()).then(|| vals.iter().sum::<f64>() / vals.len() as f64)
}

/// `step_time_ms.histogram` bucket counts that arrived between two samples (cumulative counters,
/// clamped at 0 on a reset), with the bucket upper bounds; the last bucket is open (`+Inf`).
pub fn histogram_delta(prev: Option<&Value>, cur: &Value) -> Option<(Vec<f64>, Vec<f64>)> {
    let h = cur.get("step_time_ms")?.get("histogram")?;
    let bounds: Vec<f64> = h
        .get("bounds_ms")?
        .as_array()?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let counts: Vec<f64> = h
        .get("counts")?
        .as_array()?
        .iter()
        .map(|c| c.as_f64().unwrap_or(0.0))
        .collect();
    let prev_counts: Option<Vec<f64>> = prev
        .and_then(|p| {
            p.get("step_time_ms")?
                .get("histogram")?
                .get("counts")?
                .as_array()
                .cloned()
        })
        .map(|a| a.iter().map(|c| c.as_f64().unwrap_or(0.0)).collect());
    let out = match prev_counts {
        Some(pc) if pc.len() == counts.len() => counts
            .iter()
            .zip(&pc)
            .map(|(c, p)| (c - p).max(0.0))
            .collect(),
        _ => counts,
    };
    Some((bounds, out))
}

/// Series computed from two consecutive samples. Each is `None` when its inputs are not exposed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Derived {
    /// Sequences being prefilled or decoded (`active`).
    pub in_flight: Option<f64>,
    pub waiting: Option<f64>,
    pub requests_per_s: Option<f64>,
    /// Scheduler steps per second (`batch_steps`).
    pub steps_per_s: Option<f64>,
    /// Decode tokens/s aggregate (a generated-token counter; not exposed yet).
    pub decode_tok_s: Option<f64>,
    /// Prompt tokens/s (a prompt-token counter; not exposed yet).
    pub prompt_tok_s: Option<f64>,
    /// Growth of `processed_tokens` (the live sessions' context, prompt + generated) per second. An
    /// estimate: tokens of sessions that finished between samples are not counted.
    pub context_tok_s: Option<f64>,
    /// Prompt tokens restored from the prefix store per second (`prefix_reused_tokens`).
    pub prefix_reuse_tok_s: Option<f64>,
    /// Mean step time (`step_timing`: draft + forward + finish per step; present with WW_STEP_TIMING).
    pub step_ms: Option<f64>,
    /// Rows (sequences x tokens) per step under step timing.
    pub rows_per_step: Option<f64>,
    pub ttft_ms: Option<f64>,
    /// Mean TTFT of the requests whose first token arrived in this interval (`Δttft_ms_sum / Δttft_count`);
    /// None when none did.
    pub ttft_new_ms: Option<f64>,
    pub draft_acceptance: Option<f64>,
    pub errors_per_s: Option<f64>,
    /// `decode_arena_v2` hits / (hits + fallbacks) over the interval.
    pub arena_hit_ratio: Option<f64>,
    /// `meminfo_cache` skipped / (skipped + real) over the interval.
    pub meminfo_hit_ratio: Option<f64>,
    /// `decode_arena.decode_expert_fills` per second (expert uploads into the decode path).
    pub expert_fills_per_s: Option<f64>,
    /// `step_time_ms.p95` / `.max` (proposed schema).
    pub step_p95_ms: Option<f64>,
    pub step_max_ms: Option<f64>,
    /// `expert_cache` hits / (hits + misses) over the interval (proposed schema).
    pub expert_hit_ratio: Option<f64>,
    /// `queue.wait_ms_p50` (proposed schema).
    pub queue_wait_ms: Option<f64>,
}

impl Derived {
    pub fn compute(prev: &Value, cur: &Value, dt: f64) -> Derived {
        let d = |p: &str| delta(num(prev, p), num(cur, p));
        let df = |ps: &[&str]| delta(first(prev, ps), first(cur, ps));
        let r = |p: &str| rate(num(prev, p), num(cur, p), dt);
        let rf = |ps: &[&str]| rate(first(prev, ps), first(cur, ps), dt);
        let st_sum = |v: &Value| -> Option<f64> {
            Some(
                num(v, "step_timing.draft_ms_sum")?
                    + num(v, "step_timing.forward_ms_sum")?
                    + num(v, "step_timing.finish_ms_sum")?,
            )
        };
        let steps = d("step_timing.steps");
        let arena_hits = d("decode_arena_v2.arena_v2_hits");
        let arena_fb = d("decode_arena_v2.arena_v2_fallbacks");
        let mi_skip = d("meminfo_cache.queries_skipped");
        let mi_real = d("meminfo_cache.queries_real");
        Derived {
            in_flight: num(cur, "active"),
            waiting: num(cur, "waiting"),
            requests_per_s: r("requests_started"),
            steps_per_s: r("batch_steps"),
            // An aggregate counter when exposed, else the engine's per-request recent rates summed.
            decode_tok_s: rf(&GENERATED_TOKENS)
                .or_else(|| sum_requests(cur, "tok_s_recent", Some("decode"))),
            prompt_tok_s: rf(&PROMPT_TOKENS),
            context_tok_s: r("processed_tokens"),
            prefix_reuse_tok_s: r("prefix_reused_tokens"),
            step_ms: num(cur, "step_time_ms.p50")
                .or_else(|| ratio(delta(st_sum(prev), st_sum(cur)), steps)),
            rows_per_step: ratio(d("step_timing.rows_sum"), steps),
            ttft_ms: ratio(df(&TTFT_SUM), df(&TTFT_COUNT))
                .or_else(|| first(cur, &["ttft_ms", "last_ttft_ms"]))
                .or_else(|| mean_requests(cur, "ttft_ms")),
            ttft_new_ms: ratio(df(&TTFT_SUM), df(&TTFT_COUNT)),
            draft_acceptance: ratio(df(&DRAFT_ACCEPTED), df(&DRAFT_PROPOSED)).or_else(|| {
                ratio(
                    sum_requests(cur, "accepted_draft_tokens", None),
                    sum_requests(cur, "proposed_draft_tokens", None),
                )
            }),
            errors_per_s: r("request_errors.total"),
            arena_hit_ratio: ratio(arena_hits, arena_hits.zip(arena_fb).map(|(a, b)| a + b)),
            meminfo_hit_ratio: ratio(mi_skip, mi_skip.zip(mi_real).map(|(a, b)| a + b)),
            expert_fills_per_s: r("decode_arena.decode_expert_fills"),
            step_p95_ms: num(cur, "step_time_ms.p95"),
            step_max_ms: num(cur, "step_time_ms.max"),
            expert_hit_ratio: {
                let (h, m) = (d("expert_cache.hits"), d("expert_cache.misses"));
                ratio(h, h.zip(m).map(|(a, b)| a + b))
            },
            queue_wait_ms: num(cur, "queue.wait_ms_p50"),
        }
    }

    /// `(name, value)` in a fixed order (CSV columns, `--json`).
    pub fn fields(&self) -> Vec<(&'static str, Option<f64>)> {
        vec![
            ("in_flight", self.in_flight),
            ("waiting", self.waiting),
            ("requests_per_s", self.requests_per_s),
            ("steps_per_s", self.steps_per_s),
            ("decode_tok_s", self.decode_tok_s),
            ("prompt_tok_s", self.prompt_tok_s),
            ("context_tok_s", self.context_tok_s),
            ("prefix_reuse_tok_s", self.prefix_reuse_tok_s),
            ("step_ms", self.step_ms),
            ("rows_per_step", self.rows_per_step),
            ("ttft_ms", self.ttft_ms),
            ("draft_acceptance", self.draft_acceptance),
            ("errors_per_s", self.errors_per_s),
            ("arena_hit_ratio", self.arena_hit_ratio),
            ("meminfo_hit_ratio", self.meminfo_hit_ratio),
            ("expert_fills_per_s", self.expert_fills_per_s),
            ("step_p95_ms", self.step_p95_ms),
            ("step_max_ms", self.step_max_ms),
            ("expert_hit_ratio", self.expert_hit_ratio),
            ("queue_wait_ms", self.queue_wait_ms),
        ]
    }

    pub fn to_json(&self) -> Value {
        let mut m = Map::new();
        for (k, v) in self.fields() {
            m.insert(k.into(), v.map(Value::from).unwrap_or(Value::Null));
        }
        Value::Object(m)
    }
}

/// One row of the counters table.
#[derive(Clone, Debug, PartialEq)]
pub struct CounterRow {
    pub path: String,
    pub value: f64,
    /// Change per second over the last interval (clamped at 0 on a decrease).
    pub per_s: Option<f64>,
    /// Mean change per second since the baseline (first sample, or the last `r`).
    pub avg_per_s: Option<f64>,
}

pub fn counter_rows(
    prev: Option<(&Value, f64)>,
    base: Option<(&Value, f64)>,
    cur: &Value,
) -> Vec<CounterRow> {
    let lookup =
        |v: &Value| -> std::collections::HashMap<String, f64> { flatten(v).into_iter().collect() };
    let prev_map = prev.map(|(v, dt)| (lookup(v), dt));
    let base_map = base.map(|(v, dt)| (lookup(v), dt));
    flatten(cur)
        .into_iter()
        .map(|(path, value)| {
            let per_s = prev_map
                .as_ref()
                .and_then(|(m, dt)| rate(m.get(&path).copied(), Some(value), *dt));
            let avg_per_s = base_map
                .as_ref()
                .and_then(|(m, dt)| rate(m.get(&path).copied(), Some(value), *dt));
            CounterRow {
                path,
                value,
                per_s,
                avg_per_s,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn done_and_cancelled_rows_are_finished() {
        assert!(super::finished_phase("done") && super::finished_phase("cancelled"));
        assert!(!super::finished_phase("decode") && !super::finished_phase("queued"));
        assert_eq!(crate::app::phase_rank("cancelled"), crate::app::phase_rank("done"));
        assert_eq!(crate::overview::plain_phase("cancelled"), "cancelled");
    }

    use super::*;
    use serde_json::json;

    #[test]
    fn rates_and_resets() {
        assert_eq!(rate(Some(10.0), Some(30.0), 2.0), Some(10.0));
        assert_eq!(
            rate(Some(30.0), Some(10.0), 2.0),
            Some(0.0),
            "counter reset clamps to 0"
        );
        assert_eq!(rate(None, Some(10.0), 1.0), None);
        assert_eq!(rate(Some(1.0), None, 1.0), None);
        assert_eq!(rate(Some(1.0), Some(2.0), 0.0), None);
        assert_eq!(ratio(Some(3.0), Some(4.0)), Some(0.75));
        assert_eq!(ratio(Some(3.0), Some(0.0)), None);
    }

    #[test]
    fn derived_from_two_samples() {
        let a = json!({"active": 2, "requests_started": 10, "batch_steps": 100, "processed_tokens": 5000,
            "prefix_reused_tokens": 0, "request_errors": {"total": 1},
            "step_timing": {"steps": 100, "draft_ms_sum": 100.0, "forward_ms_sum": 1000.0, "finish_ms_sum": 100.0, "rows_sum": 400},
            "decode_arena_v2": {"arena_v2_hits": 90, "arena_v2_fallbacks": 10},
            "generated_tokens": 1000, "draft_proposed": 70, "draft_accepted": 35});
        let b = json!({"active": 3, "requests_started": 12, "batch_steps": 150, "processed_tokens": 4000,
            "prefix_reused_tokens": 2048, "request_errors": {"total": 1},
            "step_timing": {"steps": 150, "draft_ms_sum": 150.0, "forward_ms_sum": 1500.0, "finish_ms_sum": 150.0, "rows_sum": 600},
            "decode_arena_v2": {"arena_v2_hits": 120, "arena_v2_fallbacks": 10},
            "generated_tokens": 1500, "draft_proposed": 140, "draft_accepted": 91});
        let d = Derived::compute(&a, &b, 2.0);
        assert_eq!(d.in_flight, Some(3.0));
        assert_eq!(d.requests_per_s, Some(1.0));
        assert_eq!(d.steps_per_s, Some(25.0));
        assert_eq!(d.context_tok_s, Some(0.0), "a shrinking gauge clamps to 0");
        assert_eq!(d.prefix_reuse_tok_s, Some(1024.0));
        assert_eq!(d.errors_per_s, Some(0.0));
        assert!((d.step_ms.unwrap() - 12.0).abs() < 1e-9);
        assert_eq!(d.rows_per_step, Some(4.0));
        assert_eq!(d.arena_hit_ratio, Some(1.0));
        assert_eq!(d.decode_tok_s, Some(250.0));
        assert_eq!(d.draft_acceptance, Some(0.8));
        assert_eq!(d.prompt_tok_s, None);
        assert_eq!(d.ttft_ms, None);
        // An empty or non-object sample never panics.
        let e = Derived::compute(&json!(null), &json!({"active": "x"}), 1.0);
        assert_eq!(e, Derived::default());
    }

    #[test]
    fn proposed_schema_fields() {
        let fx: Value =
            serde_json::from_str(include_str!("../tests/fixtures/metrics-proposed.json")).unwrap();
        let mut prev = fx.clone();
        prev["expert_cache"]["hits"] = json!(fx["expert_cache"]["hits"].as_f64().unwrap() - 90.0);
        prev["expert_cache"]["misses"] =
            json!(fx["expert_cache"]["misses"].as_f64().unwrap() - 10.0);
        let d = Derived::compute(&prev, &fx, 1.0);
        assert_eq!(d.expert_hit_ratio, Some(0.9));
        assert_eq!(d.step_ms, num(&fx, "step_time_ms.p50"));
        assert_eq!(
            d.decode_tok_s,
            Some(0.0),
            "the aggregate counter wins (unchanged here)"
        );
        let (mut p2, mut c2) = (prev.clone(), fx.clone());
        p2.as_object_mut().unwrap().remove("generated_tokens");
        c2.as_object_mut().unwrap().remove("generated_tokens");
        assert_eq!(
            Derived::compute(&p2, &c2, 1.0).decode_tok_s,
            Some(61.2),
            "else requests[].tok_s_recent of decode rows"
        );
        assert!(d.ttft_ms.is_some());
        assert!(d.draft_acceptance.unwrap() > 0.0 && d.draft_acceptance.unwrap() <= 1.0);
        assert!(
            flatten(&fx)
                .iter()
                .all(|(k, _)| !k.starts_with("requests[")),
            "rows have their own table"
        );
        let (bounds, counts) = histogram_delta(None, &fx).unwrap();
        assert_eq!(counts.len(), bounds.len() + 1);
        let (_, zero) = histogram_delta(Some(&fx), &fx).unwrap();
        assert!(zero.iter().all(|c| *c == 0.0));
    }

    /// `tests/fixtures/metrics-engine.json` is written by the engine's own serializer
    /// (src/api/context_tests.rs `write_ww_top_engine_fixture`; the engine test fails when the
    /// file no longer matches its shape).
    #[test]
    fn engine_serializer_sample_parses() {
        let fx: Value =
            serde_json::from_str(include_str!("../tests/fixtures/metrics-engine.json")).unwrap();
        let mut prev = fx.clone();
        for (k, d) in [
            ("generated_tokens", 120.0),
            ("prompt_tokens", 4096.0),
            ("ttft_count", 2.0),
        ] {
            prev[k] = json!(fx[k].as_f64().unwrap() - d);
        }
        prev["ttft_ms_sum"] = json!(fx["ttft_ms_sum"].as_f64().unwrap() - 50.0);
        let d = Derived::compute(&prev, &fx, 2.0);
        assert_eq!(d.decode_tok_s, Some(60.0), "rate of generated_tokens");
        assert_eq!(d.prompt_tok_s, Some(2048.0), "rate of prompt_tokens");
        assert_eq!(
            d.ttft_ms,
            Some(25.0),
            "interval mean from ttft_ms_sum / ttft_count"
        );
        assert_eq!(d.step_ms, num(&fx, "step_time_ms.p50"));
        assert!(d.step_ms.is_some() && d.step_p95_ms.is_some() && d.step_max_ms.is_some());
        assert_eq!(d.expert_hit_ratio, None, "no lookups in the CPU sample");
        assert!(d.queue_wait_ms.is_some());
        let rows = requests(&fx).unwrap();
        assert_eq!(rows.len(), 2);
        let phases: Vec<&str> = rows.iter().filter_map(|r| r["phase"].as_str()).collect();
        assert_eq!(phases, ["decode", "done"]);
        assert!(
            rows.iter()
                .all(|r| r["id"].is_string() && r["tok_s_recent"].is_number())
        );
        assert_eq!(
            sum_requests(&fx, "tok_s_recent", Some("decode")),
            Some(61.25)
        );
        assert!(
            unix_s(rows[0]["started_at"].as_f64().unwrap()) < 2e9,
            "unix ms -> s"
        );
        let (bounds, counts) = histogram_delta(None, &fx).unwrap();
        assert_eq!(counts.len(), bounds.len() + 1);
        assert!(counts.iter().sum::<f64>() > 0.0);
        let flat = flatten(&fx);
        assert!(flat.iter().all(|(k, _)| !k.starts_with("requests[")));
        for k in [
            "generated_tokens",
            "expert_cache.hits",
            "prefix_tier.ram_bytes",
            "queue.depth",
            "errors.http_4xx",
            "uptime_s",
        ] {
            assert!(flat.iter().any(|(p, _)| p == k), "{k}");
        }
        // Across an engine upgrade (previous sample without the totals) the rate falls back to
        // the rows' engine-computed rates.
        let live: Value =
            serde_json::from_str(include_str!("../tests/fixtures/metrics-sample.json")).unwrap();
        assert_eq!(Derived::compute(&live, &fx, 1.0).decode_tok_s, Some(61.25));
    }

    #[test]
    fn unix_seconds_from_ms_or_s() {
        assert_eq!(unix_s(1_765_295_012_000.0), 1_765_295_012.0);
        assert_eq!(unix_s(1_765_295_012.25), 1_765_295_012.25);
    }

    #[test]
    fn live_sample_has_no_proposed_fields() {
        let live: Value =
            serde_json::from_str(include_str!("../tests/fixtures/metrics-sample.json")).unwrap();
        let d = Derived::compute(&live, &live, 1.0);
        assert_eq!(d.requests_per_s, Some(0.0));
        assert_eq!(d.decode_tok_s, None);
        assert_eq!(d.expert_hit_ratio, None);
        assert!(requests(&live).is_none() && histogram_delta(None, &live).is_none());
        assert!(flatten(&live).len() > 100);
    }

    #[test]
    fn flatten_keys() {
        let v = json!({"engine": "W", "a": 1, "b": {"c": true, "d": [{"class": "moe", "n": 2}, {"device": 1, "n": 3}, 4]},
                       "runtime_flags": {"generation": 5}});
        let f = flatten(&v);
        let keys: Vec<&str> = f.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "a",
                "b.c",
                "b.d[moe].n",
                "b.d[1].device",
                "b.d[1].n",
                "b.d[2]"
            ]
        );
        assert_eq!(f[1].1, 1.0);
    }

    #[test]
    fn counter_rows_rates() {
        let base = json!({"x": 0, "y": 5});
        let prev = json!({"x": 10, "y": 5});
        let cur = json!({"x": 20, "y": 1, "z": 3});
        let rows = counter_rows(Some((&prev, 1.0)), Some((&base, 4.0)), &cur);
        assert_eq!(
            rows[0],
            CounterRow {
                path: "x".into(),
                value: 20.0,
                per_s: Some(10.0),
                avg_per_s: Some(5.0)
            }
        );
        assert_eq!(rows[1].per_s, Some(0.0));
        assert_eq!(rows[2].per_s, None, "a new field has no rate yet");
    }
}
