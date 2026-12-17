//! `thinking_temperature` / `WW_THINKING_TEMPERATURE` through the scheduler
//! over the scripted engine: which temperature each step's sampler reads.
//!
//! The script is "Let", " me", " think.", "</think>", "Hello", " world."
//! (one token per step, then end of sequence), so with thinking on steps 1-4
//! are inside the thinking segment (the fourth commits `</think>`) and steps
//! 5-6 sample the visible answer.
use super::tests::TestEngine;
use super::*;
use crate::runtime_flags::{Store, FLAGS, THINKING_TEMPERATURE};
use crate::thinking_temperature::Step;
use scheduler::Limits;

const PIECES: [&str; 6] = ["Let", " me", " think.", "</think>", "Hello", " world."];

fn script(tok: &Tokenizer) -> Vec<u32> {
    PIECES.iter().map(|p| tok.token_to_id(p).unwrap()).collect()
}

fn prepared(thinking: bool, temperature: f32, thinking_temperature: Option<f32>) -> Prepared {
    Prepared {
        model: DEFAULT_MODEL_ID.into(),
        ids: vec![7],
        thinking,
        tools: false,
        max_tokens: 64,
        requested: Some(64),
        temperature,
        thinking_temperature,
        think_style: None,
        seed: None,
        stops: vec![],
        stream: false,
        include_usage: false,
        default_max: DEFAULT_MAX_TOKENS,
        dropped: vec![],
        namespaces: vec![],
        client_tag: None,
        tool_rules: Default::default(),
    }
}
fn job_from(input: Prepared) -> (Job, oneshot::Receiver<Result<Value>>) {
    let (send, recv) = oneshot::channel();
    let job = Job { input, wire: Wire::OpenAi, reply: Reply::Json(send), track: live::Track::default(), restore: Default::default() };
    (job, recv)
}
fn job(thinking: bool, temperature: f32, thinking_temperature: Option<f32>) -> (Job, oneshot::Receiver<Result<Value>>) {
    job_from(prepared(thinking, temperature, thinking_temperature))
}

/// The process-wide flag cell, reset when the test ends (also on a panic).
struct FlagCell;
impl FlagCell {
    fn set(value: Option<&str>) -> Self {
        THINKING_TEMPERATURE.set(Some(crate::thinking_temperature::encode(value)));
        Self
    }
    /// No override now (the boot environment: unset in the tests); reset at the end.
    fn unset() -> Self {
        THINKING_TEMPERATURE.set(None);
        Self
    }
}
impl Drop for FlagCell {
    fn drop(&mut self) {
        THINKING_TEMPERATURE.set(None);
    }
}

/// Runs one job to completion on `engine` (the default script unless the
/// engine has one) with `store`; returns each step's sampling and the answer.
fn run_steps(mut engine: TestEngine, job: (Job, oneshot::Receiver<Result<Value>>), store: &Store) -> (Vec<Step>, Value) {
    let tok = super::conformance_tests::tokenizer();
    if engine.script.is_empty() {
        engine.script = script(&tok);
    }
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = mpsc::channel(1);
    let (job, done) = job;
    tx.try_send(job).unwrap_or_else(|_| panic!("empty queue"));
    drop(tx);
    let metrics = Mutex::new(Metrics::default());
    let limits = Limits { resident: 1, live: 1, quantum: 32 };
    scheduler::schedule_with_flags(&mut engine, &tok, rx, limits, &metrics, runtime.handle(), store);
    let answer = done.blocking_recv().unwrap().unwrap();
    let steps = engine.samplings.iter().map(|t| { assert_eq!(t.len(), 1); t[0] }).collect();
    (steps, answer)
}
/// `run_steps`, temperatures only.
fn run(engine: TestEngine, job: (Job, oneshot::Receiver<Result<Value>>), store: &Store) -> (Vec<f32>, Value) {
    let (steps, answer) = run_steps(engine, job, store);
    (steps.iter().map(|s| s.temperature).collect(), answer)
}
fn close() -> Option<u32> {
    super::conformance_tests::tokenizer().token_to_id("</think>")
}

fn store() -> &'static Store {
    Box::leak(Box::new(Store::new(&FLAGS, |_| None, || None, |_| None)))
}

#[test]
fn thinking_steps_sample_at_the_thinking_value_and_visible_steps_at_the_request_temperature() {
    let _g = crate::runtime_flags::test_lock();
    let (steps, answer) = run(TestEngine::default(), job(true, 1., Some(0.3)), store());
    assert_eq!(steps, [0.3, 0.3, 0.3, 0.3, 1., 1.]);
    let message = &answer["choices"][0]["message"];
    assert_eq!((message["reasoning_content"].as_str(), message["content"].as_str()),
               (Some("Let me think."), Some("Hello world.")));
    // The answer is the same text: only the sampler's temperature differs.
    let (_, plain) = run(TestEngine::default(), job(true, 1., None), store());
    assert_eq!(plain["choices"][0]["message"], answer["choices"][0]["message"]);
}

#[test]
fn off_is_the_request_temperature_on_every_step() {
    let _g = crate::runtime_flags::test_lock();
    for t in [0., 0.7, 1.] {
        let (steps, _) = run(TestEngine::default(), job(true, t, None), store());
        assert_eq!(steps, [t; 6]);
        let (steps, _) = run(TestEngine::default(), job(false, t, None), store());
        assert_eq!(steps, [t; 6]);
    }
    // Flag 0 with a greedy request: greedy throughout, as without the flag.
    let _cell = FlagCell::set(Some("0"));
    let (steps, _) = run(TestEngine::default(), job(true, 0., None), store());
    assert_eq!(steps, [0.; 6]);
    // A request without thinking ignores both the flag and its own field.
    let (steps, _) = run(TestEngine::default(), job(false, 1., Some(0.)), store());
    assert_eq!(steps, [1.; 6]);
}

#[test]
fn the_request_field_wins_over_the_flag() {
    let _g = crate::runtime_flags::test_lock();
    let _cell = FlagCell::set(Some("0.6"));
    let (steps, _) = run(TestEngine::default(), job(true, 1., None), store());
    assert_eq!(steps, [0.6, 0.6, 0.6, 0.6, 1., 1.]);
    let (steps, _) = run(TestEngine::default(), job(true, 1., Some(0.)), store());
    assert_eq!(steps, [0., 0., 0., 0., 1., 1.]);
    // A request field equal to its own temperature switches nothing.
    let (steps, _) = run(TestEngine::default(), job(true, 1., Some(1.)), store());
    assert_eq!(steps, [1.; 6]);
    // The flag set back to empty (off): the request temperature again.
    drop(_cell);
    let _off = FlagCell::set(Some(""));
    let (steps, _) = run(TestEngine::default(), job(true, 1., None), store());
    assert_eq!(steps, [1.; 6]);
}

/// `POST /admin/flags` mid-request: a change submitted while step 2 runs is
/// invisible to that step and applies from step 3 (the next boundary); the
/// visible segment then still uses the request temperature.
#[test]
fn a_runtime_change_applies_from_the_next_step() {
    let _g = crate::runtime_flags::test_lock();
    let _reset = FlagCell::unset();
    let store = store();
    let reply = Arc::new(Mutex::new(None));
    let reply2 = reply.clone();
    let engine = TestEngine {
        step_hook: Some(Box::new(move |n| {
            if n == 2 {
                let change = store.parse(&json!({"set": {"WW_THINKING_TEMPERATURE": "0"}})).unwrap();
                *reply2.lock().unwrap() = Some(store.submit(change));
            }
        })),
        ..Default::default()
    };
    let (steps, _) = run(engine, job(true, 1., None), store);
    assert_eq!(steps, [1., 1., 0., 0., 1., 1.]);
    let answer = reply.lock().unwrap().take().unwrap().blocking_recv().unwrap();
    assert!(matches!(answer, crate::runtime_flags::Outcome::Applied { generation: 1, .. }), "{answer:?}");
    assert_eq!(crate::thinking_temperature::configured(), Some(0.));
    // Invalid values are refused before anything is queued.
    for bad in ["-0.1", "2.5", "x", " 0"] {
        assert!(store.parse(&json!({"set": {"WW_THINKING_TEMPERATURE": bad}})).is_err(), "{bad:?}");
    }
}

/// The boundary cut rides with the thinking value: set on every thinking
/// step while the value differs from the request's (so the model cuts an
/// accepted chain right after `</think>`), never on visible steps, never with
/// the flag off or an equal value (byte-identical).
#[test]
fn the_boundary_cut_is_set_only_while_the_values_differ() {
    let _g = crate::runtime_flags::test_lock();
    let (steps, _) = run_steps(TestEngine::default(), job(true, 1., Some(0.3)), store());
    let cuts: Vec<_> = steps.iter().map(|s| s.boundary).collect();
    assert_eq!(cuts, [close(), close(), close(), close(), None, None]);
    assert!(close().is_some());
    for j in [job(true, 1., None), job(true, 1., Some(1.)), job(false, 1., Some(0.))] {
        let (steps, _) = run_steps(TestEngine::default(), j, store());
        assert!(steps.iter().all(|s| s.boundary.is_none() && s.temperature == 1.), "{steps:?}");
    }
}

/// An output that never closes its thinking (here: the output ends inside the
/// reasoning) samples every token at the thinking value.
#[test]
fn an_unclosed_thinking_segment_samples_everything_at_the_thinking_value() {
    let _g = crate::runtime_flags::test_lock();
    let tok = super::conformance_tests::tokenizer();
    let engine = TestEngine {
        script: ["Let", " me", " think."].iter().map(|p| tok.token_to_id(p).unwrap()).collect(),
        ..Default::default()
    };
    let (steps, answer) = run_steps(engine, job(true, 1., Some(0.3)), store());
    assert_eq!(steps.iter().map(|s| s.temperature).collect::<Vec<_>>(), [0.3; 3]);
    assert!(steps.iter().all(|s| s.boundary == close()));
    assert_eq!(answer["choices"][0]["message"]["reasoning_content"], "Let me think.");
}

/// A real multi-turn request whose history (the prompt) contains `</think>`:
/// the parser sees only this request's output, so the new output still
/// starts inside its thinking segment.
#[test]
fn history_containing_the_boundary_does_not_end_the_segment() {
    let _g = crate::runtime_flags::test_lock();
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, ApiConfig::default(), 4096);
    let req = json!({"model":DEFAULT_MODEL_ID,"thinking_temperature":0.3,
        "chat_template_kwargs":{"drop_thinking":false},
        "messages":[{"role":"user","content":"x"},
                    {"role":"assistant","content":"Hello world.","reasoning_content":"Let me think."},
                    {"role":"user","content":"x x"}]});
    let input = prepare(req, &state, false, Wire::OpenAi).unwrap();
    assert!(input.thinking);
    assert!(input.ids.contains(&close().unwrap()), "the history renders </think>");
    let mut input = input;
    input.max_tokens = 64;
    input.temperature = 1.;
    let (steps, _) = run(TestEngine::default(), job_from(input), store());
    assert_eq!(steps, [0.3, 0.3, 0.3, 0.3, 1., 1.]);
}

/// Thinking disabled on a real wire request (Anthropic `thinking.type:
/// disabled`): the flag and the request's own `thinking.temperature` are
/// inert (still range-checked: API.md), every step at the request temperature.
#[test]
fn thinking_disabled_on_the_wire_makes_the_flag_inert() {
    let _g = crate::runtime_flags::test_lock();
    let _cell = FlagCell::set(Some("0"));
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, ApiConfig::default(), 4096);
    let req = |t: Value| json!({"model":DEFAULT_MODEL_ID,"max_tokens":64,"temperature":1,
        "thinking":{"type":"disabled","temperature":t},"messages":[{"role":"user","content":"x x"}]});
    let input = prepare(req(json!(0.2)), &state, false, Wire::Anthropic).unwrap();
    assert!(!input.thinking);
    assert_eq!(input.thinking_temperature, Some(0.2));
    let (steps, _) = run_steps(TestEngine::default(), job_from(input), store());
    assert!(steps.iter().all(|s| *s == Step { temperature: 1., boundary: None, thinking: None }), "{steps:?}");
    // Validated even when disabled.
    assert!(prepare(req(json!(3)), &state, false, Wire::Anthropic).is_err());
}

/// Review F2: on both wires a request temperature (and thinking temperature)
/// below 1e-6 arrives greedy (0); 1e-5 is kept as sent.
#[test]
fn a_tiny_temperature_is_greedy_on_every_wire() {
    let _g = crate::runtime_flags::test_lock();
    let tok = super::conformance_tests::tokenizer();
    let (state, _jobs) = super::conformance_tests::state_with(&tok, ApiConfig::default(), 4096);
    for (t, want) in [(1e-40f64, 0f32), (1e-7, 0.), (1e-5, 1e-5)] {
        let openai = json!({"model":DEFAULT_MODEL_ID,"temperature":t,"thinking_temperature":t,
            "messages":[{"role":"user","content":"x x"}]});
        let input = prepare(openai, &state, false, Wire::OpenAi).unwrap();
        assert_eq!((input.temperature, input.thinking_temperature), (want, Some(want)), "openai {t:e}");
        let anthropic = json!({"model":DEFAULT_MODEL_ID,"max_tokens":64,"temperature":t,
            "thinking":{"type":"enabled","temperature":t},"messages":[{"role":"user","content":"x x"}]});
        let input = prepare(anthropic, &state, false, Wire::Anthropic).unwrap();
        assert_eq!((input.temperature, input.thinking_temperature), (want, Some(want)), "anthropic {t:e}");
    }
}
