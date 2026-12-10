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
use scheduler::Limits;

const PIECES: [&str; 6] = ["Let", " me", " think.", "</think>", "Hello", " world."];

fn script(tok: &Tokenizer) -> Vec<u32> {
    PIECES.iter().map(|p| tok.token_to_id(p).unwrap()).collect()
}

fn job(thinking: bool, temperature: f32, thinking_temperature: Option<f32>) -> (Job, oneshot::Receiver<Result<Value>>) {
    let (send, recv) = oneshot::channel();
    let input = Prepared {
        model: DEFAULT_MODEL_ID.into(),
        ids: vec![7],
        thinking,
        tools: false,
        max_tokens: 64,
        requested: Some(64),
        temperature,
        thinking_temperature,
        seed: None,
        stops: vec![],
        stream: false,
        include_usage: false,
        default_max: DEFAULT_MAX_TOKENS,
        dropped: vec![],
        namespaces: vec![],
        client_tag: None,
    };
    let job = Job { input, wire: Wire::OpenAi, reply: Reply::Json(send), track: live::Track::default() };
    (job, recv)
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

/// Runs one job to completion on `engine` with `store`; returns each step's
/// temperature and the answer.
fn run(mut engine: TestEngine, job: (Job, oneshot::Receiver<Result<Value>>), store: &Store) -> (Vec<f32>, Value) {
    let tok = super::conformance_tests::tokenizer();
    engine.script = script(&tok);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (tx, rx) = mpsc::channel(1);
    let (job, done) = job;
    tx.try_send(job).unwrap_or_else(|_| panic!("empty queue"));
    drop(tx);
    let metrics = Mutex::new(Metrics::default());
    let limits = Limits { resident: 1, live: 1, quantum: 32 };
    scheduler::schedule_with_flags(&mut engine, &tok, rx, limits, &metrics, runtime.handle(), store);
    let answer = done.blocking_recv().unwrap().unwrap();
    let steps = engine.temperatures.iter().map(|t| { assert_eq!(t.len(), 1); t[0] }).collect();
    (steps, answer)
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
