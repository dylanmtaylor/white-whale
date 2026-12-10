use super::*;
use std::sync::Mutex as StdMutex;

// ---- A test registry over its own cells ---------------------------------

static TA: Override = Override::new();
static TN: Override = Override::new();
static TI: Override = Override::new();
/// The test registry's cells are shared by the tests below.
static SERIAL: StdMutex<()> = StdMutex::new(());
/// Tests that read or change the process store and its cells.
static GLOBAL: StdMutex<()> = StdMutex::new(());
pub(super) fn global_lock() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn num(v: &str) -> bool {
    v.parse::<u64>().is_ok_and(|n| (1..=4096).contains(&n))
}
static TEST_FLAGS: [Flag; 3] = [
    Flag { name: "WW_TEST_A", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&TA), idle_only: false },
    Flag { name: "WW_TEST_N", accepts: "1..=4096", valid: num,
           encode: |v| v.map_or(64, |s| s.parse().unwrap()), target: Target::Cell(&TN), idle_only: false },
    Flag { name: "WW_TEST_IDLE", accepts: "0 or 1", valid: bool01, encode: enc_one,
           target: Target::Cell(&TI), idle_only: true },
];
fn test_env(name: &str) -> Option<String> {
    match name {
        "WW_TEST_A" => Some("1".into()),
        "WW_AUDITED" => Some("0".into()),
        _ => None,
    }
}
fn no_guard() -> Option<String> {
    None
}
fn no_audit(_: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    None
}
/// Refuses WW_TEST_N=13 (stands in for the decode arena v2 audit).
fn audit_13(view: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    (view("WW_TEST_N").as_deref() == Some("13")).then(|| "WW_TEST_N=13 is outside the audit".into())
}
fn store() -> (Store, std::sync::MutexGuard<'static, ()>) {
    let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for cell in [&TA, &TN, &TI] {
        cell.set(None);
    }
    (Store::new(&TEST_FLAGS, test_env, no_guard, audit_13), guard)
}
fn set(pairs: &[(&str, &str)]) -> Value {
    let map: Map<String, Value> = pairs.iter().map(|(k, v)| (k.to_string(), Value::from(*v))).collect();
    json!({ "set": map })
}
fn applied(rx: oneshot::Receiver<Outcome>) -> Outcome {
    rx.blocking_recv().expect("answered")
}

#[test]
fn get_lists_every_flag_at_its_boot_value_and_generation_zero() {
    let (s, _g) = store();
    let snap = s.snapshot();
    assert_eq!(snap["generation"], 0);
    assert_eq!(snap["switchable"], json!(["WW_TEST_A", "WW_TEST_N", "WW_TEST_IDLE"]));
    assert_eq!(snap["flags"], json!({"WW_TEST_A": "1", "WW_TEST_N": "", "WW_TEST_IDLE": ""}));
}

#[test]
fn unknown_boot_only_and_invalid_values_are_refused_with_nothing_queued() {
    let (s, _g) = store();
    let err = |body: Value| s.parse(&body).unwrap_err();
    assert!(err(set(&[("NOT_A_FLAG", "1")])).contains("unknown flag"));
    assert!(err(set(&[("WW_HOP_FUSION", "staging")])).contains("boot-only"));
    assert!(err(set(&[("WW_TEST_A", "2")])).contains("invalid"));
    assert!(err(set(&[("WW_TEST_A", " 1")])).contains("invalid"));
    assert!(err(set(&[("WW_TEST_N", "0")])).contains("invalid"));
    assert!(err(json!({"set": {"WW_TEST_A": 1}})).contains("must be a string"));
    assert!(err(json!({"set": {}})).contains("empty"));
    assert!(err(json!({"flags": {"WW_TEST_A": "1"}})).contains("body must be"));
    assert!(err(json!({"set": {"WW_TEST_A": "1"}, "extra": 1})).contains("unknown field"));
    assert!(err(json!([1])).contains("body must be"));
    // Audit refusal (the decode arena v2 allow-list stand-in).
    assert!(err(set(&[("WW_TEST_N", "13")])).contains("audit"));
    assert!(!s.has_pending());
    assert_eq!(s.generation(), 0);
    assert_eq!((TA.get(), TN.get(), TI.get()), (None, None, None));
}

#[test]
fn a_request_with_one_bad_flag_applies_nothing() {
    let (s, _g) = store();
    assert!(s.parse(&set(&[("WW_TEST_A", "0"), ("WW_TEST_N", "bogus")])).is_err());
    assert!(s.parse(&set(&[("WW_TEST_N", "128"), ("WW_TEST_B", "1")])).is_err());
    assert_eq!(s.service(false), 0);
    assert_eq!((TA.get(), TN.get()), (None, None));
    assert_eq!(s.snapshot()["flags"]["WW_TEST_A"], "1");
}

#[test]
fn values_publish_only_at_the_boundary_and_all_together() {
    let (s, _g) = store();
    let change = s.parse(&set(&[("WW_TEST_A", "0"), ("WW_TEST_N", "128")])).unwrap();
    let rx = s.submit(change);
    // Mid-step: the request is queued, the cells (what every launch of the
    // running step reads) and the reported values are unchanged.
    assert!(s.has_pending());
    assert_eq!((TA.get(), TN.get()), (None, None));
    assert_eq!(s.snapshot()["generation"], 0);
    // The boundary adopts it.
    assert_eq!(s.service(true), 1);
    assert_eq!((TA.flag(), TN.get()), (Some(false), Some(128)));
    match applied(rx) {
        Outcome::Applied { applied, generation } => {
            assert_eq!(generation, 1);
            assert_eq!(
                s.applied_json(&applied, generation),
                json!({"applied": {"WW_TEST_A": "0", "WW_TEST_N": "128"}, "generation": 1, "quiesced": true})
            );
        }
        other => panic!("{other:?}"),
    }
    let snap = s.snapshot();
    assert_eq!(snap["generation"], 1);
    assert_eq!(snap["flags"], json!({"WW_TEST_A": "0", "WW_TEST_N": "128", "WW_TEST_IDLE": ""}));
    // "" = unset: the reader's own parse of no value, not the boot value.
    let rx = s.submit(s.parse(&set(&[("WW_TEST_N", "")])).unwrap());
    s.service(false);
    assert!(matches!(applied(rx), Outcome::Applied { generation: 2, .. }));
    assert_eq!(TN.get(), Some(64));
    assert_eq!(s.snapshot()["flags"]["WW_TEST_N"], "");
}

#[test]
fn queued_changes_adopt_in_order_with_one_generation_each() {
    let (s, _g) = store();
    let a = s.submit(s.parse(&set(&[("WW_TEST_N", "8")])).unwrap());
    let b = s.submit(s.parse(&set(&[("WW_TEST_N", "16")])).unwrap());
    assert_eq!(s.service(false), 2);
    assert!(matches!(applied(a), Outcome::Applied { generation: 1, .. }));
    assert!(matches!(applied(b), Outcome::Applied { generation: 2, .. }));
    assert_eq!(TN.get(), Some(16));
}

#[test]
fn reset_restores_the_boot_values_and_clears_every_override() {
    let (s, _g) = store();
    let rx = s.submit(s.parse(&set(&[("WW_TEST_A", "0"), ("WW_TEST_IDLE", "1")])).unwrap());
    s.service(false);
    applied(rx);
    let rx = s.submit(Change::Reset);
    s.service(false);
    match applied(rx) {
        Outcome::Applied { applied, generation } => {
            assert_eq!(generation, 2);
            assert_eq!(applied.len(), 3);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!((TA.get(), TN.get(), TI.get()), (None, None, None));
    assert_eq!(s.snapshot()["flags"], json!({"WW_TEST_A": "1", "WW_TEST_N": "", "WW_TEST_IDLE": ""}));
}

#[test]
fn idle_only_flags_answer_busy_on_a_busy_engine_and_apply_nothing() {
    let (s, _g) = store();
    let rx = s.submit(s.parse(&set(&[("WW_TEST_A", "0"), ("WW_TEST_IDLE", "1")])).unwrap());
    s.service(true);
    assert!(matches!(applied(rx), Outcome::Busy(m) if m.contains("WW_TEST_IDLE")));
    assert_eq!((TA.get(), TI.get()), (None, None));
    assert_eq!(s.generation(), 0);
    // Setting an idle-only flag to its current value is not a change.
    let rx = s.submit(s.parse(&set(&[("WW_TEST_A", "0"), ("WW_TEST_IDLE", "")])).unwrap());
    s.service(true);
    assert!(matches!(applied(rx), Outcome::Applied { generation: 1, .. }));
    // Idle: applied.
    let rx = s.submit(s.parse(&set(&[("WW_TEST_IDLE", "1")])).unwrap());
    s.service(false);
    assert!(matches!(applied(rx), Outcome::Applied { generation: 2, .. }));
    assert_eq!(TI.flag(), Some(true));
}

#[test]
fn a_guard_refuses_every_change() {
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = Store::new(&TEST_FLAGS, test_env, || Some("WW_DECODE_GRAPH is on".into()), no_audit);
    assert!(s.parse(&set(&[("WW_TEST_A", "0")])).unwrap_err().contains("WW_DECODE_GRAPH"));
}

#[test]
fn a_stopped_worker_answers_stopped() {
    let (s, _g) = store();
    let queued = s.submit(s.parse(&set(&[("WW_TEST_A", "0")])).unwrap());
    s.close();
    assert_eq!(applied(queued), Outcome::Stopped);
    let later = s.submit(Change::Reset);
    assert_eq!(applied(later), Outcome::Stopped);
    assert_eq!(TA.get(), None);
}

// ---- The real registry ---------------------------------------------------

fn real(env: fn(&str) -> Option<String>) -> Store {
    Store::new(&FLAGS, env, no_guard, no_audit)
}

#[test]
fn registry_names_are_unique_and_read_somewhere_in_the_engine() {
    let mut names: Vec<&str> = FLAGS.iter().map(|f| f.name).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), FLAGS.len());
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = String::new();
    for dir in ["src", "native"] {
        for entry in std::fs::read_dir(root.join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.file_name().unwrap() == "runtime_flags.rs" || path.is_dir() {
                continue;
            }
            sources.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
        }
    }
    for name in names {
        assert!(sources.contains(&format!("\"{name}\"")), "{name} has no reader");
    }
}

/// Class B (docs/notes/runtime-flags-2026-12-07.md): allocation, sizing, stream or
/// path decisions made once at boot. None of them is accepted.
const BOOT_ONLY: &[&str] = &[
    "WW_HOP_FUSION", "WW_HOP_FUSION_STAGING", "WW_HOP_FUSION_TP_INPUT", "WW_HOP_FUSION_TP_RETURN",
    "WW_HOP_FUSION_COLLECT", "WW_HOP_FUSION_MODE", "WW_UPLOAD_STREAM", "WW_HC_SIDE_STREAM",
    "WW_DECODE_ARENA", "WW_DECODE_ARENA_MIB", "WW_PROMPT_BUFFER_RELEASE", "WW_MEMINFO_CACHE",
    "WW_FETCH_SPLIT", "WW_EARLY_STAGING", "WW_LAZY_CAPACITY", "WW_MOE_CACHE_GIB", "WW_DRAFTER",
    "WW_SPEC_K", "WW_SPEC_K_SOLO", "WW_MOE_STATS", "WW_RES_ACQUIRE_LITE", "WW_DECODE_GRAPH",
    "WW_MOE_CUDA_GRAPH", "WW_RESIDENT_NOWAIT", "WW_MAX_SEQS", "WW_TRANSIENT_POOL_MIB",
    "WW_PREFILL_MX_TILES", "WW_FAST_ATTN", "WW_CP_INDEX", "WW_PEER_OUTPUT_RING",
];

#[test]
fn class_b_flags_are_refused() {
    let s = real(|_| None);
    for name in BOOT_ONLY {
        assert!(s.index(name).is_none(), "{name} must stay boot-only");
        let err = s.parse(&set(&[(name, "1")])).unwrap_err();
        assert!(err.contains("boot-only"), "{name}: {err}");
    }
}

#[test]
fn every_flag_accepts_unset_and_its_documented_values_only() {
    let s = real(|_| None);
    let good: &[(&str, &[&str])] = &[
        ("WW_DECODE_INDEX_MMA", &["0", "1", "3"]),
        ("WW_INDEX_SCORE_EPILOGUE", &["0", "1", "2", "3"]),
        ("WW_SPLIT_ARGMAX", &["0", "1", "greedy"]),
        ("WW_HEAD_TOKEN_TILES", &["1", "2", "4", "8"]),
        ("WW_VERIFY_MX_TILES", &["1", "2", "4"]),
        ("WW_VERIFY_MX_TILES_UPTO", &["0", "48", "4096"]),
        ("WW_STABLE_DOT_WS_R", &["4", "8", "16"]),
        ("WW_STABLE_DOT_WS_TB", &["4", "8", "16"]),
        ("WW_INDEX_SELECT_BATCH_MIB", &["1", "64", "512"]),
        ("WW_FAST_ATTN_V3_MIN_ROWS", &["0", "1", "16", "32", "4096"]),
        ("WW_CONFIDENCE_THRESHOLD", &["0", "0.4", "1"]),
        ("WW_CONFIDENCE_BATCH_DELTA", &["0", "0.1", "1"]),
        ("WW_TREE_LOWCONF_WIDTH", &["2", "3", "4"]),
        ("WW_TREE_LOWCONF_DEPTH", &["1", "2"]),
        ("WW_TREE_LOWCONF_MAX_CONF", &["0", "0.4", "1"]),
        ("WW_GATE_MIN_CHAIN", &["0", "1", "2"]),
        ("WW_DRAFT_SKIP_AFTER", &["1", "4", "64"]),
        ("WW_DRAFT_SKIP_PROBE_EVERY", &["1", "8", "64"]),
        ("WW_SPEC_SAMPLING_DRAFT_TEMP", &["1", "0.4", "1.5", "4"]),
        ("WW_SPEC_SAMPLING_ADAPTIVE_TAU", &["0.7", "0.9", "1"]),
        ("WW_SPEC_ACCEPT", &["exact", "typical"]),
        ("WW_SPEC_ACCEPT_EPS", &["0.09", "0.05", "1"]),
        ("WW_SPEC_ACCEPT_DELTA", &["0.3", "0.2", "1"]),
        ("WW_THINKING_TEMPERATURE", &["0", "0.3", "1", "1.5", "2"]),
        ("WW_THINK_STYLE", &["none", "terse"]),
        ("WW_PREFIX_TURN_MIN_GAP", &["128", "1024", "4097", "16384"]),
    ];
    for flag in &FLAGS {
        let values = good.iter().find(|(n, _)| *n == flag.name).map_or(&["0", "1"][..], |(_, v)| v);
        for v in values.iter().chain(&[""]) {
            assert!(s.parse(&set(&[(flag.name, v)])).is_ok(), "{}={v:?}", flag.name);
        }
        for v in ["2x", "true", "-1", "1.5", "4097", "on", " 1", "+1"] {
            if values.contains(&v) {
                continue;
            }
            assert!(s.parse(&set(&[(flag.name, v)])).is_err(), "{}={v:?} accepted", flag.name);
        }
    }
    assert!(s.parse(&set(&[("WW_INDEX_SELECT_BATCH_MIB", "513")])).is_err());
    assert!(s.parse(&set(&[("WW_FAST_ATTN_V3_MIN_ROWS", "0x10")])).is_err());
    assert!(s.parse(&set(&[("WW_FAST_ATTN_V3_MIN_ROWS", "99999")])).is_err());
    assert!(s.parse(&set(&[("WW_CONFIDENCE_THRESHOLD", "NaN")])).is_err());
    for (name, bad) in [
        ("WW_GATE_MIN_CHAIN", "3"), ("WW_DRAFT_SKIP_AFTER", "0"), ("WW_DRAFT_SKIP_AFTER", "65"),
        ("WW_DRAFT_SKIP_PROBE_EVERY", "0"), ("WW_DRAFT_SKIP_PROBE_EVERY", "08x"), ("WW_DRAFT_SKIP", "2"),
    ] {
        assert!(s.parse(&set(&[(name, bad)])).is_err(), "{name}={bad:?} accepted");
    }
}

#[test]
fn encodings_match_the_boot_readers() {
    let code = |name: &str, v: Option<&str>| (FLAGS.iter().find(|f| f.name == name).unwrap().encode)(v);
    assert_eq!(code("WW_FAST_ATTN_V2", Some("1")), 1);
    assert_eq!(code("WW_THINK_STYLE", None), 0);
    assert_eq!(code("WW_THINK_STYLE", Some("none")), 0);
    assert_eq!(code("WW_THINK_STYLE", Some("terse")), 1);
    assert_eq!(code("WW_PREFIX_TURN_STEPS", None), 0);
    assert_eq!(code("WW_PREFIX_TURN_STEPS", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_TURN_MIN_GAP", None), 1024);
    assert_eq!(code("WW_PREFIX_TURN_MIN_GAP", Some("512")), 512);
    assert_eq!(code("WW_FAST_ATTN_V2", Some("0")), 0);
    assert_eq!(code("WW_FAST_ATTN_V2", None), 0);
    assert_eq!(code("WW_FAST_ATTN_V3", Some("1")), 1);
    assert_eq!(code("WW_FAST_ATTN_V3_MIN_ROWS", None), 0);
    assert_eq!(code("WW_FAST_ATTN_V3_MIN_ROWS", Some("16")), 16);
    assert_eq!(code("WW_FAST_ATTN_V3_MIN_ROWS", Some("4096")), 4096);
    assert_eq!(code("WW_DECODE_INDEX_MMA", Some("3")), 3);
    assert_eq!(code("WW_DECODE_INDEX_MMA", Some("0")), 0);
    assert_eq!(code("WW_DECODE_INDEX_MMA", None), 0);
    assert_eq!(code("WW_INDEX_SCORE_EPILOGUE", None), 1);
    assert_eq!(code("WW_INDEX_SCORE_EPILOGUE", Some("0")), 1);
    assert_eq!(code("WW_INDEX_SCORE_EPILOGUE", Some("2")), 2);
    assert_eq!(code("WW_INDEX_SELECT_BATCH_MIB", None), 64 << 20);
    assert_eq!(code("WW_INDEX_SELECT_BATCH_MIB", Some("8")), 8 << 20);
    assert_eq!(code("WW_HEAD_TOKEN_TILES", None), 0);
    assert_eq!(code("WW_HEAD_TOKEN_TILES", Some("8")), 8);
    assert_eq!(code("WW_VERIFY_MX_TILES", None), 1);
    assert_eq!(code("WW_VERIFY_MX_TILES", Some("4")), 4);
    assert_eq!(code("WW_VERIFY_MX_TILES_UPTO", None), 0);
    assert_eq!(code("WW_VERIFY_MX_TILES_UPTO", Some("48")), 48);
    assert_eq!(code("WW_STABLE_DOT_WS_R", None), 0);
    assert_eq!(code("WW_STABLE_DOT_WS_TB", None), 8);
    assert_eq!(code("WW_STABLE_DOT_WS_TB", Some("16")), 16);
    assert_eq!(code("WW_SPLIT_ARGMAX", Some("greedy")), 2);
    assert_eq!(code("WW_SPLIT_ARGMAX", Some("1")), 1);
    assert_eq!(code("WW_SPLIT_ARGMAX", None), 0);
    assert_eq!(code("WW_DENSE_GROUPED", Some("1")), 1);
    assert_eq!(code("WW_CONFIDENCE_THRESHOLD", None), u64::from(0f32.to_bits()));
    assert_eq!(code("WW_CONFIDENCE_THRESHOLD", Some("0.4")), u64::from(0.4f32.to_bits()));
    assert_eq!(code("WW_CONFIDENCE_BATCH_DELTA", None), u64::from(0.1f32.to_bits()));
    assert_eq!(code("WW_TREE_LOWCONF", Some("1")), 1);
    assert_eq!(code("WW_TREE_LOWCONF", None), 0);
    assert_eq!(code("WW_TREE_LOWCONF_WIDTH", None), 2);
    assert_eq!(code("WW_TREE_LOWCONF_WIDTH", Some("3")), 3);
    assert_eq!(code("WW_TREE_LOWCONF_DEPTH", None), 1);
    assert_eq!(code("WW_TREE_LOWCONF_DEPTH", Some("2")), 2);
    assert_eq!(code("WW_TREE_LOWCONF_MAX_CONF", None), crate::model::spec_tree::MAX_CONF_UNSET);
    assert_eq!(code("WW_TREE_LOWCONF_MAX_CONF", Some("0.3")), u64::from(0.3f32.to_bits()));
    assert_eq!(code("WW_GATE_MIN_CHAIN", None), 0);
    assert_eq!(code("WW_GATE_MIN_CHAIN", Some("0")), 0);
    assert_eq!(code("WW_GATE_MIN_CHAIN", Some("2")), 2);
    assert_eq!(code("WW_DRAFT_SKIP", None), 0);
    assert_eq!(code("WW_DRAFT_SKIP", Some("1")), 1);
    assert_eq!(code("WW_DRAFT_SKIP_AFTER", None), 4);
    assert_eq!(code("WW_DRAFT_SKIP_AFTER", Some("12")), 12);
    assert_eq!(code("WW_DRAFT_SKIP_PROBE_EVERY", None), 8);
    assert_eq!(code("WW_DRAFT_SKIP_PROBE_EVERY", Some("3")), 3);
    for mode in [
        crate::runtime::split_argmax::Mode::Off,
        crate::runtime::split_argmax::Mode::All,
        crate::runtime::split_argmax::Mode::Greedy,
    ] {
        assert_eq!(crate::runtime::split_argmax::Mode::from_code(mode.code()), mode);
    }
}

/// With no runtime change every reported value is the environment's, and
/// no override cell is set: every reader takes its unchanged boot path.
#[test]
fn without_changes_the_effective_values_are_the_environment() {
    fn env(name: &str) -> Option<String> {
        match name {
            "WW_FAST_ATTN_V2" => Some("1".into()),
            "WW_VERIFY_MX_TILES_UPTO" => Some("48".into()),
            "WW_SPLIT_ARGMAX" => Some("greedy".into()),
            "WW_INDEX_SCORE_EPILOGUE" => Some("".into()),
            _ => None,
        }
    }
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = real(env);
    let snap = s.snapshot();
    assert_eq!(snap["generation"], 0);
    for flag in &FLAGS {
        assert_eq!(snap["flags"][flag.name], env(flag.name).unwrap_or_default(), "{}", flag.name);
    }
    assert_eq!(snap["switchable"].as_array().unwrap().len(), FLAGS.len());
    // The process store (no test changes it) reports the real environment.
    let global = global().snapshot();
    for flag in &FLAGS {
        assert_eq!(global["flags"][flag.name], crate::env::var(flag.name).unwrap_or_default());
    }
    for cell in [
        &INDEX_SCORE_EPILOGUE, &DECODE_INDEX_MMA, &INDEX_SELECT_BATCH, &INDEX_SELECT_RADIX,
        &INDEX_SELECT_BATCH_MIB, &EXPERT_GRID_FIT, &QKV_PREP_FUSE, &DENSE_GROUPED, &HEAD_TOKEN_TILES,
        &HEAD_ROW_TILES, &VERIFY_MX_TILES, &VERIFY_MX_TILES_UPTO, &SPLIT_ARGMAX, &CONFIDENCE_THRESHOLD,
        &CONFIDENCE_BATCH_DELTA, &STEP_TIMING, &STABLE_DOT_WS_R, &STABLE_DOT_WS_TB, &TREE_LOWCONF,
        &TREE_LOWCONF_WIDTH, &TREE_LOWCONF_DEPTH, &TREE_LOWCONF_MAX_CONF,
        &CONFIDENCE_BATCH_DELTA, &STEP_TIMING, &STABLE_DOT_WS_R, &STABLE_DOT_WS_TB, &GATE_MIN_CHAIN,
        &DRAFT_SKIP, &DRAFT_SKIP_AFTER, &DRAFT_SKIP_PROBE_EVERY, &SPEC_SAMPLING, &SPEC_SAMPLING_DRAFT_TEMP,
        &SPEC_ACCEPT, &SPEC_ACCEPT_EPS, &SPEC_ACCEPT_DELTA,
        &THINKING_TEMPERATURE, &THINK_STYLE, &PREFIX_TURN_STEPS, &PREFIX_TURN_MIN_GAP,
    ] {
        assert_eq!(cell.get(), None);
    }
}

/// The native force cells: -1 follows the environment (the boot value), and
/// a set value wins until it is cleared again.
#[test]
fn native_setters_override_and_restore() {
    unsafe extern "C" {
        fn ds4_attn_fast_version_now() -> i32;
        fn ds4_attn_fast_version_for_rows(rows: i32) -> i32;
        fn ds_hc_expand_prepare_v2_enabled() -> i32;
    }
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot_version = unsafe { ds4_attn_fast_version_now() };
    let boot_rows: Vec<i32> = [1, 8, 16, 36, 48].iter().map(|&r| unsafe { ds4_attn_fast_version_for_rows(r) }).collect();
    let boot_v2 = unsafe { ds_hc_expand_prepare_v2_enabled() };
    unsafe {
        ds_set_flag_fast_attn_v3(1);
        assert_eq!(ds4_attn_fast_version_now(), 3);
        ds_set_flag_fast_attn_v3(0);
        ds_set_flag_fast_attn_v2(1);
        assert_eq!(ds4_attn_fast_version_now(), 2);
        ds_set_flag_fast_attn_v2(0);
        assert_eq!(ds4_attn_fast_version_now(), 1);
        ds_set_flag_fast_attn_v2(-1);
        ds_set_flag_fast_attn_v3(-1);
        assert_eq!(ds4_attn_fast_version_now(), boot_version);
        // WW_FAST_ATTN_V3_MIN_ROWS: v3 per launch only at >= n rows.
        ds_set_flag_fast_attn_v3(1);
        let rows = |min: i32| {
            ds_set_flag_fast_attn_v3_min_rows(min);
            [1, 8, 16, 36, 48].map(|r| ds4_attn_fast_version_for_rows(r))
        };
        assert_eq!(rows(0), [3, 3, 3, 3, 3]);
        assert_eq!(rows(16), [2, 2, 3, 3, 3]);
        assert_eq!(rows(32), [2, 2, 2, 3, 3]);
        // The threshold never turns v3 on, nor touches v1 / v2.
        ds_set_flag_fast_attn_v3(0);
        ds_set_flag_fast_attn_v2(1);
        assert_eq!(rows(16), [2, 2, 2, 2, 2]);
        ds_set_flag_fast_attn_v2(0);
        assert_eq!(rows(16), [1, 1, 1, 1, 1]);
        ds_set_flag_fast_attn_v2(-1);
        ds_set_flag_fast_attn_v3(-1);
        ds_set_flag_fast_attn_v3_min_rows(-1);
        let back: Vec<i32> = [1, 8, 16, 36, 48].iter().map(|&r| ds4_attn_fast_version_for_rows(r)).collect();
        assert_eq!(back, boot_rows);
        ds_set_flag_expand_prepare_v2(1 - boot_v2);
        assert_eq!(ds_hc_expand_prepare_v2_enabled(), 1 - boot_v2);
        ds_set_flag_expand_prepare_v2(-1);
        assert_eq!(ds_hc_expand_prepare_v2_enabled(), boot_v2);
    }
}

/// Every Rust override cell reaches its reader, and a reset returns the
/// reader to the boot value. Driven through the process store's adoption
/// (as the scheduler does), on flags no other CPU test reads.
#[test]
fn process_store_reaches_the_readers_and_resets() {
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot_split = crate::runtime::split_argmax::mode();
    let boot_batch = crate::attention::index_batch::enabled();
    let boot_radix = crate::attention::index_batch::radix();
    let Change::Set(set_) = s
        .parse(&set(&[("WW_SPLIT_ARGMAX", "greedy"), ("WW_INDEX_SELECT_BATCH", "1"), ("WW_INDEX_SELECT_RADIX", "1")]))
        .unwrap()
    else {
        unreachable!()
    };
    let before = s.generation();
    assert!(matches!(s.adopt(Change::Set(set_), false), Outcome::Applied { .. }));
    assert_eq!(s.generation(), before + 1);
    assert_eq!(crate::runtime::split_argmax::mode(), crate::runtime::split_argmax::Mode::Greedy);
    assert!(crate::attention::index_batch::enabled());
    assert!(crate::attention::index_batch::radix());
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(crate::runtime::split_argmax::mode(), boot_split);
    assert_eq!(crate::attention::index_batch::enabled(), boot_batch);
    assert_eq!(crate::attention::index_batch::radix(), boot_radix);
    assert_eq!(SPLIT_ARGMAX.get(), None);
}

/// `WW_TREE_LOWCONF*` switch between steps: the store's adoption reaches
/// the per-step policy reader (`spec_tree::config`), flag by flag, an unset
/// value returns that flag to the environment, and a reset restores the boot
/// policy (off in the test environment).
#[test]
fn tree_lowconf_flags_switch_at_runtime() {
    use crate::model::spec_tree::{config, Config};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = config();
    let adopt = |pairs: &[(&str, &str)]| {
        let Change::Set(c) = s.parse(&set(pairs)).unwrap() else { unreachable!() };
        assert!(matches!(s.adopt(Change::Set(c), true), Outcome::Applied { .. }), "busy engines accept it");
    };
    adopt(&[("WW_TREE_LOWCONF", "1")]);
    assert_eq!(config(), Some(Config { width: 2, depth: 1, max_conf: None }));
    adopt(&[("WW_TREE_LOWCONF_WIDTH", "3"), ("WW_TREE_LOWCONF_DEPTH", "2")]);
    assert_eq!(config(), Some(Config { width: 3, depth: 2, max_conf: None }));
    adopt(&[("WW_TREE_LOWCONF_MAX_CONF", "0.25")]);
    assert_eq!(config().unwrap().max_conf, Some(0.25));
    adopt(&[("WW_TREE_LOWCONF_MAX_CONF", ""), ("WW_TREE_LOWCONF_WIDTH", "")]);
    assert_eq!(config(), Some(Config { width: 2, depth: 2, max_conf: None }));
    adopt(&[("WW_TREE_LOWCONF", "0")]);
    assert_eq!(config(), None);
    assert!(s.parse(&set(&[("WW_TREE_LOWCONF_WIDTH", "5")])).is_err());
    assert!(s.parse(&set(&[("WW_TREE_LOWCONF_DEPTH", "3")])).is_err());
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(config(), boot);
    for cell in [&TREE_LOWCONF, &TREE_LOWCONF_WIDTH, &TREE_LOWCONF_DEPTH, &TREE_LOWCONF_MAX_CONF] {
        assert_eq!(cell.get(), None);
    }
}

/// The speculation levers (src/gate_levers.rs) switch at a step boundary:
/// the readers follow the published values and return to the boot
/// environment (unset in the test process) on a reset.
#[test]
fn gate_levers_switch_at_runtime_and_reset() {
    use crate::model::gate_levers::{min_chain, skip_config, SkipConfig};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = (min_chain(), skip_config());
    let Change::Set(set_) = s
        .parse(&set(&[
            ("WW_GATE_MIN_CHAIN", "1"),
            ("WW_DRAFT_SKIP", "1"),
            ("WW_DRAFT_SKIP_AFTER", "6"),
            ("WW_DRAFT_SKIP_PROBE_EVERY", "3"),
        ]))
        .unwrap()
    else {
        unreachable!()
    };
    // Not idle-only: adopted on a busy engine.
    assert!(matches!(s.adopt(Change::Set(set_), true), Outcome::Applied { .. }));
    assert_eq!(min_chain(), 1);
    assert_eq!(skip_config(), Some(SkipConfig { after: 6, probe_every: 3 }));
    let Change::Set(set_) = s.parse(&set(&[("WW_GATE_MIN_CHAIN", "2"), ("WW_DRAFT_SKIP", "0")])).unwrap() else {
        unreachable!()
    };
    assert!(matches!(s.adopt(Change::Set(set_), true), Outcome::Applied { .. }));
    assert_eq!((min_chain(), skip_config()), (2, None));
    // "" = unset: the defaults (k = 4, m = 8) with the switch on.
    let Change::Set(set_) = s
        .parse(&set(&[("WW_DRAFT_SKIP", "1"), ("WW_DRAFT_SKIP_AFTER", ""), ("WW_DRAFT_SKIP_PROBE_EVERY", "")]))
        .unwrap()
    else {
        unreachable!()
    };
    assert!(matches!(s.adopt(Change::Set(set_), true), Outcome::Applied { .. }));
    assert_eq!(skip_config(), Some(SkipConfig { after: 4, probe_every: 8 }));
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((min_chain(), skip_config()), boot);
    assert_eq!(GATE_MIN_CHAIN.get(), None);
}

#[test]
fn the_arena_audit_refuses_values_outside_its_allow_list() {
    // The allow-list itself: a merged view with an unaudited value of an
    // allow-listed flag is refused, the audited values pass.
    let view = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    };
    assert!(crate::runtime::decode_arena_v2::refusal(view(&[("WW_SPLIT_ARGMAX", "greedy")])).is_none());
    assert!(crate::runtime::decode_arena_v2::refusal(view(&[("WW_INDEX_SELECT_BATCH", "1")])).is_none());
    assert!(crate::runtime::decode_arena_v2::refusal(view(&[("WW_EXPERT_EPILOGUE_FUSE", "2")])).is_some());
    // WW_FAST_ATTN_V3 and its row threshold are not on the allow-list: the
    // attention core's scratch is the per-device `Buffer`, not an arena
    // slice, so no value of either is audited or refused.
    for v in ["0", "1", "2", "garbage"] {
        let get = |name: &str| (name == "WW_FAST_ATTN_V3").then(|| v.to_string());
        assert!(crate::runtime::decode_arena_v2::refusal(get).is_none(), "WW_FAST_ATTN_V3={v}");
    }
    assert!(crate::runtime::decode_arena_v2::refusal(view(&[("WW_FAST_ATTN_V3_MIN_ROWS", "garbage")])).is_none());
    // Every value a class-A flag accepts keeps the audit true (so with the
    // arena on, no accepted runtime change ever turns it off).
    for flag in &FLAGS {
        for v in ["", "0", "1", "2", "3", "4", "8", "16", "48", "greedy", "0.4"] {
            if !v.is_empty() && !(flag.valid)(v) {
                continue;
            }
            let get = |name: &str| (name == flag.name).then(|| v.to_string()).filter(|v| !v.is_empty());
            assert!(crate::runtime::decode_arena_v2::refusal(get).is_none(), "{}={v:?}", flag.name);
        }
    }
}

/// `/metrics` `step_timing`: cumulative sums over the multi-session steps,
/// unaffected by the 256-step log window or a generation change.
#[test]
fn step_timing_block_accumulates_multi_session_steps() {
    use crate::model::step_timing;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    STEP_TIMING.set(Some(1));
    let before = step_timing::stats().expect("present while on");
    step_timing::step(6, 7, 30);
    step_timing::step(1, 1, 9); // single session: not counted (as in the log line)
    step_timing::step(4, 5, 10);
    let after = step_timing::stats().unwrap();
    STEP_TIMING.set(None);
    assert_eq!(after.steps - before.steps, 2);
    assert_eq!(after.sessions_sum - before.sessions_sum, 10);
    assert_eq!(after.rows_sum - before.rows_sum, 12);
    assert_eq!(after.draft_tokens_sum - before.draft_tokens_sum, 40);
    assert!(after.forward_ms_sum >= before.forward_ms_sum && after.draft_ms_sum >= before.draft_ms_sum);
    let v = serde_json::to_value(&after).unwrap();
    for key in ["steps", "forward_ms_sum", "draft_ms_sum", "finish_ms_sum", "sessions_sum", "rows_sum", "draft_tokens_sum"] {
        assert!(v.get(key).is_some(), "{key}");
    }
}

// ---- WW_ADMIN_FLAGS ------------------------------------------------------

#[test]
fn admin_flags_parse() {
    assert_eq!(parse_admin_flags(None), Ok(true));
    // An open server (no API key) serves the admin routes only when asked explicitly.
    assert_eq!(admin_decision(None, true), Ok(false));
    assert_eq!(admin_decision(Some("1"), true), Ok(true));
    assert_eq!(admin_decision(Some("0"), true), Ok(false));
    assert_eq!(admin_decision(None, false), Ok(true));
    assert_eq!(admin_decision(Some("0"), false), Ok(false));
    assert!(admin_decision(Some("yes"), true).is_err());
    assert_eq!(parse_admin_flags(Some("1")), Ok(true));
    assert_eq!(parse_admin_flags(Some("0")), Ok(false));
    for bad in ["", "2", "true", "off", " 0", "0 ", "01"] {
        assert!(parse_admin_flags(Some(bad)).unwrap_err().contains("WW_ADMIN_FLAGS"), "{bad:?}");
    }
    // The flag itself is boot-only: never in the switchable registry.
    let s = real(|_| None);
    assert!(s.index("WW_ADMIN_FLAGS").is_none());
    assert!(s.parse(&set(&[("WW_ADMIN_FLAGS", "0")])).unwrap_err().contains("boot-only"));
    // The process store follows the environment (unset in the test runs = on).
    assert_eq!(global().enabled(), admin_enabled());
}

/// A disabled store is never armed: a submitted change answers `Stopped`
/// without being queued, the boundary adopts nothing, no cell moves and
/// the generation stays 0.
#[test]
fn a_disabled_store_never_arms() {
    let (s, _g) = store();
    let s = s.with_enabled(false);
    assert!(!s.enabled());
    let change = s.parse(&set(&[("WW_TEST_A", "0")])).unwrap();
    let rx = s.submit(change);
    assert!(!s.has_pending());
    assert_eq!(s.service(false), 0);
    assert_eq!(applied(rx), Outcome::Stopped);
    assert_eq!(s.submit(Change::Reset).blocking_recv().unwrap(), Outcome::Stopped);
    assert_eq!(s.generation(), 0);
    assert_eq!(s.snapshot()["generation"], 0);
    assert_eq!((TA.get(), TN.get(), TI.get()), (None, None, None));
    // Enabled (the default) is today's behaviour.
    assert!(Store::new(&TEST_FLAGS, test_env, no_guard, no_audit).enabled());
}

#[test]
fn legacy_names_in_a_post_are_normalised_aliases() {
    let (s, _g) = store();
    let legacy = crate::env::legacy_name("WW_TEST_N").unwrap();
    let want = Change::Set(vec![(1, Some("128".into()))]);
    assert_eq!(s.parse(&set(&[(legacy.as_str(), "128")])).unwrap(), want);
    // Both spellings in one body: the WW_ entry wins, in either order.
    assert_eq!(s.parse(&set(&[(legacy.as_str(), "7"), ("WW_TEST_N", "128")])).unwrap(), want);
    assert_eq!(s.parse(&set(&[("WW_TEST_N", "128"), (legacy.as_str(), "7")])).unwrap(), want);
    // A legacy boot-only name is reported under its WW_ name.
    let boot_only = crate::env::legacy_name("WW_MOE_CACHE_GIB").unwrap();
    let e = s.parse(&set(&[(boot_only.as_str(), "70")])).unwrap_err();
    assert!(e.starts_with("WW_MOE_CACHE_GIB is not switchable"), "{e}");
    // The answer names the canonical flag.
    let rx = s.submit(s.parse(&set(&[(legacy.as_str(), "128")])).unwrap());
    s.service(false);
    let Outcome::Applied { applied: a, generation } = applied(rx) else { panic!("not applied") };
    assert_eq!(s.applied_json(&a, generation)["applied"], json!({"WW_TEST_N": "128"}));
}
