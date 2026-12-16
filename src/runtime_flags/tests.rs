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
    assert_eq!(snap["boot"], snap["flags"], "before any change the live values are the boot values");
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
    // `boot` keeps the environment's values next to the live ones.
    assert_eq!(snap["boot"], json!({"WW_TEST_A": "1", "WW_TEST_N": "", "WW_TEST_IDLE": ""}));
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
    "WW_SPEC_K", "WW_SPEC_K_SOLO", "WW_MOE_STATS", "WW_RES_ACQUIRE_LITE",
    "WW_MOE_CUDA_GRAPH", "WW_DECODE_GRAPH_BUCKETS", "WW_DECODE_GRAPH_MAX", "WW_RESIDENT_NOWAIT", "WW_MAX_SEQS", "WW_TRANSIENT_POOL_MIB",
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
        ("WW_SPEC_VERIFY_SPLIT", &["0", "1", "16", "32", "256"]),
        ("WW_SPEC_VERIFY_HOIST_Q", &["0", "1"]),
        ("WW_SPEC_VERIFY_PREFETCH", &["0", "8", "16"]),
        ("WW_SPEC_ACCEPT", &["exact", "typical"]),
        ("WW_SPEC_ACCEPT_EPS", &["0.09", "0.05", "1"]),
        ("WW_SPEC_ACCEPT_DELTA", &["0.3", "0.2", "1"]),
        ("WW_THINKING_TEMPERATURE", &["0", "0.3", "1", "1.5", "2"]),
        ("WW_THINK_STYLE", &["none", "terse"]),
        ("WW_TOKENIZER", &["hf", "fast", "parallel"]),
        ("WW_PREFIX_TURN_MIN_GAP", &["128", "1024", "4097", "16384"]),
        ("WW_CONFIDENCE_POLICY", &["none", "cap:5", "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2"]),
        ("WW_CONFIDENCE_POLICY_SOLO", &["none", "cap:3", "fixed:0.4+survival:0.2"]),
        ("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", &["0", "1", "4096", "4097", "524288"]),
        ("WW_LOOKUP_K", &["1", "32", "128"]),
        ("WW_OUTPUT_LOOKUP", &["0", "1", "single", "repeated"]),
        ("WW_PREFIX_SHARE_WINDOW_MS", &["1", "2000", "4097", "60000"]),
        ("WW_PREFIX_SHARE_MIN_TOKENS", &["1", "4096", "4097", "524288"]),
        ("WW_COLD_RESIDENT_FIRST", &["0", "1", "probe"]),
        // `check` only in `pdl-check` builds (src/pdl.rs `CHECK_BUILT`; refused otherwise, see the PDL test below).
        ("WW_PDL", if crate::pdl::CHECK_BUILT { &["0", "1", "check"][..] } else { &["0", "1"][..] }),
        ("WW_DECODE_FUSE", &["prep", "hop", "entry", "prep,hop", "hop,entry", "prep,hop,entry", "entry,prep"]),
        ("WW_EXPERT_BALANCE_BIAS", &["-8", "-1", "0", "1", "2", "8"]),
        ("WW_MOE_CACHE_MAX_GIB", &["1", "80", "96", "1024"]),
        ("WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", &["0", "1", "2048", "4097", "65536"]),
        ("WW_TRANSIENT_FLOOR_MIB", &["0", "1", "768", "1536", "4097", "65536"]),
        ("WW_DECODE_GRAPH", &["0", "1", "2"]),
        ("WW_IDLE_OWN_OUTPUT", &["0", "1", "solo"]),
        ("WW_IDLE_OWN_OUTPUT_MAX_ROWS", &["0", "1", "4096", "4097", "16384", "524288"]),
        ("WW_IDLE_OWN_OUTPUT_STEP_ROWS", &["0", "1", "1024", "4097", "12288", "524288"]),
        ("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", &["0", "1", "50", "100"]),
        ("WW_PREFIX_SHARE_EXTENT", &["chunk", "step"]),
        ("WW_PROMPT_ORDER", &["rr", "arrival", "arrival:4", "arrival:short=32768", "arrival:2:short=32768:burst=3"]),
        ("WW_PREFIX_EVICT", &["oldest", "burst", "chain"]),
        ("WW_PREFIX_EVICT_BURST_S", &["10", "300", "3600"]),
        ("WW_PREFIX_RESTORE_READERS", &["1", "6", "16"]),
        ("WW_PREFIX_RESTORE_CHUNK_MIB", &["1", "64", "1024"]),
        ("WW_PREFIX_RESTORE_HASH_THREADS", &["1", "4", "16"]),
        ("WW_PREFIX_PERSIST_THREADS", &["1", "2", "8"]),
        ("WW_PREFIX_PERSIST_QUEUE", &["1", "8", "64"]),
        ("WW_PREFIX_PERSIST_MIB", &["1", "2048", "4097", "1048576"]),
        ("WW_PREFIX_DISK_TOUCH_S", &["0", "1", "60", "4097", "86400"]),
        ("WW_PREFIX_CHECKSUM", &["sha256", "blake3", "xxh3"]),
        ("WW_AGENT_TEXT_CACHE_MIB", &["1", "32", "128", "1024"]),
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
        ("WW_CONFIDENCE_POLICY", "fixed:x"), ("WW_CONFIDENCE_POLICY", "bogus:1"), ("WW_CONFIDENCE_POLICY", "ramp:0.1"),
        ("WW_CONFIDENCE_POLICY_SOLO", "cap:3/cap:4"), ("WW_CONFIDENCE_POLICY_SOLO", "cap:x"),
        ("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "524289"), ("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "01"),
        ("WW_LOOKUP_K", "0"), ("WW_LOOKUP_K", "129"), ("WW_LOOKUP_K", "032"), ("WW_OUTPUT_LOOKUP", "always"),
        ("WW_PREFIX_SHARE_WINDOW_MS", "0"), ("WW_PREFIX_SHARE_WINDOW_MS", "60001"),
        ("WW_PREFIX_SHARE_MIN_TOKENS", "0"), ("WW_PREFIX_SHARE_MIN_TOKENS", "524289"),
        ("WW_PREFIX_SHARE_EXTENT", "chunks"), ("WW_PROMPT_ORDER", " arrival"), ("WW_PROMPT_ORDER", "arrival:0"),
        ("WW_PROMPT_ORDER", "fifo"), ("WW_PREFIX_EVICT", "lru"), ("WW_PREFIX_EVICT", "Chain"), ("WW_PREFIX_EVICT_BURST_S", "9"),
        ("WW_PREFIX_EVICT_BURST_S", "3601"), ("WW_PREFIX_EVICT_BURST_S", "0300"),
    ] {
        assert!(s.parse(&set(&[(name, bad)])).is_err(), "{name}={bad:?} accepted");
    }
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
    assert_eq!(code("WW_OUTPUT_LOOKUP", None), 0);
    assert_eq!(code("WW_OUTPUT_LOOKUP", Some("single")), 1);
    assert_eq!(code("WW_OUTPUT_LOOKUP", Some("1")), 2);
    assert_eq!(code("WW_OUTPUT_LOOKUP", Some("repeated")), 3);
    assert_eq!(code("WW_LOOKUP_K", None), 32);
    assert_eq!(code("WW_LOOKUP_K", Some("128")), 128);
    assert_eq!(code("WW_HEAD_PARALLEL_MIXED", None), 2);
    assert_eq!(code("WW_HEAD_PARALLEL_MIXED", Some("0")), 0);
    assert_eq!(code("WW_HEAD_PARALLEL_MIXED", Some("1")), 1);
    assert_eq!(code("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", None), 0);
    assert_eq!(code("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", Some("16384")), 16384);
    assert_eq!(code("WW_PREFIX_SHARE_WINDOW_MS", None), crate::model::prefix_share::WINDOW_MS_DEFAULT);
    assert_eq!(code("WW_PREFIX_SHARE_MIN_TOKENS", None), 0);
    assert_eq!(code("WW_PREFIX_SHARE_EXTENT", None), 0);
    assert_eq!(code("WW_PREFIX_SHARE_EXTENT", Some("chunk")), 0);
    assert_eq!(code("WW_PREFIX_SHARE_EXTENT", Some("step")), 1);
    assert_eq!(code("WW_PREFIX_EVICT", None), 0);
    assert_eq!(code("WW_PREFIX_EVICT", Some("oldest")), 0);
    assert_eq!(code("WW_PREFIX_EVICT", Some("burst")), 1);
    assert_eq!(code("WW_PREFIX_EVICT", Some("chain")), 2);
    assert_eq!(code("WW_PREFIX_PROTECT_LAST", None), 0);
    assert_eq!(code("WW_PREFIX_PROTECT_LAST", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_EVICT_BURST_S", None), 300);
    assert_eq!(code("WW_PREFIX_EVICT_BURST_S", Some("60")), 60);
    assert_eq!(code("WW_PREFIX_RESTORE_ASYNC", None), 0);
    assert_eq!(code("WW_PREFIX_RESTORE_ASYNC", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_RESTORE_READERS", None), 6);
    assert_eq!(code("WW_PREFIX_RESTORE_READERS", Some("4")), 4);
    assert_eq!(code("WW_PREFIX_RESTORE_DIRECT", None), 0);
    assert_eq!(code("WW_PREFIX_RESTORE_DIRECT", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_RESTORE_CHUNK_MIB", None), 64);
    assert_eq!(code("WW_PREFIX_RESTORE_CHUNK_MIB", Some("16")), 16);
    assert_eq!(code("WW_PREFIX_RESTORE_HASH_THREADS", None), 4);
    assert_eq!(code("WW_PREFIX_RESTORE_HASH_THREADS", Some("2")), 2);
    assert_eq!(code("WW_PREFIX_QUEUE_PIN", None), 0);
    assert_eq!(code("WW_PREFIX_QUEUE_PIN", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_PERSIST_THREADS", None), 2);
    assert_eq!(code("WW_PREFIX_PERSIST_THREADS", Some("4")), 4);
    assert_eq!(code("WW_PREFIX_PERSIST_QUEUE", None), 8);
    assert_eq!(code("WW_PREFIX_PERSIST_MIB", None), 2048);
    assert_eq!(code("WW_PREFIX_DISK_TOUCH_S", None), 60);
    assert_eq!(code("WW_PREFIX_DISK_TOUCH_S", Some("0")), 0);
    assert_eq!(code("WW_PREFIX_CHECKSUM", None), 2);
    assert_eq!(code("WW_PREFIX_CHECKSUM", Some("sha256")), 0);
    assert_eq!(code("WW_PREFIX_CHECKSUM", Some("blake3")), 1);
    assert_eq!(code("WW_PREFIX_CHECKSUM", Some("xxh3")), 2);
    assert_eq!(code("WW_AGENT_TEXT_CACHE_MIB", None), 32);
    assert_eq!(code("WW_AGENT_TEXT_CACHE_MIB", Some("128")), 128);
    assert_eq!(code("WW_PROMPT_ORDER", None), TEXT_UNSET);
    let order = code("WW_PROMPT_ORDER", Some("arrival:short=32768"));
    assert_eq!(text(order).as_deref(), Some("arrival:short=32768"));
    assert_eq!(code("WW_CONFIDENCE_POLICY", None), TEXT_UNSET);
    let a = code("WW_CONFIDENCE_POLICY", Some("cap:5"));
    assert_eq!(code("WW_CONFIDENCE_POLICY_SOLO", Some("cap:5")), a, "one table, one code per text");
    assert_eq!(text(a).as_deref(), Some("cap:5"));
    assert_eq!(text(TEXT_UNSET), None);
    assert_eq!(code("WW_COLD_RESIDENT_FIRST", None), 0);
    assert_eq!(code("WW_COLD_RESIDENT_FIRST", Some("")), 0);
    assert_eq!(code("WW_COLD_RESIDENT_FIRST", Some("0")), 0);
    assert_eq!(code("WW_COLD_RESIDENT_FIRST", Some("1")), 1);
    assert_eq!(code("WW_COLD_RESIDENT_FIRST", Some("probe")), 2);
    assert_eq!(code("WW_THINK_STYLE", None), 0);
    assert_eq!(code("WW_THINK_STYLE", Some("none")), 0);
    assert_eq!(code("WW_THINK_STYLE", Some("terse")), 1);
    assert_eq!(code("WW_TOKENIZER", None), 0);
    assert_eq!(code("WW_TOKENIZER", Some("hf")), 0);
    assert_eq!(code("WW_TOKENIZER", Some("fast")), 1);
    assert_eq!(code("WW_TOKENIZER", Some("parallel")), 2);
    assert_eq!(code("WW_PREFIX_TURN_STEPS", None), 0);
    assert_eq!(code("WW_PREFIX_TURN_STEPS", Some("1")), 1);
    assert_eq!(code("WW_PREFIX_TURN_MIN_GAP", None), 1024);
    assert_eq!(code("WW_PREFIX_TURN_MIN_GAP", Some("512")), 512);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT", None), 0);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT", Some("1")), 1);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT", Some("solo")), 2);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_MAX_ROWS", None), 24576);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_MAX_ROWS", Some("0")), 0);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_FIRST", None), 0);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_FIRST", Some("1")), 1);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_STEP_ROWS", None), 1024);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_STEP_ROWS", Some("0")), 0);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", None), 50);
    assert_eq!(code("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", Some("100")), 100);
    assert_eq!(code("WW_PREFIX_OWN_OUTPUT_KV", None), 0);
    assert_eq!(code("WW_PREFIX_OWN_OUTPUT_KV", Some("1")), 1);
    // `WW_DECODE_GRAPH`: unset is off, as in the environment.
    assert_eq!(code("WW_DECODE_GRAPH", None), 0);
    assert_eq!(code("WW_DECODE_GRAPH", Some("0")), 0);
    assert_eq!(code("WW_DECODE_GRAPH", Some("2")), 2);
    for name in ["WW_EXPERT_FLAT", "WW_FETCH_EARLY", "WW_FETCH_LATE_ONE"] {
        assert_eq!(code(name, None), 0, "{name}");
        assert_eq!(code(name, Some("0")), 0, "{name}");
        assert_eq!(code(name, Some("1")), 1, "{name}");
    }
    assert!(!crate::moe::parse_fetch_flag(None) && !crate::moe::parse_fetch_flag(Some("0")));
    assert!(crate::moe::parse_fetch_flag(Some("1")));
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
    assert_eq!(code("WW_DRAFT_BATCH_SELECT", None), 0);
    assert_eq!(code("WW_DRAFT_BATCH_SELECT", Some("1")), 1);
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
        &DRAFT_SKIP, &DRAFT_SKIP_AFTER, &DRAFT_SKIP_PROBE_EVERY, &DRAFT_BATCH_SELECT, &SPEC_SAMPLING, &SPEC_SAMPLING_DRAFT_TEMP,
        &SPEC_SAMPLING_DEVICE, &SPEC_VERIFY_SPLIT, &SPEC_VERIFY_HOIST_Q, &SPEC_VERIFY_PREFETCH,
        &SPEC_ACCEPT, &SPEC_ACCEPT_EPS, &SPEC_ACCEPT_DELTA,
        &THINKING_TEMPERATURE, &THINK_STYLE, &TOKENIZER, &CONFIDENCE_POLICY, &CONFIDENCE_POLICY_SOLO, &CONFIDENCE_TRACE,
        &IDLE_TOOL_PREFILL_MAX_TOKENS, &PROMPT_LOOKUP, &LOOKUP_K, &ADAPTIVE_LOOKUP, &OUTPUT_LOOKUP,
        &C1_OUTPUT_CONSENSUS, &EXTEND_REPETITION, &HEAD_PARALLEL_PREFILL, &HEAD_PARALLEL_MIXED, &PREFIX_SHARE,
        &PREFIX_SHARE_WINDOW_MS, &PREFIX_SHARE_MIN_TOKENS,
        &PREFIX_TURN_STEPS, &PREFIX_TURN_MIN_GAP, &COLD_RESIDENT_FIRST, &FETCH_EARLY, &FETCH_LATE_ONE,
        &IDLE_OWN_OUTPUT, &IDLE_OWN_OUTPUT_MAX_ROWS, &PREFIX_OWN_OUTPUT_KV,
        &IDLE_OWN_OUTPUT_FIRST, &IDLE_OWN_OUTPUT_STEP_ROWS, &IDLE_OWN_OUTPUT_RAM_WATERMARK, &PDL, &DECODE_FUSE,
        &EXPERT_BALANCE, &EXPERT_BALANCE_BIAS, &EXPERT_BALANCE_TIMING, &DECODE_GRAPH, &RESIDENT_DISPATCH,
        &MOE_CACHE_ADAPTIVE, &MOE_CACHE_MAX_GIB, &MOE_CACHE_ADAPTIVE_RESERVE_MIB, &TRANSIENT_FLOOR_MIB,
        &PREFIX_SHARE_EXTENT, &PROMPT_ORDER, &PREFIX_EVICT, &PREFIX_EVICT_BURST_S, &PREFIX_PROTECT_LAST,
        &PREFIX_RESTORE_ASYNC, &PREFIX_RESTORE_READERS, &PREFIX_CHECKSUM, &AGENT_TEXT_CACHE_MIB,
        &PREFIX_RESTORE_DIRECT, &PREFIX_RESTORE_CHUNK_MIB, &PREFIX_RESTORE_HASH_THREADS, &PREFIX_QUEUE_PIN,
        &PREFIX_PERSIST_THREADS, &PREFIX_PERSIST_QUEUE, &PREFIX_PERSIST_MIB, &PREFIX_DISK_TOUCH_S,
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

/// `WW_EXPERT_FLAT` (native cell), `WW_FETCH_EARLY` and `WW_FETCH_LATE_ONE`
/// (Rust cells read per resident decode layer): a change adopted at the
/// boundary reaches the readers, a reset returns them to the boot value
/// (off in the test environment), and anything but 0, 1 or unset is refused
/// with the store's invalid-value text before anything is queued.
#[test]
fn expert_row_cost_flags_switch_at_runtime() {
    unsafe extern "C" {
        fn ds_expert_flat_on() -> i32;
    }
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = (unsafe { ds_expert_flat_on() }, crate::moe::fetch_early(), crate::moe::fetch_late_one());
    for (name, bad) in [("WW_EXPERT_FLAT", "2"), ("WW_FETCH_EARLY", "true"), ("WW_FETCH_LATE_ONE", " 1")] {
        let err = s.parse(&set(&[(name, bad)])).unwrap_err();
        assert!(err.contains("invalid"), "{name}={bad:?}: {err}");
    }
    let generation = s.generation();
    let Change::Set(on) =
        s.parse(&set(&[("WW_EXPERT_FLAT", "1"), ("WW_FETCH_EARLY", "1"), ("WW_FETCH_LATE_ONE", "1")])).unwrap()
    else {
        unreachable!()
    };
    // Queued until the boundary: the readers keep the boot values.
    assert_eq!((unsafe { ds_expert_flat_on() }, crate::moe::fetch_early(), crate::moe::fetch_late_one()), boot);
    assert!(matches!(s.adopt(Change::Set(on), false), Outcome::Applied { .. }));
    assert_eq!(s.generation(), generation + 1);
    assert_eq!((unsafe { ds_expert_flat_on() }, crate::moe::fetch_early(), crate::moe::fetch_late_one()), (1, true, true));
    let Change::Set(off) = s.parse(&set(&[("WW_EXPERT_FLAT", "0"), ("WW_FETCH_LATE_ONE", "")])).unwrap() else {
        unreachable!()
    };
    assert!(matches!(s.adopt(Change::Set(off), false), Outcome::Applied { .. }));
    // "" = unset: the reader's own parse of no value (off), not the boot value.
    assert_eq!((unsafe { ds_expert_flat_on() }, crate::moe::fetch_early(), crate::moe::fetch_late_one()), (0, true, false));
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((unsafe { ds_expert_flat_on() }, crate::moe::fetch_early(), crate::moe::fetch_late_one()), boot);
    assert_eq!((FETCH_EARLY.get(), FETCH_LATE_ONE.get()), (None, None));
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

/// The retired pre-rename prefix (2026-12-15, docs/names.md) is no alias: a POST naming a flag with
/// it is refused as an unknown flag, alone or beside the `WW_` name.
#[test]
fn retired_prefix_names_in_a_post_are_unknown_flags() {
    let (s, _g) = store();
    let old = [crate::env::RETIRED_PREFIX, "TEST_N"].concat();
    let e = s.parse(&set(&[(old.as_str(), "128")])).unwrap_err();
    assert!(e.starts_with(&format!("unknown flag {old:?}")), "{e}");
    assert!(s.parse(&set(&[(old.as_str(), "7"), ("WW_TEST_N", "128")])).is_err());
    assert_eq!(s.parse(&set(&[("WW_TEST_N", "128")])).unwrap(), Change::Set(vec![(1, Some("128".into()))]));
}

// ---- docs/notes/runtime-flags-2026-12-11.md -------------------------------

/// Adopt `pairs` through the process store as the scheduler does.
fn adopt_global(pairs: &[(&str, &str)], busy: bool) -> Outcome {
    let s = global();
    let Change::Set(c) = s.parse(&set(pairs)).unwrap_or_else(|e| panic!("{pairs:?}: {e}")) else { unreachable!() };
    s.adopt(Change::Set(c), busy)
}

/// `WW_CONFIDENCE_POLICY` / `_SOLO`: a runtime value reaches the per-step
/// reader (`policy::configured`, which `Gate::configured` calls per draft
/// call) as exactly the configuration a boot with the same values parses
/// (`policy::resolve`, shared with the boot `load`); unset values merge with
/// the environment as at boot; a reset returns to the boot configuration.
#[test]
fn confidence_policy_switches_at_runtime_as_a_boot_would_parse_it() {
    use crate::draft::confidence::policy::{configured, resolve, trace_name};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = configured().unwrap().cloned();
    let prod = "fixed:0.4+survival:0.2/fixed:0.5+survival:0.2";
    assert!(matches!(adopt_global(&[("WW_CONFIDENCE_POLICY", prod)], true), Outcome::Applied { .. }));
    assert_eq!(configured().unwrap().cloned(), resolve(Some(prod), None).unwrap());
    assert_eq!(trace_name(), Some(prod));
    // The solo override replaces only the solo side.
    adopt_global(&[("WW_CONFIDENCE_POLICY_SOLO", "cap:3")], true);
    let c = configured().unwrap().unwrap();
    assert_eq!(c, &resolve(Some(prod), Some("cap:3")).unwrap().unwrap());
    assert_eq!(c.side(1).unwrap().name(), "cap:3");
    assert_eq!(c.side(2).unwrap().name(), "fixed:0.5+survival:0.2");
    // Policy unset, solo kept: the multi side returns to the legacy rule.
    adopt_global(&[("WW_CONFIDENCE_POLICY", "")], true);
    let c = configured().unwrap().unwrap();
    assert!(c.multi.is_none() && c.side(2).is_none());
    assert_eq!(c, &resolve(None, Some("cap:3")).unwrap().unwrap());
    // Both unset: no policy (the legacy threshold rule everywhere).
    adopt_global(&[("WW_CONFIDENCE_POLICY_SOLO", "")], true);
    assert_eq!(configured().unwrap(), None);
    // Invalid values are refused with the store's 400 text; nothing changes.
    for (name, bad) in [("WW_CONFIDENCE_POLICY", "fixed:x"), ("WW_CONFIDENCE_POLICY_SOLO", "cap:3/cap:4")] {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert_eq!(configured().unwrap(), None);
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(configured().unwrap().cloned(), boot);
    assert_eq!((CONFIDENCE_POLICY.get(), CONFIDENCE_POLICY_SOLO.get()), (None, None));
}

/// `WW_CONFIDENCE_TRACE` and `WW_PREFIX_SHARE` change only on an idle engine
/// (trace ids and share keys are given at admission).
#[test]
fn trace_and_share_switches_are_idle_only() {
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    for (name, v) in [("WW_CONFIDENCE_TRACE", "1"), ("WW_PREFIX_SHARE", "0")] {
        let out = adopt_global(&[(name, v)], true);
        assert!(matches!(&out, Outcome::Busy(m) if m.starts_with(name)), "{name}: {out:?}");
    }
    assert_eq!((CONFIDENCE_TRACE.get(), PREFIX_SHARE.get()), (None, None));
    let boot = crate::model::round_trace::enabled();
    assert!(matches!(adopt_global(&[("WW_CONFIDENCE_TRACE", "1")], false), Outcome::Applied { .. }));
    assert!(crate::model::round_trace::enabled());
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(CONFIDENCE_TRACE.get(), None);
    assert_eq!(crate::model::round_trace::enabled(), boot);
}

/// `WW_IDLE_TOOL_PREFILL_MAX_TOKENS`: read when a turn finishes, clamped to
/// the max context as at boot; a reset returns to the boot value.
#[test]
fn idle_tool_prefill_limit_switches_at_runtime() {
    use crate::model::idle_tool_limit_now as now;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(now(0, 524_288), 0, "no override: the boot value");
    adopt_global(&[("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "65536")], true);
    assert_eq!(now(0, 524_288), 65536);
    assert_eq!(now(0, 32768), 32768, "clamped to the max context");
    adopt_global(&[("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "0")], true);
    assert_eq!(now(4096, 524_288), 0);
    // Unset at runtime = the reader's unset (0, off), as at boot.
    adopt_global(&[("WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "")], true);
    assert_eq!(now(4096, 524_288), 0);
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(now(4096, 524_288), 4096);
}

/// `WW_HEAD_PARALLEL_PREFILL` / `_MIXED`: read per prompt layer; an empty
/// `_MIXED` is the prompt order's default, as an unset boot value.
#[test]
fn head_parallel_gates_switch_at_runtime() {
    use crate::model::prompt_order::{configured, head_parallel_mixed, parse_mixed};
    use crate::runtime::head_parallel_prefill;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = (head_parallel_prefill(), head_parallel_mixed());
    adopt_global(&[("WW_HEAD_PARALLEL_PREFILL", "1"), ("WW_HEAD_PARALLEL_MIXED", "0")], true);
    assert_eq!((head_parallel_prefill(), head_parallel_mixed()), (true, false));
    adopt_global(&[("WW_HEAD_PARALLEL_PREFILL", "0"), ("WW_HEAD_PARALLEL_MIXED", "1")], true);
    assert_eq!((head_parallel_prefill(), head_parallel_mixed()), (false, true));
    adopt_global(&[("WW_HEAD_PARALLEL_MIXED", "")], true);
    let order = configured().unwrap().order;
    assert_eq!(head_parallel_mixed(), parse_mixed(None, order).unwrap());
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((head_parallel_prefill(), head_parallel_mixed()), boot);
}

/// `WW_COLD_RESIDENT_FIRST`: idle engine only; a runtime value reaches the
/// per-group reader (`moe::cold_resident_first`) as the boot parse of the
/// same text; an invalid value is refused with the store's 400 text and
/// changes nothing; a reset returns to the boot value.
#[test]
fn cold_resident_first_switches_at_runtime_on_an_idle_engine() {
    use crate::moe::{cold_resident_first as now, parse_cold_resident_first as parse, ColdResidentFirst::*};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert_eq!(boot, parse(crate::env::var("WW_COLD_RESIDENT_FIRST").ok().as_deref()).unwrap());
    let out = adopt_global(&[("WW_COLD_RESIDENT_FIRST", "1")], true);
    assert!(matches!(&out, Outcome::Busy(m) if m.starts_with("WW_COLD_RESIDENT_FIRST")), "{out:?}");
    assert_eq!((COLD_RESIDENT_FIRST.get(), now()), (None, boot));
    for (v, want) in [("1", On), ("probe", Probe), ("0", Off), ("", Off)] {
        assert!(matches!(adopt_global(&[("WW_COLD_RESIDENT_FIRST", v)], false), Outcome::Applied { .. }), "{v:?}");
        assert_eq!(now(), want, "{v:?}");
        assert_eq!(now(), parse(Some(v)).unwrap(), "{v:?}: runtime value = boot parse");
    }
    adopt_global(&[("WW_COLD_RESIDENT_FIRST", "1")], false);
    for bad in ["2", "on", "Probe", " 1"] {
        let e = global().parse(&set(&[("WW_COLD_RESIDENT_FIRST", bad)])).unwrap_err();
        assert!(e.starts_with(&format!("WW_COLD_RESIDENT_FIRST={bad:?} is invalid")), "{e}");
    }
    assert_eq!(now(), On);
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((COLD_RESIDENT_FIRST.get(), now()), (None, boot));
}

/// `WW_IDLE_OWN_OUTPUT` (idle engine only: end clips re-key the turn-step
/// namespace), `WW_IDLE_OWN_OUTPUT_MAX_ROWS` and `WW_PREFIX_OWN_OUTPUT_KV`
/// (read at a replay's or a request's admission): a runtime value reaches
/// the reader as the boot parse of the same text; invalid values are refused
/// with the store's 400 text; a reset returns to the boot values.
#[test]
fn own_output_flags_switch_at_runtime() {
    use crate::model::own_output::{kv_on, max_rows, parse_kv, parse_max_rows, parse_replay, replay_mode, Replay};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let var = |name| crate::env::var(name).ok();
    let boot = (replay_mode(), max_rows(), kv_on());
    assert_eq!(boot.0, parse_replay(var("WW_IDLE_OWN_OUTPUT").as_deref()).unwrap());
    assert_eq!(boot.1, parse_max_rows(var("WW_IDLE_OWN_OUTPUT_MAX_ROWS").as_deref()).unwrap());
    assert_eq!(boot.2, parse_kv(var("WW_PREFIX_OWN_OUTPUT_KV").as_deref()).unwrap());
    let out = adopt_global(&[("WW_IDLE_OWN_OUTPUT", "1")], true);
    assert!(matches!(&out, Outcome::Busy(m) if m.starts_with("WW_IDLE_OWN_OUTPUT")), "{out:?}");
    assert_eq!((IDLE_OWN_OUTPUT.get(), replay_mode()), (None, boot.0));
    for (v, want) in [("1", Replay::Any), ("solo", Replay::Solo), ("0", Replay::Off), ("", Replay::Off)] {
        assert!(matches!(adopt_global(&[("WW_IDLE_OWN_OUTPUT", v)], false), Outcome::Applied { .. }), "{v:?}");
        assert_eq!(replay_mode(), want, "{v:?}");
    }
    // Not idle-only: applied while sessions are resident.
    assert!(matches!(adopt_global(&[("WW_IDLE_OWN_OUTPUT_MAX_ROWS", "4096"), ("WW_PREFIX_OWN_OUTPUT_KV", "1")], true),
        Outcome::Applied { .. }));
    assert_eq!((max_rows(), kv_on()), (4096, true));
    assert!(matches!(adopt_global(&[("WW_IDLE_OWN_OUTPUT_MAX_ROWS", ""), ("WW_PREFIX_OWN_OUTPUT_KV", "0")], true),
        Outcome::Applied { .. }));
    assert_eq!((max_rows(), kv_on()), (24576, false));
    for (name, bad) in [("WW_IDLE_OWN_OUTPUT", "any"), ("WW_IDLE_OWN_OUTPUT_MAX_ROWS", "524289"), ("WW_PREFIX_OWN_OUTPUT_KV", "2")] {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((replay_mode(), max_rows(), kv_on()), boot);
    assert_eq!((IDLE_OWN_OUTPUT.get(), IDLE_OWN_OUTPUT_MAX_ROWS.get(), PREFIX_OWN_OUTPUT_KV.get()), (None, None, None));
    // Round 3 policy flags: read when a response finishes or a replay is
    // admitted; not idle-only.
    use crate::model::own_output::{first_on, parse_first, parse_step_rows, parse_watermark, ram_watermark, step_rows};
    let boot = (first_on(), step_rows(), ram_watermark());
    assert_eq!(boot.0, parse_first(var("WW_IDLE_OWN_OUTPUT_FIRST").as_deref()).unwrap());
    assert_eq!(boot.1, parse_step_rows(var("WW_IDLE_OWN_OUTPUT_STEP_ROWS").as_deref()).unwrap());
    assert_eq!(boot.2, parse_watermark(var("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK").as_deref()).unwrap());
    let flip = [("WW_IDLE_OWN_OUTPUT_FIRST", "1"), ("WW_IDLE_OWN_OUTPUT_STEP_ROWS", "0"), ("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", "75")];
    assert!(matches!(adopt_global(&flip, true), Outcome::Applied { .. }));
    assert_eq!((first_on(), step_rows(), ram_watermark()), (true, 0, 75));
    for (name, bad) in [("WW_IDLE_OWN_OUTPUT_FIRST", "2"), ("WW_IDLE_OWN_OUTPUT_STEP_ROWS", "524289"),
        ("WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", "101")] {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((first_on(), step_rows(), ram_watermark()), boot);
}

/// The cross-flag conditions of the merged view (`condition_refusal`).
#[test]
fn conditions_refuse_unreachable_combinations() {
    fn view(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    }
    const PROD_LOOKUP: &[(&str, &str)] = &[("WW_PROMPT_LOOKUP", "1"), ("WW_LOOKUP_K", "128")];
    // Policy vs the boot's budget allocators.
    let p = view(&[("WW_CONFIDENCE_POLICY", "cap:5")]);
    assert!(condition_refusal(&p, view(&[]), None).is_none());
    let e = condition_refusal(&p, view(&[("WW_ADAPTIVE_DRAFT_BUDGET", "1")]), None).unwrap();
    assert!(e.contains("cannot be combined"), "{e}");
    assert!(condition_refusal(&p, view(&[("WW_BATCH_DRAFT_BUDGET_PER_REQUEST", "8")]), None).is_some());
    let solo = view(&[("WW_CONFIDENCE_POLICY_SOLO", "cap:3")]);
    assert!(condition_refusal(&solo, view(&[("WW_ADAPTIVE_DRAFT_BUDGET", "1")]), None).is_some());
    let unset = view(&[("WW_CONFIDENCE_POLICY", "")]);
    assert!(condition_refusal(&unset, view(&[("WW_ADAPTIVE_DRAFT_BUDGET", "1")]), None).is_none());
    // Lookup: never on, nor wider, beyond the boot's.
    let on = view(&[("WW_PROMPT_LOOKUP", "1")]);
    assert!(condition_refusal(&on, view(&[]), None).unwrap().contains("needs a boot"));
    assert!(condition_refusal(&on, view(PROD_LOOKUP), None).is_none());
    let narrow = view(&[("WW_PROMPT_LOOKUP", "1"), ("WW_LOOKUP_K", "32")]);
    assert!(condition_refusal(&narrow, view(PROD_LOOKUP), None).is_none());
    let wide = view(&[("WW_PROMPT_LOOKUP", "1"), ("WW_LOOKUP_K", "64")]);
    assert!(condition_refusal(&wide, view(&[("WW_PROMPT_LOOKUP", "1")]), None).unwrap().contains("wider"));
    assert!(condition_refusal(&view(&[("WW_PROMPT_LOOKUP", "0")]), view(&[]), None).is_none());
    // Share: only where the boot could share.
    let share = view(&[("WW_PREFIX_SHARE", "1")]);
    assert!(condition_refusal(&share, view(&[]), None).is_none());
    assert!(condition_refusal(&share, view(&[]), Some("needs an active WW_PREFIX_GRID")).unwrap().contains("inert"));
    assert!(condition_refusal(&view(&[("WW_PREFIX_SHARE", "0")]), view(&[]), Some("x")).is_none());
    // A boot that set 1 and is inert: its own value (present in every merged
    // view) does not refuse an unrelated change.
    let boot_share = view(&[("WW_PREFIX_SHARE", "1"), ("WW_LOOKUP_K", "32")]);
    assert!(condition_refusal(&boot_share, view(&[("WW_PREFIX_SHARE", "1")]), Some("x")).is_none());
    // Unset WW_LOOKUP_K is the default 32: wider than a boot at 16.
    let unset_k = view(&[("WW_PROMPT_LOOKUP", "1")]);
    let boot16: &'static [(&str, &str)] = &[("WW_PROMPT_LOOKUP", "1"), ("WW_LOOKUP_K", "16")];
    assert!(condition_refusal(&unset_k, view(boot16), None).unwrap().contains("WW_LOOKUP_K=32"));
    assert!(condition_refusal(&unset_k, view(&[("WW_PROMPT_LOOKUP", "1")]), None).is_none());
    // Decode graphs: off, or the boot's own mode; never a mode the boot did
    // not set up (arena, refusals of hop fusion and the upload stream).
    let g2: &'static [(&str, &str)] = &[("WW_DECODE_GRAPH", "2")];
    let off: &'static [(&str, &str)] = &[("WW_DECODE_GRAPH", "0")];
    let unset: &'static [(&str, &str)] = &[("WW_DECODE_GRAPH", "")];
    for v in [off, unset] {
        assert!(condition_refusal(&view(v), view(g2), None).is_none(), "{v:?}");
        assert!(condition_refusal(&view(v), view(&[]), None).is_none(), "{v:?} on a plain boot");
    }
    assert!(condition_refusal(&view(g2), view(g2), None).is_none());
    let e = condition_refusal(&view(g2), view(&[]), None).unwrap();
    assert!(e.contains("needs a boot with WW_DECODE_GRAPH=2"), "{e}");
    assert!(condition_refusal(&view(&[("WW_DECODE_GRAPH", "1")]), view(g2), None).is_some());
    assert!(condition_refusal(&view(g2), view(off), None).is_some());
}

/// `WW_DECODE_GRAPH` at runtime: the dispatch mode follows the cell (0 = the
/// steps run eagerly) and a reset returns to the boot mode; the process
/// guard no longer refuses changes because of decode graphs.
#[test]
fn decode_graph_switches_off_and_back_at_runtime() {
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = crate::decode_graph::mode();
    assert_eq!(crate::decode_graph::active_mode(), boot);
    DECODE_GRAPH.set(Some(0));
    assert_eq!(crate::decode_graph::active_mode(), 0);
    DECODE_GRAPH.set(Some(u64::from(boot)));
    assert_eq!(crate::decode_graph::active_mode(), boot);
    DECODE_GRAPH.set(None);
    assert_eq!(crate::decode_graph::active_mode(), boot);
    assert!(!graph_guard().is_some_and(|r| r.contains("WW_DECODE_GRAPH")));
}

/// `WW_PDL` (src/pdl.rs): a runtime value reaches the per-step reader
/// (`pdl::mode`, read once by `pdl::arm`) as the boot parse of the same text;
/// an invalid value is refused with the store's 400 text and changes nothing;
/// a reset returns to the boot value. Graph boots: the condition refuses it.
#[test]
fn pdl_switches_at_runtime_and_is_read_per_step() {
    use crate::pdl::{mode as now, parse, Mode};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert_eq!(boot, parse(crate::env::var("WW_PDL").ok().as_deref()).unwrap());
    let check = crate::pdl::CHECK_BUILT.then_some(("check", Mode::Check));
    for (v, want) in [("1", Mode::On)].into_iter().chain(check).chain([("0", Mode::Off), ("", Mode::Off)]) {
        assert!(matches!(adopt_global(&[("WW_PDL", v)], true), Outcome::Applied { .. }), "{v:?}: not idle-only");
        assert_eq!(now(), want, "{v:?}");
        assert_eq!(now(), parse(Some(v)).unwrap(), "{v:?}: runtime value = boot parse");
    }
    adopt_global(&[("WW_PDL", "1")], false);
    // `check` outside a `pdl-check` build: refused like any invalid value.
    let refused = ["2", "on", "Check", " 1", "check"];
    for bad in &refused[..refused.len() - usize::from(crate::pdl::CHECK_BUILT)] {
        let e = global().parse(&set(&[("WW_PDL", bad)])).unwrap_err();
        assert!(e.starts_with(&format!("WW_PDL={bad:?} is invalid")), "{e}");
    }
    assert_eq!(now(), Mode::On);
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((PDL.get(), now()), (None, boot));
    // A view with captured graphs refuses it (the boot check refuses the same pair).
    let view = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    };
    let none = |_: &str| None;
    assert!(condition_refusal(&view(&[("WW_PDL", "1")]), none, None).is_none());
    // On a graph boot (the decode-graph condition itself refuses mode 2 on any other boot).
    let g2 = |name: &str| (name == "WW_DECODE_GRAPH").then(|| "2".to_string());
    let graph = view(&[("WW_PDL", "1"), ("WW_DECODE_GRAPH", "2")]);
    let e = condition_refusal(&graph, g2, None).unwrap();
    assert!(e.contains("WW_PDL=1 with WW_DECODE_GRAPH=2"), "{e}");
    let moe = |name: &str| (name == "WW_MOE_CUDA_GRAPH").then(|| "1".to_string());
    assert!(condition_refusal(&view(&[("WW_PDL", "1")]), moe, None).unwrap().contains("WW_MOE_CUDA_GRAPH=1"));
    assert!(condition_refusal(&view(&[("WW_PDL", "0"), ("WW_DECODE_GRAPH", "2")]), g2, None).is_none());
    // A graph boot that switched its graphs off at runtime (WW_DECODE_GRAPH=0) still refuses it.
    let e = condition_refusal(&view(&[("WW_PDL", "1"), ("WW_DECODE_GRAPH", "0")]), g2, None).unwrap();
    assert!(e.contains("WW_PDL=1 with WW_DECODE_GRAPH=2"), "{e}");
}

/// `WW_DECODE_FUSE` (src/decode_fuse.rs): adopted on a busy engine (not
/// idle-only), read at the next decode step (`decode_fuse::arm` reads
/// `mask()`), equal to the boot parse of the same value, back to the boot
/// value on a reset; invalid values are refused with the store's text; no
/// condition refuses it (a recording declines per launch instead).
#[test]
fn decode_fuse_switches_at_runtime_and_is_read_per_step() {
    use crate::decode_fuse::{mask as now, parse, ENTRY, HOP, PREP};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert_eq!(boot, parse(crate::env::var("WW_DECODE_FUSE").ok().as_deref()).unwrap());
    for (v, want) in [("prep", PREP), ("hop,entry", HOP | ENTRY), ("entry,prep,hop", PREP | HOP | ENTRY), ("", 0)] {
        assert!(matches!(adopt_global(&[("WW_DECODE_FUSE", v)], true), Outcome::Applied { .. }), "{v:?}");
        assert_eq!(now(), want, "{v:?}");
        assert_eq!(now(), parse(Some(v)).unwrap(), "{v:?}: runtime value = boot parse");
        // The arming reads the same value (native thread-local mask).
        let armed = crate::decode_fuse::arm();
        assert_eq!(crate::decode_fuse::armed(PREP), want & PREP != 0);
        assert_eq!(crate::decode_fuse::armed(HOP | ENTRY), want & (HOP | ENTRY) != 0);
        drop(armed);
        assert!(!crate::decode_fuse::armed(PREP | HOP | ENTRY), "disarmed after the step");
    }
    for bad in ["1", "all", "prep;hop", "Prep", "dense"] {
        let e = global().parse(&set(&[("WW_DECODE_FUSE", bad)])).unwrap_err();
        assert!(e.starts_with(&format!("WW_DECODE_FUSE={bad:?} is invalid")), "{e}");
    }
    let view = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    };
    let g2 = |name: &str| (name == "WW_DECODE_GRAPH").then(|| "2".to_string());
    assert!(condition_refusal(&view(&[("WW_DECODE_FUSE", "prep,hop,entry"), ("WW_DECODE_GRAPH", "2")]), g2, None).is_none());
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((DECODE_FUSE.get(), now()), (None, boot));
}

/// `WW_PREFIX_SHARE*`: the merged configuration (`prefix_share::effective`),
/// never on a boot where sharing is inert; the cells are set directly (the
/// process store refuses `WW_PREFIX_SHARE=1` before the prefix tier opens).
#[test]
fn prefix_share_settings_merge_at_runtime() {
    use crate::model::prefix_share::{effective_with, Config};
    use std::time::Duration;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let chunk = 4096;
    let boot = Some(Config { window: Duration::from_millis(2000), min_tokens: chunk });
    assert_eq!(effective_with(boot, chunk, None), boot, "no override: the boot decision");
    assert_eq!(effective_with(None, chunk, Some("inert")), None);
    PREFIX_SHARE_WINDOW_MS.set(Some(500));
    PREFIX_SHARE_MIN_TOKENS.set(Some(8192));
    PREFIX_SHARE.set(Some(1));
    let want = Some(Config { window: Duration::from_millis(500), min_tokens: 8192 });
    assert_eq!(effective_with(None, chunk, None), want);
    assert_eq!(effective_with(boot, chunk, Some("inert")), None, "never where the boot could not share");
    PREFIX_SHARE_MIN_TOKENS.set(Some(0));
    assert_eq!(effective_with(None, chunk, None).unwrap().min_tokens, chunk, "unset = one chunk");
    PREFIX_SHARE.set(Some(0));
    assert_eq!(effective_with(boot, chunk, None), None);
    for cell in [&PREFIX_SHARE, &PREFIX_SHARE_WINDOW_MS, &PREFIX_SHARE_MIN_TOKENS] {
        cell.set(None);
    }
    assert_eq!(effective_with(boot, chunk, None), boot);
}

/// `WW_SPEC_SAMPLING_DEVICE` (src/spec_feed.rs): adopted on a busy engine,
/// read at the next draw (`spec_feed::enabled`, which `draft::sample_chains`
/// calls once per step), back to the boot value (unset: off) on a reset;
/// anything but 0 / 1 is refused.
#[test]
fn spec_sampling_device_switches_at_runtime_and_resets() {
    use crate::model::spec_feed::{enabled, parse_on};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = enabled();
    assert_eq!(boot, parse_on(crate::env::var("WW_SPEC_SAMPLING_DEVICE").ok().as_deref()).unwrap());
    assert!(matches!(adopt_global(&[("WW_SPEC_SAMPLING_DEVICE", "1")], true), Outcome::Applied { .. }));
    assert!(enabled());
    assert!(matches!(adopt_global(&[("WW_SPEC_SAMPLING_DEVICE", "0")], true), Outcome::Applied { .. }));
    assert!(!enabled());
    for bad in ["2", "on", "true", " 1"] {
        assert!(s.parse(&set(&[("WW_SPEC_SAMPLING_DEVICE", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(enabled(), boot);
    assert_eq!(SPEC_SAMPLING_DEVICE.get(), None);
}

/// `WW_DRAFT_BATCH_SELECT` (src/draft.rs `batch_select`): adopted on a busy
/// engine, read at the next draft call, back to the boot value (unset: off)
/// on a reset; the runtime parse is the boot reader's ("1" only); anything
/// but 0 / 1 is refused.
#[test]
fn draft_batch_select_switches_at_runtime_and_resets() {
    use crate::draft::{batch_select, batch_select_boot};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = batch_select();
    assert_eq!(boot, batch_select_boot());
    assert_eq!(boot, one(crate::env::var("WW_DRAFT_BATCH_SELECT").ok().as_deref()));
    assert!(matches!(adopt_global(&[("WW_DRAFT_BATCH_SELECT", "1")], true), Outcome::Applied { .. }));
    assert!(batch_select());
    assert!(matches!(adopt_global(&[("WW_DRAFT_BATCH_SELECT", "0")], true), Outcome::Applied { .. }));
    assert!(!batch_select());
    assert!(matches!(adopt_global(&[("WW_DRAFT_BATCH_SELECT", "")], true), Outcome::Applied { .. }));
    assert!(!batch_select(), "empty = unset = off, as at boot");
    for bad in ["2", "on", "true", " 1"] {
        assert!(s.parse(&set(&[("WW_DRAFT_BATCH_SELECT", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(batch_select(), boot);
    assert_eq!(DRAFT_BATCH_SELECT.get(), None);
}

/// `WW_SPEC_VERIFY_SPLIT` (src/spec_verify_split.rs): adopted on a busy
/// engine, read at the next verification (`spec_verify_split::parts`), back
/// to the boot value (unset: the single-block kernel) on a reset; "0" and ""
/// are off, values outside 1..=256 are refused.
#[test]
fn spec_verify_split_switches_at_runtime_and_resets() {
    use crate::model::spec_verify_split::{parse, parts};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = parts();
    assert_eq!(boot, parse(crate::env::var("WW_SPEC_VERIFY_SPLIT").ok().as_deref()).unwrap());
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_SPLIT", "32")], true), Outcome::Applied { .. }));
    assert_eq!(parts(), Some(32));
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_SPLIT", "0")], true), Outcome::Applied { .. }));
    assert_eq!(parts(), None);
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_SPLIT", "256")], true), Outcome::Applied { .. }));
    assert_eq!(parts(), Some(256));
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_SPLIT", "")], true), Outcome::Applied { .. }));
    assert_eq!(parts(), boot, "empty = the boot value");
    for bad in ["257", "-4", "1.5", "on"] {
        assert!(s.parse(&set(&[("WW_SPEC_VERIFY_SPLIT", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(parts(), boot);
    assert_eq!(SPEC_VERIFY_SPLIT.get(), None);
}

/// `WW_SPEC_VERIFY_HOIST_Q` / `WW_SPEC_VERIFY_PREFETCH`
/// (src/spec_verify_split.rs): adopted on a busy engine, read at the next
/// draw / verification, back to the boot values on a reset; the hoist is
/// in effect only while the split is on; invalid values are refused.
#[test]
fn spec_verify_normaliser_flags_switch_at_runtime_and_reset() {
    use crate::model::spec_verify_split::{hoist_q, parse_hoist, parse_prefetch, parts, prefetch};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot_depth = prefetch();
    assert_eq!(boot_depth, parse_prefetch(crate::env::var("WW_SPEC_VERIFY_PREFETCH").ok().as_deref()).unwrap());
    let boot_hoist = parse_hoist(crate::env::var("WW_SPEC_VERIFY_HOIST_Q").ok().as_deref()).unwrap();
    let boot_draw = hoist_q();
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_PREFETCH", "16")], true), Outcome::Applied { .. }));
    assert_eq!(prefetch(), 16);
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_PREFETCH", "8")], true), Outcome::Applied { .. }));
    assert_eq!(prefetch(), 8);
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_PREFETCH", "0")], true), Outcome::Applied { .. }));
    assert_eq!(prefetch(), 0);
    // The hoist needs the split: off with the split off, the depth with it on.
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_HOIST_Q", "1"), ("WW_SPEC_VERIFY_SPLIT", "0")], true),
                     Outcome::Applied { .. }));
    assert_eq!((parts(), hoist_q()), (None, None));
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_SPLIT", "64"), ("WW_SPEC_VERIFY_PREFETCH", "16")], true),
                     Outcome::Applied { .. }));
    assert_eq!(hoist_q(), Some(16));
    assert!(matches!(adopt_global(&[("WW_SPEC_VERIFY_HOIST_Q", "0")], true), Outcome::Applied { .. }));
    assert_eq!(hoist_q(), None);
    for bad in ["2", "on", "-1"] {
        assert!(s.parse(&set(&[("WW_SPEC_VERIFY_HOIST_Q", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    for bad in ["4", "32", "-8", "8.0", "x"] {
        assert!(s.parse(&set(&[("WW_SPEC_VERIFY_PREFETCH", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((prefetch(), hoist_q()), (boot_depth, boot_draw));
    assert_eq!(hoist_q().is_some(), boot_hoist && parts().is_some());
    assert_eq!((SPEC_VERIFY_HOIST_Q.get(), SPEC_VERIFY_PREFETCH.get()), (None, None));
}

/// `WW_EXPERT_BALANCE` (idle engine only), `WW_EXPERT_BALANCE_BIAS` and
/// `WW_EXPERT_BALANCE_TIMING` reach the per-layer readers
/// (src/moe/balance.rs) as the boot parse would; a reset returns to boot.
#[test]
fn expert_balance_flags_switch_at_runtime() {
    use crate::moe::balance_flags_now as now;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    let out = adopt_global(&[("WW_EXPERT_BALANCE", "1")], true);
    assert!(matches!(&out, Outcome::Busy(m) if m.starts_with("WW_EXPERT_BALANCE")), "{out:?}");
    assert_eq!(now(), boot);
    assert!(matches!(adopt_global(&[("WW_EXPERT_BALANCE", "1"), ("WW_EXPERT_BALANCE_BIAS", "-2")], false),
        Outcome::Applied { .. }));
    assert_eq!((now().0, now().1), (true, -2));
    // The bias moves a balanced pass's experts too: idle-only like the switch.
    let out = adopt_global(&[("WW_EXPERT_BALANCE_BIAS", "3")], true);
    assert!(matches!(&out, Outcome::Busy(m) if m.starts_with("WW_EXPERT_BALANCE_BIAS")), "{out:?}");
    assert_eq!(now().1, -2);
    assert!(matches!(adopt_global(&[("WW_EXPERT_BALANCE_TIMING", "1")], true), Outcome::Applied { .. }),
        "timing is not idle-only");
    assert!(matches!(adopt_global(&[("WW_EXPERT_BALANCE_BIAS", "")], false), Outcome::Applied { .. }));
    assert_eq!((now().1, now().2), (1, true), "unset bias = the default 1");
    for bad in ["9", "+1", " 1", "1.0"] {
        assert!(global().parse(&set(&[("WW_EXPERT_BALANCE_BIAS", bad)])).is_err(), "{bad:?}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(now(), boot);
    assert_eq!((EXPERT_BALANCE.get(), EXPERT_BALANCE_BIAS.get(), EXPERT_BALANCE_TIMING.get()), (None, None, None));
}

/// `WW_RESIDENT_DISPATCH` (src/moe/dispatch.rs): idle engine only; the
/// per-layer reader (`dispatch::enabled`) sees the boot parse of the value;
/// unset is off; a reset returns to the boot value; anything but 0 / 1 is
/// refused with the store's 400 text.
#[test]
fn resident_dispatch_switches_at_runtime_on_an_idle_engine() {
    use crate::moe::{resident_dispatch_enabled as now, resident_dispatch_parse as parse};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert_eq!(boot, parse(crate::env::var("WW_RESIDENT_DISPATCH").ok().as_deref()));
    let out = adopt_global(&[("WW_RESIDENT_DISPATCH", "1")], true);
    assert!(matches!(&out, Outcome::Busy(m) if m.starts_with("WW_RESIDENT_DISPATCH")), "{out:?}");
    assert_eq!(now(), boot);
    for (v, want) in [("1", true), ("0", false), ("", false), ("1", true)] {
        assert!(matches!(adopt_global(&[("WW_RESIDENT_DISPATCH", v)], false), Outcome::Applied { .. }), "{v:?}");
        assert_eq!(now(), want, "{v:?}");
        assert_eq!(now(), parse(Some(v).filter(|v| !v.is_empty())), "{v:?}: runtime value = boot parse");
    }
    for bad in ["2", "on", "true", " 1", "+1"] {
        let e = global().parse(&set(&[("WW_RESIDENT_DISPATCH", bad)])).unwrap_err();
        assert!(e.starts_with(&format!("WW_RESIDENT_DISPATCH={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((RESIDENT_DISPATCH.get(), now()), (None, boot));
}

/// `WW_MOE_CACHE_ADAPTIVE`, `WW_MOE_CACHE_MAX_GIB` and
/// `WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB` reach the capacity check's reader
/// (src/moe/adaptive_cap.rs `settings`) as the boot parse would, with
/// sessions resident (not idle-only); unset = the boot parse of no value; a
/// reset returns to the boot values; invalid values are refused.
#[test]
fn adaptive_cache_cap_flags_switch_at_runtime() {
    use crate::moe::adaptive_cap_now as now;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert!(matches!(
        adopt_global(&[("WW_MOE_CACHE_ADAPTIVE", "1"), ("WW_MOE_CACHE_MAX_GIB", "96"),
            ("WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", "512")], true),
        Outcome::Applied { .. }
    ), "not idle-only");
    assert_eq!(now(), (true, 96 << 30, 512 << 20));
    assert!(matches!(
        adopt_global(&[("WW_MOE_CACHE_MAX_GIB", ""), ("WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", "")], false),
        Outcome::Applied { .. }
    ));
    assert_eq!(now(), (true, usize::MAX, 2048 << 20), "unset = no bound, the 2048 MiB default");
    for (name, bad) in [("WW_MOE_CACHE_ADAPTIVE", "2"), ("WW_MOE_CACHE_MAX_GIB", "0"), ("WW_MOE_CACHE_MAX_GIB", "96.5"),
        ("WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", "65537")]
    {
        assert!(global().parse(&set(&[(name, bad)])).unwrap_err().contains("invalid"), "{name}={bad:?}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(now(), boot);
    assert_eq!((MOE_CACHE_ADAPTIVE.get(), MOE_CACHE_MAX_GIB.get(), MOE_CACHE_ADAPTIVE_RESERVE_MIB.get()), (None, None, None));
}

/// `WW_TRANSIENT_FLOOR_MIB` reaches the transient allocation paths' reader
/// (src/moe/transient_floor.rs `bytes`) as the boot parse would, with sessions
/// resident (not idle-only); unset = off; a reset returns to the boot value;
/// invalid values are refused.
#[test]
fn transient_floor_switches_at_runtime() {
    use crate::moe::transient_floor::bytes as now;
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = now();
    assert!(matches!(adopt_global(&[("WW_TRANSIENT_FLOOR_MIB", "1536")], true), Outcome::Applied { .. }), "not idle-only");
    assert_eq!(now(), 1536 << 20);
    assert_eq!(TRANSIENT_FLOOR_MIB.get(), Some(1536));
    assert!(matches!(adopt_global(&[("WW_TRANSIENT_FLOOR_MIB", "")], false), Outcome::Applied { .. }));
    assert_eq!(now(), 0, "unset = off");
    for bad in ["-1", "1.5", "1G", "01", "65537"] {
        let e = global().parse(&set(&[("WW_TRANSIENT_FLOOR_MIB", bad)])).unwrap_err();
        assert!(e.starts_with(&format!("WW_TRANSIENT_FLOOR_MIB={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(now(), boot);
    assert_eq!(TRANSIENT_FLOOR_MIB.get(), None);
}

// ---- docs/notes/burst-ttft-and-share-extents-2026-12-13.md ----------------

/// `WW_PROMPT_ORDER` at runtime: the per-step reader (`prompt_order::current`)
/// parses the published text exactly as the boot does; unset = rr; a reset
/// returns to the boot order. (The cell is set directly: the process store's
/// audit refuses a flip on this test environment, see the next test.)
#[test]
fn prompt_order_is_read_per_step_as_the_boot_parses_it() {
    use crate::model::prompt_order::{configured, current, Order};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let boot = configured().map_or(Order::RoundRobin, |c| c.order);
    assert_eq!(current(), boot, "no override: the boot order");
    for v in ["arrival:short=32768", "arrival:3", "rr"] {
        PROMPT_ORDER.set(Some(intern(Some(v))));
        assert_eq!(current(), Order::parse(Some(v)).unwrap(), "{v}");
    }
    PROMPT_ORDER.set(Some(intern(None)));
    assert_eq!(current(), Order::RoundRobin, "unset at runtime = rr, as an unset boot value");
    PROMPT_ORDER.set(None);
    assert_eq!(current(), boot);
}

/// A runtime order other than the boot's is refused while a flag whose
/// default follows the order is unset (`WW_HEAD_PARALLEL_MIXED` in the merged
/// view, `WW_PREFIX_PENDING_PIN` at boot), and a short bypass beside two
/// prompt lanes; the boot order itself is always accepted.
#[test]
fn prompt_order_flips_are_refused_where_another_default_would_move() {
    fn view(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name: &str| pairs.iter().find(|(n, _)| *n == name).map(|(_, v)| v.to_string())
    }
    const FCFS: &[(&str, &str)] = &[("WW_PROMPT_ORDER", "arrival:short=32768")];
    const FCFS_MIXED: &[(&str, &str)] = &[("WW_PROMPT_ORDER", "arrival:short=32768"), ("WW_HEAD_PARALLEL_MIXED", "1")];
    const PROD: &[(&str, &str)] = &[("WW_HEAD_PARALLEL_MIXED", "1"), ("WW_PREFIX_PENDING_PIN", "0")];
    let e = condition_refusal(&view(FCFS), view(PROD), None).unwrap();
    assert!(e.contains("WW_HEAD_PARALLEL_MIXED"), "{e}");
    let e = condition_refusal(&view(FCFS_MIXED), view(&[("WW_HEAD_PARALLEL_MIXED", "1")]), None).unwrap();
    assert!(e.contains("WW_PREFIX_PENDING_PIN"), "{e}");
    assert!(condition_refusal(&view(FCFS_MIXED), view(PROD), None).is_none(), "the plan's boot accepts it");
    // Back to the boot order, or the boot order named: always accepted.
    assert!(condition_refusal(&view(&[("WW_PROMPT_ORDER", "rr")]), view(&[]), None).is_none());
    assert!(condition_refusal(&view(FCFS), view(FCFS), None).is_none());
    // An unknown order text never gets here (the value check), and is not a refusal.
    assert!(condition_refusal(&view(&[("WW_PROMPT_ORDER", "fifo")]), view(PROD), None).is_none());
    // Two prompt lanes: no short bypass (the boot's `check_lanes`).
    const LANES: &[(&str, &str)] =
        &[("WW_HEAD_PARALLEL_MIXED", "1"), ("WW_PREFIX_PENDING_PIN", "0"), ("WW_PROMPT_LANES", "2")];
    let e = condition_refusal(&view(FCFS_MIXED), view(LANES), None).unwrap();
    assert!(e.contains("WW_PROMPT_LANES=2"), "{e}");
    const ARRIVAL: &[(&str, &str)] = &[("WW_PROMPT_ORDER", "arrival"), ("WW_HEAD_PARALLEL_MIXED", "1")];
    assert!(condition_refusal(&view(ARRIVAL), view(LANES), None).is_none());
}

/// `WW_PREFIX_EVICT` / `_BURST_S` / `WW_PREFIX_SHARE_EXTENT`: adopted on a
/// busy engine, read at the next eviction, burst tick, admission or step as
/// the boot parses the same text; a reset returns to the boot values.
#[test]
fn eviction_and_share_extent_flags_switch_at_runtime_and_reset() {
    use crate::model::prefix_share::{extent_step, parse_extent};
    use crate::prefix::evict::{burst_limit_now, mode_now, parse_burst_s, parse_mode, Mode};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let var = |name| crate::env::var(name).ok();
    let boot = (mode_now(), burst_limit_now(), extent_step());
    assert_eq!(boot.0, parse_mode(var("WW_PREFIX_EVICT").as_deref()).unwrap());
    assert_eq!(boot.1.as_secs(), parse_burst_s(var("WW_PREFIX_EVICT_BURST_S").as_deref()).unwrap());
    assert_eq!(boot.2, parse_extent(var("WW_PREFIX_SHARE_EXTENT").as_deref()).unwrap());
    let out = adopt_global(
        &[("WW_PREFIX_EVICT", "burst"), ("WW_PREFIX_EVICT_BURST_S", "60"), ("WW_PREFIX_SHARE_EXTENT", "step")],
        true,
    );
    assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
    assert_eq!((mode_now(), burst_limit_now().as_secs(), extent_step()), (Mode::Burst, 60, true));
    adopt_global(&[("WW_PREFIX_EVICT", "oldest"), ("WW_PREFIX_SHARE_EXTENT", "chunk")], true);
    assert_eq!((mode_now(), extent_step()), (Mode::Oldest, false));
    // `chain` and its protections, on a busy engine.
    let boot_protect = crate::prefix::evict::protect_now();
    let out = adopt_global(&[("WW_PREFIX_EVICT", "chain"), ("WW_PREFIX_PROTECT_LAST", "1")], true);
    assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
    assert_eq!((mode_now(), crate::prefix::evict::protect_now()), (Mode::Chain, true));
    adopt_global(&[("WW_PREFIX_PROTECT_LAST", "0")], true);
    assert!(!crate::prefix::evict::protect_now());
    adopt_global(&[("WW_PREFIX_EVICT", "oldest"), ("WW_PREFIX_PROTECT_LAST", "")], true);
    assert_eq!((mode_now(), crate::prefix::evict::protect_now()), (Mode::Oldest, false));
    // Unset at runtime = the defaults (oldest, 300 s, chunk), as an unset boot value.
    adopt_global(&[("WW_PREFIX_EVICT", ""), ("WW_PREFIX_EVICT_BURST_S", ""), ("WW_PREFIX_SHARE_EXTENT", "")], true);
    assert_eq!((mode_now(), burst_limit_now().as_secs(), extent_step()), (Mode::Oldest, 300, false));
    for (name, bad) in [("WW_PREFIX_EVICT", "lru"), ("WW_PREFIX_EVICT_BURST_S", "5"), ("WW_PREFIX_SHARE_EXTENT", "1")] {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((mode_now(), burst_limit_now(), extent_step()), boot);
    assert_eq!(crate::prefix::evict::protect_now(), boot_protect);
    for cell in [&PREFIX_EVICT, &PREFIX_EVICT_BURST_S, &PREFIX_SHARE_EXTENT, &PREFIX_PROTECT_LAST] {
        assert_eq!(cell.get(), None);
    }
}

/// `WW_PREFIX_RESTORE_ASYNC` / `_READERS`, `WW_PREFIX_CHECKSUM` and
/// `WW_AGENT_TEXT_CACHE_MIB` (docs/notes/context-restore-400k-2026-12-13.md,
/// "Built"): adopted on a busy engine, read at the next queued job, disk store
/// or text-cache insert as the boot parses the same text; a reset returns to
/// the boot values.
#[test]
fn restore_checksum_and_text_cache_flags_switch_at_runtime_and_reset() {
    use crate::prefix::restore_pool::{async_now, parse_async, parse_readers, readers_now};
    use crate::prefix::{checksum_now, parse_checksum, Checksum};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let var = |name| crate::env::var(name).ok();
    let boot = (async_now(), readers_now(), checksum_now());
    assert_eq!(boot.0, parse_async(var("WW_PREFIX_RESTORE_ASYNC").as_deref()).unwrap());
    assert_eq!(boot.1, parse_readers(var("WW_PREFIX_RESTORE_READERS").as_deref()).unwrap());
    assert_eq!(boot.2, parse_checksum(var("WW_PREFIX_CHECKSUM").as_deref()).unwrap());
    let out = adopt_global(
        &[("WW_PREFIX_RESTORE_ASYNC", "1"), ("WW_PREFIX_RESTORE_READERS", "4"), ("WW_PREFIX_CHECKSUM", "blake3"),
          ("WW_AGENT_TEXT_CACHE_MIB", "128")],
        true,
    );
    assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
    assert_eq!((async_now(), readers_now(), checksum_now()), (true, 4, Checksum::Blake3));
    assert_eq!(AGENT_TEXT_CACHE_MIB.get(), Some(128));
    // Unset at runtime = the defaults (off, 6 readers, xxh3, 32 MiB), as an unset boot value.
    adopt_global(
        &[("WW_PREFIX_RESTORE_ASYNC", ""), ("WW_PREFIX_RESTORE_READERS", ""), ("WW_PREFIX_CHECKSUM", ""),
          ("WW_AGENT_TEXT_CACHE_MIB", "")],
        true,
    );
    assert_eq!((async_now(), readers_now(), checksum_now()), (false, 6, Checksum::Xxh3));
    assert_eq!(AGENT_TEXT_CACHE_MIB.get(), Some(32));
    for (name, bad) in [("WW_PREFIX_RESTORE_ASYNC", "2"), ("WW_PREFIX_RESTORE_READERS", "0"),
        ("WW_PREFIX_RESTORE_READERS", "17"), ("WW_PREFIX_CHECKSUM", "md5"), ("WW_AGENT_TEXT_CACHE_MIB", "0")]
    {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((async_now(), readers_now(), checksum_now()), boot);
    for cell in [&PREFIX_RESTORE_ASYNC, &PREFIX_RESTORE_READERS, &PREFIX_CHECKSUM, &AGENT_TEXT_CACHE_MIB] {
        assert_eq!(cell.get(), None);
    }
}

/// `WW_PREFIX_RESTORE_DIRECT` / `_CHUNK_MIB` / `_HASH_THREADS` and
/// `WW_PREFIX_QUEUE_PIN` (docs/notes/context-restore-400k-2026-12-13.md §10):
/// adopted on a busy engine, read at the next snapshot read or queued job as
/// the boot parses the same text; empty = the defaults; a reset returns to
/// the boot values; invalid values get the store's 400 text.
#[test]
fn direct_restore_and_queue_pin_flags_switch_at_runtime_and_reset() {
    use crate::prefix::direct::{now, parse_chunk_mib, parse_direct, parse_threads, Settings};
    use crate::prefix::restore_pool::{parse_queue_pin, queue_pin_now};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let var = |name| crate::env::var(name).ok();
    let boot = (now(), queue_pin_now());
    assert_eq!(
        boot.0,
        Settings {
            on: parse_direct(var("WW_PREFIX_RESTORE_DIRECT").as_deref()).unwrap(),
            chunk_mib: parse_chunk_mib(var("WW_PREFIX_RESTORE_CHUNK_MIB").as_deref()).unwrap(),
            threads: parse_threads(var("WW_PREFIX_RESTORE_HASH_THREADS").as_deref()).unwrap(),
        }
    );
    assert_eq!(boot.1, parse_queue_pin(var("WW_PREFIX_QUEUE_PIN").as_deref()).unwrap());
    let out = adopt_global(
        &[("WW_PREFIX_RESTORE_DIRECT", "1"), ("WW_PREFIX_RESTORE_CHUNK_MIB", "16"),
          ("WW_PREFIX_RESTORE_HASH_THREADS", "8"), ("WW_PREFIX_QUEUE_PIN", "1")],
        true,
    );
    assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
    assert_eq!((now(), queue_pin_now()), (Settings { on: true, chunk_mib: 16, threads: 8 }, true));
    adopt_global(
        &[("WW_PREFIX_RESTORE_DIRECT", ""), ("WW_PREFIX_RESTORE_CHUNK_MIB", ""),
          ("WW_PREFIX_RESTORE_HASH_THREADS", ""), ("WW_PREFIX_QUEUE_PIN", "")],
        true,
    );
    assert_eq!((now(), queue_pin_now()), (Settings { on: false, chunk_mib: 64, threads: 4 }, false));
    for (name, bad) in [("WW_PREFIX_RESTORE_DIRECT", "2"), ("WW_PREFIX_RESTORE_CHUNK_MIB", "0"),
        ("WW_PREFIX_RESTORE_CHUNK_MIB", "1025"), ("WW_PREFIX_RESTORE_HASH_THREADS", "0"),
        ("WW_PREFIX_RESTORE_HASH_THREADS", "17"), ("WW_PREFIX_QUEUE_PIN", "yes")]
    {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((now(), queue_pin_now()), boot);
    for cell in [&PREFIX_RESTORE_DIRECT, &PREFIX_RESTORE_CHUNK_MIB, &PREFIX_RESTORE_HASH_THREADS, &PREFIX_QUEUE_PIN] {
        assert_eq!(cell.get(), None);
    }
}

/// `WW_PREFIX_PERSIST_THREADS` / `_QUEUE` / `_MIB` and `WW_PREFIX_DISK_TOUCH_S`
/// (code review P3, P6): adopted on a busy engine, read at the next store or
/// RAM hit as the boot parses the same text; empty = the defaults; a reset
/// returns to the boot values; invalid values get the store's 400 text.
#[test]
fn persist_and_disk_touch_flags_switch_at_runtime_and_reset() {
    use crate::prefix::persist::{limits_now, parse_mib, parse_queue, parse_threads, parse_touch_s, touch_s_now, Limits};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let var = |name| crate::env::var(name).ok();
    let boot = (limits_now(), touch_s_now());
    assert_eq!(
        boot,
        (
            Limits {
                threads: parse_threads(var("WW_PREFIX_PERSIST_THREADS").as_deref()).unwrap(),
                queue: parse_queue(var("WW_PREFIX_PERSIST_QUEUE").as_deref()).unwrap(),
                bytes: parse_mib(var("WW_PREFIX_PERSIST_MIB").as_deref()).unwrap() << 20,
            },
            parse_touch_s(var("WW_PREFIX_DISK_TOUCH_S").as_deref()).unwrap(),
        )
    );
    let names = ["WW_PREFIX_PERSIST_THREADS", "WW_PREFIX_PERSIST_QUEUE", "WW_PREFIX_PERSIST_MIB", "WW_PREFIX_DISK_TOUCH_S"];
    let out = adopt_global(&[(names[0], "4"), (names[1], "16"), (names[2], "512"), (names[3], "0")], true);
    assert!(matches!(out, Outcome::Applied { .. }), "{out:?}");
    assert_eq!((limits_now(), touch_s_now()), (Limits { threads: 4, queue: 16, bytes: 512 << 20 }, 0));
    adopt_global(&[(names[0], ""), (names[1], ""), (names[2], ""), (names[3], "")], true);
    assert_eq!((limits_now(), touch_s_now()), (Limits { threads: 2, queue: 8, bytes: 2048 << 20 }, 60));
    for (name, bad) in [(names[0], "0"), (names[0], "9"), (names[1], "65"), (names[2], "0"), (names[3], "86401")] {
        let e = global().parse(&set(&[(name, bad)])).unwrap_err();
        assert!(e.starts_with(&format!("{name}={bad:?} is invalid")), "{e}");
    }
    assert!(matches!(global().adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!((limits_now(), touch_s_now()), boot);
    for cell in [&PREFIX_PERSIST_THREADS, &PREFIX_PERSIST_QUEUE, &PREFIX_PERSIST_MIB, &PREFIX_DISK_TOUCH_S] {
        assert_eq!(cell.get(), None);
    }
}

/// `WW_TOKENIZER`: a runtime value reaches the per-request reader (`tokenizer_mode::configured`) as the boot parse
/// would; empty and a reset return to the boot value; `fast` / `parallel` are refused while the boot has no fast
/// path (its tokenizer.json is not the supported shape).
#[test]
fn tokenizer_switches_at_runtime_and_is_refused_without_the_fast_path() {
    use crate::tokenizer_mode::{configured, parse, set_available_for_test, Mode};
    let _g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = global();
    let boot = configured();
    assert_eq!(boot, parse(crate::env::var("WW_TOKENIZER").ok().as_deref()).unwrap());
    set_available_for_test(true);
    assert!(matches!(adopt_global(&[("WW_TOKENIZER", "fast")], true), Outcome::Applied { .. }));
    assert_eq!(configured(), Mode::Fast);
    assert!(matches!(adopt_global(&[("WW_TOKENIZER", "parallel")], true), Outcome::Applied { .. }));
    assert_eq!(configured(), Mode::Parallel);
    assert!(matches!(adopt_global(&[("WW_TOKENIZER", "hf")], true), Outcome::Applied { .. }));
    assert_eq!(configured(), Mode::Hf);
    assert!(matches!(adopt_global(&[("WW_TOKENIZER", "")], true), Outcome::Applied { .. }));
    assert_eq!(configured(), boot, "empty = the boot value");
    for bad in ["Fast", "onig", "1", " hf"] {
        assert!(s.parse(&set(&[("WW_TOKENIZER", bad)])).unwrap_err().contains("invalid"), "{bad}");
    }
    set_available_for_test(false);
    let e = s.parse(&set(&[("WW_TOKENIZER", "fast")])).unwrap_err();
    assert!(e.contains("needs the fast tokenizer path"), "{e}");
    assert!(s.parse(&set(&[("WW_TOKENIZER", "hf")])).is_ok());
    assert!(matches!(s.adopt(Change::Reset, false), Outcome::Applied { .. }));
    assert_eq!(configured(), boot);
    assert_eq!(TOKENIZER.get(), None);
}
