//! Registry guard tests. They link the native library, so run them with the features on:
//! `cargo test --release --features recipe-prefill,flashinfer-prefill` (a plain `cargo test`
//! fails to link on the `ds_cold_*` / `ds_recipe_*` symbols; pre-existing).
use super::*;
use crate::env::{canonical_name, legacy_name, resolve, Source, LEGACY_PREFIX, PREFIX};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsString,
    path::{Path, PathBuf},
    sync::OnceLock,
};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

/// Source files that read flags: Rust, native, the build script (and its `build_support/` modules), the test programs.
fn sources() -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| ["rs", "cu", "cuh", "h", "cpp"].contains(&x.to_str().unwrap())) {
                out.push(p);
            }
        }
    }
    let mut out = vec![root().join("build.rs")];
    for d in ["src", "native", "tests", "build_support"] {
        walk(&root().join(d), &mut out);
    }
    for e in std::fs::read_dir(root().join("tools")).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "cu") {
            out.push(p);
        }
    }
    out.sort();
    out
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().display().to_string()
}

/// The alias helpers themselves (and this registry) are exempt from the scans.
fn exempt(rel: &str) -> bool {
    // tests/engine_top.rs clears the dashboard's client-side names (ww-top/src/config.rs), not engine flags.
    matches!(rel, "src/env.rs" | "src/env_registry.rs" | "native/env_flag.cuh" | "tests/engine_top.rs")
        || rel.starts_with("src/env_registry/")
}

/// Every quoted `"<prefix>NAME"` literal in `text`.
fn literals<'a>(text: &'a str, prefix: &str) -> Vec<&'a str> {
    let quoted = format!("\"{prefix}");
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find(&quoted) {
        let tail = &rest[i + 1..];
        let end = tail.find('"').unwrap_or(tail.len());
        let name = &tail[..end];
        if name.len() > prefix.len() && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_') {
            out.push(name);
        }
        rest = &tail[end.min(tail.len())..];
    }
    out
}

#[test]
fn registry_is_sorted_unique_and_disjoint() {
    assert!(FLAGS.windows(2).all(|w| w[0] < w[1]), "FLAGS must stay sorted and unique");
    for n in FLAGS.iter().chain(UNREAD).chain(FIXTURES) {
        assert!(n.starts_with(PREFIX) && n.len() > PREFIX.len(), "{n}");
    }
    for n in UNREAD.iter().chain(FIXTURES) {
        assert!(FLAGS.binary_search(n).is_err(), "{n} is both read and listed as unread/fixture");
    }
}

/// A new flag can not bypass the registry: every quoted `WW_*` literal in a source file must be a
/// registered flag (or a unit-test fixture), and every registered flag must still be read.
#[test]
fn every_flag_named_in_the_sources_is_registered() {
    let mut seen = BTreeSet::new();
    let mut unknown = Vec::new();
    for p in sources() {
        let r = rel(&p);
        if exempt(&r) {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        for name in literals(&text, PREFIX) {
            seen.insert(name.to_string());
            if FLAGS.binary_search(&name).is_err() && !FIXTURES.contains(&name) {
                unknown.push(format!("{r}: {name}"));
            }
        }
    }
    assert!(unknown.is_empty(), "flags missing from src/env_registry.rs FLAGS:\n{}", unknown.join("\n"));
    let stale: Vec<_> = FLAGS.iter().filter(|n| !seen.contains(**n)).collect();
    assert!(stale.is_empty(), "registered but read nowhere (move to UNREAD or drop): {stale:?}");
}

/// Reads go through the alias helpers only, and no source spells a flag with the legacy prefix.
#[test]
fn reads_go_through_the_alias_helpers() {
    // Built at run time so that this file does not match its own patterns.
    let std_read = ["std::env", "::var"].concat();
    let c_read = ["get", "env("].concat();
    let build_read = [["env::var(\"", PREFIX].concat(), ["env::var_os(\"", PREFIX].concat()];
    let mut bad = Vec::new();
    for p in sources() {
        let r = rel(&p);
        if exempt(&r) {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        for (i, line) in text.lines().enumerate() {
            let at = format!("{r}:{}", i + 1);
            if r.ends_with(".rs") && line.contains(&std_read) && line.contains(PREFIX) {
                bad.push(format!("{at}: direct std::env read of a flag: {}", line.trim()));
            }
            if r.starts_with("src/") && line.contains(&std_read) {
                bad.push(format!("{at}: use crate::env::var / var_os: {}", line.trim()));
            }
            if !r.ends_with(".rs") && line.contains(&c_read) && !line.trim_start().starts_with("//") {
                bad.push(format!("{at}: use ds_getenv_flag (native/env_flag.cuh): {}", line.trim()));
            }
            if r == "build.rs" && build_read.iter().any(|pat| line.contains(pat.as_str())) {
                bad.push(format!("{at}: use build_var: {}", line.trim()));
            }
        }
        for name in literals(&text, LEGACY_PREFIX) {
            bad.push(format!("{r}: legacy literal {name} (use {})", canonical_name(name)));
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

fn parse_env_file(path: &str) -> BTreeMap<String, OsString> {
    let text = std::fs::read_to_string(root().join(path)).unwrap();
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let (k, v) = l.split_once('=').unwrap_or_else(|| panic!("{path}: {l}"));
            (k.to_string(), OsString::from(v))
        })
        .collect()
}

static OLD: OnceLock<BTreeMap<String, OsString>> = OnceLock::new();
static NEW: OnceLock<BTreeMap<String, OsString>> = OnceLock::new();
/// The production env before the rename (`DS4_*`, copied verbatim) and today's (`WW_*`).
fn old() -> &'static BTreeMap<String, OsString> {
    OLD.get_or_init(|| parse_env_file("tests/fixtures/production.ds4.env"))
}
/// production.env without the settings added after the rename (the comparable part), with the
/// values changed after the rename mapped back to the fixture's.
fn new() -> &'static BTreeMap<String, OsString> {
    NEW.get_or_init(|| {
        let mut m = parse_env_file("benchmarks/harness/production.env");
        for name in ADDED_AFTER_RENAME {
            m.remove(*name);
        }
        for (name, before, now) in CHANGED_AFTER_RENAME {
            if m.get(*name).is_some_and(|v| v == *now) {
                m.insert((*name).to_string(), OsString::from(*before));
            }
        }
        m
    })
}
fn old_env(name: &str) -> Option<String> {
    resolve(name, |n| old().get(n).cloned()).value.map(|v| v.into_string().unwrap())
}
fn new_env(name: &str) -> Option<String> {
    resolve(name, |n| new().get(n).cloned()).value.map(|v| v.into_string().unwrap())
}

/// Production settings added after the rename: in production.env only (the fixture is a verbatim
/// pre-rename copy and stays one).
const ADDED_AFTER_RENAME: &[&str] = &[
    "WW_THINK_STYLE",
    "WW_PREFIX_SHARE",
    "WW_COLD_RESIDENT_FIRST",
    "WW_PREFIX_TURN_STEPS",
    "WW_SPEC_VERIFY_SPLIT",
    "WW_IDLE_OWN_OUTPUT",
    "WW_PDL",
    "WW_PREFIX_SHARE_EXTENT",
    "WW_PREFIX_EVICT",
    "WW_PREFIX_RESTORE_ASYNC",
    "WW_TOKENIZER",
    "WW_SPEC_VERIFY_PREFETCH",
    "WW_DECODE_FUSE",
    "WW_PREFIX_QUEUE_PIN",
];

/// Production values changed after the rename: (name, fixture value, production.env value).
const CHANGED_AFTER_RENAME: &[(&str, &str, &str)] = &[
    ("WW_COLD_PLAN", "/plans/cold-local.json", "/plans/cold-planning-1214.json"),
    // Session pack-1214 (2026-12-15): the released drafter's solo width.
    ("WW_SPEC_K_SOLO", "9", "6"),
];

/// The rewritten production env boots with the identical effective configuration.
#[test]
fn old_and_new_production_env_resolve_identically() {
    let (old, new) = (old(), new());
    assert!(old.keys().all(|k| !k.starts_with(PREFIX)), "the fixture is the pre-rename file");
    assert!(new.keys().all(|k| !k.starts_with(LEGACY_PREFIX)), "production.env still has legacy names");
    let full = parse_env_file("benchmarks/harness/production.env");
    for name in ADDED_AFTER_RENAME {
        assert!(full.contains_key(*name) && is_known(name), "{name}: listed as added but not a production.env flag");
    }
    for (name, _, now) in CHANGED_AFTER_RENAME {
        assert_eq!(full.get(*name).and_then(|v| v.to_str()), Some(*now), "{name}: listed as changed");
    }
    // Same settings, key by key, once the old names are mapped.
    let mapped: BTreeMap<String, OsString> = old.iter().map(|(k, v)| (canonical_name(k), v.clone())).collect();
    assert_eq!(&mapped, new);
    // Every setting is a known flag.
    let unknown: Vec<_> = new.keys().filter(|k| k.starts_with(PREFIX) && !is_known(k)).collect();
    assert!(unknown.is_empty(), "production.env names unknown flags: {unknown:?}");
    // Every registered flag resolves to the same value from either file, through the alias.
    for name in FLAGS.iter().chain(UNREAD) {
        let a = resolve(name, |n| old.get(n).cloned());
        let b = resolve(name, |n| new.get(n).cloned());
        assert_eq!(a.value, b.value, "{name}");
        assert!(matches!(a.source, Source::Legacy | Source::Unset), "{name}: {:?}", a.source);
        assert!(matches!(b.source, Source::Canonical | Source::Unset), "{name}: {:?}", b.source);
        assert_eq!(a.source == Source::Unset, b.source == Source::Unset, "{name}");
        if a.source == Source::Legacy {
            assert!(old.contains_key(&legacy_name(name).unwrap()));
        }
    }
    // Non-prefixed settings (CUDA_*) are untouched.
    for (k, v) in new.iter().filter(|(k, _)| !k.starts_with(PREFIX)) {
        assert_eq!(old.get(k), Some(v), "{k}");
    }
}

/// The runtime-flag store (`/admin/flags`) and the decode arena v2 allow-list see the same boot
/// values from either file.
#[test]
fn runtime_flags_and_arena_audit_agree_on_both_files() {
    use crate::runtime_flags::{Store, FLAGS as SWITCHABLE};
    fn none() -> Option<String> {
        None
    }
    fn no_audit(_: &dyn Fn(&str) -> Option<String>) -> Option<String> {
        None
    }
    let a = Store::new(&SWITCHABLE, old_env, none, no_audit);
    let b = Store::new(&SWITCHABLE, new_env, none, no_audit);
    assert_eq!(a.boot(), b.boot());
    assert_eq!(a.snapshot(), b.snapshot());
    assert!(b.snapshot()["flags"].as_object().unwrap().keys().all(|k| k.starts_with(PREFIX)));
    assert_eq!(
        crate::runtime::decode_arena_v2::refusal(old_env),
        crate::runtime::decode_arena_v2::refusal(new_env)
    );
}

// ---- CONFIGURATION.md metadata (tools/configuration.toml, rendered by tools/gen_configuration.py) ----

fn configuration_toml() -> String {
    std::fs::read_to_string(root().join("tools/configuration.toml")).unwrap()
}

/// Table keys `[<section>.<key>]` (bare or quoted keys), in file order.
fn table_keys(text: &str, section: &str) -> Vec<String> {
    let open = format!("[{section}.");
    text.lines()
        .filter_map(|l| l.trim().strip_prefix(open.as_str())?.strip_suffix(']').map(|k| k.trim_matches('"').to_string()))
        .collect()
}

/// `field = "value"` of table `[<section>.<key>]` (basic strings, `\"` and `\\` escapes only).
fn table_field(text: &str, section: &str, key: &str, field: &str) -> Option<String> {
    let header = if key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        format!("[{section}.{key}]")
    } else {
        format!("[{section}.\"{key}\"]")
    };
    let mut lines = text.lines().skip_while(|l| l.trim() != header).skip(1);
    lines.by_ref().take_while(|l| !l.starts_with('[')).find_map(|l| {
        let (k, v) = l.split_once(" = ")?;
        (k.trim() == field).then(|| v.trim().trim_matches('"').replace("\\\"", "\"").replace("\\\\", "\\"))
    })
}

/// Every registered flag has CONFIGURATION.md metadata and every metadata entry is a registered flag;
/// every UNREAD name is a documented setup variable or retired name.
#[test]
fn configuration_metadata_covers_every_flag() {
    let text = configuration_toml();
    let documented: BTreeSet<String> = table_keys(&text, "flags").into_iter().collect();
    let registered: BTreeSet<String> = FLAGS.iter().map(|s| s.to_string()).collect();
    let missing: Vec<_> = registered.difference(&documented).collect();
    let stale: Vec<_> = documented.difference(&registered).collect();
    assert!(missing.is_empty(), "flags without [flags.*] metadata in tools/configuration.toml: {missing:?}");
    assert!(stale.is_empty(), "tools/configuration.toml documents unregistered flags: {stale:?}");
    for name in &registered {
        for field in ["group", "kind", "default", "status", "source", "doc"] {
            assert!(table_field(&text, "flags", name, field).is_some(), "{name}: no {field} in tools/configuration.toml");
        }
    }
    let setup: BTreeSet<String> = table_keys(&text, "setup").into_iter().collect();
    let retired: BTreeSet<String> = table_keys(&text, "retired").into_iter().collect();
    for n in UNREAD {
        assert!(setup.contains(*n) || retired.contains(*n), "UNREAD {n}: no [setup] or [retired] entry");
    }
    for n in &retired {
        assert!(UNREAD.contains(&n.as_str()), "[retired.{n}] is not in UNREAD");
    }
}

/// Every CLI argument of the binary (clap) is documented with clap's default.
#[test]
fn configuration_metadata_matches_the_cli() {
    use clap::CommandFactory;
    let text = configuration_toml();
    let cmd = crate::Args::command();
    let mut want = BTreeMap::new();
    let mut add = |scope: &str, c: &clap::Command| {
        for a in c.get_arguments() {
            let id = a.get_id().as_str();
            if matches!(id, "help" | "version") {
                continue;
            }
            let flag = match a.get_long() {
                Some(l) => format!("--{l}"),
                None => format!("<{}>", id.to_uppercase()),
            };
            let default: Vec<_> = a.get_default_values().iter().map(|v| v.to_string_lossy().into_owned()).collect();
            want.insert(format!("{scope} {flag}"), default.join(","));
        }
    };
    add("global", &cmd);
    for sub in cmd.get_subcommands() {
        if sub.get_name() == "top" {
            // `top` hands its arguments verbatim to the ww-top dashboard: document that parser's flags.
            add("top", &ww_top::cli::Args::command());
        } else {
            add(sub.get_name(), sub);
        }
    }
    let have: BTreeSet<String> = table_keys(&text, "cli").into_iter().collect();
    let keys: BTreeSet<String> = want.keys().cloned().collect();
    assert_eq!(have, keys, "tools/configuration.toml [cli.*] differs from the clap arguments of src/main.rs");
    for (key, default) in &want {
        assert_eq!(table_field(&text, "cli", key, "default").as_deref(), Some(default.as_str()), "{key}: clap default");
    }
}

/// Every route path of src/api.rs is in CONFIGURATION.md and, once it exists, in API.md.
#[test]
fn every_route_is_documented() {
    let api = std::fs::read_to_string(root().join("src/api.rs")).unwrap();
    let mut paths = BTreeSet::new();
    for piece in api.split(".route(").skip(1) {
        let piece = piece.trim_start();
        if let Some(rest) = piece.strip_prefix('"') {
            paths.insert(rest[..rest.find('"').unwrap()].to_string());
        }
    }
    assert!(paths.contains("/v1/messages") && paths.contains("/admin/flags"), "route scan broke: {paths:?}");
    let config = std::fs::read_to_string(root().join("CONFIGURATION.md")).unwrap();
    for p in &paths {
        assert!(config.contains(&format!("`{p}`")), "route {p} missing from CONFIGURATION.md (python3 tools/gen_configuration.py)");
    }
    match std::fs::read_to_string(root().join("API.md")) {
        Ok(doc) => {
            for p in &paths {
                assert!(doc.contains(p.as_str()), "route {p} missing from API.md");
            }
        }
        Err(_) => eprintln!("every_route_is_documented: API.md absent, skipping its route check (CONFIGURATION.md checked)"),
    }
}

// ---- Boot validation (docs/notes/code-review-ops-2026-12-13.md, H3, M5, M14) ----

extern "C" {
    fn ds_env_native_check_in(
        names: *const *const std::ffi::c_char,
        values: *const *const std::ffi::c_char,
        n: i32,
        out: *mut std::ffi::c_char,
        cap: i32,
    ) -> i32;
    fn ds_env_native_table(out: *mut std::ffi::c_char, cap: i32) -> i32;
}

/// The native table: (name, kind, lo, hi, choices).
fn native_table() -> Vec<(String, char, u64, u64, String)> {
    let mut buf = vec![0u8; 8192];
    let n = unsafe { ds_env_native_table(buf.as_mut_ptr().cast(), buf.len() as i32) };
    let text = std::ffi::CStr::from_bytes_until_nul(&buf).unwrap().to_str().unwrap().to_string();
    let rows: Vec<_> = text
        .lines()
        .map(|l| {
            let p: Vec<&str> = l.splitn(4, ':').collect();
            let kind = p[1].chars().next().unwrap();
            match kind {
                'i' => (p[0].to_string(), kind, p[2].parse().unwrap(), p[3].parse().unwrap(), String::new()),
                'c' => (p[0].to_string(), kind, 0, 0, p[2].to_string()),
                _ => (p[0].to_string(), kind, 0, 0, String::new()),
            }
        })
        .collect();
    assert_eq!(rows.len(), n as usize, "native table truncated");
    rows
}

/// The native check over given pairs: its refusal lines.
fn native_refusals_in(pairs: &[(&str, &str)]) -> Vec<String> {
    let names: Vec<std::ffi::CString> = pairs.iter().map(|(k, _)| std::ffi::CString::new(*k).unwrap()).collect();
    let values: Vec<std::ffi::CString> = pairs.iter().map(|(_, v)| std::ffi::CString::new(*v).unwrap()).collect();
    let np: Vec<_> = names.iter().map(|c| c.as_ptr()).collect();
    let vp: Vec<_> = values.iter().map(|c| c.as_ptr()).collect();
    let mut buf = vec![0u8; 16 << 10];
    let n = unsafe {
        ds_env_native_check_in(np.as_ptr(), vp.as_ptr(), pairs.len() as i32, buf.as_mut_ptr().cast(), buf.len() as i32)
    };
    let text = std::ffi::CStr::from_bytes_until_nul(&buf).unwrap().to_str().unwrap().to_string();
    let lines: Vec<String> = text.lines().map(str::to_string).collect();
    assert_eq!(lines.len(), n as usize);
    lines
}

fn pairs(v: &[(&str, &str)]) -> Vec<(String, String)> {
    v.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// H3, the review's failing scenarios: none of them boots any more.
#[test]
fn garbage_values_fail_the_boot() {
    for (name, value) in [
        ("WW_MOE_HEADROOM_MIB", "4G"),         // used to boot with 512 MiB
        ("WW_PINNED_H2D", "false"),            // native `v[0] != '0'`: used to read as on
        ("WW_STABLE_DOT_WS", "10"),            // native `v[0] == '1'`: used to read as on
        ("WW_WOB_SLICES", "4x"),               // native atoi: used to read as 4
        ("WW_OWNER_DIV", "32"),                // out of range: used to fall back to 2
        ("WW_DECODE_GRAPH", "true"),           // runtime flag: GET /admin/flags reported "true"
        ("WW_Y_BF16", "yes"),                  // exact-"1" reader: used to read as off
        ("WW_HOP_FUSION_TP_RETURN", "Direct"), // native choice: used to read as push
    ] {
        let err = verdict(&pairs(&[(name, value)]), &native_refusals_in(&[(name, value)]), false).unwrap_err();
        assert!(err.contains(&format!("{name}={value:?} is invalid: accepted ")), "{name}: {err}");
    }
    // Every refusal is reported at once, each name once.
    let env = [("WW_MOE_HEADROOM_MIB", "4G"), ("WW_PINNED_H2D", "false"), ("WW_COLLECT_SLICES", "9")];
    let err = verdict(&pairs(&env), &native_refusals_in(&env), false).unwrap_err();
    assert!(err.starts_with("invalid environment (3 setting(s)):"), "{err}");
    for (name, _) in env {
        assert_eq!(err.matches(&format!("{name}=")).count(), 1, "{err}");
    }
    // Unset and empty mean the default everywhere.
    for name in ["WW_MOE_HEADROOM_MIB", "WW_PINNED_H2D", "WW_DECODE_GRAPH", "WW_HOP_FUSION_TP_RETURN"] {
        assert_eq!(verdict(&pairs(&[(name, "")]), &native_refusals_in(&[(name, "")]), false), Ok(vec![]));
    }
}

/// H3 (b): the boot runs the `/admin/flags` validator of every switchable flag. Each refuses
/// "garbage" with the 400 text, and accepts every listed word and both ends of a listed range.
#[test]
fn switchable_flags_use_their_strict_validator_at_boot() {
    use crate::runtime_flags::FLAGS as SWITCHABLE;
    for f in SWITCHABLE.iter() {
        assert_eq!(
            refusal(f.name, "garbage"),
            Some(format!("{}=\"garbage\" is invalid: accepted {} or \"\" (unset)", f.name, f.accepts)),
            "{}: the boot must refuse what POST /admin/flags refuses",
            f.name
        );
        let accepts = f.accepts.split(" (").next().unwrap().replace(" or ", ", ");
        for token in accepts.split(", ").map(str::trim) {
            if let Some((lo, hi)) = token.split_once("..=") {
                let (Ok(lo), Ok(hi)) = (lo.parse::<i64>(), hi.parse::<i64>()) else { continue };
                for v in [lo, hi] {
                    assert_eq!(refusal(f.name, &v.to_string()), None, "{} = {v} ({})", f.name, f.accepts);
                }
                assert!(refusal(f.name, &(hi + 1).to_string()).is_some(), "{} = {} ({})", f.name, hi + 1, f.accepts);
            } else if !token.is_empty()
                && token != "empty"
                && token.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            {
                assert_eq!(refusal(f.name, token), None, "{} = {token} ({})", f.name, f.accepts);
            }
        }
    }
}

/// The 0/1 switches are exactly the `kind = "bool"` flags of tools/configuration.toml; a switch
/// that is also runtime-switchable has a validator that accepts exactly 0 and 1. Every integer
/// of env::INTS is a registered `kind = "int"` flag.
#[test]
fn bool01_and_ints_match_the_configuration_kinds() {
    assert!(BOOL01.windows(2).all(|w| w[0] < w[1]), "BOOL01 must stay sorted and unique");
    let text = configuration_toml();
    let bools: BTreeSet<String> = table_keys(&text, "flags")
        .into_iter()
        .filter(|n| table_field(&text, "flags", n, "kind").as_deref() == Some("bool"))
        .collect();
    let have: BTreeSet<String> = BOOL01.iter().map(|s| s.to_string()).collect();
    assert_eq!(have, bools, "src/env_registry.rs BOOL01 differs from the kind = \"bool\" flags of tools/configuration.toml");
    for f in crate::runtime_flags::FLAGS.iter().filter(|f| BOOL01.contains(&f.name)) {
        for v in ["0", "1"] {
            assert!((f.valid)(v), "{} refuses {v}", f.name);
        }
        for v in ["2", "true", "false", "on", "10", " 1"] {
            assert!(!(f.valid)(v), "{} accepts {v:?}: not a 0/1 switch", f.name);
        }
    }
    for s in crate::env::INTS {
        assert!(FLAGS.binary_search(&s.name).is_ok(), "env::INTS {} is not a registered flag", s.name);
        assert_eq!(table_field(&text, "flags", s.name, "kind").as_deref(), Some("int"), "{}", s.name);
        assert!(!BOOL01.contains(&s.name), "{} is both an integer and a switch", s.name);
    }
}

/// The review's source lint: every typed-getter call names a registered integer; no Rust reader
/// falls back silently (`.parse().ok()` on a `WW_*` read); no native code reads the environment
/// around the strict readers or with atoi.
#[test]
fn reads_are_strict() {
    let getter = ["crate::env::int_", ""].concat();
    let mut bad = Vec::new();
    let mut named = BTreeSet::new();
    for p in sources() {
        let r = rel(&p);
        if exempt(&r) || r == "native/env_check.cu" {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        if r.ends_with(".rs") {
            // Statements, joined over line breaks.
            let flat: String = text.lines().map(str::trim).collect::<Vec<_>>().join(" ");
            for (i, _) in flat.match_indices(&getter) {
                let rest = &flat[i + getter.len()..];
                let Some(name) = rest.split('"').nth(1).filter(|n| n.starts_with(PREFIX) && rest.find('"') < rest.find(')')) else {
                    continue;
                };
                named.insert(name.to_string());
                if crate::env::int_spec(name).is_none() {
                    bad.push(format!("{r}: {name} read through env::int_* but missing from env::INTS"));
                }
            }
            for stmt in flat.split(';') {
                let compact: String = stmt.split_whitespace().collect();
                let reads_flag = compact.contains("env::var(\"WW_") || compact.contains("env::var_os(\"WW_");
                let parse_ok = compact.contains(".parse().ok()") || (compact.contains(".parse::<") && compact.contains(">().ok()"));
                let defaults = [".unwrap_or(", ".map_or(", ".unwrap_or_default("].iter().any(|d| compact.contains(d));
                let reports = [".context(", ".ok_or", "bail!", ".with_context("].iter().any(|d| compact.contains(d));
                if reads_flag && parse_ok && defaults && !reports {
                    bad.push(format!("{r}: silent fallback on a garbage value: {}", &stmt[..stmt.len().min(160)]));
                }
            }
        } else {
            let raw = ["ds_getenv", "_flag("].concat();
            let shared = ["ds_hc_v2_parse(", "ds4_attn_fast_v2_mode(", "ds4_attn_fast_v3_mode(", "ds4_attn_fast_v3_min_rows_parse("];
            for (i, line) in text.lines().enumerate() {
                let l = line.trim();
                if l.starts_with("//") {
                    continue;
                }
                if l.contains(&raw) && !shared.iter().any(|s| l.contains(s)) {
                    bad.push(format!("{r}:{}: raw native read, use ww_env_bool01 / ww_env_int / ww_env_choice: {l}", i + 1));
                }
                if l.contains("atoi(") {
                    bad.push(format!("{r}:{}: atoi reads `4x` as 4: {l}", i + 1));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
    // Every INTS entry is read: by name through a getter, through a name-taking helper
    // (attention_cp_index env_usize, the lanes test's env_n), by the native table, or by a reader
    // that clamps (attention_prompt_index parse_budget: boot-validated only).
    let native: BTreeSet<String> = native_table().into_iter().map(|t| t.0).collect();
    // src/prefix.rs mib_env reads the two prefix-tier budgets with its own parse (boot-validated here).
    let indirect = ["WW_CP_INDEX_BACKOFF", "WW_CP_INDEX_BLOCK", "WW_CP_INDEX_MIN_ROWS", "WW_LANES_TEST_CHUNK", "WW_LANES_TEST_CHUNKS", "WW_PREFIX_DISK_MIB", "WW_PREFIX_RAM_MIB", "WW_PROMPT_INDEX_V2_MIB"];
    for s in crate::env::INTS {
        let read = named.contains(s.name) || native.contains(s.name) || indirect.contains(&s.name);
        assert!(read, "env::INTS {} is read by no typed getter", s.name);
    }
}

/// The native table mirrors the native read sites and the Rust registry, and its parsers agree
/// with the Rust ones on every probe value.
#[test]
fn native_table_mirrors_the_registry() {
    let table = native_table();
    assert!(table.windows(2).all(|w| w[0].0 < w[1].0), "native/env_check.cu NATIVE_ENV must stay sorted");
    let mut sites = BTreeSet::new();
    for p in sources() {
        let r = rel(&p);
        if !r.starts_with("native/") || r == "native/env_flag.cuh" || r == "native/env_check.cu" {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        for reader in ["ww_env_bool01(\"", "ww_env_int(\"", "ww_env_choice(\""] {
            for (i, _) in text.match_indices(reader) {
                let rest = &text[i + reader.len()..];
                sites.insert(rest[..rest.find('"').unwrap()].to_string());
            }
        }
    }
    let names: BTreeSet<String> = table.iter().map(|t| t.0.clone()).collect();
    assert_eq!(names, sites, "native/env_check.cu NATIVE_ENV differs from the native read sites");
    for (name, kind, lo, hi, choices) in &table {
        match kind {
            'b' => assert!(BOOL01.contains(&name.as_str()), "{name}: native switch missing from BOOL01"),
            'i' => {
                let s = crate::env::int_spec(name).unwrap_or_else(|| panic!("{name}: native integer missing from env::INTS"));
                assert_eq!((s.min, s.max), (*lo, *hi), "{name}: native range differs from env::INTS");
            }
            _ => assert!(!choices.is_empty(), "{name}"),
        }
    }
    // Parser parity: on switches and integers the native check refuses exactly what Rust refuses.
    let probes = ["", "0", "1", "2", "8", "9", "10", "01", "true", "false", "on", " 1", "1 ", "4x", "-1", "99999999999999999999"];
    for (name, kind, ..) in table.iter().filter(|t| t.1 != 'c') {
        for v in probes {
            let native = !native_refusals_in(&[(name.as_str(), v)]).is_empty();
            let rust = refusal(name, v).is_some();
            assert_eq!(native, rust, "{name}={v:?} ({kind}): native refuses {native}, Rust {rust}");
        }
    }
    for (name, v, ok) in [
        ("WW_HOP_FUSION_TP_RETURN", "push", true),
        ("WW_HOP_FUSION_TP_RETURN", "direct", true),
        ("WW_HOP_FUSION_TP_RETURN", "pus", false),
        ("WW_HOP_FUSION_TP_RETURN", "direct,", false),
        ("WW_POOL_SLACK_FREE", "1", true),
        ("WW_POOL_SLACK_FREE", "10", false),
        ("WW_POOL_SLACK_FREE", "00", false),
    ] {
        assert_eq!(native_refusals_in(&[(name, v)]).is_empty(), ok, "{name}={v:?}");
    }
}

/// Every value the deploy files give the engine passes the boot check, with no unknown name:
/// production.env, compose.yml defaults, every deploy profile and the generated harness override.
#[test]
fn deploy_values_pass_the_boot_check() {
    let mut files: Vec<String> = vec!["compose.yml".into(), "benchmarks/harness/override.yml".into()];
    for e in std::fs::read_dir(root().join("deploy/profiles")).unwrap() {
        let p = e.unwrap().path();
        if p.extension().is_some_and(|x| x == "yml") {
            files.push(rel(&p));
        }
    }
    let mut checked = 0;
    for f in &files {
        let text = std::fs::read_to_string(root().join(f)).unwrap();
        let mut vars = Vec::new();
        for line in text.lines() {
            let Some((k, v)) = line.trim().split_once(':') else { continue };
            if !k.starts_with(PREFIX) || !k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_') {
                continue;
            }
            let v = v.split(" #").next().unwrap().trim().trim_matches('"');
            // A bare `WW_X:` passes the caller's value through, or leaves the name unset.
            if v.is_empty() {
                continue;
            }
            // `${WW_X:-default}` / `${WW_X-default}`: the default is what an unset setting gives.
            let v = match v.strip_prefix("${").and_then(|x| x.strip_suffix('}')) {
                Some(inner) => inner.split_once(":-").or_else(|| inner.split_once('-')).map_or("", |(_, d)| d),
                None => v,
            };
            vars.push((k.to_string(), v.to_string()));
        }
        let native: Vec<(&str, &str)> = vars.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(verdict(&vars, &native_refusals_in(&native), false), Ok(vec![]), "{f}");
        checked += vars.len();
    }
    let prod: Vec<(String, String)> = parse_env_file("benchmarks/harness/production.env")
        .into_iter()
        .filter(|(k, _)| k.starts_with(PREFIX))
        .map(|(k, v)| (k, v.into_string().unwrap()))
        .collect();
    let native: Vec<(&str, &str)> = prod.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(verdict(&prod, &native_refusals_in(&native), false), Ok(vec![]), "production.env");
    assert!(checked > 200 && prod.len() > 150, "deploy scan broke: {checked} compose values, {} production", prod.len());
}

/// Review of fix/env-parsing: the word settings whose readers fell back silently (or logged and
/// turned the feature off) fail the boot on an unknown word; every documented value and the
/// readers' "0" pass. `CHOICES` stays sorted, each name an `enum` flag of the configuration.
#[test]
fn silent_word_settings_fail_the_boot() {
    assert!(CHOICES.windows(2).all(|w| w[0].0 < w[1].0), "CHOICES must stay sorted and unique");
    let text = configuration_toml();
    for (name, words) in CHOICES {
        assert!(FLAGS.binary_search(name).is_ok(), "{name} is not a registered flag");
        assert_eq!(table_field(&text, "flags", name, "kind").as_deref(), Some("enum"), "{name}");
        let documented = table_field(&text, "flags", name, "values").unwrap_or_default();
        for w in documented.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            assert!(words.contains(&w), "{name}: documented value {w:?} is refused");
            assert_eq!(refusal(name, w), None, "{name}={w}");
        }
        assert_eq!(refusal(name, ""), None);
        assert!(!BOOL01.contains(name) && crate::env::int_spec(name).is_none());
        assert!(!crate::runtime_flags::FLAGS.iter().any(|f| f.name == *name), "{name}: the runtime validator owns it");
    }
    for (name, value) in [
        ("WW_HOT_PIN", "true"),            // read as no pin
        ("WW_HOST_PAGE_POLICY", "Cold"),   // read as keep
        ("WW_POOL_CLASSES", "on"),         // read as off
        ("WW_MEMINFO_CACHE", "2 "),        // logged, cache off
    ] {
        let err = verdict(&pairs(&[(name, value)]), &[], false).unwrap_err();
        assert!(err.contains(&format!("{name}={value:?} is invalid: accepted ")), "{err}");
    }
}

/// `NAME=value` assignments in shell or env-file text: `WW_*` names whose value is literal (no `$`
/// expansion, no quotes), the value ending at whitespace, `)` or a line continuation.
fn literal_assignments(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for word in text.split(|c: char| c.is_whitespace() || c == '(' || c == ')') {
        let word = word.trim_start_matches('#');
        let Some((k, v)) = word.split_once('=') else { continue };
        let name_like = k.starts_with(PREFIX) && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        if name_like && !v.contains(['$', '"', '\'', '\\']) {
            out.push((k.to_string(), v.to_string()));
        }
    }
    out
}

/// Review of fix/env-parsing (docs/notes/env-parsing-2026-12-13-review.md): the remaining places
/// that hand the engine literal values pass the boot check too: the documented example values of
/// deploy/.env.example (as if uncommented), deploy/bundled-cuda.env, the harness identity pins
/// (lib.sh HARNESS_PINS, including the empty WW_DEFAULT_MAX_TOKENS=) and the production flags the
/// GPU tests export (tools/test_gpu.sh).
#[test]
fn documented_and_harness_values_pass_the_boot_check() {
    let mut sources: Vec<(&str, Vec<(String, String)>)> = Vec::new();
    // `#WW_X=value` lines; values with spaces (WW_MODEL_ID, prose defaults) are not engine-checked kinds.
    let example = std::fs::read_to_string(root().join("deploy/.env.example")).unwrap();
    let lines: Vec<&str> = example.lines().filter(|l| l.trim_start_matches('#').starts_with(PREFIX)).collect();
    sources.push(("deploy/.env.example", literal_assignments(&lines.join("\n"))));
    let bundled = parse_env_file("deploy/bundled-cuda.env");
    sources.push(("deploy/bundled-cuda.env", bundled.into_iter().map(|(k, v)| (k, v.into_string().unwrap())).collect()));
    let lib = std::fs::read_to_string(root().join("benchmarks/harness/lib.sh")).unwrap();
    let pins = lib.lines().find(|l| l.starts_with("HARNESS_PINS=(")).expect("lib.sh HARNESS_PINS");
    sources.push(("lib.sh HARNESS_PINS", literal_assignments(pins)));
    let gpu = std::fs::read_to_string(root().join("tools/test_gpu.sh")).unwrap();
    let exports: String = gpu
        .lines()
        .skip_while(|l| !l.starts_with("export WW_DRAFTER="))
        .take_while(|l| l.starts_with("export WW_DRAFTER=") || l.starts_with("    WW_"))
        .collect::<Vec<_>>()
        .join("\n");
    sources.push(("tools/test_gpu.sh exports", literal_assignments(&exports)));
    for (name, vars) in &sources {
        assert!(!vars.is_empty(), "{name}: no WW_* assignments found (scan broke)");
        let native: Vec<(&str, &str)> = vars.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(verdict(vars, &native_refusals_in(&native), false), Ok(vec![]), "{name}: {vars:?}");
    }
    let pin_names: Vec<&str> = sources[2].1.iter().map(|(k, _)| k.as_str()).collect();
    assert!(pin_names.contains(&"WW_DEFAULT_MAX_TOKENS"), "the empty pin is scanned: {pin_names:?}");
    // Empty means unset for every kind, so an empty harness pin can never fail the boot.
    for name in crate::runtime_flags::FLAGS.iter().map(|f| f.name).chain(BOOL01.iter().copied()).chain(crate::env::INTS.iter().map(|s| s.name)) {
        assert_eq!(refusal(name, ""), None, "{name}");
    }
}

/// M5: a typo is reported; registered, unread, setup, retired and harness names are not.
#[test]
fn unknown_names_are_reported() {
    let text = configuration_toml();
    let setup = table_keys(&text, "setup");
    let names: Vec<&str> = FLAGS
        .iter()
        .chain(UNREAD)
        .copied()
        .chain(setup.iter().map(String::as_str))
        .chain(["WW_BENCH_OUT", "WW_MOCK_SPEED", "WW_IMAGE", "WW_GPU_LOCK", "CUDA_VISIBLE_DEVICES", "HOME"])
        .collect();
    assert_eq!(unknown_names(names.iter().copied()), Vec::<String>::new());
    assert_eq!(unknown_names(["WW_DECODE_FUZE", "WW_DECODE_FUSE", "WW_DECODE_FUZE"]), vec!["WW_DECODE_FUZE"]);
    // A warning by default, fatal with WW_STRICT_ENV=1. Legacy names are mapped before
    // (env::normalize_process_env), so a legacy-prefix typo shows under its WW_ name.
    let env = pairs(&[("WW_DECODE_FUZE", "hop"), ("WW_DECODE_FUSE", "hop")]);
    let warn = verdict(&env, &[], false).unwrap();
    assert_eq!(warn.len(), 1);
    assert!(warn[0].contains("WW_DECODE_FUZE") && warn[0].contains("WW_STRICT_ENV=1"), "{warn:?}");
    assert!(verdict(&env, &[], true).unwrap_err().contains("unknown WW_* names (WW_STRICT_ENV=1): WW_DECODE_FUZE"));
    assert!(verdict(&pairs(&[("WW_STRICT_ENV", "yes")]), &[], false).is_err(), "WW_STRICT_ENV is a 0/1 switch");
    // Every name the harness and the tools use is known or external.
    let mut unknown = BTreeSet::new();
    for dir in ["benchmarks/harness", "tools"] {
        for e in std::fs::read_dir(root().join(dir)).unwrap() {
            let p = e.unwrap().path();
            let ext = p.extension().and_then(|x| x.to_str()).unwrap_or("");
            if !matches!(ext, "sh" | "py" | "md") && p.file_name().unwrap() != "ww" {
                continue;
            }
            let text = std::fs::read_to_string(&p).unwrap_or_default();
            for w in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                let name_like = w.len() > PREFIX.len()
                    && w.starts_with(PREFIX)
                    && !w.ends_with('_')
                    && w.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
                if name_like {
                    for u in unknown_names([w]) {
                        unknown.insert(format!("{}: {u}", rel(&p)));
                    }
                }
            }
        }
    }
    // Placeholders of the env tools' docs and tests, and a rejected design (never built).
    unknown.retain(|u| !["WW_FOO", "WW_X", "WW_Y", "WW_DRAFT_BLEND"].iter().any(|f| u.ends_with(&format!(": {f}"))));
    assert!(unknown.is_empty(), "harness/tool names missing from env_registry EXTERNAL: {unknown:?}");
}

/// M14: the per-layer and per-draft-step code of batch.rs, prompt_lanes_forward.rs and draft.rs
/// reads no environment variable outside a OnceLock initialiser and builds no stage text eagerly.
#[test]
fn hot_paths_read_no_environment() {
    for f in ["src/batch.rs", "src/prompt_lanes_forward.rs", "src/draft.rs"] {
        let text = std::fs::read_to_string(root().join(f)).unwrap();
        let body = text.split("#[cfg(test)]\nmod tests").next().unwrap();
        let lines: Vec<&str> = body.lines().collect();
        let mut bad = Vec::new();
        for (i, l) in lines.iter().enumerate() {
            if l.contains("crate::env::") && !lines[i.saturating_sub(1)..=i].join(" ").contains("get_or_init") {
                bad.push(format!("{f}:{}: {}", i + 1, l.trim()));
            }
        }
        for eager in [".debug_sync(&format!", ".trace_act(&format!"] {
            if body.contains(eager) {
                bad.push(format!("{f}: eager stage text {eager}: use debug_sync_with / trace_act_with"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}

/// Integer settings with no boot-time parse of their own, and why none is needed. Every other
/// `kind = "int"` setting is in env::INTS, a runtime flag's validator, the native table or
/// [`PARSED`] (`every_integer_setting_is_checked_before_the_load`).
const INT_NO_BOOT_CHECK: &[(&str, &str)] = &[
    ("WW_DEFAULT_MAX_TOKENS", "parsed by ApiConfig::from_env in src/main.rs, before the bind and the load"),
    ("WW_HOP_STAGE0_BATCHES", "tests/hop_fusion_stage0.rs only"),
    ("WW_HOP_STAGE0_CHECK_STRIDE", "tests/hop_fusion_stage0.rs only"),
    ("WW_HOP_STAGE0_ROUNDS", "tests/hop_fusion_stage0.rs only"),
    ("WW_HOP_STAGE0_STRESS_HOPS", "tests/hop_fusion_stage0.rs only"),
    ("WW_HOP_STAGE0_TIMEOUT_MS", "tests/hop_fusion_stage0.rs only"),
    ("WW_NVCC_CACHE_MIB", "build.rs only (the native build, not the engine)"),
    ("WW_NVCC_JOBS", "build.rs only (the native build, not the engine)"),
    ("WW_TEST_CUDA_DEVICE", "a GPU unit test in src/moe.rs only"),
];

/// Code review API pass 2, N2: every integer setting is validated by the boot check, before the
/// model loads; a new one fails this test until it is (or is listed above with its reason). No
/// listed name may be read by `serve` or the scheduler, the code that runs after the load. The
/// other direction (every typed-getter call names an env::INTS entry) is `reads_are_strict`.
#[test]
fn every_integer_setting_is_checked_before_the_load() {
    let text = configuration_toml();
    let native: BTreeSet<String> = native_table().into_iter().map(|t| t.0).collect();
    let parsed: BTreeSet<&str> = PARSED.iter().flat_map(|p| p.names.iter().copied()).collect();
    let exempt: BTreeSet<&str> = INT_NO_BOOT_CHECK.iter().map(|e| e.0).collect();
    let mut missing = Vec::new();
    for name in table_keys(&text, "flags") {
        if table_field(&text, "flags", &name, "kind").as_deref() != Some("int") {
            continue;
        }
        let checked = crate::env::int_spec(&name).is_some()
            || crate::runtime_flags::FLAGS.iter().any(|f| f.name == name)
            || native.contains(&name)
            || parsed.contains(name.as_str());
        if checked {
            assert!(!exempt.contains(name.as_str()), "{name} is checked at boot: drop it from INT_NO_BOOT_CHECK");
        } else if !exempt.contains(name.as_str()) {
            missing.push(name);
        }
    }
    assert!(missing.is_empty(), "integer settings without a boot-time check (add them to env::INTS or env_registry::PARSED): {missing:?}");
    for (name, _) in INT_NO_BOOT_CHECK {
        assert_eq!(table_field(&text, "flags", name, "kind").as_deref(), Some("int"), "{name}");
    }
    // Every PARSED name is a registered integer flag, listed once.
    let all: Vec<&str> = PARSED.iter().flat_map(|p| p.names.iter().copied()).collect();
    assert_eq!(all.len(), parsed.len(), "a name is in two PARSED checks");
    for name in &all {
        assert!(FLAGS.binary_search(name).is_ok(), "PARSED {name} is not a registered flag");
        assert_eq!(table_field(&text, "flags", name, "kind").as_deref(), Some("int"), "PARSED {name}");
        assert!(crate::env::int_spec(name).is_none(), "{name} is in env::INTS and PARSED");
    }
    // The code that runs after the load reads none of the unchecked names.
    let api = std::fs::read_to_string(root().join("src/api.rs")).unwrap();
    let start = api.find("pub fn serve(").expect("api::serve");
    let serve = &api[start..start + api[start..].find("\n}\n").unwrap()];
    let mut late = vec![("src/api.rs fn serve".to_string(), serve.to_string())];
    for f in ["src/api/scheduler.rs", "src/api/live.rs", "src/api/liveness.rs", "src/api/shutdown.rs", "src/swap.rs"] {
        let body = std::fs::read_to_string(root().join(f)).unwrap();
        late.push((f.to_string(), body.split("#[cfg(test)]").next().unwrap().to_string()));
    }
    for (file, body) in &late {
        for name in literals(body, PREFIX) {
            assert!(!exempt.contains(name), "{file} reads {name}, which has no boot-time check");
        }
    }
}

/// Review pass 2, N2, the failing scenarios: each serving setting read after the load is refused
/// by the boot check, with the reader's own message; the deploy defaults pass.
#[test]
fn serve_settings_fail_before_the_load() {
    for (env, needle) in [
        (&[("WW_FAULT_EXIT_SECONDS", "30s")][..], "WW_FAULT_EXIT_SECONDS must be a whole number"),
        (&[("WW_FAULT_EXIT_SECONDS", "-1")][..], "WW_FAULT_EXIT_SECONDS must be a whole number"),
        (&[("WW_SHUTDOWN_DRAIN_S", "2m")][..], "WW_SHUTDOWN_DRAIN_S must be a whole number"),
        (&[("WW_STEP_HANG_S", "10m")][..], "WW_STEP_HANG_S must be a whole number"),
        (&[("WW_MAX_LIVE_SEQS", "32x")][..], "WW_MAX_LIVE_SEQS must be an integer"),
        (&[("WW_MAX_LIVE_SEQS", "0")][..], "WW_MAX_LIVE_SEQS must be between WW_MAX_SEQS and 64"),
        (&[("WW_MAX_SEQS", "6"), ("WW_MAX_LIVE_SEQS", "4")][..], "WW_MAX_LIVE_SEQS must be between WW_MAX_SEQS and 64"),
        (&[("WW_MAX_SEQS", "7")][..], "WW_MAX_SEQS must be between 1 and 6"),
        (&[("WW_SWAP_QUANTUM_STEPS", "0")][..], "WW_SWAP_QUANTUM_STEPS must be positive"),
        (&[("WW_PREFIX_WAIT_MS", "10001")][..], "WW_PREFIX_WAIT_MS must be between 0 and 10000"),
        (&[("WW_SWAP_RAM_MIB", "48G")][..], "invalid WW_SWAP_RAM_MIB"),
        (&[("WW_HTTP_WRITE_TIMEOUT_S", "x")][..], "WW_HTTP_WRITE_TIMEOUT_S must be an integer"),
        (&[("WW_PREFIX_RAM_MIB", "2G")][..], "WW_PREFIX_RAM_MIB=\"2G\" is invalid"),
        (&[("WW_HOP_FUSION_TIMEOUT_MS", "0")][..], "WW_HOP_FUSION_TIMEOUT_MS must be in 1..=3600000"),
        (&[("WW_DRAFTER", "code"), ("WW_SPEC_K", "99")][..], "WW_SPEC_K must be in 1..="),
    ] {
        let err = verdict(&pairs(env), &[], false).unwrap_err();
        assert!(err.contains(needle), "{env:?}: {err}");
        assert!(err.starts_with("invalid environment (1 setting(s)):"), "{env:?}: {err}");
    }
    for env in [
        &[("WW_FAULT_EXIT_SECONDS", "0"), ("WW_SHUTDOWN_DRAIN_S", "0"), ("WW_STEP_HANG_S", "0")][..],
        &[("WW_FAULT_EXIT_SECONDS", ""), ("WW_SHUTDOWN_DRAIN_S", "")][..],
        &[("WW_MAX_SEQS", "6"), ("WW_MAX_LIVE_SEQS", "32"), ("WW_SWAP_QUANTUM_STEPS", "32")][..],
        &[("WW_MAX_SEQS", ""), ("WW_MAX_LIVE_SEQS", ""), ("WW_PREFIX_WAIT_MS", ""), ("WW_SWAP_RAM_MIB", "")][..],
        &[("WW_HTTP_WRITE_TIMEOUT_S", "0"), ("WW_SWAP_DISK_MIB", "0")][..],
    ] {
        assert_eq!(verdict(&pairs(env), &[], false), Ok(vec![]), "{env:?}");
    }
}
