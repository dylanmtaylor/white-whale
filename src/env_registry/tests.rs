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
const CHANGED_AFTER_RENAME: &[(&str, &str, &str)] =
    &[("WW_COLD_PLAN", "/plans/cold-local.json", "/plans/cold-planning.json")];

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
