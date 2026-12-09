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

/// Source files that read flags: Rust, native, the build script, the test programs.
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
    for d in ["src", "native", "tests"] {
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
    matches!(rel, "src/env.rs" | "src/env_registry.rs" | "native/env_flag.cuh") || rel.starts_with("src/env_registry/")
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
fn new() -> &'static BTreeMap<String, OsString> {
    NEW.get_or_init(|| parse_env_file("benchmarks/harness/production.env"))
}
fn old_env(name: &str) -> Option<String> {
    resolve(name, |n| old().get(n).cloned()).value.map(|v| v.into_string().unwrap())
}
fn new_env(name: &str) -> Option<String> {
    resolve(name, |n| new().get(n).cloned()).value.map(|v| v.into_string().unwrap())
}

/// The rewritten production env boots with the identical effective configuration.
#[test]
fn old_and_new_production_env_resolve_identically() {
    let (old, new) = (old(), new());
    assert!(old.keys().all(|k| !k.starts_with(PREFIX)), "the fixture is the pre-rename file");
    assert!(new.keys().all(|k| !k.starts_with(LEGACY_PREFIX)), "production.env still has legacy names");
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
