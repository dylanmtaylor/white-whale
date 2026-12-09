//! Engine environment flags: `WW_*` names, legacy `DS4_*` spelling as a deprecated alias.
//!
//! The one place in the Rust code that knows about the alias (docs/notes/rename-white-whale-2026-12-09.md,
//! "Stage 1b"). Every flag read goes through [`var`] / [`var_os`] / [`flag`]: `WW_X` is read first;
//! when it is unset, `DS4_X` is used and `env: DS4_X is deprecated, use WW_X` is logged once per
//! variable. When both are set and differ, the `WW_X` value wins and a warning is logged once.
//! Names without the `WW_` prefix (`CUDA_VISIBLE_DEVICES`, `HOME`, ...) pass straight through.
//!
//! [`normalize_process_env`] runs first in `main`, while the process is single-threaded: it logs
//! every legacy variable once, exports its value under the `WW_` name (unless `WW_X` is set) and
//! removes `DS4_X`, so the native readers (`ds_getenv_flag`, native/env_flag.cuh) and the Rust
//! readers all see only `WW_X` and the boot log carries exactly one line per legacy variable.
//!
//! Std-only on purpose: `build.rs` and `tests/hop_fusion_stage0.rs` include this file by path.
#![allow(dead_code)]

use std::{
    collections::HashSet,
    env::VarError,
    ffi::{OsStr, OsString},
    sync::Mutex,
};

pub const PREFIX: &str = "WW_";
pub const LEGACY_PREFIX: &str = "DS4_";

/// `WW_X` -> `DS4_X`; `None` for names outside the engine's prefix.
pub fn legacy_name(name: &str) -> Option<String> {
    name.strip_prefix(PREFIX).filter(|s| !s.is_empty()).map(|s| format!("{LEGACY_PREFIX}{s}"))
}

/// `DS4_X` -> `WW_X`; every other name unchanged.
pub fn canonical_name(name: &str) -> String {
    match name.strip_prefix(LEGACY_PREFIX) {
        Some(s) if !s.is_empty() => format!("{PREFIX}{s}"),
        _ => name.to_string(),
    }
}

/// Where a value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Unset,
    /// `WW_X` only.
    Canonical,
    /// `DS4_X` only (deprecated).
    Legacy,
    /// Both set to the same value (deprecated spelling present).
    BothSame,
    /// Both set, values differ: `WW_X` wins.
    BothDiffer,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub value: Option<OsString>,
    pub source: Source,
}

/// Pure resolution over any lookup (the process environment, a parsed env file, a test map).
pub fn resolve(name: &str, lookup: impl Fn(&str) -> Option<OsString>) -> Resolved {
    let ww = lookup(name);
    let Some(legacy) = legacy_name(name) else {
        let source = if ww.is_some() { Source::Canonical } else { Source::Unset };
        return Resolved { value: ww, source };
    };
    match (ww, lookup(&legacy)) {
        (None, None) => Resolved { value: None, source: Source::Unset },
        (Some(v), None) => Resolved { value: Some(v), source: Source::Canonical },
        (None, Some(v)) => Resolved { value: Some(v), source: Source::Legacy },
        (Some(v), Some(l)) => {
            let source = if v == l { Source::BothSame } else { Source::BothDiffer };
            Resolved { value: Some(v), source }
        }
    }
}

/// The deprecation / conflict line for a resolution (`None` = nothing to report).
pub fn message(name: &str, source: Source) -> Option<String> {
    let legacy = legacy_name(name)?;
    match source {
        Source::Legacy | Source::BothSame => Some(format!("env: {legacy} is deprecated, use {name}")),
        Source::BothDiffer => Some(format!(
            "env: warning: {name} and {legacy} are both set and differ; using {name} ({legacy} is deprecated)"
        )),
        Source::Unset | Source::Canonical => None,
    }
}

static REPORTED: Mutex<Option<HashSet<String>>> = Mutex::new(None);

/// Log `message` once per variable for the process.
fn report(name: &str, source: Source) {
    let Some(line) = message(name, source) else { return };
    let mut seen = REPORTED.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(HashSet::new).insert(name.to_string()) {
        eprintln!("{line}");
    }
}

/// The value of `name` (a `WW_*` name) from the process environment, with the legacy fallback.
pub fn var_os(name: impl AsRef<OsStr>) -> Option<OsString> {
    let name = name.as_ref();
    let Some(text) = name.to_str() else { return std::env::var_os(name) };
    let r = resolve(text, |n| std::env::var_os(n));
    report(text, r.source);
    r.value
}

/// Drop-in for `std::env::var` with the legacy fallback.
pub fn var(name: impl AsRef<OsStr>) -> Result<String, VarError> {
    match var_os(name) {
        Some(v) => v.into_string().map_err(VarError::NotUnicode),
        None => Err(VarError::NotPresent),
    }
}

/// The flag's value as a string (`None` = unset or not unicode).
pub fn flag(name: &str) -> Option<String> {
    var(name).ok()
}

/// Boot: report every legacy `DS4_*` variable once, export its value as `WW_*` when that is unset,
/// then remove the legacy variable, so the native readers (which log on their own) only ever see
/// `WW_*` and the boot log has exactly one line per legacy variable. Must run before any thread is
/// spawned (it calls `set_var` / `remove_var`). Returns the number of legacy variables found.
pub fn normalize_process_env() -> usize {
    let mut legacy: Vec<(String, OsString)> = std::env::vars_os()
        .filter_map(|(k, v)| {
            let k = k.into_string().ok()?;
            (k.starts_with(LEGACY_PREFIX) && k.len() > LEGACY_PREFIX.len()).then_some((k, v))
        })
        .collect();
    legacy.sort();
    for (k, v) in &legacy {
        let name = canonical_name(k);
        let r = resolve(&name, |n| std::env::var_os(n));
        report(&name, r.source);
        if r.source == Source::Legacy {
            std::env::set_var(&name, v);
        }
        std::env::remove_var(k);
    }
    legacy.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn map(pairs: &[(&str, &str)]) -> HashMap<String, OsString> {
        pairs.iter().map(|(k, v)| (k.to_string(), OsString::from(v))).collect()
    }

    #[test]
    fn names_map_both_ways() {
        assert_eq!(legacy_name("WW_SPEC_K").as_deref(), Some(&*format!("{LEGACY_PREFIX}SPEC_K")));
        assert_eq!(legacy_name("CUDA_VISIBLE_DEVICES"), None);
        assert_eq!(legacy_name("WW_"), None);
        assert_eq!(canonical_name(&format!("{LEGACY_PREFIX}SPEC_K")), "WW_SPEC_K");
        assert_eq!(canonical_name("WW_SPEC_K"), "WW_SPEC_K");
        assert_eq!(canonical_name("HOME"), "HOME");
    }

    #[test]
    fn resolution_prefers_the_canonical_name() {
        let l = legacy_name("WW_A").unwrap();
        let cases = [
            (map(&[]), None, Source::Unset),
            (map(&[("WW_A", "1")]), Some("1"), Source::Canonical),
            (map(&[(&l, "2")]), Some("2"), Source::Legacy),
            (map(&[("WW_A", "3"), (&l, "3")]), Some("3"), Source::BothSame),
            (map(&[("WW_A", "4"), (&l, "5")]), Some("4"), Source::BothDiffer),
            (map(&[("WW_A", ""), (&l, "6")]), Some(""), Source::BothDiffer),
        ];
        for (env, want, source) in cases {
            let r = resolve("WW_A", |n| env.get(n).cloned());
            assert_eq!(r.value.as_deref(), want.map(OsStr::new), "{env:?}");
            assert_eq!(r.source, source, "{env:?}");
        }
        // Names outside the prefix have no alias.
        let env = map(&[("HOME", "/h")]);
        assert_eq!(resolve("HOME", |n| env.get(n).cloned()).source, Source::Canonical);
    }

    #[test]
    fn messages_name_both_spellings() {
        let l = legacy_name("WW_A").unwrap();
        assert_eq!(message("WW_A", Source::Legacy).unwrap(), format!("env: {l} is deprecated, use WW_A"));
        assert_eq!(message("WW_A", Source::BothSame).unwrap(), format!("env: {l} is deprecated, use WW_A"));
        assert!(message("WW_A", Source::BothDiffer).unwrap().contains("using WW_A"));
        assert_eq!(message("WW_A", Source::Canonical), None);
        assert_eq!(message("WW_A", Source::Unset), None);
        assert_eq!(message("HOME", Source::Legacy), None);
    }

    /// The process environment path. Unique names: tests run on threads of one process.
    #[test]
    fn process_reads_fall_back_and_normalize() {
        let (a, b, c) = ("WW_ENV_SELFTEST_A", "WW_ENV_SELFTEST_B", "WW_ENV_SELFTEST_C");
        let (la, lb, lc) = (legacy_name(a).unwrap(), legacy_name(b).unwrap(), legacy_name(c).unwrap());
        std::env::set_var(&la, "legacy");
        std::env::set_var(b, "new");
        std::env::set_var(&lb, "old");
        std::env::set_var(&lc, "x");
        assert_eq!(var(a).unwrap(), "legacy");
        assert_eq!(flag(b).as_deref(), Some("new"));
        assert!(var("WW_ENV_SELFTEST_UNSET").is_err());
        assert!(normalize_process_env() >= 3);
        assert_eq!(std::env::var(c).unwrap(), "x");
        assert_eq!(std::env::var(b).unwrap(), "new", "WW_ wins: normalisation never overwrites it");
        for l in [&la, &lb, &lc] {
            assert!(std::env::var_os(l).is_none(), "{l} removed: native readers must not see it");
        }
        let seen = REPORTED.lock().unwrap();
        let seen = seen.as_ref().unwrap();
        assert!(seen.contains(a) && seen.contains(b) && seen.contains(c));
    }
}
