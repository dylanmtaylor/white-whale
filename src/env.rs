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
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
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

/// Set by [`normalize_process_env`]: no legacy variable is left, so a read is one `getenv`.
static NORMALIZED: AtomicBool = AtomicBool::new(false);

/// The value of `name` (a `WW_*` name) from the process environment, with the legacy fallback.
pub fn var_os(name: impl AsRef<OsStr>) -> Option<OsString> {
    let name = name.as_ref();
    // After normalisation every `DS4_X` is gone (exported as `WW_X`): skip the second lookup and
    // its `format!` (code-review-ops-2026-12-13 M14).
    if NORMALIZED.load(Ordering::Relaxed) {
        return std::env::var_os(name);
    }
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
    NORMALIZED.store(true, Ordering::Relaxed);
    legacy.len()
}

// ---- Typed values (docs/notes/code-review-ops-2026-12-13.md, H3) ----
//
// Every integer or 0/1 setting is parsed strictly. A value outside the accepted form fails the boot
// (`env_registry::check_boot`) with a message that names the variable and the form. Unset and empty
// both mean "the default" (compose passes `WW_X: ${WW_X:-}` for unset settings). There are no unit
// suffixes: a size in MiB is a plain integer (`4096`, not `4G`).

/// The refusal text, the same shape as the `/admin/flags` 400 message (src/runtime_flags.rs).
pub fn invalid(name: &str, value: &str, accepts: &str) -> String {
    format!("{name}={value:?} is invalid: accepted {accepts} or \"\" (unset)")
}

/// A strict 0/1 switch: `Ok(None)` = unset or empty, `Err(())` = anything but `0` or `1`.
pub fn parse_bool01(value: Option<&str>) -> Result<Option<bool>, ()> {
    match value {
        None | Some("") => Ok(None),
        Some("0") => Ok(Some(false)),
        Some("1") => Ok(Some(true)),
        Some(_) => Err(()),
    }
}

/// An unsigned integer setting: its accepted range and the unit named in the refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int {
    pub name: &'static str,
    pub min: u64,
    pub max: u64,
    /// "MiB", "rows", ... ("" = a plain number).
    pub unit: &'static str,
}

impl Int {
    /// The accepted form, for messages and docs.
    pub fn accepts(&self) -> String {
        let unit = if self.unit.is_empty() { String::new() } else { format!(" ({}; no unit suffix)", self.unit) };
        format!("an integer {}..={}{unit}", self.min, self.max)
    }
    /// Strict parse of a non-empty value: ASCII digits only, inside `min..=max`.
    pub fn parse(&self, value: &str) -> Result<u64, String> {
        Some(value)
            .filter(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|n| (self.min..=self.max).contains(n))
            .ok_or_else(|| invalid(self.name, value, &self.accepts()))
    }
}

/// A MiB count stays below 16 TiB, so `<< 20` can not overflow.
const MIB_MAX: u64 = 1 << 24;
const I32: u64 = i32::MAX as u64;
const U32: u64 = u32::MAX as u64;

const fn int(name: &'static str, min: u64, max: u64, unit: &'static str) -> Int {
    Int { name, min, max, unit }
}

/// Every integer setting read through [`int_or`] / [`int_opt`] (Rust) or `ww_env_int`
/// (native/env_flag.cuh), sorted by name. `env_registry::check_boot` validates every one that is set
/// before the model opens; `env_registry` tests keep this list, the call sites and
/// tools/configuration.toml (`kind = "int"`) in step.
pub static INTS: &[Int] = &[
    int("WW_BATCH_DRAFT_BUDGET_PER_REQUEST", 1, U32, "draft tokens per request"),
    int("WW_COLD_CTAS", 0, I32, "CTAs, 0 = no cap"),
    int("WW_COLD_RING", 1, I32, "slots"),
    int("WW_COLLECT_SLICES", 1, 8, "slices"),
    int("WW_CPU_EXPERTS_MAX_T", 1, 128, "tokens"),
    int("WW_CPU_EXPERTS_PREC", 0, I32, ""),
    int("WW_CPU_PROMOTE", 0, U32, "copies, 0 = never"),
    int("WW_CP_INDEX_BACKOFF", 0, U32, "selections"),
    int("WW_CP_INDEX_BLOCK", 1024, 1 << 20, "tokens"),
    int("WW_CP_INDEX_MIN_ROWS", 0, U32, "rows"),
    int("WW_DECODE_GRAPH_MAX", 0, U32, "graphs"),
    int("WW_DECODE_PHASE_WINDOW", 0, U32, "steps, 0 = off"),
    int("WW_ENGRAM_RETURN_SLICES", 1, 8, "slices"),
    int("WW_FREE_BATCH_SPIN_US", 0, I32, "microseconds"),
    int("WW_FULL_TAIL_ROWS", 0, U32, "rows, 0 = off"),
    int("WW_HOT_VERIFY", 0, U32, "stride, 0 = off"),
    int("WW_LANES_TEST_CHUNK", 1, U32, "tokens"),
    int("WW_LANES_TEST_CHUNKS", 1, U32, "chunks"),
    int("WW_LANES_TEST_DECODE", 0, U32, "steps"),
    int("WW_MOE_HEADROOM_MIB", 0, MIB_MAX, "MiB"),
    int("WW_OWNER_DIV", 2, 16, ""),
    int("WW_PEER_PAGES_MIB", 0, MIB_MAX, "MiB"),
    int("WW_PREFETCH_MAX", 0, U32, "layers"),
    int("WW_PREFILL_COPY_HIDE_SLICES", 1, 16, "slices"),
    int("WW_PREFILL_SHARD_MIN_REMAINING", 0, U32, "prompt tokens"),
    int("WW_PREFIX_DISK_MIB", 0, MIB_MAX, "MiB"),
    int("WW_PREFIX_RAM_MIB", 0, MIB_MAX, "MiB"),
    int("WW_PROMPT_GROUPS", 1, 64, "groups"),
    int("WW_PROMPT_INDEX_V2_MIB", 0, MIB_MAX, "MiB, clamped to the tile bounds"),
    int("WW_RECLAIM_MIN_MIB", 0, MIB_MAX, "MiB"),
    int("WW_SHARD_VERIFY", 0, U32, "experts, 0 = off"),
    int("WW_TEST_DEVICE", 0, I32, "CUDA device"),
    int("WW_TEST_PDL_TOKENS", 1, U32, "tokens"),
    int("WW_TEST_PEER", 0, I32, "CUDA device"),
    int("WW_TP2_GROUP_ROWS", 128, 65535, "rows"),
    int("WW_TP2_MIN_ROWS", 1, 65536, "rows"),
    int("WW_WOB_SLICES", 1, 8, "slices"),
];

/// The registered integer setting `name`.
pub fn int_spec(name: &str) -> Option<&'static Int> {
    INTS.iter().find(|s| s.name == name)
}

/// A value read through a typed getter is invalid. The boot check refuses every registered name
/// with an invalid value before the engine reads it, so only a process that skipped it (a unit or
/// GPU test) gets here; it stops instead of silently reading the default.
#[cold]
fn refuse(message: String) -> ! {
    panic!("env: {message}")
}

/// The registered integer `name` from the process environment; `default` when unset or empty.
/// Panics on an invalid value (see [`refuse`]) and on a name missing from [`INTS`].
pub fn int_or(name: &str, default: u64) -> u64 {
    int_opt(name).unwrap_or(default)
}

/// [`int_or`] without a default: `None` = unset or empty.
pub fn int_opt(name: &str) -> Option<u64> {
    let spec = int_spec(name).unwrap_or_else(|| refuse(format!("{name} is not registered in env::INTS")));
    match var(name) {
        Ok(v) if v.is_empty() => None,
        Ok(v) => Some(spec.parse(&v).unwrap_or_else(|e| refuse(e))),
        Err(VarError::NotPresent) => None,
        Err(VarError::NotUnicode(_)) => refuse(invalid(name, "<not unicode>", &spec.accepts())),
    }
}

/// A strict 0/1 switch from the process environment; `default` when unset or empty. Panics on any
/// other value (see [`refuse`]), so `WW_X=true` or `WW_X=false` never reads as either state.
pub fn bool01_or(name: &str, default: bool) -> bool {
    let v = var(name).ok();
    match parse_bool01(v.as_deref()) {
        Ok(b) => b.unwrap_or(default),
        Err(()) => refuse(invalid(name, v.as_deref().unwrap_or(""), "0 or 1")),
    }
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

    /// H3: `WW_MOE_HEADROOM_MIB=4G` used to boot with the 512 MiB default; every non-integer and
    /// every out-of-range value is now refused with a message naming the variable and the form.
    #[test]
    fn integers_are_strict() {
        let headroom = int_spec("WW_MOE_HEADROOM_MIB").unwrap();
        assert_eq!(headroom.parse("4096"), Ok(4096));
        assert_eq!(headroom.parse("0"), Ok(0));
        for bad in ["4G", "4096M", "1024MiB", " 1024", "1024 ", "-1", "+1", "1e3", "0x10", "true", "16777217"] {
            let e = headroom.parse(bad).unwrap_err();
            assert!(e.starts_with(&format!("WW_MOE_HEADROOM_MIB={bad:?} is invalid: accepted an integer 0..=16777216")), "{e}");
            assert!(e.contains("MiB; no unit suffix"), "{e}");
        }
        let div = int_spec("WW_OWNER_DIV").unwrap();
        assert_eq!(div.parse("16"), Ok(16));
        assert!(div.parse("1").is_err() && div.parse("17").is_err(), "out of range used to fall back to 2 silently");
        assert_eq!(div.accepts(), "an integer 2..=16");
        assert!(INTS.windows(2).all(|w| w[0].name < w[1].name), "INTS must stay sorted and unique");
        assert!(INTS.iter().all(|s| s.name.starts_with(PREFIX) && s.min <= s.max));
        // MiB settings are shifted by 20 bits at the read site.
        for s in INTS.iter().filter(|s| s.name.ends_with("_MIB")) {
            assert!(s.max.checked_shl(20).is_some_and(|b| b >> 20 == s.max), "{}", s.name);
        }
    }

    #[test]
    fn switches_accept_only_zero_and_one() {
        assert_eq!(parse_bool01(None), Ok(None));
        assert_eq!(parse_bool01(Some("")), Ok(None));
        assert_eq!(parse_bool01(Some("0")), Ok(Some(false)));
        assert_eq!(parse_bool01(Some("1")), Ok(Some(true)));
        for bad in ["false", "true", "off", "on", "yes", "no", "10", "01", " 1", "1 ", "2"] {
            assert_eq!(parse_bool01(Some(bad)), Err(()), "{bad}");
        }
        assert_eq!(invalid("WW_X", "false", "0 or 1"), "WW_X=\"false\" is invalid: accepted 0 or 1 or \"\" (unset)");
    }

    /// The getters stop on an invalid value instead of reading the default (the boot check makes
    /// this unreachable in the server), and refuse a name that is not registered.
    #[test]
    fn getters_never_fall_back_on_garbage() {
        // A registered name that only the GPU tests read; set and restored inside this test.
        let name = "WW_LANES_TEST_DECODE";
        let saved = std::env::var_os(name);
        std::env::set_var(name, "7");
        assert_eq!(int_or(name, 0), 7);
        std::env::set_var(name, "");
        assert_eq!(int_or(name, 3), 3);
        assert_eq!(int_opt(name), None);
        std::env::set_var(name, "7x");
        assert!(std::panic::catch_unwind(|| int_or(name, 0)).is_err());
        match saved {
            Some(v) => std::env::set_var(name, v),
            None => std::env::remove_var(name),
        }
        assert!(std::panic::catch_unwind(|| int_or("WW_ENV_SELFTEST_NOT_REGISTERED", 0)).is_err());
    }
}
