//! Engine environment flags: every setting is a `WW_*` name.
//!
//! Every flag read goes through [`var`] / [`var_os`] / [`flag`] (the `env_registry` tests refuse a
//! direct `std::env::var` in `src/`). The pre-rename `DS4_*` spelling was a deprecated alias until
//! 2026-12-15 ([names](../docs/names.md)); it is no longer read: a `DS4_*` variable is reported at
//! boot like any unknown name (`env_registry::check_boot`, fatal with `WW_STRICT_ENV=1`).
//!
//! Std-only on purpose: `build.rs` and `tests/hop_fusion_stage0.rs` include this file by path.
#![allow(dead_code)]

use std::{
    env::VarError,
    ffi::{OsStr, OsString},
};

pub const PREFIX: &str = "WW_";
/// The engine's pre-rename prefix (retired 2026-12-15): never read; `env_registry` reports every
/// name with it as unknown.
pub const RETIRED_PREFIX: &str = "DS4_";

/// The value of `name` from the process environment.
pub fn var_os(name: impl AsRef<OsStr>) -> Option<OsString> {
    std::env::var_os(name)
}

/// Drop-in for `std::env::var`.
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

    /// The retired prefix is never read: `DS4_X` does not stand in for an unset `WW_X`.
    #[test]
    fn the_retired_prefix_is_not_read() {
        let (ww, old) = ("WW_ENV_SELFTEST_A", format!("{RETIRED_PREFIX}ENV_SELFTEST_A"));
        std::env::set_var(&old, "legacy");
        assert!(var(ww).is_err());
        assert_eq!(flag(ww), None);
        std::env::set_var(ww, "new");
        assert_eq!(var(ww).unwrap(), "new");
        assert_eq!(std::env::var(&old).unwrap(), "legacy", "the retired variable is left alone");
        std::env::remove_var(ww);
        std::env::remove_var(&old);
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
