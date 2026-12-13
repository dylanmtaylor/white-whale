//! `WW_PREFIX_RESTORE_DIRECT`, `WW_PREFIX_RESTORE_CHUNK_MIB` and
//! `WW_PREFIX_RESTORE_HASH_THREADS`: disk prefix snapshots read with
//! `O_DIRECT` (docs/notes/context-restore-400k-2026-12-13.md §10).
//!
//! Without the flag a snapshot is read through the page cache: `read_exact`
//! into a fresh `Vec` (page faults plus a copy out of the page cache), 0.20 s
//! for 721 MB from a cold file before any checksum.
//!
//! With the flag every target snapshot read (the synchronous restore, the
//! `WW_PREFIX_RESTORE_ASYNC` readers and the own-output parent fetch) goes
//! through `prefix_direct_io::read`:
//!
//! - one page-aligned anonymous mapping for the whole file; the restored
//!   `Bytes` are a slice of it past the 72-byte header (same length, same
//!   content as the buffered read);
//! - `WW_PREFIX_RESTORE_HASH_THREADS` workers read `WW_PREFIX_RESTORE_CHUNK_MIB`
//!   pieces concurrently with `O_DIRECT`;
//! - the reading thread runs the file's checksum (the algorithm its magic
//!   names) over the pieces in file order while later pieces are read. The
//!   digest is the same sequential digest, compared with the header as
//!   before; the header tag, the key check and the size checks are unchanged.
//! - A file system without `O_DIRECT` (`EINVAL`, e.g. tmpfs) falls back to
//!   the buffered read of the same file, with one log line per process and a
//!   `/metrics` counter (`fallbacks`).
//!
//! DSpark sidecars (≤ 2 MiB) and the corruption re-check before a discard stay
//! buffered. All three flags are read at each read, so they switch at run time.
use anyhow::{bail, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

pub(crate) const CHUNK_MIB_DEFAULT: usize = 64;
pub(crate) const CHUNK_MIB_MAX: usize = 1024;
pub(crate) const THREADS_DEFAULT: usize = 4;
pub(crate) const THREADS_MAX: usize = 16;

/// `WW_PREFIX_RESTORE_DIRECT`: unset, empty or `0` = off; `1` = on.
pub(crate) fn parse_direct(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_RESTORE_DIRECT must be 0 or 1, got {other:?}"),
    }
}

fn parse_bounded(name: &str, value: Option<&str>, default: usize, max: usize) -> Result<usize> {
    match value.map(str::trim) {
        None | Some("") => Ok(default),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if (1..=max).contains(&n) && !v.starts_with('0') && v.bytes().all(|b| b.is_ascii_digit()) => Ok(n),
            _ => bail!("{name} must be an integer in 1..={max}, got {v:?}"),
        },
    }
}

/// `WW_PREFIX_RESTORE_CHUNK_MIB`: unset or empty = 64; else 1..=1024.
pub(crate) fn parse_chunk_mib(value: Option<&str>) -> Result<usize> {
    parse_bounded("WW_PREFIX_RESTORE_CHUNK_MIB", value, CHUNK_MIB_DEFAULT, CHUNK_MIB_MAX)
}

/// `WW_PREFIX_RESTORE_HASH_THREADS`: unset or empty = 4; else 1..=16.
pub(crate) fn parse_threads(value: Option<&str>) -> Result<usize> {
    parse_bounded("WW_PREFIX_RESTORE_HASH_THREADS", value, THREADS_DEFAULT, THREADS_MAX)
}

/// Runtime-flag validators and encoders (`src/runtime_flags.rs` FLAGS).
pub(crate) fn valid_chunk_mib(v: &str) -> bool {
    parse_chunk_mib(Some(v)).is_ok() && v.trim() == v
}
pub(crate) fn encode_chunk_mib(v: Option<&str>) -> u64 {
    parse_chunk_mib(v).unwrap_or(CHUNK_MIB_DEFAULT) as u64
}
pub(crate) fn valid_threads(v: &str) -> bool {
    parse_threads(Some(v)).is_ok() && v.trim() == v
}
pub(crate) fn encode_threads(v: Option<&str>) -> u64 {
    parse_threads(v).unwrap_or(THREADS_DEFAULT) as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub on: bool,
    pub chunk_mib: usize,
    pub threads: usize,
}

fn boot() -> Settings {
    static BOOT: OnceLock<Settings> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        Settings {
            on: parse_direct(var("WW_PREFIX_RESTORE_DIRECT").as_deref()).unwrap_or(false),
            chunk_mib: parse_chunk_mib(var("WW_PREFIX_RESTORE_CHUNK_MIB").as_deref()).unwrap_or(CHUNK_MIB_DEFAULT),
            threads: parse_threads(var("WW_PREFIX_RESTORE_HASH_THREADS").as_deref()).unwrap_or(THREADS_DEFAULT),
        }
    })
}

/// A bad value fails the boot (`PrefixCache::new`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_direct(var("WW_PREFIX_RESTORE_DIRECT").as_deref())?;
    parse_chunk_mib(var("WW_PREFIX_RESTORE_CHUNK_MIB").as_deref())?;
    parse_threads(var("WW_PREFIX_RESTORE_HASH_THREADS").as_deref())?;
    Ok(())
}

/// The settings in effect now (a runtime override wins). Read at each read.
pub(crate) fn now() -> Settings {
    use crate::runtime_flags::{PREFIX_RESTORE_CHUNK_MIB, PREFIX_RESTORE_DIRECT, PREFIX_RESTORE_HASH_THREADS};
    let b = boot();
    Settings {
        on: PREFIX_RESTORE_DIRECT.flag().unwrap_or(b.on),
        chunk_mib: PREFIX_RESTORE_CHUNK_MIB.get().map_or(b.chunk_mib, |v| v as usize),
        threads: PREFIX_RESTORE_HASH_THREADS.get().map_or(b.threads, |v| v as usize),
    }
}

/// `/metrics` `prefix_restore_direct` and its counters (process-wide).
pub(crate) mod stats {
    use super::*;

    static READS: AtomicU64 = AtomicU64::new(0);
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static READ_US: AtomicU64 = AtomicU64::new(0);
    static FAILED: AtomicU64 = AtomicU64::new(0);
    static FALLBACKS: AtomicU64 = AtomicU64::new(0);
    static LOGGED: AtomicBool = AtomicBool::new(false);

    /// A direct read landed verified bytes.
    pub(crate) fn read(bytes: usize, took: std::time::Duration) {
        READS.fetch_add(1, Relaxed);
        BYTES.fetch_add(bytes as u64, Relaxed);
        READ_US.fetch_add(took.as_micros() as u64, Relaxed);
    }
    /// A direct read failed (I/O, size, identity or checksum).
    pub(crate) fn failed() {
        FAILED.fetch_add(1, Relaxed);
    }
    /// `O_DIRECT` was refused; the buffered read ran instead (one log line per process).
    pub(crate) fn fallback(error: &std::io::Error) {
        FALLBACKS.fetch_add(1, Relaxed);
        if !LOGGED.swap(true, Relaxed) {
            eprintln!("prefix direct read: O_DIRECT unsupported here ({error}); reading buffered");
        }
    }

    #[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
    pub(crate) struct Stats {
        pub enabled: bool,
        pub chunk_mib: usize,
        pub hash_threads: usize,
        /// Direct reads that landed verified bytes, their bytes and wall time
        /// (read + checksum), ms in total.
        pub reads: u64,
        pub bytes: u64,
        pub read_ms: f64,
        /// Direct reads that failed (I/O, size, identity, checksum); the
        /// caller's fallback (re-read, discard, shallower candidate) follows.
        pub failed: u64,
        /// Reads that found `O_DIRECT` unsupported and read buffered.
        pub fallbacks: u64,
    }

    /// Present when `WW_PREFIX_RESTORE_DIRECT` is set (environment or
    /// runtime) or a direct read ran.
    pub(crate) fn stats() -> Option<Stats> {
        let set = crate::runtime_flags::PREFIX_RESTORE_DIRECT.get().is_some()
            || crate::env::var_os("WW_PREFIX_RESTORE_DIRECT").is_some();
        let touched = READS.load(Relaxed) + FAILED.load(Relaxed) + FALLBACKS.load(Relaxed) > 0;
        if !set && !touched {
            return None;
        }
        let s = super::now();
        Some(Stats {
            enabled: s.on,
            chunk_mib: s.chunk_mib,
            hash_threads: s.threads,
            reads: READS.load(Relaxed),
            bytes: BYTES.load(Relaxed),
            read_ms: READ_US.load(Relaxed) as f64 / 1e3,
            failed: FAILED.load(Relaxed),
            fallbacks: FALLBACKS.load(Relaxed),
        })
    }
}
