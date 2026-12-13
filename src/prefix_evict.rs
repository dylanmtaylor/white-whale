//! `WW_PREFIX_EVICT=oldest|burst|chain`, `WW_PREFIX_EVICT_BURST_S` and
//! `WW_PREFIX_PROTECT_LAST`: the RAM prefix tier's eviction order
//! (docs/notes/burst-ttft-and-share-extents-2026-12-13.md §2.2, §9).
//!
//! `oldest` (default): the least recently used unpinned entry goes first, as
//! before this flag existed.
//!
//! `burst`: inside one **burst** the unpinned entry with the **shallowest**
//! position goes first (the oldest first on equal positions); entries that do
//! not belong to the current burst go before any of the burst's, oldest first.
//!
//! - A **burst** begins when a foreground prompt is admitted while no burst is
//!   open (`PrefixCache::burst_admit`), i.e. a prompt begins prefilling while
//!   none is. It ends at the end of the first scheduler step after which no
//!   prompt is left prefilling (`PrefixCache::burst_tick(false)`), or after
//!   `WW_PREFIX_EVICT_BURST_S` seconds (default 300), when the next one starts
//!   at once if prompts are still prefilling: a busy agent mix can not freeze
//!   the order for hours.
//! - An entry **belongs** to the burst that was open when it was stored at,
//!   restored from or read at its position (`PrefixCache::tag`); entries
//!   tagged outside any burst, or in an earlier one, are "earlier".
//! - **Shallowest** = the smallest prompt position (tokens) of the snapshot:
//!   a target checkpoint and its DSpark sidecar carry the checkpoint position.
//! - A new entry that is itself shallower than every evictable entry of the
//!   burst, and that has a copy elsewhere (a disk store, or bytes just
//!   restored), stays out of RAM instead of pushing a deeper one out
//!   (`kept_out`). RAM-only entries (share points) are always inserted.
//!
//! Under round robin the stores of a burst arrive in position order, so the
//! victims are today's; under arrival order (each prompt stores its whole
//! checkpoint set at once) the burst keeps the same deep snapshots round
//! robin keeps (every prompt's `last_prefix`). Without an open burst both
//! modes are the same LRU. Pins keep their meaning: the rule only orders the
//! unpinned victims. RAM and disk hold the same bytes, so no output changes.
//!
//! `chain` (note §9, from the session W replay): every unpinned entry is in
//! exactly one of three classes, taken in this order.
//!
//! 1. **Superseded**: a durable checkpoint store at position P marks every
//!    RAM or in-flight entry of the same token prefix below P (target and
//!    DSpark sidecar) superseded, because the prompt that stored it now has a
//!    deeper one. Every stored position counts (`last_prefix`, turn and end
//!    clips, images: any 64-token key block), not only chunk multiples.
//!    Shallowest first, oldest first on equal positions, in any burst.
//! 2. **Final**: every other unprotected entry, oldest first (the LRU).
//! 3. **Protected** (`WW_PREFIX_PROTECT_LAST=1`): each conversation's newest
//!    snapshot: its last durable checkpoint store (target and sidecar), or
//!    the idle replay image that superseded it, from its store point until a
//!    deeper store of the same prefix supersedes it (and takes the
//!    protection over), it leaves RAM, or [`PROTECT_MAX_KEYS`] newer
//!    protections exist. A restore does not end it (session X: the replay
//!    reads the protected `last_prefix` before it stores the image that
//!    inherits). Oldest first.
//!
//! A durable newcomer (a disk copy exists) stays out of RAM instead of
//! evicting a class-2 or -3 entry when it is itself superseded, or when the
//! victim would be protected and it is not: a disk restore during a warm wave
//! cannot push out a checkpoint whose re-send has not arrived yet. RAM-only
//! entries (share points, own-output images) are always inserted. `chain`
//! uses no burst state, so a store that lands after its burst closed (an
//! asynchronous `last_prefix`) is ordered like any other.
use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// `WW_PREFIX_EVICT_BURST_S` default and bounds (seconds).
pub(crate) const BURST_S_DEFAULT: u64 = 300;
pub(crate) const BURST_S_MIN: u64 = 10;
pub(crate) const BURST_S_MAX: u64 = 3600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Least recently used first (today's rule).
    Oldest,
    /// Inside a burst, the shallowest position first.
    Burst,
    /// Superseded entries first (shallowest first), then the LRU, protected
    /// last checkpoints after both (`WW_PREFIX_PROTECT_LAST`).
    Chain,
}

impl Mode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Oldest => "oldest",
            Self::Burst => "burst",
            Self::Chain => "chain",
        }
    }
}

/// `WW_PREFIX_EVICT`: unset, empty or `oldest` = `Oldest`; `burst`; `chain`.
pub(crate) fn parse_mode(value: Option<&str>) -> Result<Mode> {
    match value.map(str::trim) {
        None | Some("") | Some("oldest") => Ok(Mode::Oldest),
        Some("burst") => Ok(Mode::Burst),
        Some("chain") => Ok(Mode::Chain),
        Some(other) => bail!("WW_PREFIX_EVICT must be oldest, burst or chain, got {other:?}"),
    }
}

/// `WW_PREFIX_PROTECT_LAST`: unset, empty or `0` = off; `1` = on.
pub(crate) fn parse_protect(value: Option<&str>) -> Result<bool> {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("WW_PREFIX_PROTECT_LAST must be 0 or 1, got {other:?}"),
    }
}

/// `WW_PREFIX_PROTECT_LAST`: the most protected keys (target and DSpark
/// sidecar, two per checkpoint), the oldest protection dropped first. 32
/// checkpoints, five times the six resident sessions, so an idle tier cannot
/// hold its oldest snapshots forever.
pub(crate) const PROTECT_MAX_KEYS: usize = 64;

/// `WW_PREFIX_EVICT_BURST_S`: unset or empty = 300; an integer in 10..=3600.
pub(crate) fn parse_burst_s(value: Option<&str>) -> Result<u64> {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        None => Ok(BURST_S_DEFAULT),
        Some(v) => {
            let ok = v.bytes().all(|b| b.is_ascii_digit()) && v.len() <= 5;
            match v.parse::<u64>() {
                Ok(n) if ok && (BURST_S_MIN..=BURST_S_MAX).contains(&n) => Ok(n),
                _ => bail!("WW_PREFIX_EVICT_BURST_S must be an integer between {BURST_S_MIN} and {BURST_S_MAX}, got {v:?}"),
            }
        }
    }
}

/// `/admin/flags` validators and cell codes (src/runtime_flags.rs).
pub(crate) fn valid_mode(v: &str) -> bool {
    matches!(v, "oldest" | "burst" | "chain")
}
pub(crate) fn encode_mode(v: Option<&str>) -> u64 {
    match parse_mode(v).unwrap_or(Mode::Oldest) {
        Mode::Oldest => 0,
        Mode::Burst => 1,
        Mode::Chain => 2,
    }
}
pub(crate) fn valid_burst_s(v: &str) -> bool {
    v == v.trim() && !v.starts_with('0') && parse_burst_s(Some(v)).is_ok()
}
pub(crate) fn encode_burst_s(v: Option<&str>) -> u64 {
    parse_burst_s(v).unwrap_or(BURST_S_DEFAULT)
}

fn boot() -> (Mode, u64, bool) {
    static BOOT: OnceLock<(Mode, u64, bool)> = OnceLock::new();
    *BOOT.get_or_init(|| {
        let var = |name| crate::env::var(name).ok();
        (
            parse_mode(var("WW_PREFIX_EVICT").as_deref()).unwrap_or(Mode::Oldest),
            parse_burst_s(var("WW_PREFIX_EVICT_BURST_S").as_deref()).unwrap_or(BURST_S_DEFAULT),
            parse_protect(var("WW_PREFIX_PROTECT_LAST").as_deref()).unwrap_or(false),
        )
    })
}

/// Fail the boot on a bad value (`PrefixCache::new`).
pub(crate) fn validate_env() -> Result<()> {
    let var = |name| crate::env::var(name).ok();
    parse_mode(var("WW_PREFIX_EVICT").as_deref())?;
    parse_burst_s(var("WW_PREFIX_EVICT_BURST_S").as_deref())?;
    parse_protect(var("WW_PREFIX_PROTECT_LAST").as_deref())?;
    Ok(())
}

/// The mode in effect: a runtime override wins over the environment. Read at
/// every eviction.
pub(crate) fn mode_now() -> Mode {
    match crate::runtime_flags::PREFIX_EVICT.get() {
        Some(1) => Mode::Burst,
        Some(2) => Mode::Chain,
        Some(_) => Mode::Oldest,
        None => boot().0,
    }
}

/// `WW_PREFIX_PROTECT_LAST` in effect now (a runtime override wins). Read at
/// every durable store (protections begin only while it is on) and every
/// eviction (while it is off, protected entries count as class 2).
pub(crate) fn protect_now() -> bool {
    match crate::runtime_flags::PREFIX_PROTECT_LAST.get() {
        Some(v) => v == 1,
        None => boot().2,
    }
}

/// The longest a burst holds the position order, in effect now. Read at every
/// burst tick.
pub(crate) fn burst_limit_now() -> Duration {
    Duration::from_secs(crate::runtime_flags::PREFIX_EVICT_BURST_S.get().unwrap_or_else(|| boot().1))
}

/// An entry's burst membership (`PrefixCache::tag`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tag {
    /// The burst open when the entry was stored or last used (`None` = none).
    pub burst: Option<u64>,
    /// Prompt position of the snapshot (tokens).
    pub pos: usize,
}

/// The open burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Burst {
    pub id: u64,
    pub started: Instant,
}

/// Which class an evicted entry came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Victim {
    /// `oldest` mode (least recently used).
    Oldest,
    /// `burst` mode, an entry of an earlier burst (or none): oldest first.
    Earlier,
    /// `burst` mode, an entry of the current burst: shallowest first.
    Current,
    /// `chain` mode: an entry a deeper store of its prefix superseded.
    Superseded,
    /// `chain` mode: an unprotected, not superseded entry (oldest first).
    Final,
    /// `chain` mode: a protected last checkpoint (oldest first).
    Protected,
}

/// Depth classes of evicted entries (by snapshot position).
pub(crate) const DEPTH_BOUNDS: [usize; 2] = [65_536, 262_144];

fn depth_class(pos: Option<usize>) -> usize {
    match pos {
        None => 3,
        Some(p) => DEPTH_BOUNDS.iter().position(|&b| p < b).unwrap_or(DEPTH_BOUNDS.len()),
    }
}

// Victims by class (oldest, earlier, current, superseded, final, protected),
// kept out, victims by depth (< 64k, < 256k, >= 256k, untagged).
static VICTIMS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static KEPT_OUT: AtomicU64 = AtomicU64::new(0);
static DEPTH: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// One burst's counters (`/metrics` `prefix_evict.bursts`, the last 8).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct Record {
    pub id: u64,
    /// Open now (the last record).
    pub open: bool,
    /// Milliseconds from its start to its end (or to now while open).
    pub ms: u64,
    /// Foreground prompts admitted while it was open.
    pub prompts: u64,
    /// Entries saved into the tier (targets and DSpark sidecars).
    pub stores: u64,
    pub victims_earlier: u64,
    pub victims_current: u64,
    /// Victims in `oldest` mode.
    pub victims_oldest: u64,
    /// Victims in `chain` mode, by class.
    pub victims_superseded: u64,
    pub victims_final: u64,
    pub victims_protected: u64,
    pub kept_out: u64,
    /// Target restores (admission and share) from RAM / disk, and lookups
    /// that found no snapshot at any candidate.
    pub restores_ram: u64,
    pub restores_disk: u64,
    pub restore_misses: u64,
    #[serde(skip)]
    started: Option<Instant>,
}

#[derive(Default)]
struct Records {
    current: Option<Record>,
    closed: VecDeque<Record>,
}

const RECORDS_KEPT: usize = 8;
static RECORDS: Mutex<Records> = Mutex::new(Records { current: None, closed: VecDeque::new() });

fn records() -> std::sync::MutexGuard<'static, Records> {
    RECORDS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn opened(id: u64, now: Instant) {
    let mut r = records();
    if let Some(old) = r.current.take() {
        push_closed(&mut r, old, now);
    }
    r.current = Some(Record { id, open: true, started: Some(now), ..Default::default() });
}

pub(crate) fn closed(id: u64, now: Instant) {
    let mut r = records();
    if r.current.as_ref().is_some_and(|c| c.id == id) {
        let rec = r.current.take().unwrap();
        push_closed(&mut r, rec, now);
    }
}

fn push_closed(r: &mut Records, mut rec: Record, now: Instant) {
    rec.open = false;
    rec.ms = rec.started.map_or(0, |s| now.saturating_duration_since(s).as_millis() as u64);
    r.closed.push_back(rec);
    while r.closed.len() > RECORDS_KEPT {
        r.closed.pop_front();
    }
}

fn bump(f: impl FnOnce(&mut Record)) {
    if let Some(rec) = records().current.as_mut() {
        f(rec);
    }
}

pub(crate) fn admitted() {
    bump(|r| r.prompts += 1);
}
pub(crate) fn stored() {
    bump(|r| r.stores += 1);
}

/// A target restore lookup's result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lookup {
    Ram,
    Disk,
    Miss,
}
pub(crate) fn looked_up(result: Lookup) {
    bump(|r| match result {
        Lookup::Ram => r.restores_ram += 1,
        Lookup::Disk => r.restores_disk += 1,
        Lookup::Miss => r.restore_misses += 1,
    });
}

pub(crate) fn evicted(class: Victim, pos: Option<usize>) {
    let i = match class {
        Victim::Oldest => 0,
        Victim::Earlier => 1,
        Victim::Current => 2,
        Victim::Superseded => 3,
        Victim::Final => 4,
        Victim::Protected => 5,
    };
    VICTIMS[i].fetch_add(1, Relaxed);
    DEPTH[depth_class(pos)].fetch_add(1, Relaxed);
    bump(|r| match class {
        Victim::Oldest => r.victims_oldest += 1,
        Victim::Earlier => r.victims_earlier += 1,
        Victim::Current => r.victims_current += 1,
        Victim::Superseded => r.victims_superseded += 1,
        Victim::Final => r.victims_final += 1,
        Victim::Protected => r.victims_protected += 1,
    });
}

/// `WW_PREFIX_SHARE` keys a follower waits for or restores this step (the
/// leaders' extents, set by `Model::share_pass`): never kept out of RAM, since
/// followers restore only what the RAM tier publishes (review M1).
static AWAITED: Mutex<Vec<[u8; 32]>> = Mutex::new(Vec::new());
pub(crate) fn set_awaited(keys: Vec<[u8; 32]>) {
    *AWAITED.lock().unwrap_or_else(|e| e.into_inner()) = keys;
}
pub(crate) fn awaited(key: &[u8; 32]) -> bool {
    AWAITED.lock().unwrap_or_else(|e| e.into_inner()).contains(key)
}

pub(crate) fn kept_out() {
    KEPT_OUT.fetch_add(1, Relaxed);
    bump(|r| r.kept_out += 1);
}

/// `/metrics` `prefix_evict`.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub(crate) struct Stats {
    /// `oldest`, `burst` or `chain`, in effect now.
    pub mode: &'static str,
    /// `WW_PREFIX_EVICT_BURST_S` in effect.
    pub burst_s: u64,
    /// `WW_PREFIX_PROTECT_LAST` in effect.
    pub protect_last: bool,
    /// RAM-tier victims by class since boot: `oldest` mode; `burst` mode from
    /// an earlier burst (oldest first) and from the current one (shallowest first).
    pub victims_oldest: u64,
    pub victims_earlier_burst: u64,
    pub victims_current_burst: u64,
    /// `chain` mode victims since boot: superseded, final (unprotected, LRU)
    /// and protected entries.
    pub victims_superseded: u64,
    pub victims_final: u64,
    pub victims_protected: u64,
    /// New entries kept out of RAM, a copy elsewhere: under `burst` shallower
    /// than every evictable entry of the burst; under `chain` superseded, or
    /// unprotected where the victim would be protected.
    pub kept_out: u64,
    /// Victims by snapshot position: below 64k, below 256k, from 256k
    /// tokens, and entries without a position (own-output images).
    pub victims_below_64k: u64,
    pub victims_below_256k: u64,
    pub victims_from_256k: u64,
    pub victims_untagged: u64,
    /// The last bursts, oldest first; the open one (if any) last.
    pub bursts: Vec<Record>,
}

/// `/metrics` `prefix_evict`: present when `WW_PREFIX_EVICT` is set at boot
/// (any value) or at runtime.
pub(crate) fn stats() -> Option<Stats> {
    if crate::runtime_flags::PREFIX_EVICT.get().is_none() {
        crate::env::var_os("WW_PREFIX_EVICT")?;
    }
    let now = Instant::now();
    let r = records();
    let mut bursts: Vec<Record> = r.closed.iter().cloned().collect();
    if let Some(open) = &r.current {
        let mut open = open.clone();
        open.ms = open.started.map_or(0, |s| now.saturating_duration_since(s).as_millis() as u64);
        bursts.push(open);
    }
    drop(r);
    let v = |i: usize| VICTIMS[i].load(Relaxed);
    let d = |i: usize| DEPTH[i].load(Relaxed);
    Some(Stats {
        mode: mode_now().label(),
        burst_s: burst_limit_now().as_secs(),
        protect_last: protect_now(),
        victims_oldest: v(0),
        victims_earlier_burst: v(1),
        victims_current_burst: v(2),
        victims_superseded: v(3),
        victims_final: v(4),
        victims_protected: v(5),
        kept_out: KEPT_OUT.load(Relaxed),
        victims_below_64k: d(0),
        victims_below_256k: d(1),
        victims_from_256k: d(2),
        victims_untagged: d(3),
        bursts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_modes_and_burst_limits() {
        assert_eq!(parse_mode(None).unwrap(), Mode::Oldest);
        assert_eq!(parse_mode(Some("")).unwrap(), Mode::Oldest);
        assert_eq!(parse_mode(Some("oldest")).unwrap(), Mode::Oldest);
        assert_eq!(parse_mode(Some("burst")).unwrap(), Mode::Burst);
        assert_eq!(parse_mode(Some("chain")).unwrap(), Mode::Chain);
        assert!(valid_mode("chain"));
        for bad in ["lru", "Burst", "1", "shallowest", "Chain"] {
            assert!(parse_mode(Some(bad)).is_err(), "{bad}");
            assert!(!valid_mode(bad), "{bad}");
        }
        assert_eq!(parse_burst_s(None).unwrap(), 300);
        assert_eq!(parse_burst_s(Some("10")).unwrap(), 10);
        assert_eq!(parse_burst_s(Some("3600")).unwrap(), 3600);
        for bad in ["9", "3601", "-1", "+60", "1.5", "x", "99999999"] {
            assert!(parse_burst_s(Some(bad)).is_err(), "{bad}");
            assert!(!valid_burst_s(bad), "{bad}");
        }
        assert!(!valid_burst_s("060"), "leading zero");
        assert_eq!((encode_mode(None), encode_mode(Some("burst")), encode_mode(Some("chain"))), (0, 1, 2));
        for off in [None, Some(""), Some("0")] {
            assert!(!parse_protect(off).unwrap(), "{off:?}");
        }
        assert!(parse_protect(Some("1")).unwrap());
        for bad in ["2", "on", "true", "-1"] {
            assert!(parse_protect(Some(bad)).is_err(), "{bad}");
        }
        assert_eq!((encode_burst_s(None), encode_burst_s(Some("60"))), (300, 60));
        assert_eq!(depth_class(Some(24_576)), 0);
        assert_eq!(depth_class(Some(196_608)), 1);
        assert_eq!(depth_class(Some(403_968)), 2);
        assert_eq!(depth_class(None), 3);
    }
}
