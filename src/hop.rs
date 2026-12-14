//! R4-9 hop fusion (`WW_HOP_FUSION`, docs/notes/r4-9-hop-fusion-2026-12-06.md):
//! cross-device decode hops as P2P stores into persistent landing buffers on
//! the consuming GPU, published with a 64-bit monotonic sequence number and
//! consumed by a one-CTA poller kernel (`native/hop.cu`).
//!
//! - `WW_HOP_FUSION=<comma list>` of `staging` (stage 1: the decode MoE
//!   route/x staging), `tp` (stage 3: the TP-dense `wq_b`/`wo_b` input and
//!   return wires) and `collect` (stage 2: the decode MoE peer collect; needs
//!   `staging`, whose hop chain orders the collect landing's reuse).
//!   Unset or empty: off, and every call path is the one before this change.
//! - `WW_HOP_FUSION_MODE=flag|event` (default `flag`): `event` keeps the P2P
//!   stores but waits a cross-device event recorded after the producer
//!   instead of polling (the stage-0 fallback, "R4-9-lite").
//! - `WW_HOP_FUSION_TIMEOUT_MS` (default 10000): the pollers' spin bound, a
//!   deadlock detector. A timeout fails the step at its end through the CUDA
//!   error path and turns fusion off for the process.
//! - `WW_HOP_FUSION_ROWS`: overrides the landing row bound (default: the
//!   widest verification batch the boot can schedule, see `row_bound`).
//! - `WW_HOP_FUSION_TP_RETURN=direct` (default `push`): the TP return of
//!   modes 3/4/7 is stored straight into the owner's landing by the
//!   projection's last kernel and published by a separate signal kernel,
//!   instead of projected locally and pushed (read by
//!   `native/parallel_dense.cu`; only `direct` changes anything). Opt-in
//!   until stage 0's `store-signal-kernel` mode shows that a producing
//!   kernel's peer stores are visible before a later kernel's release.
//! - `WW_HOP_FUSION_COLLECT=direct` (default `push`): the same rule for the
//!   collect. `push`: the peer's expert passes write their own persistent
//!   output rows and a push kernel (which publishes itself) moves them into
//!   the owner's collect landing. `direct`: the expert passes store their
//!   rows straight into the owner's landing and a separate signal kernel
//!   publishes (review M1: not proven by the PTX model; opt-in until stage
//!   0's `store-signal-kernel` mode passes).
//!
//! - `WW_HOP_FUSION_STAGING=direct` (default `push`, §10.13 of the design
//!   doc): in a fused staging layer the producers of the staged payload store
//!   it into the peer's staging landing themselves: the router top-k kernel
//!   the packed routes, and the FFN-input kernel (`expand_prepare` /
//!   `prepare`, the last writer of `x`) the activations. A one-thread signal
//!   kernel on the owner's legacy stream publishes; no push kernel, no hop
//!   side stream, no `SideJoin`. When the layer's `x` did not come from a
//!   producer that stored it (`direct_x` record missing or not matching) the
//!   routes stay direct and `x` alone is pushed (counted).
//!   `WW_HOP_FUSION_STAGING_X_ROWS=<n>` (1..=128, default: no cap) keeps
//!   the direct `x` store to steps of at most `n` rows (wider steps push `x`
//!   on the side stream, overlapped with the shared expert, routes still
//!   direct): the knob for C6 if the owner-side store time of a ~1 MB `x`
//!   inside `expand_prepare` costs more than the push it replaces.
//! - `WW_HOP_FUSION_TP_INPUT=direct` (default `push`): the same for the
//!   fused `wq_b` input (the q norm stores it into the peer's TP-input
//!   landing; a signal replaces the input push). `wo_b`'s input (`wo_a`'s
//!   grouped projection, mode-dependent last writers incl. cuBLAS) keeps the
//!   push.
//!
//! All of this runs on the single decode-issuing thread.
use anyhow::{bail, Context, Result};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

unsafe extern "C" {
    fn ds_hop_init(
        d0: i32,
        d1: i32,
        capacity: *const u64,
        timeout_ns: u64,
        flag_mode: i32,
        timing: i32,
        canary: i32,
    ) -> i32;
    fn ds_hop_counters(out: *mut u64) -> i32;
    fn ds_hop_wait_stats(kind: i32, ns: *mut u64, waits: *mut u64) -> i32;
    fn ds_hop_join_side(producer: i32) -> i32;
    safe fn ds_hop_landing(consumer: i32, kind: i32) -> *mut std::ffi::c_void;
    fn ds_hop_capacity(consumer: i32, kind: i32) -> u64;
    safe fn ds_hop_step_begin();
    safe fn ds_hop_aborts() -> u64;
    fn ds_dg_capturing() -> i32;
    fn cudaGetErrorString(code: i32) -> *const std::ffi::c_char;
}

/// Native hop kinds (`native/hop.cu`).
pub(crate) const KIND_STAGING: i32 = 0;
pub(crate) const KIND_TP_IN: i32 = 1;
pub(crate) const KIND_TP_RET: i32 = 2;
pub(crate) const KIND_COLLECT: i32 = 3;
const KINDS: usize = 4;

/// Hidden size and router top-k of the backbone (`src/moe.rs`).
const HIDDEN: usize = 5120;
const TOP_K: usize = 6;
/// The TP-dense decode wires this stage fuses: `wq_b` (32768 x 1280) and
/// `wo_b` (5120 x 8192). Inputs up to 8192 columns, returned peer halves up
/// to 16384 rows; anything wider (the vocabulary head, stage 3b) stays on the
/// copy path and is counted as `hop_fusion_tp_other_shapes`.
pub(crate) const TP_MAX_COLS: usize = 8192;
pub(crate) const TP_MAX_HALF_ROWS: usize = 16384;
/// The BF16 TP wire is used only above 128 rows (`parallel_dense.rs`); the
/// row bound stays at or below it so a fused call can never be a packed one.
const MAX_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Channels {
    pub staging: bool,
    pub tp: bool,
    pub collect: bool,
}

impl Channels {
    fn any(&self) -> bool {
        self.staging || self.tp || self.collect
    }
    fn names(&self) -> String {
        let mut v = Vec::new();
        if self.staging {
            v.push("staging");
        }
        if self.tp {
            v.push("tp");
        }
        if self.collect {
            v.push("collect");
        }
        v.join(",")
    }
}

/// `WW_HOP_FUSION`: unset or empty is off; otherwise a comma list of
/// `staging`, `tp`, `collect` (whitespace around items ignored, repeats
/// allowed). Anything else is a startup error.
pub(crate) fn parse_channels(value: Option<&str>) -> Result<Channels> {
    let mut c = Channels::default();
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(c);
    };
    for item in text.split(',').map(str::trim) {
        match item {
            "staging" => c.staging = true,
            "tp" => c.tp = true,
            "collect" => c.collect = true,
            _ => bail!("WW_HOP_FUSION must be a comma list of staging, tp, collect (got {item:?})"),
        }
    }
    Ok(c)
}

/// `WW_HOP_FUSION_COLLECT`: how the fused collect's payload reaches the
/// owner's landing (`push`, the default, or `direct`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CollectMode {
    /// The peer's passes write its own output rows; a push kernel copies
    /// them into the owner's landing and its last CTA publishes (M1: the
    /// kernel that stores remotely publishes itself).
    Push,
    /// The peer's passes store straight into the owner's landing; a separate
    /// one-thread signal kernel publishes (opt-in, see the module docs).
    Direct,
}

pub(crate) fn parse_collect_mode(value: Option<&str>) -> Result<CollectMode> {
    match value.map(str::trim) {
        None | Some("") | Some("push") => Ok(CollectMode::Push),
        Some("direct") => Ok(CollectMode::Direct),
        Some(other) => bail!("WW_HOP_FUSION_COLLECT must be push or direct (got {other:?})"),
    }
}

/// `WW_HOP_FUSION_STAGING` / `WW_HOP_FUSION_TP_INPUT`: how a fused hop's
/// payload reaches the consumer's landing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Producer {
    /// A push kernel copies the producer's local output and publishes (today).
    Push,
    /// The producing kernels store into the landing themselves; a one-thread
    /// signal kernel on the same (legacy) stream publishes after them.
    Direct,
}

pub(crate) fn parse_producer(name: &str, value: Option<&str>) -> Result<Producer> {
    match value.map(str::trim) {
        None | Some("") | Some("push") => Ok(Producer::Push),
        Some("direct") => Ok(Producer::Direct),
        Some(other) => bail!("{name} must be push or direct (got {other:?})"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Flag + one-CTA poller (the design).
    Flag,
    /// P2P stores + one cross-device event per hop, no poller.
    Event,
}

pub(crate) fn parse_mode(value: Option<&str>) -> Result<Mode> {
    match value.map(str::trim) {
        None | Some("") | Some("flag") => Ok(Mode::Flag),
        Some("event") => Ok(Mode::Event),
        Some(other) => bail!("WW_HOP_FUSION_MODE must be flag or event (got {other:?})"),
    }
}

pub(crate) fn parse_timeout_ms(value: Option<&str>) -> Result<u64> {
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(10_000);
    };
    let ms: u64 = text
        .parse()
        .with_context(|| format!("WW_HOP_FUSION_TIMEOUT_MS must be an integer (got {text:?})"))?;
    if !(1..=3_600_000).contains(&ms) {
        bail!("WW_HOP_FUSION_TIMEOUT_MS must be in 1..=3600000");
    }
    Ok(ms)
}

pub(crate) fn parse_rows(value: Option<&str>) -> Result<Option<usize>> {
    parse_rows_named("WW_HOP_FUSION_ROWS", value)
}

fn parse_rows_named(name: &str, value: Option<&str>) -> Result<Option<usize>> {
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(None);
    };
    let rows: usize = text
        .parse()
        .with_context(|| format!("{name} must be an integer (got {text:?})"))?;
    if !(1..=MAX_ROWS).contains(&rows) {
        bail!("{name} must be in 1..={MAX_ROWS}");
    }
    Ok(Some(rows))
}

/// `WW_HOP_FUSION_STAGING_X_ROWS`: unset or empty is no cap; else 1..=128.
pub(crate) fn parse_staging_x_rows(value: Option<&str>) -> Result<Option<usize>> {
    parse_rows_named("WW_HOP_FUSION_STAGING_X_ROWS", value)
}

/// Landing row bound: the widest verification batch, max over n = 1..=max_seqs
/// of n x (width(n) + 1), width(1) = `WW_SPEC_K_SOLO` when set, else
/// `WW_SPEC_K` (0 without a learned drafter). Production: max(1 x 10,
/// 6 x 8) = 48. Lookup verification widths and the warm-up's forced shapes
/// are wider and take the event path per call (counted).
pub(crate) fn row_bound(max_seqs: usize, multi: usize, solo: Option<usize>) -> usize {
    (1..=max_seqs.max(1))
        .map(|n| n * (if n == 1 { solo.unwrap_or(multi) } else { multi } + 1))
        .max()
        .unwrap_or(1)
        .min(MAX_ROWS)
}

/// Landing bytes per device and kind for `rows` rows (`native/hop.cu`
/// allocates each kind on both devices: each GPU consumes one link's staging
/// and TP inputs and the other link's TP returns and collect). The collect
/// carries at most one fp32 hidden row per (token, route): the peer's
/// compact expert-output rows (`remote.len() <= rows x TOP_K`).
pub(crate) fn capacities(c: Channels, rows: usize) -> [u64; KINDS] {
    let f = size_of::<f32>();
    let routes = (rows * TOP_K * 2 * f).div_ceil(256) * 256;
    [
        if c.staging { (routes + rows * HIDDEN * f) as u64 } else { 0 },
        if c.tp { (rows * TP_MAX_COLS * f) as u64 } else { 0 },
        if c.tp { (rows * TP_MAX_HALF_ROWS * f) as u64 } else { 0 },
        if c.collect { (rows * TOP_K * HIDDEN * f) as u64 } else { 0 },
    ]
}

/// The flags whose paths are not audited with fused hops (design §5.6), and
/// the values that keep them off. The first violation refuses fusion for the
/// process (boot line), like the decode-arena allow-list.
const REFUSED: &[(&str, &[&str], &str)] = &[
    ("WW_DECODE_TP", &["", "0"], "head-split TP decode has its own wires"),
    ("WW_DECODE_PIPELINE", &["", "0"], "pipelined decode is not audited"),
    ("WW_HOMES_THREADS", &["", "0"], "two issuing threads break the single-thread invariant"),
    ("WW_HOMES", &["", "1"], "two homes are not audited"),
    ("WW_HOME", &[""], "a fixed home is not audited"),
    ("WW_CPU_EXPERTS", &["", "0"], "host threads publish into GPU work"),
    ("WW_SYNC_FREE", &["", "0"], "host threads publish into GPU work"),
    ("WW_MOE_CUDA_GRAPH", &["", "0"], "MoE graph replays are not audited"),
    ("WW_DECODE_GRAPH", &["", "0"], "a captured poller would replay a stale sequence number"),
    ("WW_PEER_OUTPUT_RING", &["", "0"], "the peer output ring is not audited with fused hops"),
    ("WW_ASYNC_TRANSIENTS", &["", "0"], "unaudited pool retirement of the side-stream reader"),
];

pub(crate) fn refusal(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    for &(flag, allowed, why) in REFUSED {
        let value = get(flag);
        if let Some(v) = value.as_deref() {
            if !allowed.contains(&v) {
                return Some(format!("{flag}={v:?}: {why}"));
            }
        }
    }
    None
}

/// The boot configuration, after refusals and prerequisites.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    pub channels: Channels,
    pub mode: Mode,
    pub rows: usize,
    pub timeout_ms: u64,
    pub collect_mode: CollectMode,
    pub staging_producer: Producer,
    pub tp_input_producer: Producer,
    /// `WW_HOP_FUSION_STAGING_X_ROWS`: direct `x` stores only up to this
    /// many rows (`None`: up to the landing bound).
    pub staging_x_rows: Option<usize>,
}

static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
static DISABLED: AtomicBool = AtomicBool::new(false);
static SEEN_TIMEOUTS: AtomicU64 = AtomicU64::new(0);
/// Per channel (staging, tp, collect): fused calls, fallbacks for rows above
/// the landing capacity, other fallbacks (capture, fusion disabled, a
/// resident skip after the link was opened).
static FUSED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FALLBACK_ROWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FALLBACK_OTHER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static TP_OTHER_SHAPES: AtomicU64 = AtomicU64::new(0);
/// `WW_HOP_FUSION_STAGING=direct`: fused layers whose routes AND `x` were
/// stored by their producers; layers whose routes were direct but whose `x`
/// was pushed (no matching producer record).
static STAGING_DIRECT: AtomicU64 = AtomicU64::new(0);
static STAGING_DIRECT_X_PUSH: AtomicU64 = AtomicU64::new(0);
/// `WW_HOP_FUSION_TP_INPUT=direct`: fused TP calls whose input was stored by
/// its producer (signal instead of push).
static TP_INPUT_DIRECT: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Channel {
    Staging = 0,
    Tp = 1,
    Collect = 2,
}

/// Per-call outcome, decided on the host before anything is enqueued.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Decision {
    Fuse,
    FallbackRows,
    FallbackOther,
}

/// Pure decision for a call that is a fusion target: rows above the landing
/// bound, a decode-graph capture in progress, or fusion turned off (timeout)
/// take the event path.
pub(crate) fn decide(rows: usize, bound: usize, capturing: bool, disabled: bool) -> Decision {
    if disabled || capturing {
        Decision::FallbackOther
    } else if rows > bound {
        Decision::FallbackRows
    } else {
        Decision::Fuse
    }
}

fn config() -> Option<Config> {
    CONFIG.get().copied().flatten()
}

fn channel_on(ch: Channel) -> bool {
    config().is_some_and(|c| match ch {
        Channel::Staging => c.channels.staging,
        Channel::Tp => c.channels.tp,
        Channel::Collect => c.channels.collect,
    })
}

/// Whether `ch` is booted (cheap: no CUDA call, nothing counted). Callers
/// test it before any other per-call work so the flag-unset path does
/// exactly what it did before this change.
pub(crate) fn channel_enabled(ch: Channel) -> bool {
    channel_on(ch)
}

/// Decide (and count the fallbacks of) one target call of `ch` with `rows`
/// rows. `None` when the channel is off (not a target: nothing counted).
pub(crate) fn plan(ch: Channel, rows: usize) -> Option<Decision> {
    if !channel_on(ch) {
        return None;
    }
    let c = config()?;
    let d = decide(rows, c.rows, unsafe { ds_dg_capturing() } != 0, DISABLED.load(Relaxed));
    match d {
        Decision::Fuse => {}
        Decision::FallbackRows => {
            FALLBACK_ROWS[ch as usize].fetch_add(1, Relaxed);
        }
        Decision::FallbackOther => {
            FALLBACK_OTHER[ch as usize].fetch_add(1, Relaxed);
        }
    }
    Some(d)
}

/// Stage 2, the pure part of the per-layer collect decision: `plan` is the
/// channel's decision for the layer's rows (`None`: channel off). The collect
/// fuses only in a layer whose staging fused (its hop chain is what orders
/// the collect landing's reuse, and the peer's first pass behind the staging
/// poller) and that has no host-published (CPU expert) rows.
pub(crate) fn collect_decision(plan: Option<Decision>, staging_fused: bool, host_rows: bool) -> Option<Decision> {
    match plan? {
        Decision::Fuse if staging_fused && !host_rows => Some(Decision::Fuse),
        Decision::Fuse => Some(Decision::FallbackOther),
        other => Some(other),
    }
}

/// Decide (and count) the collect of one resident decode layer that has peer
/// rows. `None` when the channel is off.
pub(crate) fn plan_collect(rows: usize, staging_fused: bool, host_rows: bool) -> Option<Decision> {
    let planned = plan(Channel::Collect, rows)?;
    let d = collect_decision(Some(planned), staging_fused, host_rows);
    if planned == Decision::Fuse && d != Some(Decision::Fuse) {
        fallback_other(Channel::Collect);
    }
    d
}

/// Whether a resident decode layer may skip every `done` pair of its peer
/// link (the inner explicit end, the inner `PeerWork` drop, the outer
/// `PeerWork` drop) on its success path: only when the staging AND the
/// collect fused. Then nothing on the owner needs the peer's position: the
/// peer read only its staging landing (released by the collect chain) and
/// wrote only its persistent output and the owner's collect landing (read
/// after the poller). A layer with no peer rows, a collect fallback or a
/// staging fallback keeps all of them.
pub(crate) fn skip_done_pairs(staging_fused: bool, collect: Option<Decision>) -> bool {
    staging_fused && collect == Some(Decision::Fuse)
}

/// `WW_HOP_FUSION_COLLECT=direct` is booted.
pub(crate) fn collect_direct() -> bool {
    config().is_some_and(|c| c.channels.collect && c.collect_mode == CollectMode::Direct)
}

/// The owner's collect landing (direct mode: the peer's expert passes store
/// into it) when it holds `rows` fp32 hidden rows; null otherwise.
pub(crate) fn collect_landing(owner: i32, rows: usize) -> *mut f32 {
    let bytes = (rows * HIDDEN * size_of::<f32>()) as u64;
    unsafe {
        if ds_hop_capacity(owner, KIND_COLLECT) < bytes {
            return std::ptr::null_mut();
        }
        ds_hop_landing(owner, KIND_COLLECT).cast()
    }
}

/// `WW_HOP_FUSION_STAGING=direct` is booted (with `staging`).
pub(crate) fn staging_direct() -> bool {
    config().is_some_and(|c| c.channels.staging && c.staging_producer == Producer::Direct)
}

/// `WW_HOP_FUSION_TP_INPUT=direct` is booted (with `tp`).
pub(crate) fn tp_input_direct() -> bool {
    config().is_some_and(|c| c.channels.tp && c.tp_input_producer == Producer::Direct)
}

/// Byte offset of `x` in the staging landing for `rows` rows: the packed
/// routes (rows x TOP_K x 2 fp32) rounded up to 256 bytes, exactly as
/// `ds_moe_peer_stage_fused` / `_direct` compute it from `count`.
pub(crate) fn staging_x_offset(rows: usize) -> usize {
    (rows * TOP_K * 2 * size_of::<f32>()).div_ceil(256) * 256
}

/// Pure: whether a producer may store a hop payload of `rows` rows into the
/// landing now (the same rules as `decide` for a fused call: off when
/// disabled, capturing, or above the row bound) and the landing holds it.
pub(crate) fn direct_target_ok(rows: usize, bound: usize, capturing: bool, disabled: bool, fits: bool) -> bool {
    rows > 0 && fits && decide(rows, bound, capturing, disabled) == Decision::Fuse
}

/// The peer's staging landing for a decode layer's routes (offset 0), when
/// `WW_HOP_FUSION_STAGING=direct` may store `rows` rows; null otherwise.
/// Nothing counted (the layer's `plan` counts).
pub(crate) fn staging_routes_target(peer: i32, rows: usize) -> *mut f32 {
    staging_target(peer, rows, 0)
}

/// The x region of the peer's staging landing (`staging_x_offset(rows)`), for
/// the FFN-input producer of a decode layer; null when not allowed now or
/// above `WW_HOP_FUSION_STAGING_X_ROWS` (that layer pushes `x`).
pub(crate) fn staging_x_target(peer: i32, rows: usize) -> *mut f32 {
    if config().and_then(|c| c.staging_x_rows).is_some_and(|cap| rows > cap) {
        return std::ptr::null_mut();
    }
    staging_target(peer, rows, staging_x_offset(rows))
}

fn staging_target(peer: i32, rows: usize, offset: usize) -> *mut f32 {
    let Some(c) = config() else { return std::ptr::null_mut() };
    if !staging_direct() {
        return std::ptr::null_mut();
    }
    let end = (staging_x_offset(rows) + rows * HIDDEN * size_of::<f32>()) as u64;
    let fits = unsafe { ds_hop_capacity(peer, KIND_STAGING) } >= end;
    if !direct_target_ok(rows, c.rows, unsafe { ds_dg_capturing() } != 0, DISABLED.load(Relaxed), fits) {
        return std::ptr::null_mut();
    }
    let base = ds_hop_landing(peer, KIND_STAGING);
    if base.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { base.cast::<u8>().add(offset).cast() }
}

/// The peer's TP-input landing for a fused `rows x cols` input, when
/// `WW_HOP_FUSION_TP_INPUT=direct` may store it now; null otherwise.
pub(crate) fn tp_input_target(peer: i32, rows: usize, cols: usize) -> *mut f32 {
    let Some(c) = config() else { return std::ptr::null_mut() };
    if !tp_input_direct() || cols > TP_MAX_COLS {
        return std::ptr::null_mut();
    }
    let fits = unsafe { ds_hop_capacity(peer, KIND_TP_IN) } >= (rows * cols * size_of::<f32>()) as u64;
    if !direct_target_ok(rows, c.rows, unsafe { ds_dg_capturing() } != 0, DISABLED.load(Relaxed), fits) {
        return std::ptr::null_mut();
    }
    ds_hop_landing(peer, KIND_TP_IN).cast()
}

/// What a direct producer stored: the local buffer it also wrote (`ptr`),
/// its rows (and width), on which device, for which layer/kind. The consumer
/// call takes the record (always, whatever it decides) and uses the direct
/// path only on an exact match; anything else pushes. Process-wide state of
/// the single decode-issuing thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DirectRecord {
    pub device: i32,
    /// Backbone layer (staging) or input width (TP input).
    pub key: usize,
    pub ptr: usize,
    pub rows: usize,
}

thread_local! {
    static DIRECT: std::cell::Cell<[Option<DirectRecord>; 2]> = const { std::cell::Cell::new([None, None]) };
}

/// Record slots.
pub(crate) const DIRECT_STAGING_X: usize = 0;
pub(crate) const DIRECT_TP_INPUT: usize = 1;

/// A producer ran for `slot`: `record` is what it stored remotely, `None`
/// when it did not (it must still call this, so a stale record never
/// survives a producer that stored nothing).
pub(crate) fn note_direct(slot: usize, record: Option<DirectRecord>) {
    DIRECT.with(|d| {
        let mut v = d.get();
        v[slot] = record;
        d.set(v);
    });
}

/// The consumer of `slot`: takes the record (it is gone afterwards) and
/// returns whether it matches `want` exactly.
pub(crate) fn take_direct(slot: usize, want: DirectRecord) -> bool {
    DIRECT.with(|d| {
        let mut v = d.get();
        let had = v[slot].take();
        d.set(v);
        had == Some(want)
    })
}

/// Drop the record of one slot (whatever it holds).
pub(crate) fn clear_direct_slot(slot: usize) {
    DIRECT.with(|d| {
        let mut v = d.get();
        v[slot] = None;
        d.set(v);
    });
}

/// Clears a record slot when dropped: held by the producer's caller from the
/// record to the end of the consumer call it was made for, so the record
/// cannot outlive that call on any path (success, `?` error before the
/// consumer took it, or a dispatch that never reached the consumer).
pub(crate) struct DirectSlotGuard(pub(crate) usize);
impl Drop for DirectSlotGuard {
    fn drop(&mut self) {
        clear_direct_slot(self.0);
    }
}

/// Step start: no record crosses a step boundary, and the step's waits get a
/// fresh abort epoch (`begin_abort_epoch`).
pub(crate) fn clear_direct() {
    DIRECT.with(|d| d.set([None, None]));
    begin_abort_epoch();
}

/// Review F1 (docs/notes/code-review-native-2026-12-13.md): a wait that
/// times out marks its device's abort word with the step's epoch, and every
/// later wait of that step on that device stops at once instead of spinning
/// its own `WW_HOP_FUSION_TIMEOUT_MS`. A new epoch per step keeps an abort
/// inside its step. Host only (no launch, no sync): the waits enqueued after
/// this call carry the new epoch. A no-op without hop fusion.
pub(crate) fn begin_abort_epoch() {
    if config().is_some() {
        ds_hop_step_begin();
    }
}

pub(crate) fn staging_direct_done(x_direct: bool) {
    if x_direct {
        STAGING_DIRECT.fetch_add(1, Relaxed);
    } else {
        STAGING_DIRECT_X_PUSH.fetch_add(1, Relaxed);
    }
}

pub(crate) fn tp_input_direct_done() {
    TP_INPUT_DIRECT.fetch_add(1, Relaxed);
}

pub(crate) fn fused(ch: Channel) {
    FUSED[ch as usize].fetch_add(1, Relaxed);
}

pub(crate) fn fallback_other(ch: Channel) {
    FALLBACK_OTHER[ch as usize].fetch_add(1, Relaxed);
}

pub(crate) fn tp_other_shape() {
    if channel_on(Channel::Tp) {
        TP_OTHER_SHAPES.fetch_add(1, Relaxed);
    }
}

/// Any error on a fused path: no further call is fused in this process.
pub(crate) fn disable(why: &str) {
    if !DISABLED.swap(true, Relaxed) && config().is_some() {
        eprintln!("hop fusion: disabled for the process ({why})");
    }
}

/// Joins the primary's hop side stream into its legacy stream on drop (the
/// staging push read the arena input `x` there). Held by `forward_resident`
/// from the fused staging to its return, on every path.
pub(crate) struct SideJoin(pub(crate) i32);
impl Drop for SideJoin {
    fn drop(&mut self) {
        let rc = unsafe { ds_hop_join_side(self.0) };
        if rc != 0 {
            // The native side drained the side stream; the next CUDA call fails the step.
            disable(&format!("side-stream join failed ({rc})"));
        }
    }
}

/// Where a decode step's timeout check runs (`decode_group`, src/model.rs).
/// Both read the pinned status pages; neither adds a host synchronization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepCheck {
    /// Right after the target forward was enqueued, before any read-back: the
    /// fast failure. It sees a timeout of a poller that ended before the
    /// forward's last host wait (layer 39's route read-back). A poller queued
    /// after that wait (layer 39's collect, the peer's last waits) may still
    /// be spinning: a poller writes its count only when its bound expires.
    Early,
    /// After the group's results were read back (`finish_decode`), before
    /// `step_batch` returns them to the scheduler, which streams only after
    /// that. The read-back is ordered after every poller of the step on both
    /// devices: each consumer waits on its legacy stream, and the
    /// tensor-parallel head reads both devices' last layer. A timeout anywhere
    /// in the step is therefore counted by now and fails this step, never the
    /// next one (review R1, docs/notes/code-review-runtime-2026-12-13.md).
    Late,
}

/// A poller timeout recorded on either GPU since the last check fails the
/// current step and turns fusion off for the process. Each timeout fails
/// exactly one step: the one whose early or late check first sees it, which
/// is the step it happened in (`StepCheck`).
pub(crate) fn check_step(at: StepCheck) -> Result<()> {
    if config().is_none() {
        return Ok(());
    }
    let mut out = [0u64; 5];
    if unsafe { ds_hop_counters(out.as_mut_ptr()) } != 0 {
        return Ok(());
    }
    judge(&SEEN_TIMEOUTS, &out, at).inspect_err(|_| disable("poller timeout"))
}

/// `check_step`'s decision over one read of the counters (the
/// `ds_hop_counters` layout: total timeouts, refused waits, last kind / seq /
/// observed flag). A total above `seen` is new: it is recorded and reported.
pub(crate) fn judge(seen: &AtomicU64, out: &[u64; 5], at: StepCheck) -> Result<()> {
    if out[0] > seen.load(Relaxed) {
        seen.store(out[0], Relaxed);
        let when = match at {
            StepCheck::Early => "",
            StepCheck::Late => ", found after the read-back",
        };
        bail!(
            "hop fusion: poller timeout (kind {}, waited for seq {}, flag held {}{when}); step failed, fusion disabled",
            out[2],
            out[3],
            out[4]
        );
    }
    Ok(())
}

fn env(name: &str) -> Option<String> {
    crate::env::var(name).ok()
}

/// Boot: parse, refuse, size and allocate (once per process; later runtimes
/// in the same process, i.e. tests, reuse the first configuration).
pub(crate) fn init(devices: [i32; 2], tp_dense: bool) -> Result<()> {
    if CONFIG.get().is_some() {
        return Ok(());
    }
    let requested = parse_channels(env("WW_HOP_FUSION").as_deref())?;
    let mode = parse_mode(env("WW_HOP_FUSION_MODE").as_deref())?;
    let timeout_ms = parse_timeout_ms(env("WW_HOP_FUSION_TIMEOUT_MS").as_deref())?;
    let collect_mode = parse_collect_mode(env("WW_HOP_FUSION_COLLECT").as_deref())?;
    let staging_producer = parse_producer("WW_HOP_FUSION_STAGING", env("WW_HOP_FUSION_STAGING").as_deref())?;
    let tp_input_producer = parse_producer("WW_HOP_FUSION_TP_INPUT", env("WW_HOP_FUSION_TP_INPUT").as_deref())?;
    let staging_x_rows = parse_staging_x_rows(env("WW_HOP_FUSION_STAGING_X_ROWS").as_deref())?;
    let rows_override = parse_rows(env("WW_HOP_FUSION_ROWS").as_deref())?;
    if !requested.any() {
        let _ = CONFIG.set(None);
        return Ok(());
    }
    if let Some(why) = refusal(env) {
        eprintln!("hop fusion: off ({why})");
        let _ = CONFIG.set(None);
        return Ok(());
    }
    let mut channels = requested;
    let expert_parallel = env("WW_EXPERT_PARALLEL").as_deref() == Some("1")
        && env("WW_EXPERT_STAGED").as_deref() != Some("0");
    if channels.staging && !expert_parallel {
        eprintln!("hop fusion: staging inert (needs WW_EXPERT_PARALLEL=1 with staged experts)");
        channels.staging = false;
    }
    if channels.collect && !channels.staging {
        eprintln!("hop fusion: collect inert (needs staging: the staging hop chain orders the collect landing's reuse)");
        channels.collect = false;
    }
    if channels.tp && !tp_dense {
        eprintln!("hop fusion: tp inert (needs WW_TP_DENSE=1)");
        channels.tp = false;
    }
    if !channels.any() || devices[0] == devices[1] {
        let _ = CONFIG.set(None);
        return Ok(());
    }
    let rows = match rows_override {
        Some(r) => r,
        None => {
            let multi = crate::model::spec_k()?;
            let solo = crate::model::spec_width::SpecWidth::configured(multi)?.solo;
            let max_seqs = match env("WW_MAX_SEQS") {
                Some(v) => v.trim().parse().context("WW_MAX_SEQS must be an integer")?,
                None => 6,
            };
            row_bound(max_seqs, multi, solo)
        }
    };
    let caps = capacities(channels, rows);
    let timing = env("WW_STEP_TIMING").as_deref() == Some("1");
    let rc = unsafe {
        ds_hop_init(
            devices[0],
            devices[1],
            caps.as_ptr(),
            timeout_ms * 1_000_000,
            i32::from(mode == Mode::Flag),
            i32::from(timing),
            1,
        )
    };
    if rc != 0 {
        let what = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(rc)) }.to_string_lossy();
        eprintln!("hop fusion: off (boot setup or canary failed: {what})");
        let _ = CONFIG.set(None);
        return Ok(());
    }
    let mib = caps.iter().sum::<u64>() as f64 / (1 << 20) as f64;
    let collect_mib = caps[KIND_COLLECT as usize] as f64 / (1 << 20) as f64;
    let direct = [
        (channels.staging && staging_producer == Producer::Direct).then(|| match staging_x_rows {
            Some(cap) => format!("staging (x up to {cap} rows)"),
            None => "staging".to_string(),
        }),
        (channels.tp && tp_input_producer == Producer::Direct).then(|| "tp input".to_string()),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    eprintln!(
        "hop fusion: {} (mode {}, rows <= {rows}, landing {mib:.1} MiB per GPU{}{}, spin bound {timeout_ms} ms)",
        channels.names(),
        match mode {
            Mode::Flag => "flag",
            Mode::Event => "event",
        },
        if direct.is_empty() { String::new() } else { format!(", direct {}", direct.join(" + ")) },
        if channels.collect {
            format!(
                " incl. collect {collect_mib:.1} MiB, collect {}",
                match collect_mode {
                    CollectMode::Push => "push",
                    CollectMode::Direct => "direct",
                }
            )
        } else {
            String::new()
        }
    );
    let _ = CONFIG.set(Some(Config {
        channels,
        mode,
        rows,
        timeout_ms,
        collect_mode,
        staging_producer,
        tp_input_producer,
        staging_x_rows,
    }));
    Ok(())
}

/// `/metrics` fields (flattened); present only when fusion is on.
#[derive(Clone, Default, Debug, serde::Serialize)]
pub(crate) struct Stats {
    pub hop_fusion_enabled: u64,
    pub hop_fusion_staging_fused: u64,
    pub hop_fusion_staging_fallback_rows: u64,
    pub hop_fusion_staging_fallback_other: u64,
    pub hop_fusion_tp_fused: u64,
    pub hop_fusion_tp_fallback_rows: u64,
    pub hop_fusion_tp_fallback_other: u64,
    pub hop_fusion_tp_other_shapes: u64,
    pub hop_fusion_collect_fused: u64,
    pub hop_fusion_collect_fallback_rows: u64,
    pub hop_fusion_collect_fallback_other: u64,
    /// `WW_HOP_FUSION_STAGING=direct`: fused layers with routes and `x`
    /// stored by their producers / with direct routes and a pushed `x`.
    pub hop_fusion_staging_direct: u64,
    pub hop_fusion_staging_direct_x_push: u64,
    /// `WW_HOP_FUSION_TP_INPUT=direct`: fused TP calls with a direct input.
    pub hop_fusion_tp_input_direct: u64,
    pub hop_fusion_timeouts: u64,
    /// Waits stopped by the abort word after a timeout earlier in the same
    /// step on the same device (review F1; once per CTA for a folded spin).
    /// Not a failure of its own: the timeout before it failed that step.
    pub hop_fusion_aborts: u64,
    /// Waits refused because no producer was enqueued (must stay 0).
    pub hop_fusion_order_violations: u64,
    /// `WW_STEP_TIMING=1` and flag mode: poller wait totals (GPU-measured).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_staging_wait_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_staging_waits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_tp_wait_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_tp_waits: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_collect_wait_us: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hop_fusion_collect_waits: Option<u64>,
}

pub(crate) fn stats() -> Option<Stats> {
    let c = config()?;
    let mut out = [0u64; 5];
    unsafe { ds_hop_counters(out.as_mut_ptr()) };
    let wait = |kinds: &[i32]| {
        let (mut ns, mut n) = (0u64, 0u64);
        for &k in kinds {
            let (mut a, mut b) = (0u64, 0u64);
            unsafe { ds_hop_wait_stats(k, &mut a, &mut b) };
            ns += a;
            n += b;
        }
        (ns as f64 / 1e3, n)
    };
    let timing = c.mode == Mode::Flag && env("WW_STEP_TIMING").as_deref() == Some("1");
    let (staging_us, staging_n) = wait(&[KIND_STAGING]);
    let (tp_us, tp_n) = wait(&[KIND_TP_IN, KIND_TP_RET]);
    let (collect_us, collect_n) = wait(&[KIND_COLLECT]);
    let get = |a: &[AtomicU64; 3], i: usize| a[i].load(Relaxed);
    Some(Stats {
        hop_fusion_enabled: u64::from(!DISABLED.load(Relaxed)),
        hop_fusion_staging_fused: get(&FUSED, 0),
        hop_fusion_staging_fallback_rows: get(&FALLBACK_ROWS, 0),
        hop_fusion_staging_fallback_other: get(&FALLBACK_OTHER, 0),
        hop_fusion_tp_fused: get(&FUSED, 1),
        hop_fusion_tp_fallback_rows: get(&FALLBACK_ROWS, 1),
        hop_fusion_tp_fallback_other: get(&FALLBACK_OTHER, 1),
        hop_fusion_tp_other_shapes: TP_OTHER_SHAPES.load(Relaxed),
        hop_fusion_collect_fused: get(&FUSED, 2),
        hop_fusion_collect_fallback_rows: get(&FALLBACK_ROWS, 2),
        hop_fusion_collect_fallback_other: get(&FALLBACK_OTHER, 2),
        hop_fusion_staging_direct: STAGING_DIRECT.load(Relaxed),
        hop_fusion_staging_direct_x_push: STAGING_DIRECT_X_PUSH.load(Relaxed),
        hop_fusion_tp_input_direct: TP_INPUT_DIRECT.load(Relaxed),
        hop_fusion_timeouts: out[0],
        hop_fusion_aborts: ds_hop_aborts(),
        hop_fusion_order_violations: out[1],
        hop_fusion_staging_wait_us: timing.then_some(staging_us),
        hop_fusion_staging_waits: timing.then_some(staging_n),
        hop_fusion_tp_wait_us: timing.then_some(tp_us),
        hop_fusion_tp_waits: timing.then_some(tp_n),
        hop_fusion_collect_wait_us: timing.then_some(collect_us),
        hop_fusion_collect_waits: timing.then_some(collect_n),
    })
}

/// The ignored two-GPU identity tests (`moe.rs`, `parallel_dense.rs`) boot
/// the native hop state directly; it is process-global, so they serialize.
#[cfg(test)]
pub(crate) static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) mod test_ffi {
    use std::ffi::c_void;
    unsafe extern "C" {
        pub fn ds_hop_init(
            d0: i32,
            d1: i32,
            capacity: *const u64,
            timeout_ns: u64,
            flag_mode: i32,
            timing: i32,
            canary: i32,
        ) -> i32;
        pub fn ds_hop_shutdown();
        pub safe fn ds_hop_landing(consumer: i32, kind: i32) -> *mut c_void;
        pub safe fn ds_hop_test_skip_next_wait(kind: i32);
        pub fn ds_hop_test_skipped_waits() -> u64;
        pub safe fn ds_hop_test_stall_wait(kind: i32, after: u64);
        pub safe fn ds_hop_test_stalled_waits() -> u64;
        pub safe fn ds_hop_test_seq(consumer: i32, kind: i32) -> u64;
        pub fn ds_hop_debug_spin(device: i32, ns: u64) -> i32;
        pub fn ds_hop_join_side(producer: i32) -> i32;
        pub fn ds_hop_counters(out: *mut u64) -> i32;
        pub safe fn ds_hop_step_begin();
        pub safe fn ds_hop_aborts() -> u64;
        pub fn ds_hop_test_stale_waits(consumer: i32, kind: i32, pollers: i32, spinners: i32, ctas: i32) -> i32;
    }
}

/// Review F1, mirrored from `hop_poll_kernel` / `fuse_spin_cta` for the CPU
/// tests (the native code is the one that runs): one device's abort word and
/// the step epoch the host hands to every wait.
#[cfg(test)]
#[derive(Default)]
struct AbortModel {
    /// The device word: 0 at boot, else the epoch of the step that timed out.
    word: u64,
    /// The host's current epoch (`ds_hop_step_begin`; starts at 1).
    epoch: u32,
}

/// `WW_HOP_ABORT_AFTER_NS` (native/decode_fuse.cuh): a wait reads the abort
/// word only after spinning this long.
#[cfg(test)]
const ABORT_AFTER_NS: u64 = 100_000;

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitEnd {
    Seen,
    TimedOut,
    Aborted,
}

#[cfg(test)]
impl AbortModel {
    fn new() -> Self {
        Self { word: 0, epoch: 1 }
    }
    fn step_begin(&mut self) {
        self.epoch = self.epoch.wrapping_add(1).max(1);
    }
    /// One wait for `want` with the flag published at `publish_ns` (`None`:
    /// never), polling every `poll_ns`: the kernel's loop (the abort word is
    /// read only after `ABORT_AFTER_NS`). Returns how it ended and the
    /// simulated time it spun.
    fn wait(&mut self, want: u64, flag: u64, publish_ns: Option<u64>, timeout_ns: u64, poll_ns: u64) -> (WaitEnd, u64) {
        let epoch = u64::from(self.epoch);
        let mut t = 0u64;
        let mut v = if publish_ns == Some(0) { want } else { flag };
        while !reached(v, want) {
            if t > ABORT_AFTER_NS && self.word == epoch {
                return (WaitEnd::Aborted, t);
            }
            if t > timeout_ns {
                self.word = epoch;
                return (WaitEnd::TimedOut, t);
            }
            t += poll_ns;
            if publish_ns.is_some_and(|p| t >= p) {
                v = want;
            }
        }
        (WaitEnd::Seen, t)
    }
}

/// Host-side sequence bookkeeping, mirrored from `native/hop.cu` for the CPU
/// tests (the native code is the one that runs): per channel the last
/// sequence number handed to a producer and the one a wait may consume.
#[cfg(test)]
#[derive(Default)]
struct SeqBook {
    seq: u64,
    pending: u64,
    violations: u64,
}

#[cfg(test)]
impl SeqBook {
    /// A producer was enqueued successfully: the next number, never reused.
    fn produce(&mut self) -> Option<u64> {
        if self.pending != 0 {
            self.violations += 1;
            return None;
        }
        self.seq += 1;
        self.pending = self.seq;
        Some(self.seq)
    }
    /// The consumer's wait: only after a producer, for exactly its number.
    fn consume(&mut self) -> Option<u64> {
        if self.pending == 0 {
            self.violations += 1;
            return None;
        }
        Some(std::mem::take(&mut self.pending))
    }
}

/// The poller's condition (`hop_reached`): cyclic `>=` on u64.
#[cfg(test)]
fn reached(flag: u64, want: u64) -> bool {
    (flag.wrapping_sub(want) as i64) >= 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hop_fusion_flag_parses_lists_and_rejects_others() {
        assert_eq!(parse_channels(None).unwrap(), Channels::default());
        assert_eq!(parse_channels(Some("")).unwrap(), Channels::default());
        assert_eq!(parse_channels(Some("  ")).unwrap(), Channels::default());
        let c = parse_channels(Some("staging")).unwrap();
        assert!(c.staging && !c.tp && !c.collect);
        let c = parse_channels(Some("staging,tp")).unwrap();
        assert!(c.staging && c.tp && !c.collect);
        let c = parse_channels(Some(" tp , staging ,tp")).unwrap();
        assert!(c.staging && c.tp);
        assert_eq!(c.names(), "staging,tp");
        for bad in ["1", "0", "yes", "staging;tp", "staging,", "TP", "all"] {
            assert!(parse_channels(Some(bad)).is_err(), "{bad:?}");
        }
        // Stage 2 is built: `collect` is accepted, alone or with the others.
        let c = parse_channels(Some("staging,tp,collect")).unwrap();
        assert!(c.staging && c.tp && c.collect);
        assert_eq!(c.names(), "staging,tp,collect");
        let c = parse_channels(Some("collect")).unwrap();
        assert!(c.collect && !c.staging && !c.tp);
        assert!(parse_channels(Some("staging,collect,")).is_err());
        assert!(parse_channels(Some("Collect")).is_err());
    }

    #[test]
    fn hop_fusion_collect_mode_parses() {
        assert_eq!(parse_collect_mode(None).unwrap(), CollectMode::Push);
        assert_eq!(parse_collect_mode(Some("")).unwrap(), CollectMode::Push);
        assert_eq!(parse_collect_mode(Some("push")).unwrap(), CollectMode::Push);
        assert_eq!(parse_collect_mode(Some(" direct ")).unwrap(), CollectMode::Direct);
        for bad in ["1", "signal", "Push", "copy"] {
            assert!(parse_collect_mode(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn hop_fusion_direct_producer_modes_parse() {
        for name in ["WW_HOP_FUSION_STAGING", "WW_HOP_FUSION_TP_INPUT"] {
            assert_eq!(parse_producer(name, None).unwrap(), Producer::Push);
            assert_eq!(parse_producer(name, Some("")).unwrap(), Producer::Push);
            assert_eq!(parse_producer(name, Some("push")).unwrap(), Producer::Push);
            assert_eq!(parse_producer(name, Some(" direct ")).unwrap(), Producer::Direct);
            for bad in ["1", "signal", "Direct", "copy", "push,direct"] {
                let e = parse_producer(name, Some(bad)).unwrap_err().to_string();
                assert!(e.starts_with(name), "{e}");
            }
        }
        assert_eq!(parse_staging_x_rows(None).unwrap(), None);
        assert_eq!(parse_staging_x_rows(Some(" ")).unwrap(), None);
        assert_eq!(parse_staging_x_rows(Some("16")).unwrap(), Some(16));
        for bad in ["0", "129", "x", "-1"] {
            let e = parse_staging_x_rows(Some(bad)).unwrap_err().to_string();
            assert!(e.starts_with("WW_HOP_FUSION_STAGING_X_ROWS"), "{e}");
        }
    }

    #[test]
    fn hop_fusion_direct_staging_targets_and_records() {
        // The x offset is the routes region rounded to 256 bytes (as the
        // native staging computes it from `count = rows x 12`).
        for rows in 1..=MAX_ROWS {
            let count = rows * TOP_K * 2;
            assert_eq!(staging_x_offset(rows), (count * 4).div_ceil(256) * 256);
            assert_eq!(staging_x_offset(rows) % 256, 0);
            // The landing sized for the bound holds routes + x for any rows <= bound.
            let cap = capacities(Channels { staging: true, ..Channels::default() }, rows)[0] as usize;
            assert!(cap >= staging_x_offset(rows) + rows * HIDDEN * 4);
        }
        assert_eq!(staging_x_offset(10), 512);
        assert_eq!(staging_x_offset(48), 2304);
        // A producer may store only when the fused call could fuse: within
        // the bound, not capturing, not disabled, and the landing fits.
        assert!(direct_target_ok(10, 48, false, false, true));
        assert!(direct_target_ok(48, 48, false, false, true));
        assert!(!direct_target_ok(49, 48, false, false, true));
        assert!(!direct_target_ok(10, 48, true, false, true));
        assert!(!direct_target_ok(10, 48, false, true, true));
        assert!(!direct_target_ok(10, 48, false, false, false));
        assert!(!direct_target_ok(0, 48, false, false, true));
        // Unbooted process: never a target (the flag-unset path stores nothing).
        if config().is_none() {
            assert!(staging_x_target(1, 10).is_null() && staging_routes_target(1, 10).is_null());
            assert!(tp_input_target(1, 10, 1280).is_null());
            assert!(!staging_direct() && !tp_input_direct());
        }
        // Records: taken by the consumer whatever it decides; exact match only.
        let r = DirectRecord { device: 0, key: 7, ptr: 0x1000, rows: 10 };
        clear_direct();
        assert!(!take_direct(DIRECT_STAGING_X, r));
        note_direct(DIRECT_STAGING_X, Some(r));
        assert!(take_direct(DIRECT_STAGING_X, r));
        assert!(!take_direct(DIRECT_STAGING_X, r), "a record is consumed once");
        for other in [
            DirectRecord { device: 1, ..r },
            DirectRecord { key: 8, ..r },
            DirectRecord { ptr: 0x2000, ..r },
            DirectRecord { rows: 9, ..r },
        ] {
            note_direct(DIRECT_STAGING_X, Some(r));
            assert!(!take_direct(DIRECT_STAGING_X, other), "{other:?}");
            // A mismatch consumed it too: a later exact query fails.
            assert!(!take_direct(DIRECT_STAGING_X, r));
        }
        // A producer that stored nothing overwrites a stale record.
        note_direct(DIRECT_STAGING_X, Some(r));
        note_direct(DIRECT_STAGING_X, None);
        assert!(!take_direct(DIRECT_STAGING_X, r));
        // The slots are independent; the step start clears both.
        note_direct(DIRECT_STAGING_X, Some(r));
        note_direct(DIRECT_TP_INPUT, Some(DirectRecord { key: 1280, ..r }));
        assert!(!take_direct(DIRECT_TP_INPUT, r));
        assert!(take_direct(DIRECT_STAGING_X, r));
        note_direct(DIRECT_TP_INPUT, Some(r));
        clear_direct();
        assert!(!take_direct(DIRECT_TP_INPUT, r));
    }

    #[test]
    fn hop_fusion_tp_input_record_never_outlives_its_call() {
        // Review m1: the q norm's record must be gone after the `wq_b` call
        // whatever happened in it: an error before `ParallelDense::project`
        // took it (a `?` in `linear_dev`), a non-fused dispatch, or success.
        let r = DirectRecord { device: 1, key: 1280, ptr: 0x4000, rows: 8 };
        fn wq_b_call(r: DirectRecord, outcome: u8) -> anyhow::Result<()> {
            note_direct(DIRECT_TP_INPUT, Some(r));
            let guard = DirectSlotGuard(DIRECT_TP_INPUT);
            let result: anyhow::Result<()> = match outcome {
                0 => Err(anyhow::anyhow!("upload failed before project")),
                1 => Ok(()), // dispatched without reaching the TP project
                _ => {
                    assert!(take_direct(DIRECT_TP_INPUT, r));
                    Ok(())
                }
            };
            drop(guard);
            result?;
            Ok(())
        }
        clear_direct();
        // The other slot is untouched by the guard.
        note_direct(DIRECT_STAGING_X, Some(r));
        assert!(wq_b_call(r, 0).is_err());
        assert!(!take_direct(DIRECT_TP_INPUT, r), "record survived an error");
        assert!(wq_b_call(r, 1).is_ok());
        assert!(!take_direct(DIRECT_TP_INPUT, r), "record survived a non-fused call");
        assert!(wq_b_call(r, 2).is_ok());
        assert!(!take_direct(DIRECT_TP_INPUT, r));
        // Early return via `?` with the guard still alive (drop on unwind of scope).
        fn early(r: DirectRecord) -> anyhow::Result<()> {
            note_direct(DIRECT_TP_INPUT, Some(r));
            let _guard = DirectSlotGuard(DIRECT_TP_INPUT);
            Err(anyhow::anyhow!("error"))?;
            Ok(())
        }
        assert!(early(r).is_err());
        assert!(!take_direct(DIRECT_TP_INPUT, r));
        assert!(take_direct(DIRECT_STAGING_X, r));
    }

    #[test]
    fn hop_fusion_collect_decision_and_done_pairs() {
        use Decision::*;
        // Channel off: not a target, nothing skipped.
        assert_eq!(collect_decision(None, true, false), None);
        assert!(!skip_done_pairs(true, None));
        // Fused only behind a fused staging and without host-published rows.
        assert_eq!(collect_decision(Some(Fuse), true, false), Some(Fuse));
        assert_eq!(collect_decision(Some(Fuse), false, false), Some(FallbackOther));
        assert_eq!(collect_decision(Some(Fuse), true, true), Some(FallbackOther));
        // Rows above the landing (the staging fell back for the same rows) and
        // other fallbacks pass through.
        assert_eq!(collect_decision(Some(FallbackRows), false, false), Some(FallbackRows));
        assert_eq!(collect_decision(Some(FallbackOther), true, false), Some(FallbackOther));
        // The done pairs go only when both hops of the layer fused.
        assert!(skip_done_pairs(true, Some(Fuse)));
        for d in [None, Some(FallbackRows), Some(FallbackOther)] {
            assert!(!skip_done_pairs(true, d), "{d:?}");
        }
        assert!(!skip_done_pairs(false, Some(Fuse)));
        // The capacity rule of the landing: rows <= bound fuse, one more falls back.
        assert_eq!(collect_decision(Some(decide(48, 48, false, false)), true, false), Some(Fuse));
        assert_eq!(collect_decision(Some(decide(49, 48, false, false)), false, false), Some(FallbackRows));
    }

    #[test]
    fn hop_fusion_mode_timeout_and_rows_parse() {
        assert_eq!(parse_mode(None).unwrap(), Mode::Flag);
        assert_eq!(parse_mode(Some("flag")).unwrap(), Mode::Flag);
        assert_eq!(parse_mode(Some("event")).unwrap(), Mode::Event);
        assert!(parse_mode(Some("poll")).is_err());
        assert_eq!(parse_timeout_ms(None).unwrap(), 10_000);
        assert_eq!(parse_timeout_ms(Some("250")).unwrap(), 250);
        for bad in ["0", "-1", "x", "3600001"] {
            assert!(parse_timeout_ms(Some(bad)).is_err(), "{bad}");
        }
        assert_eq!(parse_rows(None).unwrap(), None);
        assert_eq!(parse_rows(Some("64")).unwrap(), Some(64));
        for bad in ["0", "129", "x"] {
            assert!(parse_rows(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn hop_fusion_row_bound_matches_the_design() {
        // Production: WW_MAX_SEQS=6, WW_SPEC_K=7, WW_SPEC_K_SOLO=9.
        assert_eq!(row_bound(6, 7, Some(9)), 48);
        // Solo wider than six sessions' share would be: one session wins.
        assert_eq!(row_bound(1, 7, Some(9)), 10);
        assert_eq!(row_bound(2, 7, Some(17)), 18);
        assert_eq!(row_bound(6, 7, None), 48);
        assert_eq!(row_bound(6, 0, None), 6); // no drafter: one row per session
        assert_eq!(row_bound(6, 17, None), 108);
        assert_eq!(row_bound(64, 17, None), MAX_ROWS);
    }

    #[test]
    fn hop_fusion_landings_are_sized_for_the_row_bound() {
        let both = Channels { staging: true, tp: true, collect: false };
        let caps = capacities(both, 48);
        // Routes (48 x 12 fp32 = 2304 B, rounded to 2304) + x (48 x 5120 fp32).
        assert_eq!(caps[0], 2304 + 48 * 5120 * 4);
        assert_eq!(caps[1], 48 * 8192 * 4);
        assert_eq!(caps[2], 48 * 16384 * 4);
        assert_eq!(caps[3], 0);
        // ~5.4 MiB per GPU for staging + TP at 48 rows.
        let mib = caps.iter().sum::<u64>() as f64 / (1 << 20) as f64;
        assert!((5.0..6.0).contains(&mib), "{mib}");
        // Stage 2: the collect landing holds every (token, route) row: 48 x 6
        // x 5120 fp32 = 5.625 MiB; all three stages ~11.1 MiB per GPU (the
        // design's 11.6 MiB includes gaps and canaries that were not built).
        let all = capacities(Channels { staging: true, tp: true, collect: true }, 48);
        assert_eq!(all[3], 48 * 6 * 5120 * 4);
        assert_eq!(all[3], 5_898_240);
        let mib = all.iter().sum::<u64>() as f64 / (1 << 20) as f64;
        assert!((11.0..11.2).contains(&mib), "{mib}");
        // The landing holds the widest collect of a fused layer: every route
        // of every token on the peer.
        for rows in 1..=MAX_ROWS {
            let c = capacities(Channels { collect: true, ..Channels::default() }, rows);
            assert!(c[3] as usize >= rows * TOP_K * HIDDEN * 4);
        }
        let staging = capacities(Channels { staging: true, ..Channels::default() }, 48);
        assert_eq!(staging[1] + staging[2], 0);
        // x starts 256-byte aligned after the routes for any row count.
        for rows in 1..=MAX_ROWS {
            let routes = (rows * TOP_K * 2 * 4).div_ceil(256) * 256;
            assert_eq!(routes % 256, 0);
            assert!(capacities(Channels { staging: true, ..Channels::default() }, rows)[0] as usize >= routes + rows * HIDDEN * 4);
        }
    }

    #[test]
    fn hop_fusion_capacity_fallback_decision() {
        assert_eq!(decide(48, 48, false, false), Decision::Fuse);
        assert_eq!(decide(1, 48, false, false), Decision::Fuse);
        assert_eq!(decide(49, 48, false, false), Decision::FallbackRows);
        assert_eq!(decide(128, 48, false, false), Decision::FallbackRows);
        assert_eq!(decide(8, 48, true, false), Decision::FallbackOther);
        assert_eq!(decide(8, 48, false, true), Decision::FallbackOther);
        // A disabled process never fuses, whatever the rows.
        assert_eq!(decide(200, 48, false, true), Decision::FallbackOther);
    }

    #[test]
    fn hop_fusion_refuses_unaudited_paths() {
        use std::collections::HashMap;
        let env = |pairs: &[(&str, &str)]| {
            let map: HashMap<String, String> =
                pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            move |k: &str| map.get(k).cloned()
        };
        assert_eq!(refusal(env(&[])), None);
        // Production-like values pass.
        let production = [
            ("WW_ASYNC_TRANSIENTS", "0"),
            ("WW_HOMES", "1"),
            ("WW_DECODE_TP", "0"),
            ("WW_PEER_OUTPUT_RING", "0"),
        ];
        assert_eq!(refusal(env(&production)), None);
        for (flag, bad) in [
            ("WW_DECODE_TP", "1"),
            ("WW_DECODE_PIPELINE", "1"),
            ("WW_HOMES_THREADS", "1"),
            ("WW_HOMES", "2"),
            ("WW_HOME", "0"),
            ("WW_CPU_EXPERTS", "1"),
            ("WW_SYNC_FREE", "1"),
            ("WW_MOE_CUDA_GRAPH", "1"),
            ("WW_DECODE_GRAPH", "1"),
            ("WW_PEER_OUTPUT_RING", "4"),
            ("WW_ASYNC_TRANSIENTS", "1"),
        ] {
            let why = refusal(env(&[(flag, bad)])).unwrap_or_default();
            assert!(why.starts_with(flag), "{flag}={bad}: {why:?}");
        }
    }

    #[test]
    fn hop_fusion_sequence_numbers_are_monotonic_and_waits_follow_producers() {
        let mut book = SeqBook::default();
        // A wait without a producer is refused (never enqueued).
        assert_eq!(book.consume(), None);
        assert_eq!(book.violations, 1);
        let mut last = 0;
        for _ in 0..1000 {
            let s = book.produce().unwrap();
            assert!(s > last);
            // A second producer before the wait is refused too.
            assert_eq!(book.produce(), None);
            assert_eq!(book.consume(), Some(s));
            last = s;
        }
        assert_eq!(book.violations, 1001);
        // A stale flag (an earlier number) never satisfies a later wait; the
        // flag holding the number or a later one does.
        assert!(!reached(last - 1, last));
        assert!(reached(last, last));
        assert!(reached(last + 1, last));
        assert!(!reached(0, 1)); // a zeroed (boot) flag never satisfies seq 1
        // Cyclic comparison: still right across the u64 wrap.
        assert!(reached(2, u64::MAX - 1));
        assert!(!reached(u64::MAX - 1, 2));
    }

    /// Review F1, CPU model of the abort word: in a step whose first wait
    /// times out, every later unpublished wait on the device stops within
    /// one poll, a wait whose flag is already there still passes, the
    /// sequence bookkeeping is unchanged (an aborted wait consumes its
    /// number like a timed-out one), and the next step's waits are not
    /// aborted by the earlier step's mark.
    #[test]
    fn hop_fusion_abort_word_ends_a_failed_step_within_one_poll() {
        const TIMEOUT: u64 = 10_000_000_000;
        const POLL: u64 = 256;
        let mut dev = AbortModel::new();
        let mut book = SeqBook::default();
        let mut flag = 0u64; // the last number a producer published
        let step = |dev: &mut AbortModel, book: &mut SeqBook, flag: &mut u64, published: &[bool]| {
            dev.step_begin();
            let mut ends = Vec::new();
            let mut spun = 0u64;
            for &p in published {
                let want = book.produce().unwrap();
                if p {
                    *flag = want;
                }
                assert_eq!(book.consume(), Some(want));
                let (end, t) = dev.wait(want, *flag, p.then_some(0), TIMEOUT, POLL);
                spun += t;
                ends.push(end);
            }
            (ends, spun)
        };
        // Healthy step: nothing aborts.
        let (ends, _) = step(&mut dev, &mut book, &mut flag, &[true; 6]);
        assert!(ends.iter().all(|e| *e == WaitEnd::Seen));
        // Ten unpublished waits: the first times out, the other nine stop
        // after ~100 us each (one poll past `ABORT_AFTER_NS`), not ten times
        // the bound.
        let (ends, spun) = step(&mut dev, &mut book, &mut flag, &[false; 10]);
        assert_eq!(ends[0], WaitEnd::TimedOut);
        assert!(ends[1..].iter().all(|e| *e == WaitEnd::Aborted), "{ends:?}");
        assert!(spun <= TIMEOUT + POLL + 9 * (ABORT_AFTER_NS + POLL), "spun {spun} ns");
        // Before `ABORT_AFTER_NS` the abort word is not read: a flag that
        // lands within 100 us after a timeout of the step is still seen.
        dev.step_begin();
        let want = book.produce().unwrap();
        assert_eq!(book.consume(), Some(want));
        assert_eq!(dev.wait(want, flag, None, TIMEOUT, POLL).0, WaitEnd::TimedOut);
        let want = book.produce().unwrap();
        assert_eq!(book.consume(), Some(want));
        assert_eq!(dev.wait(want, flag, Some(300 * POLL), TIMEOUT, POLL), (WaitEnd::Seen, 300 * POLL));
        // Mixed: after the timeout a published wait still passes (its flag is
        // read before the abort word), the unpublished ones abort.
        let (ends, _) = step(&mut dev, &mut book, &mut flag, &[false, true, false]);
        assert_eq!(ends, [WaitEnd::TimedOut, WaitEnd::Seen, WaitEnd::Aborted]);
        // The next step starts clean: a late producer is waited for normally.
        dev.step_begin();
        let want = book.produce().unwrap();
        assert_eq!(book.consume(), Some(want));
        assert_eq!(dev.wait(want, flag, Some(5 * POLL), TIMEOUT, POLL), (WaitEnd::Seen, 5 * POLL));
        assert_eq!(book.violations, 0);
        // The epoch never takes the boot value 0, also across the wrap.
        let mut wrap = AbortModel { word: 0, epoch: u32::MAX };
        wrap.step_begin();
        assert_eq!(wrap.epoch, 1);
    }

    /// Review of the F1 fix, finding 1 (docs/notes/
    /// native-timeouts-2026-12-13-review.md), with R1's step checks: a
    /// timeout in a middle layer is counted before the forward's last host
    /// wait, so the early check fails its step; the step's later waits on
    /// that device abort and write their counts after the early check. The
    /// step total `check_step` judges (`ds_hop_counters` out[0]) counts the
    /// timeouts only, so the next, healthy step passes. With the aborts added
    /// to that total (the F1 branch as written) the next step failed too.
    #[test]
    fn hop_fusion_aborts_never_fail_the_next_step() {
        const TIMEOUT: u64 = 10_000_000_000;
        const POLL: u64 = 256;
        // Per step: (waits before the last host wait, waits after it), and
        // whether the step's first wait loses its signal.
        let steps = [(false, 6usize, 2usize), (true, 6, 2), (false, 6, 2)];
        let run = |aborts_in_total: bool| -> Vec<bool> {
            let mut dev = AbortModel::new();
            let seen = AtomicU64::new(0);
            let (mut timeouts, mut aborts) = (0u64, 0u64);
            let page = |t: u64, a: u64| [if aborts_in_total { t + a } else { t }, 0, 0, 0, 0];
            let mut ok = Vec::new();
            for &(lost, early_waits, late_waits) in &steps {
                dev.step_begin();
                let mut ends = Vec::new();
                for i in 0..early_waits + late_waits {
                    let publish = if lost && i == 0 { None } else if lost { Some(u64::MAX) } else { Some(0) };
                    ends.push(dev.wait(1, 0, publish, TIMEOUT, POLL).0);
                }
                let count = |ends: &[WaitEnd]| {
                    (
                        ends.iter().filter(|e| **e == WaitEnd::TimedOut).count() as u64,
                        ends.iter().filter(|e| **e == WaitEnd::Aborted).count() as u64,
                    )
                };
                // Counted before the forward's last host wait: the early check.
                let (t, a) = count(&ends[..early_waits]);
                timeouts += t;
                aborts += a;
                let early = judge(&seen, &page(timeouts, aborts), StepCheck::Early);
                // The step's last pollers end after it (the read-back).
                let (t, a) = count(&ends[early_waits..]);
                timeouts += t;
                aborts += a;
                let step_ok = early.is_ok() && judge(&seen, &page(timeouts, aborts), StepCheck::Late).is_ok();
                ok.push(step_ok);
            }
            assert_eq!(aborts, 7, "every later wait of the failed step aborted");
            ok
        };
        assert_eq!(run(false), [true, false, true], "only the step with the lost signal fails");
        assert_eq!(run(true), [true, false, false], "aborts in the step total fail the next step");
    }

    /// Review F1 on the hardware: ten pollers wait for a number no producer
    /// publishes, with the production bound (10 s). The first times out, the
    /// other nine stop on the abort word (counted as aborts, not timeouts:
    /// review finding 1): the batch takes about one bound
    /// (< 15 s), not ten (~100 s). Then, in a new step, one poller and two
    /// spin-folded interleaves of four CTAs: the poller times out again (the
    /// earlier step's mark does not reach it), the eight CTAs abort. Run:
    /// `env -u SHELLOPTS bash tools/test_gpu.sh cuda_hop_timeout_aborts_the_step -- --nocapture`.
    #[test]
    #[ignore = "requires two peer-accessible inference GPUs (tools/test_gpu.sh)"]
    fn cuda_hop_timeout_aborts_the_step() -> Result<()> {
        use test_ffi::*;
        unsafe extern "C" {
            fn cudaSetDevice(device: i32) -> i32;
        }
        const BOUND_NS: u64 = 10_000_000_000;
        let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let caps = capacities(Channels { tp: true, ..Default::default() }, 48);
        anyhow::ensure!(unsafe { cudaSetDevice(0) } == 0, "cudaSetDevice");
        anyhow::ensure!(unsafe { ds_hop_init(0, 1, caps.as_ptr(), BOUND_NS, 1, 0, 1) } == 0, "ds_hop_init");
        let result = (|| -> Result<()> {
            let counters = || {
                let mut c = [0u64; 5];
                unsafe { ds_hop_counters(c.as_mut_ptr()) };
                (c[0], ds_hop_aborts())
            };
            ds_hop_step_begin();
            let started = std::time::Instant::now();
            anyhow::ensure!(unsafe { ds_hop_test_stale_waits(0, KIND_TP_RET, 10, 0, 1) } == 0, "stale pollers");
            let took = started.elapsed();
            let (timeouts, aborts) = counters();
            eprintln!("hop abort: 10 pollers in {took:?}, {timeouts} timed out, {aborts} aborted");
            anyhow::ensure!(took < std::time::Duration::from_secs(15), "10 timed-out pollers took {took:?} (bound 10 s each)");
            anyhow::ensure!(timeouts == 1 && aborts == 9, "timeouts {timeouts}, aborts {aborts}");
            ds_hop_step_begin();
            let started = std::time::Instant::now();
            anyhow::ensure!(unsafe { ds_hop_test_stale_waits(0, KIND_TP_RET, 1, 2, 4) } == 0, "stale poller + spinners");
            let took = started.elapsed();
            let (timeouts, aborts) = counters();
            eprintln!("hop abort: 1 poller + 2 x 4 spinning CTAs in {took:?}, {timeouts} timed out, {aborts} aborted");
            anyhow::ensure!(took >= std::time::Duration::from_secs(9), "the new step's first wait was aborted ({took:?})");
            anyhow::ensure!(took < std::time::Duration::from_secs(15), "spinners after a timeout took {took:?}");
            anyhow::ensure!(timeouts == 2 && aborts == 17, "timeouts {timeouts}, aborts {aborts}");
            Ok(())
        })();
        unsafe { ds_hop_shutdown() };
        result
    }
}
