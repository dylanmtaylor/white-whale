//! `DS4_UPLOAD_STREAM` (docs/upload-stream-2026-12-07.md; levers L1 and L1b of
//! docs/c1-next-levers-2026-12-06.md): the grouped decode attention's three
//! small per-layer H2D uploads (rotary angles, `FastTok` descriptors, window
//! pairs) go through a per-device ring of pinned host + persistent device
//! slots on a non-blocking copy stream (`native/upload.cu`), and the legacy
//! stream waits on the copy's event right before the consumer kernel instead
//! of running the copy itself.
//!
//! - unset, empty or `0`: off; every call path is the one before this change.
//! - `attn`: the three attention uploads.
//! - `attn,route`: also the router read-back D2H (`RouterRead`, `src/moe.rs`)
//!   on the copy stream after a `topk_done` event on the legacy stream.
//!
//! Anything else is a startup error. Refused (boot line, flag inert) with
//! decode graphs, two homes, per-home threads, CPU experts / sync-free MoE and
//! async transients. Applies only to resident decode (`!target_prefill`) and
//! never while a capture or side stream is installed on the issuing thread.
//! All of this runs on the single decode-issuing thread.
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

unsafe extern "C" {
    fn ds_upload_init(device: i32) -> i32;
    fn ds_upload_stage(device: i32, src: *const c_void, bytes: usize, dst: *mut *mut c_void, slot: *mut i32) -> i32;
    fn ds_upload_release(device: i32, slot: i32) -> i32;
    fn ds_upload_drain(device: i32) -> i32;
    fn ds_upload_counters(out: *mut u64);
    fn ds_upload_slot_bytes() -> usize;
    fn ds_upload_slots() -> i32;
    fn cudaGetErrorString(code: i32) -> *const std::ffi::c_char;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Mode {
    pub attn: bool,
    pub route: bool,
}

impl Mode {
    fn bits(self) -> u8 {
        u8::from(self.attn) | (u8::from(self.route) << 1)
    }
    #[cfg(test)]
    fn from_bits(b: u8) -> Self {
        Self { attn: b & 1 != 0, route: b & 2 != 0 }
    }
    fn names(self) -> &'static str {
        match (self.attn, self.route) {
            (true, true) => "attn,route",
            (true, false) => "attn",
            _ => "off",
        }
    }
}

/// `DS4_UPLOAD_STREAM`: unset, empty or `0` is off; `attn`; `attn,route`
/// (items trimmed, any order, no repeats). `route` needs `attn` (it shares
/// the copy stream, and the A/B arms are `attn` and `attn,route`).
pub(crate) fn parse(value: Option<&str>) -> Result<Mode> {
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty() && *t != "0") else {
        return Ok(Mode::default());
    };
    let mut m = Mode::default();
    for item in text.split(',').map(str::trim) {
        match item {
            "attn" if !m.attn => m.attn = true,
            "route" if !m.route => m.route = true,
            _ => bail!("DS4_UPLOAD_STREAM must be attn or attn,route (got {text:?})"),
        }
    }
    if !m.attn {
        bail!("DS4_UPLOAD_STREAM must be attn or attn,route (got {text:?})");
    }
    Ok(m)
}

/// Flags whose paths are not audited with the copy stream, and the values
/// that keep them off. The first violation leaves the flag off (boot line).
const REFUSED: &[(&str, &[&str], &str)] = &[
    ("DS4_DECODE_GRAPH", &["", "0"], "decode graphs keep their own fixed descriptor tables"),
    ("DS4_HOMES", &["", "1"], "two-home steps are not audited"),
    ("DS4_HOMES_THREADS", &["", "0"], "two issuing threads would share the ring"),
    ("DS4_CPU_EXPERTS", &["", "0"], "host threads publish into GPU work"),
    ("DS4_SYNC_FREE", &["", "0"], "host threads publish into GPU work"),
    ("DS4_ASYNC_TRANSIENTS", &["", "0"], "unaudited pool retirement of the copy-stream reader"),
];

pub(crate) fn refusal(get: impl Fn(&str) -> Option<String>) -> Option<String> {
    for &(flag, allowed, why) in REFUSED {
        if let Some(v) = get(flag) {
            if !allowed.contains(&v.as_str()) {
                return Some(format!("{flag}={v:?}: {why}"));
            }
        }
    }
    None
}

/// Booted mode bits (0 = off). Written once at boot (tests may override).
static MODE: AtomicU8 = AtomicU8::new(0);
static BOOTED: std::sync::Once = std::sync::Once::new();

/// The attention uploads go through the ring (cheap: one atomic load).
pub(crate) fn attn() -> bool {
    MODE.load(Relaxed) & 1 != 0
}

/// The router read-back goes through the copy stream.
pub(crate) fn route() -> bool {
    MODE.load(Relaxed) & 2 != 0
}

/// Boot: parse, refuse, allocate both devices' rings (once per process).
pub(crate) fn init(devices: [i32; 2]) -> Result<()> {
    let requested = parse(std::env::var("DS4_UPLOAD_STREAM").ok().as_deref())?;
    let mut result = Ok(());
    BOOTED.call_once(|| result = boot(devices, requested));
    result
}

fn boot(devices: [i32; 2], requested: Mode) -> Result<()> {
    if requested == Mode::default() {
        return Ok(());
    }
    if let Some(why) = refusal(|k| std::env::var(k).ok()) {
        eprintln!("upload stream: off ({why})");
        return Ok(());
    }
    enable(devices, requested)
}

/// Allocate the rings and publish `mode` (boot, and the ignored GPU tests).
pub(crate) fn enable(devices: [i32; 2], mode: Mode) -> Result<()> {
    for d in devices {
        let rc = unsafe { ds_upload_init(d) };
        if rc != 0 {
            let what = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(rc)) }.to_string_lossy();
            eprintln!("upload stream: off (ring setup failed on device {d}: {what})");
            MODE.store(0, Relaxed);
            return Ok(());
        }
    }
    let (slots, bytes) = unsafe { (ds_upload_slots() as usize, ds_upload_slot_bytes()) };
    eprintln!(
        "upload stream: {} (ring {slots} x {} KiB pinned + device per GPU, non-blocking copy stream)",
        mode.names(),
        bytes >> 10
    );
    MODE.store(mode.bits(), Relaxed);
    Ok(())
}

/// Ignored GPU tests: switch the mode of an already booted process.
#[cfg(test)]
pub(crate) fn set_mode_for_test(mode: Mode) {
    MODE.store(mode.bits(), Relaxed);
}

/// Runtime teardown: nothing of the ring is in flight afterwards.
pub(crate) fn drain(device: i32) {
    if MODE.load(Relaxed) != 0 {
        unsafe { ds_upload_drain(device) };
    }
}

/// A staged upload: the device address of the bytes in a ring slot, valid
/// for kernels enqueued on the legacy stream after `stage` returned. Dropping
/// it records the slot's `consumed` event on the legacy stream, so every
/// consumer must be enqueued before the drop (hold it like the `Dev` it
/// replaces).
pub(crate) struct Slot {
    device: i32,
    slot: i32,
    ptr: *mut c_void,
}

impl Slot {
    pub(crate) fn as_ptr(&self) -> *const f32 {
        self.ptr.cast_const().cast()
    }
}

#[cfg(test)]
thread_local! {
    /// Release attempts issued by `Slot`'s drop on this thread (unit tests).
    static RELEASE_ATTEMPTS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl Drop for Slot {
    fn drop(&mut self) {
        #[cfg(test)]
        RELEASE_ATTEMPTS.with(|n| n.set(n.get() + 1));
        let rc = unsafe { ds_upload_release(self.device, self.slot) };
        if rc != 0 {
            // The native side drained the legacy stream instead (the readers
            // are done); the next CUDA call reports the sticky error, if any.
            eprintln!("upload stream: releasing slot {} on device {} failed ({rc})", self.slot, self.device);
        }
    }
}

/// Stage `words` for the legacy stream of `device`. `None`: not taken (too
/// large for a slot, capture or side stream installed, or the next slot
/// still held by an unreleased `Slot`): use the legacy
/// upload (counted as a fallback by the native side).
pub(crate) fn stage(device: i32, words: &[f32]) -> Result<Option<Slot>> {
    let mut ptr = std::ptr::null_mut();
    let mut slot = -1;
    let rc = unsafe { ds_upload_stage(device, words.as_ptr().cast(), size_of_val(words), &mut ptr, &mut slot) };
    if rc != 0 {
        let what = unsafe { std::ffi::CStr::from_ptr(cudaGetErrorString(rc)) }.to_string_lossy();
        bail!("upload stream: staging {} bytes on device {device} failed: {what}", size_of_val(words));
    }
    // Lazy: a fallback (`slot` -1) builds no `Slot`, so its drop never calls
    // `ds_upload_release(-1)` (a no-op `cudaErrorInvalidValue` that only
    // logged a line per fallback).
    Ok((slot >= 0).then(|| Slot { device, slot, ptr }))
}

/// `/metrics` fields (flattened); present only when the flag is on.
#[derive(Clone, Default, Debug, serde::Serialize)]
pub(crate) struct Stats {
    /// H2D copies issued on the copy stream.
    pub upload_stream_uploads: u64,
    /// Legacy-stream waits on a copy's event (one per upload).
    pub upload_stream_waits: u64,
    /// Stages that found their host slot still being copied (the host waited).
    pub upload_stream_ring_stalls: u64,
    /// Uploads that took the legacy path (oversize, capture/side stream).
    pub upload_stream_fallbacks: u64,
    /// Router read-backs issued on the copy stream (`attn,route`).
    pub upload_stream_route_reads: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    if MODE.load(Relaxed) == 0 {
        return None;
    }
    let mut c = [0u64; 5];
    unsafe { ds_upload_counters(c.as_mut_ptr()) };
    Some(Stats {
        upload_stream_uploads: c[0],
        upload_stream_waits: c[1],
        upload_stream_ring_stalls: c[2],
        upload_stream_fallbacks: c[3],
        upload_stream_route_reads: c[4],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_stream_fallback_stage_attempts_no_release() {
        // Nothing booted (CPU test): the native stage takes the fallback
        // (`slot` -1, return 0) before any CUDA call.
        let before = RELEASE_ATTEMPTS.with(|n| n.get());
        for words in [&[1.0f32, 2.0][..], &[][..], &vec![0.0f32; (32 << 10) / 4 + 1][..]] {
            let staged = stage(0, words).expect("a fallback is not an error");
            assert!(staged.is_none(), "nothing is booted: every stage falls back");
            drop(staged);
        }
        assert_eq!(RELEASE_ATTEMPTS.with(|n| n.get()), before, "a fallback stage must not try to release a slot");
        // Positive control: a taken slot's drop does attempt the release
        // (device -1 is invalid, so the native side returns before any CUDA call).
        drop(Slot { device: -1, slot: 0, ptr: std::ptr::null_mut() });
        assert_eq!(RELEASE_ATTEMPTS.with(|n| n.get()), before + 1);
    }

    #[test]
    fn upload_stream_parses_only_attn_and_attn_route() {
        for off in [None, Some(""), Some("0"), Some("  ")] {
            assert_eq!(parse(off).unwrap(), Mode::default(), "{off:?}");
        }
        assert_eq!(parse(Some("attn")).unwrap(), Mode { attn: true, route: false });
        for both in ["attn,route", " route , attn "] {
            assert_eq!(parse(Some(both)).unwrap(), Mode { attn: true, route: true }, "{both}");
        }
        for bad in ["1", "route", "attn,", "attn,attn", "attn;route", "attn,route,x", "ATTN", "yes"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
        for m in [Mode::default(), Mode { attn: true, route: false }, Mode { attn: true, route: true }] {
            assert_eq!(Mode::from_bits(m.bits()), m);
        }
    }

    #[test]
    fn upload_stream_refuses_unaudited_paths() {
        let env = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| pairs.iter().find(|(f, _)| *f == k).map(|(_, v)| v.to_string())
        };
        assert_eq!(refusal(env(&[])), None);
        let production: &[(&str, &str)] =
            &[("DS4_DECODE_GRAPH", "0"), ("DS4_CPU_EXPERTS", "0"), ("DS4_HOMES", "1"), ("DS4_ASYNC_TRANSIENTS", "0")];
        assert_eq!(refusal(env(production)), None);
        for (flag, value) in [
            ("DS4_DECODE_GRAPH", "2"),
            ("DS4_HOMES", "2"),
            ("DS4_HOMES_THREADS", "1"),
            ("DS4_CPU_EXPERTS", "1"),
            ("DS4_SYNC_FREE", "1"),
            ("DS4_ASYNC_TRANSIENTS", "1"),
        ] {
            let pairs: &'static [(&'static str, &'static str)] = Box::leak(Box::new([(flag, value)]));
            assert!(refusal(env(pairs)).is_some_and(|r| r.starts_with(flag)), "{flag}={value}");
        }
    }

    /// The largest upload of a grouped decode layer at 128 rows fits a slot
    /// (wider verification batches fall back per upload, counted).
    #[test]
    fn upload_stream_slot_holds_a_128_row_layer() {
        const SLOT_BYTES: usize = 32 << 10; // native/upload.cu
        let rows = 128;
        let rotary = rows * crate::attention::rotary_row_floats() * size_of::<f32>();
        let fast_tok = rows * crate::attention::fast_tok_bytes();
        let pairs = rows * 2 * size_of::<u64>();
        assert_eq!(rotary, SLOT_BYTES);
        assert!(fast_tok <= SLOT_BYTES && pairs <= SLOT_BYTES);
        assert!((rows + 1) * crate::attention::rotary_row_floats() * size_of::<f32>() > SLOT_BYTES);
    }

    /// Protocol model of the native ring (`native/upload.cu`): one host
    /// thread stages uploads (each read by one legacy-stream consumer) and
    /// the legacy stream and the copy stream lag behind by arbitrary amounts.
    /// Checks, for every schedule: a consumer never runs before its copy
    /// (read after write), a copy never overwrites a device slot before the
    /// previous consumer of that slot ran (device write after read), the
    /// host never rewrites a pinned slot before its previous copy finished
    /// (host write after read), and the host stalls only when it is more than
    /// SLOTS uploads ahead of the copy stream.
    #[test]
    fn upload_stream_ring_bookkeeping_model() {
        const SLOTS: usize = 4;
        #[derive(Clone, Copy)]
        struct Use {
            copy_done: Option<usize>,
            consumer_done: Option<usize>,
        }
        // Event clocks: `copied[s]` / `consumed[s]` hold the use index of the
        // last record; the device "time" of an event is when that use's
        // operation completed.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for _ in 0..500 {
            let total = 40;
            let mut uses: Vec<Use> = vec![Use { copy_done: None, consumer_done: None }; total];
            let mut copied: [Option<usize>; SLOTS] = [None; SLOTS];
            let mut consumed: [Option<usize>; SLOTS] = [None; SLOTS];
            let mut host_slot_owner: [Option<usize>; SLOTS] = [None; SLOTS];
            let mut dev_slot_owner: [Option<usize>; SLOTS] = [None; SLOTS];
            let (mut next, mut issued, mut copies_run, mut consumers_run, mut t) = (0usize, 0usize, 0usize, 0usize, 0usize);
            let mut stalls = 0;
            // Pending device ops: copies wait on consumed[s] of the previous
            // use of the slot; consumers wait on copied of their own use.
            let mut copy_wait: Vec<Option<usize>> = vec![None; total];
            while consumers_run < total {
                t += 1;
                match rnd(3) {
                    0 if issued < total => {
                        let s = next;
                        // Host write after read: wait copied[s] (stall if not done).
                        if let Some(prev) = copied[s] {
                            if uses[prev].copy_done.is_none() {
                                stalls += 1;
                                assert!(issued >= copies_run + SLOTS, "stall with a free slot");
                                continue; // the host blocks until the copy runs
                            }
                        }
                        host_slot_owner[s] = Some(issued);
                        copy_wait[issued] = consumed[s];
                        copied[s] = Some(issued);
                        next = (s + 1) % SLOTS;
                        issued += 1;
                        // The consumer launch and the release follow on the
                        // host: consumed[s] now names this use.
                        consumed[s] = Some(issued - 1);
                    }
                    1 if copies_run < issued => {
                        let u = copies_run;
                        let s = u % SLOTS;
                        if let Some(w) = copy_wait[u] {
                            if uses[w].consumer_done.is_none() {
                                continue; // the copy stream waits
                            }
                        }
                        // Device write after read and host read: the pinned
                        // slot still holds this use's bytes.
                        assert_eq!(host_slot_owner[s], Some(u));
                        if let Some(prev) = dev_slot_owner[s] {
                            assert!(uses[prev].consumer_done.is_some(), "device slot overwritten under a reader");
                        }
                        dev_slot_owner[s] = Some(u);
                        uses[u].copy_done = Some(t);
                        copies_run += 1;
                    }
                    _ if consumers_run < issued => {
                        let u = consumers_run;
                        // The legacy stream waits copied (this use's record).
                        if uses[u].copy_done.is_none() {
                            continue;
                        }
                        assert_eq!(dev_slot_owner[u % SLOTS], Some(u), "consumer read another use's bytes");
                        uses[u].consumer_done = Some(t);
                        consumers_run += 1;
                    }
                    _ => {}
                }
            }
            let _ = stalls;
        }
    }
}
