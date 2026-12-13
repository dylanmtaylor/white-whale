//! `WW_DECODE_FUSE=<prep,hop,entry>` (docs/notes/planning-gap-round2-2026-12-13.md
//! §8): exact launch-fusion groups on the decode step's target forward.
//!
//! Each group joins adjacent same-stream launches into one kernel without
//! changing any arithmetic, its order or its data; only launch boundaries
//! move (native/decode_fuse.cuh has the kernels and the exactness argument):
//!
//! - `prep`: `prepare -> mx_project` (the projection rounds its FP32 input
//!   to BF16 per element itself; every plain packed MXFP8 projection);
//! - `hop`: the hop pollers fold into their consumers (the TP-input wait
//!   into the peer's first projection launch, the TP-return wait into the
//!   interleave, the collect wait into the first scatter) and the direct TP
//!   return's signal into the peer's split sum;
//! - `entry`: `mx_sum -> consumer` for the q norm, the router top-k and the
//!   two HC mix updates per layer (the last CTA of the sum runs the
//!   consumer's body).
//!
//! Unset or empty: off, and every launch is the one before this change.
//! Read once per decode step: [`arm`] reads the value (runtime cell, else
//! the boot environment) in the same window as `WW_PDL` (the target forward
//! of `Model::decode_group`; drafter, sampling tail and prompt chunks stay
//! outside) and arms the inference thread. A decode-graph recording keeps
//! every launch unfused (counted as a capture decline). Runtime-switchable:
//! pure dispatch, no state survives a step (the entry counters are
//! persistent, allocated at boot by [`init`], and zero between launches).
use anyhow::{bail, Result};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// Group bits (native/decode_fuse.cuh `WW_FUSE_*`).
pub(crate) const PREP: u32 = 1;
pub(crate) const HOP: u32 = 2;
pub(crate) const ENTRY: u32 = 4;
const NAMES: [(&str, u32); 3] = [("prep", PREP), ("hop", HOP), ("entry", ENTRY)];

/// `WW_DECODE_FUSE`: unset or empty is off; otherwise a comma list of
/// `prep`, `hop`, `entry` (whitespace around items ignored, repeats allowed).
/// Anything else is an error.
pub(crate) fn parse(value: Option<&str>) -> Result<u32> {
    let mut mask = 0;
    let Some(text) = value.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(0);
    };
    for item in text.split(',').map(str::trim) {
        match NAMES.iter().find(|(n, _)| *n == item) {
            Some((_, bit)) => mask |= bit,
            None => bail!("WW_DECODE_FUSE must be empty or a comma list of prep, hop, entry (got {item:?})"),
        }
    }
    Ok(mask)
}

/// The runtime registry's validator (a non-empty value).
pub(crate) fn valid(value: &str) -> bool {
    parse(Some(value)).is_ok()
}

/// The runtime registry's encoding: the boot reader's parse (the mask).
pub(crate) fn encode(value: Option<&str>) -> u64 {
    parse(value).map_or(0, u64::from)
}

/// `prep,hop,entry` order; empty for none.
pub(crate) fn names(mask: u32) -> String {
    NAMES.iter().filter(|(_, b)| mask & b != 0).map(|(n, _)| *n).collect::<Vec<_>>().join(",")
}

static BOOT: OnceLock<u32> = OnceLock::new();

fn boot() -> u32 {
    *BOOT.get_or_init(|| parse(crate::env::var("WW_DECODE_FUSE").ok().as_deref()).unwrap_or(0))
}

/// Validate `WW_DECODE_FUSE` at boot (an invalid value is a startup error)
/// and return the boot line when it is on.
pub(crate) fn configured() -> Result<Option<String>> {
    let mask = parse(crate::env::var("WW_DECODE_FUSE").ok().as_deref())?;
    let mask = *BOOT.get_or_init(|| mask);
    Ok((mask != 0).then(|| {
        format!("decode fuse: {} (exact launch-fusion groups on the decode step)", names(mask))
    }))
}

/// The groups in effect: the runtime cell, else the boot environment.
pub(crate) fn mask() -> u32 {
    match crate::runtime_flags::DECODE_FUSE.get() {
        Some(code) => (code as u32) & (PREP | HOP | ENTRY),
        None => boot(),
    }
}

/// Whether `group` is armed on this thread for the current decode step (a
/// caller that sizes something only for a fused launch asks first, so the
/// unarmed path is unchanged).
pub(crate) fn armed(group: u32) -> bool {
    (unsafe { ds_fuse_armed_mask() }) & group != 0
}

unsafe extern "C" {
    fn ds_fuse_armed_mask() -> u32;
    fn ds_fuse_init(device: i32) -> i32;
    fn ds_fuse_arm(mask: u32);
    fn ds_fuse_disarm(out: *mut u64);
    fn ds_fuse_totals(out: *mut u64);
    fn ds_fuse_tail_finish() -> i32;
    fn ds_fuse_tail_clear();
}

/// Boot, once per process and device, before any decode (warm-up included):
/// the entry sites' persistent counters and the fused kernels loaded on
/// both devices. Always runs (the flag is runtime-switchable).
pub(crate) fn init(devices: [i32; 2]) -> Result<()> {
    for d in devices {
        let rc = unsafe { ds_fuse_init(d) };
        if rc != 0 {
            bail!("WW_DECODE_FUSE: boot init on device {d} failed (code {rc})");
        }
    }
    Ok(())
}

static STEPS: AtomicU64 = AtomicU64::new(0);
static LAST: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// One decode step's arming; dropping it disarms the thread and records the
/// launches each group saved in the step.
pub(crate) struct Armed {
    mask: u32,
}

/// Arm the inference thread for one decode step's target forward with the
/// value in effect now (read once: the cell changes only between steps).
pub(crate) fn arm() -> Armed {
    arm_mask(mask())
}

pub(crate) fn arm_mask(mask: u32) -> Armed {
    unsafe { ds_fuse_arm(mask) };
    Armed { mask }
}

impl Drop for Armed {
    fn drop(&mut self) {
        let mut saved = [0u64; 3];
        unsafe { ds_fuse_disarm(saved.as_mut_ptr()) };
        if self.mask != 0 {
            STEPS.fetch_add(1, Relaxed);
            for (last, n) in LAST.iter().zip(saved) {
                last.store(n, Relaxed);
            }
        }
    }
}

/// An entry tail registered for the coming projection (the consumer's
/// `*_tail` entry point returned `registered`). [`Tail::finish`] after the
/// projection says whether its split sum ran the consumer (the caller then
/// skips the consumer's own launch); dropping it unfinished (an error path)
/// clears the registration.
pub(crate) struct Tail {
    registered: bool,
}

impl Tail {
    pub(crate) fn new(registered: i32) -> Self {
        Tail { registered: registered != 0 }
    }
    /// True when the consumer already ran (fused into the split sum).
    pub(crate) fn finish(mut self) -> bool {
        if !self.registered {
            return false;
        }
        self.registered = false;
        (unsafe { ds_fuse_tail_finish() }) != 0
    }
}

impl Drop for Tail {
    fn drop(&mut self) {
        if self.registered {
            unsafe { ds_fuse_tail_clear() };
        }
    }
}

/// `/metrics` (top level): present while `WW_DECODE_FUSE` is on or once a
/// step ran with it.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub(crate) struct Stats {
    /// The groups in effect (`prep,hop,entry` order; empty: off).
    pub(crate) decode_fuse_mode: String,
    /// Decode steps armed with at least one group.
    pub(crate) decode_fuse_steps: u64,
    /// Launches saved per group, all steps (one per joined pair: a
    /// `prepare`, a poller or signal, an entry consumer).
    pub(crate) decode_fuse_prep_launches: u64,
    pub(crate) decode_fuse_hop_launches: u64,
    pub(crate) decode_fuse_entry_launches: u64,
    /// The same in the last armed step.
    pub(crate) decode_fuse_prep_last_step: u64,
    pub(crate) decode_fuse_hop_last_step: u64,
    pub(crate) decode_fuse_entry_last_step: u64,
    /// Launches that stayed unfused: during a decode-graph recording, a
    /// spin consumer above the residency bound, a projection path without
    /// the fused kernel (or a registered entry tail it did not claim).
    pub(crate) decode_fuse_declined_capture: u64,
    pub(crate) decode_fuse_declined_grid: u64,
    pub(crate) decode_fuse_declined_path: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    let mask = mask();
    let steps = STEPS.load(Relaxed);
    if mask == 0 && steps == 0 {
        return None;
    }
    let mut t = [0u64; 6];
    unsafe { ds_fuse_totals(t.as_mut_ptr()) };
    Some(Stats {
        decode_fuse_mode: names(mask),
        decode_fuse_steps: steps,
        decode_fuse_prep_launches: t[0],
        decode_fuse_hop_launches: t[1],
        decode_fuse_entry_launches: t[2],
        decode_fuse_prep_last_step: LAST[0].load(Relaxed),
        decode_fuse_hop_last_step: LAST[1].load(Relaxed),
        decode_fuse_entry_last_step: LAST[2].load(Relaxed),
        decode_fuse_declined_capture: t[3],
        decode_fuse_declined_grid: t[4],
        decode_fuse_declined_path: t[5],
    })
}

#[cfg(test)]
#[path = "decode_fuse_tests.rs"]
mod tests;
