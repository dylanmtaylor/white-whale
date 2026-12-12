//! `WW_PDL` (docs/notes/pdl-decode-2026-12-12.md): programmatic dependent
//! launch on the decode step's same-stream kernel chains.
//!
//! The native side (`native/pdl.cuh`) compiles every converted kernel twice,
//! as a template on `bool Pdl`, and `ww_launch` chooses at launch time: the
//! `Pdl = true` instantiation with `cudaLaunchAttributeProgrammaticStreamSerialization`
//! while the issuing thread is armed, else the `Pdl = false` one, which is the
//! pre-PDL kernel unchanged (no mode read, no wait, no trigger; SASS
//! byte-identical, tools/sass_diff.sh). The PDL instantiation begins with
//! `griddepcontrol.wait` and ends with `griddepcontrol.launch_dependents`, so
//! the arithmetic, its order and every value are unchanged: the attribute only
//! lets a kernel's CTAs be scheduled while its same-stream predecessor drains.
//!
//! Values: unset, empty or `0` (off), `1` (on), `check` (on, plus the race
//! amplifier of `native/pdl.cuh`: every converted kernel triggers its
//! dependents at entry and spins [`CHECK_DELAY_NS`] after its wait, so a
//! missing or late wait shows up as different tokens in the identity test).
//! `check` exists only in builds with the cargo feature `pdl-check`
//! ([`CHECK_BUILT`]; nvcc gets `-DWW_PDL_CHECK`): a production build refuses
//! it at boot and through `/admin/flags`, and its kernels carry no check code.
//!
//! Read once per decode step: [`arm`] reads the value (runtime cell, else the
//! boot environment) at the start of `Model::decode_group`'s target forward and
//! arms the inference thread; the guard's drop disarms it. Prompt chunks, the
//! drafter and the sampling tail issue outside that window and keep plain
//! launches. Refused at boot together with captured decode graphs
//! (`WW_DECODE_GRAPH` 1 or 2) and MoE graphs (`WW_MOE_CUDA_GRAPH=1`): stream
//! capture would turn the attribute into programmatic graph edges, which no
//! test has verified, and a graph boot refuses every runtime flag change.
use anyhow::{bail, Result};
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;

/// Check-mode spin after each converted kernel's wait (`WW_PDL=check`).
pub(crate) const CHECK_DELAY_NS: u32 = 2_000;

/// Whether this build carries the check mode (cargo feature `pdl-check`; the
/// native side reports the same through `ds_pdl_check_built`).
pub(crate) const CHECK_BUILT: bool = cfg!(feature = "pdl-check");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    /// On, with the native race amplifier.
    Check,
}

impl Mode {
    pub(crate) fn on(self) -> bool {
        self != Mode::Off
    }
    /// The runtime-flag cell and native encoding (`ds_pdl_arm`).
    pub(crate) fn code(self) -> u64 {
        match self {
            Mode::Off => 0,
            Mode::On => 1,
            Mode::Check => 2,
        }
    }
    pub(crate) fn from_code(code: u64) -> Self {
        match code {
            1 => Mode::On,
            2 if CHECK_BUILT => Mode::Check,
            _ => Mode::Off,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Mode::Off => "0",
            Mode::On => "1",
            Mode::Check => "check",
        }
    }
}

pub(crate) fn parse(value: Option<&str>) -> Result<Mode> {
    Ok(match value {
        None | Some("" | "0") => Mode::Off,
        Some("1") => Mode::On,
        Some("check") if CHECK_BUILT => Mode::Check,
        Some("check") => bail!(
            "WW_PDL=check needs a build with the cargo feature pdl-check (the race amplifier is compiled only into \
             test and diagnostic builds); use 0 or 1"
        ),
        Some(other) => bail!(
            "WW_PDL must be 0, 1{} (got {other:?})",
            if CHECK_BUILT { " or check" } else { "" }
        ),
    })
}

/// The runtime registry's validator (a non-empty value).
pub(crate) fn valid(value: &str) -> bool {
    parse(Some(value)).is_ok()
}

/// The runtime registry's encoding: the boot reader's parse.
pub(crate) fn encode(value: Option<&str>) -> u64 {
    parse(value).map_or(0, Mode::code)
}

/// Why `mode` can not run on a boot with these graph settings (`None`: it can).
pub(crate) fn refusal(mode: Mode, decode_graph: u8, moe_graph: bool) -> Option<String> {
    if !mode.on() {
        return None;
    }
    if decode_graph != 0 {
        return Some(format!(
            "WW_PDL={} with WW_DECODE_GRAPH={decode_graph}: captured decode graphs would keep the launch attribute as \
             programmatic graph edges, which no identity test covers; use one lever per boot",
            mode.name()
        ));
    }
    if moe_graph {
        return Some(format!(
            "WW_PDL={} with WW_MOE_CUDA_GRAPH=1: captured MoE graphs would keep the launch attribute as programmatic \
             graph edges, which no identity test covers; use one lever per boot",
            mode.name()
        ));
    }
    None
}

static BOOT: OnceLock<Mode> = OnceLock::new();

/// Validate `WW_PDL` at boot (an invalid value or a graph boot is a startup
/// error) and return the boot line when it is on.
pub(crate) fn configured() -> Result<Option<String>> {
    if (unsafe { ds_pdl_check_built() } != 0) != CHECK_BUILT {
        bail!("WW_PDL: the native objects and the Rust crate disagree on the pdl-check feature (rebuild)");
    }
    let mode = parse(crate::env::var("WW_PDL").ok().as_deref())?;
    let moe_graph = crate::env::var("WW_MOE_CUDA_GRAPH").as_deref() == Ok("1");
    if let Some(why) = refusal(mode, crate::decode_graph::mode(), moe_graph) {
        bail!("{why}");
    }
    let mode = *BOOT.get_or_init(|| mode);
    Ok(match mode {
        Mode::Off => None,
        Mode::On => Some("pdl: on (programmatic dependent launch on the decode step's same-stream chains)".into()),
        Mode::Check => Some(format!(
            "pdl: check (programmatic dependent launch, converted kernels trigger at entry and spin {CHECK_DELAY_NS} ns \
             after their wait; debug only)"
        )),
    })
}

/// The value in effect: the runtime cell, else the boot environment.
pub(crate) fn mode() -> Mode {
    if let Some(code) = crate::runtime_flags::PDL.get() {
        return Mode::from_code(code);
    }
    *BOOT.get_or_init(|| parse(crate::env::var("WW_PDL").ok().as_deref()).unwrap_or(Mode::Off))
}

unsafe extern "C" {
    fn ds_pdl_arm(mode: i32, check_ns: u32);
    fn ds_pdl_disarm() -> u64;
    fn ds_pdl_refused_launches() -> u64;
    fn ds_pdl_check_built() -> i32;
}

static STEPS: AtomicU64 = AtomicU64::new(0);
static CHECK_STEPS: AtomicU64 = AtomicU64::new(0);
static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static LAST_STEP: AtomicU64 = AtomicU64::new(0);

/// One decode step's arming; dropping it disarms the thread and counts the
/// step's PDL launches.
pub(crate) struct Armed {
    mode: Mode,
}

/// Arm the inference thread for one decode step's target forward with the
/// value in effect now (read once: the cell changes only between steps).
pub(crate) fn arm() -> Armed {
    arm_mode(mode())
}

pub(crate) fn arm_mode(mode: Mode) -> Armed {
    unsafe { ds_pdl_arm(mode.code() as i32, CHECK_DELAY_NS) };
    Armed { mode }
}

impl Drop for Armed {
    fn drop(&mut self) {
        let launches = unsafe { ds_pdl_disarm() };
        if self.mode.on() {
            STEPS.fetch_add(1, Relaxed);
            if self.mode == Mode::Check {
                CHECK_STEPS.fetch_add(1, Relaxed);
            }
            LAUNCHES.fetch_add(launches, Relaxed);
            LAST_STEP.store(launches, Relaxed);
        }
    }
}

/// `/metrics` (top level): present once a step ran with PDL or while it is on.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub(crate) struct Stats {
    /// The value in effect (`0`, `1` or `check`).
    pub(crate) pdl_mode: &'static str,
    /// Decode steps armed with `1` or `check`.
    pub(crate) pdl_steps: u64,
    /// Of those, steps armed with `check`.
    pub(crate) pdl_check_steps: u64,
    /// Kernels launched with the attribute, all steps.
    pub(crate) pdl_launches: u64,
    /// Kernels launched with the attribute in the last armed step.
    pub(crate) pdl_launches_last_step: u64,
    /// Launches the driver refused with the attribute (re-issued plainly).
    pub(crate) pdl_refused: u64,
}

pub(crate) fn stats() -> Option<Stats> {
    let mode = mode();
    let steps = STEPS.load(Relaxed);
    if !mode.on() && steps == 0 {
        return None;
    }
    Some(Stats {
        pdl_mode: mode.name(),
        pdl_steps: steps,
        pdl_check_steps: CHECK_STEPS.load(Relaxed),
        pdl_launches: LAUNCHES.load(Relaxed),
        pdl_launches_last_step: LAST_STEP.load(Relaxed),
        pdl_refused: unsafe { ds_pdl_refused_launches() },
    })
}

#[cfg(test)]
#[path = "pdl_tests.rs"]
mod tests;
