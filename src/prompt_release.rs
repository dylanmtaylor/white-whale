//! `DS4_PROMPT_BUFFER_RELEASE=1` (R4-1c, `docs/prompt-buffer-release-2026-12-06.md`):
//! once no prompt is in progress, free the grow-only buffers that a prompt
//! chunk sized and that nothing else ever shrinks, so the expert cache can use
//! that memory during decode.
//!
//! R4-1 measured it: at `--chunk-size 512` the six-client 404k coding phase
//! filled ×0.71 as many experts as at the production 12288. The buffers are
//! sized by the chunk (rows × width), allocated with plain `cudaMalloc`, and
//! invisible to the expert cache's reclaim (only the transient pools are
//! reclaimable). They are:
//!
//! | Class | Owner | Size at a 12288-row chunk (per GPU) |
//! |---|---|---|
//! | `rank_io` | `moe::tp2::Workspace::io` (layer peer) | (x + K·x) = 12288 × 5120 × 7 × 4 B = 1.64 GiB |
//! | `tp_staging` | `parallel_dense::Link` (9 buffers × 2 links) | 1.54 GiB head-parallel, up to 3.7 GiB after a mixed step |
//! | `dense` | `dense.cu` `Context` (cuBLASLt prompt scratch, BF16 input, split-K partials) | ~0.8 GiB (`wq_b` half: 12288 × 16384 × 4 B) |
//! | `kernel_scratch` | `moe::DeviceCache::scratch` | ~0.78 GiB (R4-1 A1: `requested_bytes=840698112`) |
//! | `cold_scratch` | `recipe_prefill.cu` `ColdStream::scratch` | cold rows of one prompt group |
//! | `peer_link` | `moe.cu` `PeerEvents` (staging, routes, metadata, early input) | full-slot prompt rows × 5120 × 4 B |
//!
//! Only buffers above the floor (`DS4_PROMPT_BUFFER_RELEASE_FLOOR_MIB`,
//! default 128) are freed, so decode-sized buffers stay put and are not
//! re-allocated after every short agent turn. A freed buffer regrows on its
//! next use exactly as it grows today (the first use after boot). Every free
//! takes the same lifetime rule as that buffer's growth, or a stricter one.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Flags whose non-default value puts a released buffer's address somewhere
/// this change has not audited (captured graphs) or weakens the free fence.
const REFUSE: &[(&str, &str, &str)] = &[
    // (flag, required value, reason). "0" also accepts unset/empty.
    ("DS4_FREE_ALL_DEVICES", "1", "deferred frees must fence both GPUs' streams"),
    ("DS4_DECODE_GRAPH", "0", "decode graphs capture scratch addresses not tracked by every epoch"),
    ("DS4_MOE_CUDA_GRAPH", "0", "MoE graphs capture the kernel scratch"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Config {
    /// Buffers holding at most this many bytes stay allocated.
    pub floor: usize,
    /// Consecutive scheduler steps without a prompt in flight before a pass
    /// (`DS4_PROMPT_BUFFER_RELEASE_IDLE_STEPS`, default 1 = the first such step).
    /// Larger values skip the free/regrow cycle when agent turns follow each
    /// other closely (each pass may drain both GPUs for the peer link).
    pub idle_steps: usize,
}

pub(crate) const DEFAULT_FLOOR_MIB: usize = 128;
pub(crate) const DEFAULT_IDLE_STEPS: usize = 1;
/// Steps after a releasing pass during which the scheduler keeps issuing the
/// deferred frees whose fences completed. `ds_free` only queues a plain free
/// behind its all-stream fence; the queue is otherwise drained by the next
/// unrelated `ds_free` on that device, which decode under the arena may not
/// make for a long time, so the expert cache would not see the bytes.
pub(crate) const COLLECT_STEPS: usize = 64;

/// Parse `DS4_PROMPT_BUFFER_RELEASE`, `DS4_PROMPT_BUFFER_RELEASE_FLOOR_MIB`
/// and `DS4_PROMPT_BUFFER_RELEASE_IDLE_STEPS`.
pub(crate) fn parse(
    flag: Option<&str>,
    floor_mib: Option<&str>,
    idle_steps: Option<&str>,
) -> Result<Option<Config>, String> {
    match flag.map(str::trim) {
        None | Some("") | Some("0") => return Ok(None),
        Some("1") => (),
        Some(v) => return Err(format!("DS4_PROMPT_BUFFER_RELEASE must be 0 or 1, got {v:?}")),
    }
    let mib = match floor_mib.map(str::trim) {
        None | Some("") => DEFAULT_FLOOR_MIB,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| *n <= 65536)
            .ok_or_else(|| format!("DS4_PROMPT_BUFFER_RELEASE_FLOOR_MIB must be 0..=65536, got {v:?}"))?,
    };
    let idle_steps = match idle_steps.map(str::trim) {
        None | Some("") => DEFAULT_IDLE_STEPS,
        Some(v) => v
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=1_000_000).contains(n))
            .ok_or_else(|| format!("DS4_PROMPT_BUFFER_RELEASE_IDLE_STEPS must be 1..=1000000, got {v:?}"))?,
    };
    Ok(Some(Config { floor: mib << 20, idle_steps }))
}

/// The first `REFUSE` flag that is not at its required value.
pub(crate) fn refused(get: impl Fn(&str) -> Option<String>) -> Option<(&'static str, String, &'static str)> {
    REFUSE.iter().find_map(|&(flag, want, why)| {
        let value = get(flag).unwrap_or_default();
        let ok = if want == "0" { value.is_empty() || value == "0" } else { value == want };
        (!ok).then_some((flag, value, why))
    })
}

/// The process configuration (logged once). `None`: no release, as before.
pub(crate) fn config() -> Option<Config> {
    static CONFIG: std::sync::OnceLock<Option<Config>> = std::sync::OnceLock::new();
    *CONFIG.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok();
        let config = match parse(
            env("DS4_PROMPT_BUFFER_RELEASE").as_deref(),
            env("DS4_PROMPT_BUFFER_RELEASE_FLOOR_MIB").as_deref(),
            env("DS4_PROMPT_BUFFER_RELEASE_IDLE_STEPS").as_deref(),
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("prompt buffer release: {e}; running without it");
                None
            }
        }?;
        if let Some((flag, value, why)) = refused(env) {
            eprintln!("prompt buffer release: DS4_PROMPT_BUFFER_RELEASE=1 refused: {flag}={value:?} ({why})");
            return None;
        }
        eprintln!(
            "prompt buffer release: on, buffers above {} MiB are freed after {} step(s) with no prompt in progress",
            config.floor >> 20,
            config.idle_steps
        );
        ENABLED.store(1, Relaxed);
        Some(config)
    })
}

/// Whether a buffer of `bytes` is released under `floor`.
pub(crate) fn above(bytes: usize, floor: usize) -> bool {
    bytes > floor
}

/// The scheduler's decision: release after a prompt chunk ran (`dirty`) once
/// no admitted request has been prefilling for `idle_steps` consecutive steps.
/// `streak` counts those steps (reset by any step with a prompt in flight).
pub(crate) fn due(idle_steps: usize, streak: &mut usize, dirty: bool, prefill_in_flight: bool) -> bool {
    if prefill_in_flight {
        *streak = 0;
        return false;
    }
    *streak = streak.saturating_add(1);
    dirty && *streak >= idle_steps
}

/// Bytes released by one pass, per class.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Released {
    pub tp_staging: usize,
    pub dense: usize,
    pub rank_io: usize,
    pub kernel_scratch: usize,
    pub cold_scratch: usize,
    pub peer_link: usize,
    /// `DS4_PROMPT_LANES=2`: the second prompt lane's buffers of every class
    /// above (plus its attention workspace and peer picks). Omitted from
    /// `/metrics` and the log line while zero, so one lane reads as before.
    #[serde(skip_serializing_if = "is_zero")]
    pub lane_b: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl Released {
    pub(crate) fn total(&self) -> usize {
        self.tp_staging + self.dense + self.rank_io + self.kernel_scratch + self.cold_scratch + self.peer_link + self.lane_b
    }
}

impl std::fmt::Display for Released {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mib = |b: usize| b as f64 / (1u64 << 20) as f64;
        write!(
            f,
            "tp_staging={:.0} dense={:.0} rank_io={:.0} kernel_scratch={:.0} cold_scratch={:.0} peer_link={:.0}{} MiB (total {:.2} GiB)",
            mib(self.tp_staging),
            mib(self.dense),
            mib(self.rank_io),
            mib(self.kernel_scratch),
            mib(self.cold_scratch),
            mib(self.peer_link),
            if self.lane_b > 0 { format!(" lane_b={:.0}", mib(self.lane_b)) } else { String::new() },
            self.total() as f64 / (1u64 << 30) as f64
        )
    }
}

static ENABLED: AtomicU64 = AtomicU64::new(0);
static PASSES: AtomicU64 = AtomicU64::new(0);
static RELEASING_PASSES: AtomicU64 = AtomicU64::new(0);
static FAILURES: AtomicU64 = AtomicU64::new(0);
static BYTES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Count one pass (`released.total() == 0` when nothing was above the floor).
pub(crate) fn record(released: &Released) {
    PASSES.fetch_add(1, Relaxed);
    if released.total() > 0 {
        RELEASING_PASSES.fetch_add(1, Relaxed);
    }
    let parts = [
        released.tp_staging,
        released.dense,
        released.rank_io,
        released.kernel_scratch,
        released.cold_scratch,
        released.peer_link,
        released.lane_b,
    ];
    for (total, bytes) in BYTES.iter().zip(parts) {
        total.fetch_add(bytes as u64, Relaxed);
    }
}

pub(crate) fn record_failure() {
    FAILURES.fetch_add(1, Relaxed);
}

#[derive(Clone, Debug, serde::Serialize)]
pub(crate) struct Stats {
    enabled: bool,
    passes: u64,
    releasing_passes: u64,
    failures: u64,
    /// Cumulative bytes per class.
    released_bytes: Released,
}

/// `/metrics` block; present whenever `DS4_PROMPT_BUFFER_RELEASE` is set (either arm).
pub(crate) fn stats() -> Option<Stats> {
    std::env::var_os("DS4_PROMPT_BUFFER_RELEASE")?;
    let b = |i: usize| BYTES[i].load(Relaxed) as usize;
    Some(Stats {
        enabled: ENABLED.load(Relaxed) != 0,
        passes: PASSES.load(Relaxed),
        releasing_passes: RELEASING_PASSES.load(Relaxed),
        failures: FAILURES.load(Relaxed),
        released_bytes: Released {
            tp_staging: b(0),
            dense: b(1),
            rank_io: b(2),
            kernel_scratch: b(3),
            cold_scratch: b(4),
            peer_link: b(5),
            lane_b: b(6),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_and_floor_parse() {
        let config = |floor: usize, idle_steps: usize| Ok(Some(Config { floor, idle_steps }));
        assert_eq!(parse(None, None, None), Ok(None));
        assert_eq!(parse(Some("0"), Some("1"), Some("5")), Ok(None));
        assert_eq!(parse(Some(""), None, None), Ok(None));
        assert_eq!(parse(Some("1"), None, None), config(128 << 20, 1));
        assert_eq!(parse(Some(" 1 "), Some("0"), Some("")), config(0, 1));
        assert_eq!(parse(Some("1"), Some("512"), Some(" 32 ")), config(512 << 20, 32));
        assert!(parse(Some("2"), None, None).is_err());
        assert!(parse(Some("1"), Some("-1"), None).is_err());
        assert!(parse(Some("1"), Some("65537"), None).is_err());
        assert!(parse(Some("1"), Some("x"), None).is_err());
        assert!(parse(Some("1"), None, Some("0")).is_err(), "0 idle steps would release mid-prompt");
        assert!(parse(Some("1"), None, Some("x")).is_err());
    }

    #[test]
    fn refuses_outside_the_audited_flags() {
        let prod = |k: &str| (k == "DS4_FREE_ALL_DEVICES").then(|| "1".to_owned());
        assert_eq!(refused(prod), None);
        // The free fence must cover both GPUs.
        assert_eq!(refused(|_| None).map(|r| r.0), Some("DS4_FREE_ALL_DEVICES"));
        let with = |flag: &'static str, value: &'static str| {
            move |k: &str| match k {
                "DS4_FREE_ALL_DEVICES" => Some("1".to_owned()),
                k if k == flag => Some(value.to_owned()),
                _ => None,
            }
        };
        assert_eq!(refused(with("DS4_DECODE_GRAPH", "0")), None);
        assert_eq!(refused(with("DS4_DECODE_GRAPH", "")), None);
        assert_eq!(refused(with("DS4_DECODE_GRAPH", "2")).map(|r| r.0), Some("DS4_DECODE_GRAPH"));
        assert_eq!(refused(with("DS4_MOE_CUDA_GRAPH", "1")).map(|r| r.0), Some("DS4_MOE_CUDA_GRAPH"));
    }

    #[test]
    fn release_waits_for_every_prompt_and_a_dirty_mark() {
        let mut streak = 0;
        assert!(due(1, &mut streak, true, false));
        assert!(!due(1, &mut streak, true, true), "a prompt still in flight keeps its buffers");
        assert_eq!(streak, 0);
        assert!(!due(1, &mut streak, false, false), "no chunk since the last pass");
    }

    #[test]
    fn idle_steps_need_an_unbroken_run_without_prompts() {
        let mut streak = 0;
        assert!(!due(3, &mut streak, true, false));
        assert!(!due(3, &mut streak, true, false));
        // The next agent turn arrives before the third idle step: no pass.
        assert!(!due(3, &mut streak, true, true));
        assert!(!due(3, &mut streak, true, false));
        assert!(!due(3, &mut streak, true, false));
        assert!(due(3, &mut streak, true, false));
        // Clean (no chunk since): the streak keeps counting but nothing is due.
        assert!(!due(3, &mut streak, false, false));
        assert!(due(3, &mut streak, true, false), "a long idle run releases at once");
    }

    #[test]
    fn floor_keeps_decode_sized_buffers() {
        let floor = DEFAULT_FLOOR_MIB << 20;
        assert!(!above(0, floor));
        assert!(!above(floor, floor));
        assert!(above(floor + 1, floor));
        // R4-1 A1's kernel scratch (one 12288-row prompt group) is released,
        // the C6 decode kernel scratch (~360 routed rows x 192.5 KiB) is not.
        assert!(above(840_698_112, floor));
        assert!(!above(360 * 192_512, floor));
    }

    #[test]
    fn released_totals_and_display() {
        let r = Released { tp_staging: 1 << 30, dense: 1 << 20, rank_io: 2 << 20, kernel_scratch: 0, cold_scratch: 0, peer_link: 3 << 20, lane_b: 0 };
        assert_eq!(r.total(), (1 << 30) + (6 << 20));
        let text = r.to_string();
        assert!(text.contains("tp_staging=1024") && text.contains("peer_link=3") && text.contains("total 1.01 GiB"), "{text}");
    }
}
