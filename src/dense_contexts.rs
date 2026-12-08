//! Dense (cuBLAS) context creation policy (docs/eager-side-contexts-2026-12-07.md).
//!
//! - **Eager side contexts.** With `DS4_HC_SIDE_STREAM=1` (with
//!   `DS4_FUSE_RESIDUAL=1` and no decode graph mode: the static conditions
//!   under which the lazy path can fire) the
//!   per-device side dense contexts are created in `Runtime::open`, next to
//!   the legacy contexts, instead of in the first decode step. `cublasCreate`
//!   allocates cuBLAS's default workspace (64 MiB per handle with cuBLAS 13.1
//!   on the RTX PRO 6000) outside the tracked wrappers; at boot that happens
//!   before any meminfo anchor exists. The lazy path stays as a fallback.
//! - **`DS4_CUBLAS_WORKSPACE_MIB`** (default unset: cuBLAS's own default pool,
//!   today's behaviour): every dense context gets an engine-owned workspace
//!   from the tracked `cudaMalloc` wrapper (`ds_dense_set_workspace`), and the
//!   cuBLAS default pool is shrunk to `POOL_CONFIG` through
//!   `CUBLAS_WORKSPACE_CONFIG` (only when that variable is unset). `<n>` gives
//!   every context n MiB; `<legacy>,<side>` sizes the legacy contexts (which
//!   run the prompt-path `cublasGemmEx` under `DS4_PREFILL_BLAS=1`) and the
//!   side contexts (which never run a cuBLAS GEMM) separately.
//! - Every creation calls `meminfo::note_untracked` after `cublasCreate`
//!   returns, so a context created at serving time drops the stale anchors.
use anyhow::{bail, Result};

/// Which context a creation is for (log lines and workspace size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// The per-device primary context (boot).
    Legacy,
    /// The `DS4_HC_SIDE_STREAM` side context, created at boot.
    HcSide,
    /// The side context created lazily in a decode step (fallback).
    HcSideLazy,
    /// `DS4_PROMPT_LANES=2`: the second prompt lane's context (boot). It runs
    /// the same prompt projections as the legacy context, so it gets the
    /// legacy workspace size (r78: the workspace size changes cuBLAS's
    /// algorithm choice, so both lanes must use the same one).
    PromptLaneB,
}

impl Role {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Role::Legacy => "legacy",
            Role::HcSide => "hc-side",
            Role::HcSideLazy => "hc-side (lazy, serving time)",
            Role::PromptLaneB => "prompt-lane-b",
        }
    }
}

/// `DS4_CUBLAS_WORKSPACE_MIB`, per role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Workspace {
    pub legacy_mib: usize,
    pub side_mib: usize,
}

impl Workspace {
    pub(crate) fn bytes(self, role: Role) -> usize {
        match role {
            Role::Legacy | Role::PromptLaneB => self.legacy_mib,
            Role::HcSide | Role::HcSideLazy => self.side_mib,
        }
        .checked_shl(20)
        .unwrap_or(usize::MAX)
    }
}

/// Largest accepted workspace per context.
pub(crate) const MAX_MIB: usize = 1024;

/// The cuBLAS default pool while the engine supplies the workspaces: one
/// 64 KiB buffer (`:SIZE_KiB:COUNT`), under one 2 MiB allocation granule.
/// ds_project re-applies the engine's workspace after every
/// `cublasSetStream` (which resets a handle to the default pool), so no GEMM
/// runs on it.
pub(crate) const POOL_CONFIG: &str = ":64:1";

/// `None`: unset or empty (cuBLAS default). `n`: n MiB for every context;
/// `legacy,side`: per role. Each 1..=`MAX_MIB`.
pub(crate) fn parse_workspace(value: Option<&str>) -> Result<Option<Workspace>> {
    let Some(value) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let mib = |part: &str| -> Result<usize> {
        match part.trim().parse::<usize>() {
            Ok(n) if (1..=MAX_MIB).contains(&n) => Ok(n),
            _ => bail!("DS4_CUBLAS_WORKSPACE_MIB: each size must be 1..={MAX_MIB} MiB, got {value:?}"),
        }
    };
    let parts: Vec<&str> = value.split(',').collect();
    Ok(Some(match parts.as_slice() {
        [all] => {
            let n = mib(all)?;
            Workspace { legacy_mib: n, side_mib: n }
        }
        [legacy, side] => Workspace { legacy_mib: mib(legacy)?, side_mib: mib(side)? },
        _ => bail!("DS4_CUBLAS_WORKSPACE_MIB must be <mib> or <legacy_mib>,<side_mib>, got {value:?}"),
    }))
}

/// The process setting (read once).
pub(crate) fn workspace() -> Result<Option<Workspace>> {
    static VALUE: std::sync::OnceLock<std::result::Result<Option<Workspace>, String>> =
        std::sync::OnceLock::new();
    VALUE
        .get_or_init(|| {
            parse_workspace(std::env::var("DS4_CUBLAS_WORKSPACE_MIB").ok().as_deref()).map_err(|e| format!("{e:#}"))
        })
        .clone()
        .map_err(anyhow::Error::msg)
}

/// What to do with `CUBLAS_WORKSPACE_CONFIG` given the workspace setting and
/// the variable's current value: `Some(value)` to set it.
pub(crate) fn pool_override(ws: Option<Workspace>, current: Option<&str>) -> Option<&'static str> {
    (ws.is_some() && current.is_none()).then_some(POOL_CONFIG)
}

/// Before the first `cublasCreate` of the process (`main`, and again in
/// `Runtime::open`; only the first call acts): with `DS4_CUBLAS_WORKSPACE_MIB`
/// set, shrink cuBLAS's default pool unless `CUBLAS_WORKSPACE_CONFIG` is
/// already set (an explicit value wins and is logged). cuBLAS reads the
/// variable when a handle is created, not when the library is loaded.
pub(crate) fn configure_cublas_pool() -> Result<()> {
    static DONE: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        let ws = workspace().map_err(|e| format!("{e:#}"))?;
        let Some(w) = ws else { return Ok(()) };
        let current = std::env::var("CUBLAS_WORKSPACE_CONFIG").ok();
        match pool_override(ws, current.as_deref()) {
            Some(value) => {
                std::env::set_var("CUBLAS_WORKSPACE_CONFIG", value);
                eprintln!(
                    "cuBLAS workspace: engine-owned, tracked, legacy {} MiB / side {} MiB per context; \
                     cuBLAS default pool CUBLAS_WORKSPACE_CONFIG={value} (DS4_CUBLAS_WORKSPACE_MIB)",
                    w.legacy_mib, w.side_mib
                );
            }
            None => eprintln!(
                "cuBLAS workspace: engine-owned, tracked, legacy {} MiB / side {} MiB per context; \
                 CUBLAS_WORKSPACE_CONFIG={} kept as set (DS4_CUBLAS_WORKSPACE_MIB)",
                w.legacy_mib,
                w.side_mib,
                current.unwrap_or_default()
            ),
        }
        Ok(())
    })
    .clone()
    .map_err(anyhow::Error::msg)
}

/// Devices whose side context `Runtime::open` creates: both with
/// `DS4_HC_SIDE_STREAM=1`, `DS4_FUSE_RESIDUAL=1` and no decode graph mode.
/// These are the static conditions of the lazy path: the side tail runs only
/// from `expand_prepare` (fused residual boundaries), and under a graph mode
/// the side stream is never eligible.
pub(crate) fn eager_hc_devices(side_stream: bool, fuse_residual: bool, graph_mode: u8, devices: [i32; 2]) -> Vec<i32> {
    if side_stream && fuse_residual && graph_mode == 0 {
        devices.to_vec()
    } else {
        Vec::new()
    }
}

/// The boot / serving-time log line of one creation.
pub(crate) fn creation_line(device: i32, role: Role, create_bytes: i64, ws: Option<Workspace>) -> String {
    let untracked = if create_bytes < 0 {
        "not measured".to_string()
    } else {
        format!("{create_bytes} bytes ({:.1} MiB)", create_bytes as f64 / (1u64 << 20) as f64)
    };
    let workspace = match ws {
        Some(w) => format!("engine-owned {} MiB (tracked)", w.bytes(role) >> 20),
        None => "cuBLAS default pool".to_string(),
    };
    let tail = if role == Role::HcSideLazy { "; meminfo anchors on this device dropped" } else { "" };
    format!(
        "dense context: device={device} role={} cublasCreate took {untracked} of untracked VRAM, workspace {workspace}{tail}",
        role.name()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_setting_parses_strictly() {
        assert_eq!(parse_workspace(None).unwrap(), None);
        assert_eq!(parse_workspace(Some("")).unwrap(), None);
        assert_eq!(parse_workspace(Some(" ")).unwrap(), None);
        assert_eq!(parse_workspace(Some("8")).unwrap(), Some(Workspace { legacy_mib: 8, side_mib: 8 }));
        assert_eq!(parse_workspace(Some(" 64 , 8 ")).unwrap(), Some(Workspace { legacy_mib: 64, side_mib: 8 }));
        assert_eq!(parse_workspace(Some("1024,1")).unwrap(), Some(Workspace { legacy_mib: 1024, side_mib: 1 }));
        for bad in ["0", "1025", "-1", "8MiB", "8,", ",8", "8,8,8", "x", "0,8", "8,0", "1.5"] {
            assert!(parse_workspace(Some(bad)).is_err(), "{bad:?}");
        }
        let w = Workspace { legacy_mib: 64, side_mib: 8 };
        assert_eq!(w.bytes(Role::Legacy), 64 << 20);
        assert_eq!(w.bytes(Role::HcSide), 8 << 20);
        assert_eq!(w.bytes(Role::HcSideLazy), 8 << 20);
    }

    #[test]
    fn default_pool_is_shrunk_only_when_the_engine_owns_the_workspace() {
        let w = Some(Workspace { legacy_mib: 8, side_mib: 8 });
        assert_eq!(pool_override(None, None), None, "flag unset: cuBLAS default, untouched");
        assert_eq!(pool_override(None, Some(":4096:2")), None);
        assert_eq!(pool_override(w, None), Some(POOL_CONFIG));
        assert_eq!(pool_override(w, Some(":4096:2")), None, "an explicit value wins");
        // 64 KiB: below one 2 MiB granule.
        assert_eq!(POOL_CONFIG, ":64:1");
    }

    #[test]
    fn side_contexts_are_created_eagerly_exactly_when_the_lazy_path_could_fire() {
        assert_eq!(eager_hc_devices(true, true, 0, [1, 2]), vec![1, 2]);
        assert!(eager_hc_devices(false, true, 0, [1, 2]).is_empty(), "DS4_HC_SIDE_STREAM off");
        assert!(eager_hc_devices(true, false, 0, [1, 2]).is_empty(), "DS4_FUSE_RESIDUAL off: no fused boundary");
        for mode in [1, 2] {
            assert!(eager_hc_devices(true, true, mode, [1, 2]).is_empty(), "decode graph mode {mode}");
        }
    }

    #[test]
    fn creation_lines_name_the_untracked_bytes() {
        let line = creation_line(1, Role::HcSide, 64 << 20, None);
        assert!(line.contains("role=hc-side") && line.contains("67108864 bytes (64.0 MiB)") && line.contains("default pool"));
        let line = creation_line(0, Role::HcSideLazy, -1, Some(Workspace { legacy_mib: 64, side_mib: 8 }));
        assert!(line.contains("not measured") && line.contains("8 MiB (tracked)") && line.contains("anchors"));
        // The second prompt lane's context gets the legacy size, not the side size.
        let line = creation_line(0, Role::PromptLaneB, -1, Some(Workspace { legacy_mib: 64, side_mib: 8 }));
        assert!(line.contains("role=prompt-lane-b") && line.contains("64 MiB (tracked)"));
    }
}
