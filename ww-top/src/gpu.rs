//! `nvidia-smi --query-gpu` sampling. Every numeric field is optional (`[N/A]`, `[Not Supported]`).
use serde_json::{Value, json};
use std::process::Command;

pub const QUERY: &str = "index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,clocks.sm,temperature.gpu";

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gpu {
    pub index: String,
    pub uuid: String,
    pub name: String,
    pub util_pct: Option<f64>,
    pub mem_used_mib: Option<f64>,
    pub mem_total_mib: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub sm_mhz: Option<f64>,
    pub temp_c: Option<f64>,
}

impl Gpu {
    pub fn mem_ratio(&self) -> Option<f64> {
        match (self.mem_used_mib, self.mem_total_mib) {
            (Some(u), Some(t)) if t > 0.0 => Some((u / t).clamp(0.0, 1.0)),
            _ => None,
        }
    }
    pub fn to_json(&self) -> Value {
        json!({"index": self.index, "uuid": self.uuid, "name": self.name, "util_pct": self.util_pct,
               "mem_used_mib": self.mem_used_mib, "mem_total_mib": self.mem_total_mib, "power_w": self.power_w,
               "power_limit_w": self.power_limit_w, "sm_mhz": self.sm_mhz, "temp_c": self.temp_c})
    }
}

fn num(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Parse `--format=csv,noheader,nounits` output of [`QUERY`]; malformed lines are skipped.
pub fn parse_csv(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            if f.len() < 10 {
                return None;
            }
            // A GPU name may contain commas: the name is everything between uuid and the last 7 fields.
            let n = f.len();
            Some(Gpu {
                index: f[0].into(),
                uuid: f[1].into(),
                name: f[2..n - 7].join(","),
                util_pct: num(f[n - 7]),
                mem_used_mib: num(f[n - 6]),
                mem_total_mib: num(f[n - 5]),
                power_w: num(f[n - 4]),
                power_limit_w: num(f[n - 3]),
                sm_mhz: num(f[n - 2]),
                temp_c: num(f[n - 1]),
            })
        })
        .collect()
}

/// Whether an `nvidia-smi` executable is on `$PATH` (a machine or image without the NVIDIA tools turns the
/// GPU panel off instead of showing an error every sample).
pub fn available(env: &dyn Fn(&str) -> Option<String>) -> bool {
    use std::os::unix::fs::PermissionsExt;
    env("PATH").is_some_and(|path| {
        std::env::split_paths(&path).any(|dir| {
            std::fs::metadata(dir.join("nvidia-smi"))
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
    })
}

/// One `nvidia-smi` query of `gpus` (comma-separated indices or UUIDs; empty = all GPUs).
pub fn query(gpus: &str) -> Result<Vec<Gpu>, String> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.arg(format!("--query-gpu={QUERY}"))
        .arg("--format=csv,noheader,nounits");
    if !gpus.trim().is_empty() {
        cmd.arg("-i").arg(gpus.trim());
    }
    let out = cmd.output().map_err(|e| format!("nvidia-smi: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let msg = String::from_utf8_lossy(&out.stdout);
        let detail = if err.trim().is_empty() { msg } else { err };
        return Err(format!(
            "nvidia-smi: {}",
            detail.lines().next().unwrap_or("failed").trim()
        ));
    }
    let gpus = parse_csv(&String::from_utf8_lossy(&out.stdout));
    if gpus.is_empty() {
        Err("nvidia-smi: no GPU rows".into())
    } else {
        Ok(gpus)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fixture_with_na_fields() {
        let text = "1, GPU-11111111-2222-3333-4444-555555555555, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 87, 95123, 97887, 412.35, 600.00, 2617, 64\n\
                    2, GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee, NVIDIA GeForce RTX 5080, [N/A], 1200, 16303, [N/A], [Not Supported], 0, 41\n\
                    garbage line\n";
        let g = parse_csv(text);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].index, "1");
        assert_eq!(
            g[0].name,
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        );
        assert_eq!(g[0].util_pct, Some(87.0));
        assert_eq!(g[0].power_w, Some(412.35));
        assert!((g[0].mem_ratio().unwrap() - 95123.0 / 97887.0).abs() < 1e-12);
        assert_eq!(g[1].util_pct, None);
        assert_eq!(g[1].power_w, None);
        assert_eq!(g[1].power_limit_w, None);
        assert_eq!(g[1].sm_mhz, Some(0.0));
        assert_eq!(g[1].temp_c, Some(41.0));
    }

    #[test]
    fn available_searches_path() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("ww-top-gpu-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.to_str().unwrap().to_string();
        let env = |p: String| move |k: &str| (k == "PATH").then(|| p.clone());
        assert!(!available(&env(path.clone())));
        assert!(!available(&|_: &str| None));
        let exe = dir.join("nvidia-smi");
        std::fs::write(&exe, "#!/bin/sh\n").unwrap();
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(!available(&env(path.clone())), "not executable");
        std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(available(&env(format!("/nonexistent:{path}"))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn name_with_comma() {
        let g = parse_csv("0, GPU-x, Weird, Name, 1, 2, 4, 5, 6, 7, 8");
        assert_eq!(g[0].name, "Weird,Name");
        assert_eq!(g[0].temp_c, Some(8.0));
        assert_eq!(g[0].mem_ratio(), Some(0.5));
    }
}
