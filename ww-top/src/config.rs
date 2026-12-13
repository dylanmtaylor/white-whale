//! Base URL, API key and GPU list resolution. Mirrors `tools/ww_env.py` (`base_url`, `api_key`): `WW_*`
//! names with the legacy `DS4_*` spelling as a fallback, the first non-empty key wins.
use std::path::{Path, PathBuf};

/// Key variable names in the order `tools/ww_env.py` `KEY_NAMES` uses.
pub const KEY_NAMES: [&str; 3] = ["WW_API_KEY", "LITELLM_MASTER_KEY", "DSV41_API_KEY"];

/// A `WW_X` lookup with the deprecated `DS4_X` fallback; empty values count as unset.
pub fn ww_get(env: &dyn Fn(&str) -> Option<String>, name: &str) -> Option<String> {
    let nonempty = |v: Option<String>| v.filter(|s| !s.is_empty());
    nonempty(env(name)).or_else(|| {
        name.strip_prefix("WW_")
            .and_then(|rest| nonempty(env(&format!("DS4_{rest}"))))
    })
}

/// `--base`, else `WW_BASE`, else `http://127.0.0.1:<port>` with `WW_PORT`, else the port of the engine
/// server running in the same container (`serve_port`), else 8001; a trailing `/` is dropped.
pub fn resolve_base(
    flag: Option<&str>,
    env: &dyn Fn(&str) -> Option<String>,
    serve_port: Option<String>,
) -> String {
    let base = match flag.filter(|s| !s.is_empty()) {
        Some(b) => b.to_string(),
        None => ww_get(env, "WW_BASE").unwrap_or_else(|| {
            format!(
                "http://127.0.0.1:{}",
                ww_get(env, "WW_PORT")
                    .or(serve_port)
                    .unwrap_or_else(|| "8001".into())
            )
        }),
    };
    base.trim_end_matches('/').to_string()
}

/// The `--port` of a `white-whale serve` command line (NUL-separated, as `/proc/<pid>/cmdline` holds it), or
/// `None` for any other process. Compose passes the port as an argument (`serve --port ${WW_PORT:-8001}`),
/// not as an environment variable, so this is how `docker exec <engine> white-whale top` finds it.
pub fn serve_port(cmdline: &[u8]) -> Option<String> {
    let args: Vec<String> = cmdline
        .split(|b| *b == 0)
        .filter(|a| !a.is_empty())
        .map(|a| String::from_utf8_lossy(a).into_owned())
        .collect();
    let exe = args.first()?.rsplit('/').next()?.to_string();
    if !matches!(exe.as_str(), "white-whale" | "ds4-flash-rs") || !args.iter().any(|a| a == "serve")
    {
        return None;
    }
    let port = args
        .iter()
        .enumerate()
        .find_map(|(i, a)| match a.strip_prefix("--port") {
            Some("") => args.get(i + 1).cloned(),
            Some(rest) => rest.strip_prefix('=').map(str::to_string),
            None => None,
        });
    // `serve` without `--port` listens on the engine's default.
    Some(port.unwrap_or_else(|| "8001".into())).filter(|p| p.parse::<u16>().is_ok())
}

/// `--gpus`; else, inside a container that the NVIDIA runtime gave a device subset
/// (`NVIDIA_VISIBLE_DEVICES` set to indices or UUIDs, which `nvidia-smi` renumbers from 0), every visible GPU
/// (empty list); else `WW_GPUS`; else `1,2` (host indices or UUIDs, passed to `nvidia-smi -i`).
pub fn resolve_gpus(flag: Option<&str>, env: &dyn Fn(&str) -> Option<String>) -> String {
    if let Some(f) = flag.filter(|s| !s.is_empty()) {
        return f.to_string();
    }
    let subset = env("NVIDIA_VISIBLE_DEVICES")
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| !matches!(v.as_str(), "" | "all" | "none" | "void"));
    if subset {
        return String::new();
    }
    ww_get(env, "WW_GPUS").unwrap_or_else(|| "1,2".into())
}

/// Where the key came from (shown in the header; the key itself is never printed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeySource {
    Flag,
    Env(String),
    File(PathBuf, String),
    None,
}

impl KeySource {
    pub fn describe(&self) -> String {
        match self {
            KeySource::Flag => "key: --api-key".into(),
            KeySource::Env(n) => format!("key: ${n}"),
            KeySource::File(p, n) => format!("key: {n} from {}", p.display()),
            KeySource::None => "key: none".into(),
        }
    }
}

/// The env files `tools/ww_env.py` `env_files()` reads, in lookup order: `WW_ENV_FILE` from the environment
/// alone; else the file `<repo>/deploy/.env` names in its own `WW_ENV_FILE` line (a leading `~/` is expanded),
/// then `<repo>/deploy/.env`.
pub fn env_files(env: &dyn Fn(&str) -> Option<String>, repo: &Path) -> Vec<PathBuf> {
    if let Some(f) = ww_get(env, "WW_ENV_FILE") {
        return vec![PathBuf::from(f)];
    }
    let deploy = repo.join("deploy/.env");
    let mut out = Vec::new();
    let text = std::fs::read_to_string(&deploy).unwrap_or_default();
    if let Some((_, named)) = file_values(&text)
        .into_iter()
        .find(|(k, _)| k == "WW_ENV_FILE")
    {
        if !named.is_empty() {
            let home = env("HOME").unwrap_or_default();
            match named.strip_prefix("~/") {
                Some(rest) if !home.is_empty() => out.push(Path::new(&home).join(rest)),
                _ => out.push(PathBuf::from(&named)),
            }
        }
    }
    out.push(deploy);
    out
}

/// `KEY=value` lines of an env file (first occurrence wins, `#` lines skipped); empty on error.
pub fn file_values(text: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some((k, v)) = line.split_once('=') {
            let k = k.trim();
            if k.starts_with('#') || out.iter().any(|(x, _)| x == k) {
                continue;
            }
            out.push((k.to_string(), v.trim().to_string()));
        }
    }
    out
}

/// `--api-key` (an explicitly empty flag disables the header; `env:NAME` reads the variable NAME and `file:PATH`
/// the first line of PATH, so the key stays off the process's command line), else the first non-empty of
/// `KEY_NAMES` in the environment, else each of `KEY_NAMES` in every env file (in lookup order) before the next name.
pub fn resolve_key(
    flag: Option<&str>,
    env: &dyn Fn(&str) -> Option<String>,
    files: &[PathBuf],
    read: &dyn Fn(&Path) -> Option<String>,
) -> (Option<String>, KeySource) {
    if let Some(name) = flag.and_then(|k| k.strip_prefix("env:")) {
        return match env(name).filter(|v| !v.is_empty()) {
            Some(v) => (Some(v), KeySource::Env(name.into())),
            None => (None, KeySource::None),
        };
    }
    if let Some(path) = flag.and_then(|k| k.strip_prefix("file:")) {
        let path = PathBuf::from(path);
        let first = read(&path).and_then(|t| t.lines().next().map(|l| l.trim().to_string()));
        return match first.filter(|v| !v.is_empty()) {
            Some(v) => (Some(v), KeySource::File(path, "--api-key file".into())),
            None => (None, KeySource::None),
        };
    }
    if let Some(k) = flag {
        return if k.is_empty() {
            (None, KeySource::None)
        } else {
            (Some(k.to_string()), KeySource::Flag)
        };
    }
    for name in KEY_NAMES {
        if let Some(v) = ww_get(env, name) {
            return (Some(v), KeySource::Env(name.into()));
        }
    }
    // Name by name over every file, as Compose resolves the server's ${WW_API_KEY:-${LITELLM_MASTER_KEY}}.
    let parsed: Vec<(&PathBuf, Vec<(String, String)>)> = files
        .iter()
        .filter_map(|p| read(p).map(|text| (p, file_values(&text))))
        .collect();
    for name in KEY_NAMES {
        for (path, values) in &parsed {
            if let Some((_, v)) = values.iter().find(|(k, v)| k == name && !v.is_empty()) {
                return (Some(v.clone()), KeySource::File((*path).clone(), name.into()));
            }
        }
    }
    (None, KeySource::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let m: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    #[test]
    fn base_order() {
        assert_eq!(
            resolve_base(None, &env_of(&[]), None),
            "http://127.0.0.1:8001"
        );
        assert_eq!(
            resolve_base(None, &env_of(&[("WW_PORT", "9000")]), Some("7000".into())),
            "http://127.0.0.1:9000"
        );
        assert_eq!(
            resolve_base(None, &env_of(&[("DS4_PORT", "9001")]), None),
            "http://127.0.0.1:9001"
        );
        let e = env_of(&[("WW_BASE", "http://h:1/"), ("WW_PORT", "9000")]);
        assert_eq!(resolve_base(None, &e, None), "http://h:1");
        assert_eq!(resolve_base(Some("http://x:2"), &e, None), "http://x:2");
        assert_eq!(
            resolve_base(
                None,
                &env_of(&[("WW_BASE", ""), ("DS4_BASE", "http://old:3")]),
                None
            ),
            "http://old:3"
        );
        // Inside the engine container: the server's own --port when WW_PORT is not set.
        assert_eq!(
            resolve_base(None, &env_of(&[]), Some("8123".into())),
            "http://127.0.0.1:8123"
        );
    }

    #[test]
    fn serve_port_from_cmdline() {
        let c = |args: &[&str]| args.join("\0").into_bytes();
        let compose = c(&[
            "/usr/local/bin/white-whale",
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "8123",
            "--max-context",
            "524288",
        ]);
        assert_eq!(serve_port(&compose), Some("8123".into()));
        assert_eq!(
            serve_port(&c(&["white-whale", "serve", "--port=9001"])),
            Some("9001".into())
        );
        assert_eq!(
            serve_port(&c(&["ds4-flash-rs", "serve"])),
            Some("8001".into())
        );
        assert_eq!(
            serve_port(&c(&["/sbin/docker-init", "--", "white-whale", "serve"])),
            None
        );
        assert_eq!(serve_port(&c(&["white-whale", "top"])), None);
        assert_eq!(
            serve_port(&c(&["white-whale", "serve", "--port", "x"])),
            None
        );
        assert_eq!(serve_port(b""), None);
    }

    #[test]
    fn gpus_order() {
        assert_eq!(resolve_gpus(None, &env_of(&[])), "1,2");
        assert_eq!(
            resolve_gpus(None, &env_of(&[("WW_GPUS", "GPU-abc")])),
            "GPU-abc"
        );
        assert_eq!(resolve_gpus(Some("0"), &env_of(&[("WW_GPUS", "3")])), "0");
        // Engine container: the runtime renumbers its device subset from 0, so show every visible GPU.
        let c = env_of(&[("NVIDIA_VISIBLE_DEVICES", "1,2"), ("WW_GPUS", "1,2")]);
        assert_eq!(resolve_gpus(None, &c), "");
        assert_eq!(resolve_gpus(Some("0"), &c), "0");
        // `docker run --gpus all`: host numbering, so the host default applies.
        assert_eq!(
            resolve_gpus(None, &env_of(&[("NVIDIA_VISIBLE_DEVICES", "all")])),
            "1,2"
        );
    }

    #[test]
    fn key_order() {
        let files = vec![PathBuf::from("/a/.env"), PathBuf::from("/b/.env")];
        let read = |p: &Path| match p.to_str().unwrap() {
            "/a/.env" => Some("# c\nOTHER=1\nLITELLM_MASTER_KEY=\n".to_string()),
            "/b/.env" => Some("DSV41_API_KEY=fromb\nWW_API_KEY=wwb\n".to_string()),
            _ => None,
        };
        // Flag wins; an empty flag means "no header".
        assert_eq!(
            resolve_key(Some("f"), &env_of(&[("WW_API_KEY", "e")]), &files, &read).1,
            KeySource::Flag
        );
        assert_eq!(
            resolve_key(Some(""), &env_of(&[("WW_API_KEY", "e")]), &files, &read),
            (None, KeySource::None)
        );
        // env:NAME and file:PATH keep the key off the command line; missing or empty = no header.
        assert_eq!(
            resolve_key(Some("env:MY_KEY"), &env_of(&[("MY_KEY", "k1")]), &files, &read),
            (Some("k1".into()), KeySource::Env("MY_KEY".into()))
        );
        assert_eq!(
            resolve_key(Some("env:MY_KEY"), &env_of(&[("WW_API_KEY", "e")]), &files, &read),
            (None, KeySource::None)
        );
        let read_key = |p: &Path| (p.to_str() == Some("/run/key")).then(|| "k2\n".to_string());
        assert_eq!(
            resolve_key(Some("file:/run/key"), &env_of(&[]), &files, &read_key),
            (
                Some("k2".into()),
                KeySource::File("/run/key".into(), "--api-key file".into())
            )
        );
        assert_eq!(
            resolve_key(Some("file:/missing"), &env_of(&[]), &files, &read_key),
            (None, KeySource::None)
        );
        // Environment in KEY_NAMES order, empty values skipped.
        let e = env_of(&[
            ("WW_API_KEY", ""),
            ("LITELLM_MASTER_KEY", "lm"),
            ("DSV41_API_KEY", "ds"),
        ]);
        assert_eq!(
            resolve_key(None, &e, &files, &read),
            (
                Some("lm".into()),
                KeySource::Env("LITELLM_MASTER_KEY".into())
            )
        );
        assert_eq!(
            resolve_key(None, &env_of(&[("DS4_API_KEY", "legacy")]), &files, &read).1,
            KeySource::Env("WW_API_KEY".into())
        );
        // Then files in turn: /a has only an empty key, /b has WW_API_KEY ahead of DSV41_API_KEY by name order.
        assert_eq!(
            resolve_key(None, &env_of(&[]), &files, &read),
            (
                Some("wwb".into()),
                KeySource::File("/b/.env".into(), "WW_API_KEY".into())
            )
        );
        assert_eq!(
            resolve_key(None, &env_of(&[]), &[], &read),
            (None, KeySource::None)
        );
        // Name by name over all files (the server's key under Compose): a later file's WW_API_KEY beats an
        // earlier file's LITELLM_MASTER_KEY.
        let read2 = |p: &Path| match p.to_str().unwrap() {
            "/a/.env" => Some("LITELLM_MASTER_KEY=lma\n".to_string()),
            "/b/.env" => Some("WW_API_KEY=wwb\n".to_string()),
            _ => None,
        };
        assert_eq!(
            resolve_key(None, &env_of(&[]), &files, &read2),
            (
                Some("wwb".into()),
                KeySource::File("/b/.env".into(), "WW_API_KEY".into())
            )
        );
    }

    #[test]
    fn env_file_order() {
        let repo = Path::new("/repo");
        assert_eq!(
            env_files(&env_of(&[("HOME", "/h")]), repo),
            vec![PathBuf::from("/repo/deploy/.env")]
        );
        // deploy/.env may name one more file (the bridge); it is read first.
        let dir = std::env::temp_dir().join(format!("ww-top-env-files-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("deploy")).unwrap();
        std::fs::write(
            dir.join("deploy/.env"),
            "WW_ENV_FILE=~/other/.env\nWW_PORT=1\n",
        )
        .unwrap();
        assert_eq!(
            env_files(&env_of(&[("HOME", "/h")]), &dir),
            vec![PathBuf::from("/h/other/.env"), dir.join("deploy/.env")]
        );
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(
            env_files(&env_of(&[("HOME", "/h"), ("WW_ENV_FILE", "/x")]), repo),
            vec![PathBuf::from("/x")]
        );
    }
}
