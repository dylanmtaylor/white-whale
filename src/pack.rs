//! The model pack check at boot. White Whale serves Diffbot's DeepSeek V4.1 Flash 1214 EXL3 pack
//! (`diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000`) and nothing else: the prompt
//! encoding (src/chat.rs, grounding markers), the bundled cold plans and the drafter defaults
//! follow that pack. The 1017 pack is served by the `1017-pack` git tag
//! (image `ghcr.io/theogravity/white-whale:1017`, the same image as `0.1.1`).
//!
//! The pack is identified by the base checkpoint its `config.json` names
//! (`quantization_config.source`: `deepseek-ai/DeepSeek-V4.1-Flash-1214@<revision>`); any other
//! checkpoint fails the boot. The fingerprint (SHA-256 over `config.json` and
//! `model.safetensors.index.json`) is logged, reported in `/metrics` `model_pack` and
//! `/v1/models` `metadata`, and keyed into every prefix snapshot (src/prefix.rs
//! `namespace_with`). Notes: docs/notes/pack-1214-2026-12-14.md.
use anyhow::{bail, ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, sync::OnceLock};

/// The pack this engine serves.
pub(crate) const PACK: &str = "1214";
/// The Hugging Face repository of the pack.
pub(crate) const REPO: &str = "diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000";
/// The base checkpoint and revision the pack's `config.json` names.
const BASE: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
const BASE_REVISION: &str = "1589ebaad349c28fa53ee02584ff0b48c1728522";
/// Where to go for a checkpoint this build does not serve.
const OTHER_PACKS: &str = "the 1017 pack (diffbot/DeepSeek-V4.1-Flash-EXL3-3bpw-2x-RTX-PRO-6000) is served by the \
     `1017-pack` git tag, image ghcr.io/theogravity/white-whale:1017 (its compose file and plans come from that tag)";

/// What the boot found (`/metrics` `model_pack`, `/v1/models` `metadata`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct Info {
    /// Always `1214`.
    pub pack: &'static str,
    pub repo: &'static str,
    /// The base checkpoint and its revision, from `config.json`.
    pub base: String,
    pub base_revision: String,
    /// SHA-256 over `config.json` and `model.safetensors.index.json` (hex).
    pub fingerprint: String,
}

/// The fingerprint of a pack's metadata: length-prefixed `config.json`, then the index.
pub(crate) fn fingerprint(config: &[u8], index: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"white-whale model pack fingerprint v1");
    for part in [config, index] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().into()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Identify a pack from its `config.json` and index bytes; an error for every pack but 1214.
pub(crate) fn identify(config: &[u8], index: &[u8]) -> Result<Info> {
    let cfg: serde_json::Value = serde_json::from_slice(config).context("config.json is not JSON")?;
    let _: serde_json::Value = serde_json::from_slice(index).context("model.safetensors.index.json is not JSON")?;
    ensure!(
        cfg["model_type"] == "deepseek_v41",
        "config.json model_type is {}, not deepseek_v41: not a DeepSeek V4.1 Flash pack",
        cfg["model_type"]
    );
    let source = cfg["quantization_config"]["source"].as_str().unwrap_or("");
    let named = source.split([':', ' ']).next().unwrap_or("");
    let (base, revision) = named.split_once('@').unwrap_or((named, ""));
    if base != BASE || revision != BASE_REVISION {
        let found = if named.is_empty() { "no base checkpoint in quantization_config.source".to_owned() } else { named.to_owned() };
        bail!(
            "unsupported model pack: config.json names {found}; this engine serves the 1214 pack ({REPO}, base \
             {BASE}@{BASE_REVISION}) only. Point --model-dir (the mounted model pack) at it; {OTHER_PACKS}"
        );
    }
    Ok(Info {
        pack: PACK,
        repo: REPO,
        base: base.to_owned(),
        base_revision: revision.to_owned(),
        fingerprint: hex(&fingerprint(config, index)),
    })
}

/// `WW_DRAFTER=code` overlays `<pack>/drafter-code-k7`. The 1214 pack ships no code-tuned head
/// (its RELEASE_NOTES.md: the 1017 one was built for 1017), so a missing overlay is refused with
/// the way out instead of a file error; a head placed there is used.
pub(crate) fn check_drafter(root: &Path, drafter: Option<&str>) -> Result<()> {
    if drafter == Some("code") && !root.join("drafter-code-k7").is_dir() {
        bail!(
            "WW_DRAFTER=code needs a code-tuned drafter head in {}, and the 1214 pack ships none: set \
             WW_DRAFTER=released (the pack's DSpark drafter) or none",
            root.join("drafter-code-k7").display()
        );
    }
    Ok(())
}

static BOOT: OnceLock<Info> = OnceLock::new();

/// Check the pack at `root` once per process (`Model::open`), log it and remember it. A second
/// call with another pack fails (one process serves one checkpoint).
pub(crate) fn boot(root: &Path) -> Result<&'static Info> {
    let config = fs::read(root.join("config.json")).with_context(|| format!("reading {}/config.json", root.display()))?;
    let index = fs::read(root.join("model.safetensors.index.json"))
        .with_context(|| format!("reading {}/model.safetensors.index.json", root.display()))?;
    let info = identify(&config, &index)?;
    check_drafter(root, crate::env::var("WW_DRAFTER").ok().as_deref())?;
    let stored = BOOT.get_or_init(|| info.clone());
    ensure!(*stored == info, "a second model pack in one process ({} after {})", info.fingerprint, stored.fingerprint);
    eprintln!(
        "model pack: {} ({}, base {}@{}, fingerprint {})",
        stored.pack,
        root.display(),
        stored.base,
        &stored.base_revision[..8],
        &stored.fingerprint[..16]
    );
    Ok(stored)
}

/// The pack this process booted (`None` before `boot`, and in tests that never open a model).
pub(crate) fn current() -> Option<&'static Info> {
    BOOT.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG_1214: &str = include_str!("../tests/fixtures/pack/1214/config.json");
    const CONFIG_1017: &str = include_str!("../tests/fixtures/pack/1017/config.json");
    const INDEX_1214: &str = include_str!("../tests/fixtures/pack/1214/model.safetensors.index.json");
    const INDEX_1017: &str = include_str!("../tests/fixtures/pack/1017/model.safetensors.index.json");

    #[test]
    fn the_1214_pack_is_identified() {
        let info = identify(CONFIG_1214.as_bytes(), INDEX_1214.as_bytes()).unwrap();
        assert_eq!((info.pack, info.repo), ("1214", REPO));
        assert_eq!((info.base.as_str(), info.base_revision.as_str()), (BASE, BASE_REVISION));
        assert_eq!(info.fingerprint, hex(&fingerprint(CONFIG_1214.as_bytes(), INDEX_1214.as_bytes())));
        assert_eq!(info.fingerprint.len(), 64);
    }

    #[test]
    fn the_1017_pack_is_refused_with_the_way_to_serve_it() {
        let err = identify(CONFIG_1017.as_bytes(), INDEX_1017.as_bytes()).unwrap_err().to_string();
        assert!(err.contains("deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170"), "{err}");
        assert!(err.contains("1017-pack") && err.contains("white-whale:1017") && err.contains("--model-dir"), "{err}");
    }

    #[test]
    fn unknown_checkpoints_are_refused() {
        // Another revision of the 1214 base, no source at all, another model type, not JSON.
        let other = CONFIG_1214.replace(BASE_REVISION, "0000000000000000000000000000000000000000");
        for (config, want) in [
            (other.as_str(), "unsupported model pack"),
            (r#"{"model_type":"deepseek_v41","quantization_config":{}}"#, "no base checkpoint"),
            (r#"{"model_type":"llama"}"#, "not deepseek_v41"),
            ("{", "not JSON"),
        ] {
            let err = identify(config.as_bytes(), INDEX_1214.as_bytes()).unwrap_err().to_string();
            assert!(err.contains(want), "{want}: {err}");
        }
        assert!(identify(CONFIG_1214.as_bytes(), b"[").is_err());
    }

    #[test]
    fn the_fingerprint_covers_config_and_index() {
        let base = fingerprint(CONFIG_1214.as_bytes(), INDEX_1214.as_bytes());
        assert_ne!(base, fingerprint(CONFIG_1214.as_bytes(), INDEX_1017.as_bytes()));
        assert_ne!(base, fingerprint(CONFIG_1017.as_bytes(), INDEX_1214.as_bytes()));
        // Length-prefixed: moving bytes between the two parts changes it.
        assert_ne!(fingerprint(b"ab", b"c"), fingerprint(b"a", b"bc"));
    }

    #[test]
    fn a_code_drafter_needs_its_overlay() {
        let dir = tempfile::tempdir().unwrap();
        for ok in [None, Some("none"), Some("released")] {
            check_drafter(dir.path(), ok).unwrap();
        }
        let err = check_drafter(dir.path(), Some("code")).unwrap_err().to_string();
        assert!(err.contains("WW_DRAFTER=released"), "{err}");
        fs::create_dir(dir.path().join("drafter-code-k7")).unwrap();
        check_drafter(dir.path(), Some("code")).unwrap();
    }
}
