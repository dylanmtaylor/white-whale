// SPDX-License-Identifier: MIT
//! `WW_TOKENIZER`: which implementation encodes the ordinary text of a prompt (docs/notes/tokenizer-fast-2026-12-13.md).
//!
//! - `hf` (default): HF `tokenizers`, as before.
//! - `fast`: [`crate::tokenizer_fast::FastTokenizer`] on the request's thread; ids identical to `hf`.
//! - `parallel`: `fast`, and a text span of [`crate::tokenizer_fast::PARALLEL_MIN_BYTES`] or more is cut at proven
//!   split points and encoded on a dedicated pool of `POOL_THREADS` threads (created at first use).
//!
//! Runtime-switchable through `/admin/flags`; read once per request when its prompt is encoded. `fast` and
//! `parallel` need the fast path, built at boot from the served tokenizer: a tokenizer.json of another shape leaves
//! it unavailable, a boot with `fast` / `parallel` then fails and a runtime change to them is refused.
use crate::tokenizer_fast::FastTokenizer;
use std::sync::{
    atomic::{AtomicBool, Ordering::Relaxed},
    OnceLock,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Hf,
    Fast,
    Parallel,
}

impl Mode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Mode::Hf => "hf",
            Mode::Fast => "fast",
            Mode::Parallel => "parallel",
        }
    }
    fn code(self) -> u64 {
        self as u64
    }
    fn from_code(c: u64) -> Self {
        match c {
            1 => Mode::Fast,
            2 => Mode::Parallel,
            _ => Mode::Hf,
        }
    }
}

/// Threads of the `parallel` pool.
pub(crate) const POOL_THREADS: usize = 8;

/// `None` / empty = hf; else `hf`, `fast` or `parallel` exactly.
pub(crate) fn parse(v: Option<&str>) -> Result<Mode, String> {
    match v {
        None | Some("") | Some("hf") => Ok(Mode::Hf),
        Some("fast") => Ok(Mode::Fast),
        Some("parallel") => Ok(Mode::Parallel),
        Some(s) => Err(format!("WW_TOKENIZER must be empty, hf, fast or parallel, got {s:?}")),
    }
}

/// The runtime-flag encoding (`runtime_flags::FLAGS`).
pub(crate) fn encode(v: Option<&str>) -> u64 {
    parse(v).unwrap_or_default().code()
}

fn boot() -> Mode {
    static BOOT: OnceLock<Mode> = OnceLock::new();
    // `validate_env` failed the boot on a bad value; the tests read here.
    *BOOT.get_or_init(|| parse(crate::env::var("WW_TOKENIZER").ok().as_deref()).unwrap_or_default())
}

/// Set once at boot when the fast path was built for the served tokenizer.
static AVAILABLE: AtomicBool = AtomicBool::new(false);

/// Builds the fast path from the served tokenizer (its own serialization, so both read the same file). Fails the
/// boot on a bad `WW_TOKENIZER` value, or when it asks for `fast` / `parallel` and the tokenizer is not supported.
pub(crate) fn build(tokenizer: &tokenizers::Tokenizer) -> anyhow::Result<Option<FastTokenizer>> {
    let mode = parse(crate::env::var("WW_TOKENIZER").ok().as_deref()).map_err(anyhow::Error::msg)?;
    match from_served(tokenizer) {
        Ok(f) => {
            AVAILABLE.store(true, Relaxed);
            Ok(Some(f))
        }
        Err(e) if mode == Mode::Hf => {
            eprintln!("tokenizer: fast path unavailable ({e:#}); WW_TOKENIZER=fast|parallel will be refused");
            Ok(None)
        }
        Err(e) => Err(e.context(format!("WW_TOKENIZER={} needs the fast tokenizer path", mode.name()))),
    }
}

#[cfg(test)]
pub(crate) fn set_available_for_test(on: bool) {
    AVAILABLE.store(on, Relaxed);
}

/// The fast path for `tokenizer`, from its own serialization.
pub(crate) fn from_served(tokenizer: &tokenizers::Tokenizer) -> anyhow::Result<FastTokenizer> {
    let json = tokenizer.to_string(false).map_err(|e| anyhow::anyhow!("{e}"))?;
    FastTokenizer::from_json(&serde_json::from_str(&json)?)
}

/// `/admin/flags` refusal for `fast` / `parallel` when the boot could not build the fast path.
pub(crate) fn refusal(value: Option<&str>) -> Option<String> {
    let mode = parse(value).ok()?;
    (mode != Mode::Hf && !AVAILABLE.load(Relaxed)).then(|| {
        format!(
            "WW_TOKENIZER={} needs the fast tokenizer path, which this boot's tokenizer.json does not support",
            mode.name()
        )
    })
}

/// The boot line, only with a mode other than hf set at boot.
pub(crate) fn boot_line() -> Option<String> {
    let mode = boot();
    (mode != Mode::Hf).then(|| {
        format!(
            "tokenizer: {} (ids identical to HF tokenizers; WW_TOKENIZER)",
            mode.name()
        )
    })
}

/// The mode in effect: a runtime override wins over the boot environment. Read once per request.
pub(crate) fn configured() -> Mode {
    crate::runtime_flags::TOKENIZER.get().map_or_else(boot, Mode::from_code)
}

/// The `parallel` pool (created at first use).
pub(crate) fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(POOL_THREADS)
            .thread_name(|i| format!("ww-tokenize-{i}"))
            .build()
            .expect("tokenizer thread pool")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_is_strict() {
        assert_eq!(parse(None), Ok(Mode::Hf));
        assert_eq!(parse(Some("")), Ok(Mode::Hf));
        assert_eq!(parse(Some("hf")), Ok(Mode::Hf));
        assert_eq!(parse(Some("fast")), Ok(Mode::Fast));
        assert_eq!(parse(Some("parallel")), Ok(Mode::Parallel));
        for bad in ["Fast", "1", "onig", " fast"] {
            assert!(parse(Some(bad)).is_err(), "{bad}");
        }
        for m in [Mode::Hf, Mode::Fast, Mode::Parallel] {
            assert_eq!(Mode::from_code(encode(Some(m.name()))), m);
        }
    }

    /// The fast path's class table equals Oniguruma's (the engine HF runs the pre-tokenizer regexes on) for every
    /// Unicode scalar value. CPU only, ~1 s. Fails when a dependency bump changes either side's Unicode tables.
    #[test]
    fn class_table_matches_oniguruma_for_every_scalar_value() {
        let table = crate::tokenizer_fast::Classes::shared();
        let onig: Vec<onig::Regex> = [r"\p{N}", r"\p{L}", r"\p{M}", r"\p{P}", r"\p{S}", r"\s"]
            .iter()
            .map(|p| onig::Regex::new(&format!(r"\A{p}\z")).unwrap())
            .collect();
        let mut buf = [0u8; 4];
        for cp in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(cp) else { continue };
            let s = c.encode_utf8(&mut buf);
            for (bit, re) in onig.iter().enumerate() {
                assert_eq!(re.is_match(s), table.get(c) & (1 << bit) != 0, "U+{cp:04X} class {bit}");
            }
        }
    }

    /// HF `plain` and the fast path from the served tokenizer's serialization; fails, naming the path, without the
    /// pack (the tests that call it are ignored when the pack was absent at build time: build.rs `ww_pack`).
    fn pack() -> (tokenizers::Tokenizer, FastTokenizer) {
        let dir = std::path::PathBuf::from(
            crate::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()),
        );
        let mut t = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap_or_else(|e| {
            panic!("no tokenizer.json under {} (WW_PACK): this test needs the model pack: {e}", dir.display())
        });
        // `from_served`, not `build`: `build` publishes availability, which the runtime-flag test sets itself.
        let fast = from_served(&t).expect("the pack's tokenizer.json is the supported shape");
        t.with_added_vocabulary(tokenizers::AddedVocabulary::new());
        (t, fast)
    }

    fn hf(t: &tokenizers::Tokenizer, s: &str) -> Vec<u32> {
        t.encode(s, false).unwrap().get_ids().to_vec()
    }

    /// Exactness against HF (CPU only, a few seconds; needs the pack, else ignored with the reason): every string up to five
    /// characters over the regex's edge alphabet, a seeded random corpus (code, JSON, Markdown, whitespace runs,
    /// numbers, CJK, emoji, marks, control characters, random scalar values), this repository's own sources and
    /// docs, and the 25.6k edit prompt; serial, parallel with 64-byte chunks, and through `Prompt::encode_with`.
    #[test]
    #[cfg_attr(not(ww_pack), ignore = "needs the model pack's tokenizer.json (WW_PACK); absent at build time")]
    fn fast_and_parallel_ids_equal_hf() {
        use crate::tokenizer_fast::corpus;
        let (t, fast) = pack();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for s in corpus::exhaustive(5) {
            assert_eq!(fast.encode(&s), hf(&t, &s), "{s:?}");
        }
        let mut texts: Vec<String> = (0..2000).map(|i| corpus::sample(20261213 + i)).collect();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for dir in ["src", "docs", "tools", "native"] {
            for e in std::fs::read_dir(root.join(dir)).unwrap().flatten() {
                if let Ok(text) = std::fs::read_to_string(e.path()) {
                    texts.push(text);
                }
            }
        }
        let functions: Vec<String> = (0..700)
            .map(|i| {
                format!(
                    "def func_{i}(x, y):\n    result = x * {i} + y\n    if result > {}:\n        return result - {i}\n    return result\n",
                    i * 3
                )
            })
            .collect();
        texts.push(format!(
            "Here is a Python module:\n\n{}\n\nRewrite func_50 through func_90 with type hints and a one-line docstring each. Output only code.",
            functions.join("\n")
        ));
        for s in &texts {
            let r = hf(&t, s);
            assert_eq!(fast.encode(s), r, "serial: {:?}", &s[..s.len().min(120)]);
            assert_eq!(
                pool.install(|| fast.encode_parallel_min(s, 64)),
                r,
                "parallel: {:?}",
                &s[..s.len().min(120)]
            );
        }
        // Through the prompt renderer: control tokens, the text cache and every encoder agree.
        let full = tokenizers::Tokenizer::from_file(
            std::path::PathBuf::from(
                crate::env::var_os("WW_PACK").unwrap_or_else(|| "/mnt/models/dsv41-flash-1214-exl3".into()),
            )
            .join("tokenizer.json"),
        )
        .unwrap();
        let plain = t;
        let body = texts[2000..].join("\n\n<｜User｜> spelled in text </think>\n");
        let req = serde_json::json!({"model": "m", "messages": [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": body},
        ]});
        let (prompt, _, _) = crate::chat::render(&req).unwrap();
        let want = prompt.encode(&full, &plain, None).unwrap();
        use crate::chat::TextEncoder;
        for enc in [TextEncoder::Fast(&fast), TextEncoder::Parallel(&fast, &pool)] {
            let cache = crate::chat::TextCache::default();
            assert_eq!(prompt.encode_with(&full, &plain, None, enc).unwrap(), want);
            assert_eq!(prompt.encode_with(&full, &plain, Some(&cache), enc).unwrap(), want);
            assert_eq!(
                prompt.encode_with(&full, &plain, Some(&cache), enc).unwrap(),
                want,
                "cache hit"
            );
        }
    }
}
