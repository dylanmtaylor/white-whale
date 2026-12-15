//! Content-addressed snapshots at exact prefill boundaries. A file contains
//! target KV only. The decoder always evaluates the remaining prompt and output.
use crate::{
    attention::AttentionState,
    restore_timing::{timed, Host, Tier},
};
use anyhow::{ensure, Context, Result};
use bytes::Bytes;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeSet, HashMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::SystemTime,
};

pub(crate) type Key = [u8; 32];
/// The snapshot namespace's magic (hashed into every key) and the file magic
/// of a snapshot whose payload checksum is SHA-256.
const MAGIC: &[u8; 8] = b"DS4KV004";
/// File magics of snapshots whose payload checksum is BLAKE3 / XXH3-128
/// (`WW_PREFIX_CHECKSUM`). Same header layout and key; only the 32-byte
/// digest field's algorithm differs (XXH3-128: its canonical big-endian 16
/// bytes, then 16 zero bytes).
const MAGIC_BLAKE3: &[u8; 8] = b"DS4KV4B3";
const MAGIC_XXH3: &[u8; 8] = b"DS4KV4X3";
const HEADER: usize = 8 + 32 + 32;
/// The name prefix of a persist's temp file (`tempfile`'s default), removed
/// by `trim_disk_in` when a killed process left one (review P4).
const TEMP_PREFIX: &str = ".tmp";

/// `WW_PREFIX_CHECKSUM`: the payload checksum written into new snapshot
/// files. A file names its algorithm in its magic, and reads verify every
/// file with the algorithm it names, so files of any kind restore under any
/// setting. Verification is never skipped. The threat is corruption of our
/// own files (truncation, partial writes, bit rot), not an adversary, so a
/// non-cryptographic 128-bit hash (XXH3-128) is an adequate guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Checksum {
    Sha256,
    Blake3,
    Xxh3,
}
/// One checksum computed over a payload in pieces (`read_file` hashes each
/// chunk while the next one is read).
pub(crate) enum Streaming {
    Sha256(Sha256),
    Blake3(Box<blake3::Hasher>),
    Xxh3(Box<twox_hash::XxHash3_128>),
}
impl Streaming {
    pub(crate) fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha256(h) => h.update(data),
            Self::Blake3(h) => {
                h.update(data);
            }
            Self::Xxh3(h) => h.write(data),
        }
    }
    pub(crate) fn finish(self) -> [u8; 32] {
        match self {
            Self::Sha256(h) => h.finalize().into(),
            Self::Blake3(h) => *h.finalize().as_bytes(),
            Self::Xxh3(h) => xxh3_field(h.finish_128()),
        }
    }
}
/// The 32-byte digest field of an XXH3-128 value.
fn xxh3_field(value: u128) -> [u8; 32] {
    let mut out = [0u8; 32];
    out[..16].copy_from_slice(&value.to_be_bytes());
    out
}
impl Checksum {
    fn magic(self) -> &'static [u8; 8] {
        match self {
            Self::Sha256 => MAGIC,
            Self::Blake3 => MAGIC_BLAKE3,
            Self::Xxh3 => MAGIC_XXH3,
        }
    }
    fn of_magic(magic: &[u8]) -> Option<Self> {
        [Self::Sha256, Self::Blake3, Self::Xxh3].into_iter().find(|c| c.magic() == magic)
    }
    /// The 32-byte digest field of a payload, on this thread (readers run in
    /// parallel beside decode, so a hash takes no other cores). XXH3 uses
    /// `twox-hash`, which picks AVX2 at run time (the engine is built without
    /// a target CPU, so a compile-time choice would run its SSE2 path).
    pub(crate) fn digest(self, data: &[u8]) -> [u8; 32] {
        match self {
            Self::Sha256 => Sha256::digest(data).into(),
            Self::Blake3 => *blake3::hash(data).as_bytes(),
            Self::Xxh3 => xxh3_field(twox_hash::XxHash3_128::oneshot(data)),
        }
    }
    pub(crate) fn streaming(self) -> Streaming {
        match self {
            Self::Sha256 => Streaming::Sha256(Sha256::new()),
            Self::Blake3 => Streaming::Blake3(Box::new(blake3::Hasher::new())),
            Self::Xxh3 => Streaming::Xxh3(Box::new(twox_hash::XxHash3_128::new())),
        }
    }
    #[cfg(test)]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
            Self::Xxh3 => "xxh3",
        }
    }
}
/// `WW_PREFIX_CHECKSUM`: unset, empty or `xxh3` = XXH3-128 (the default since
/// 2026-12-13, §8.3 of docs/notes/context-restore-400k-2026-12-13.md); `sha256`; `blake3`.
pub(crate) fn parse_checksum(value: Option<&str>) -> Result<Checksum> {
    match value.map(str::trim) {
        None | Some("") | Some("xxh3") => Ok(Checksum::Xxh3),
        Some("sha256") => Ok(Checksum::Sha256),
        Some("blake3") => Ok(Checksum::Blake3),
        Some(other) => anyhow::bail!("WW_PREFIX_CHECKSUM must be sha256, blake3 or xxh3, got {other:?}"),
    }
}
pub(crate) fn valid_checksum(v: &str) -> bool {
    matches!(v, "sha256" | "blake3" | "xxh3")
}
pub(crate) fn encode_checksum(v: Option<&str>) -> u64 {
    match parse_checksum(v) {
        Ok(Checksum::Sha256) => 0,
        Ok(Checksum::Blake3) => 1,
        _ => 2,
    }
}
/// The algorithm for the next disk store (a runtime override wins).
pub(crate) fn checksum_now() -> Checksum {
    static BOOT: std::sync::OnceLock<Checksum> = std::sync::OnceLock::new();
    match crate::runtime_flags::PREFIX_CHECKSUM.get() {
        Some(1) => Checksum::Blake3,
        Some(0) => Checksum::Sha256,
        Some(_) => Checksum::Xxh3,
        None => *BOOT.get_or_init(|| {
            parse_checksum(crate::env::var("WW_PREFIX_CHECKSUM").ok().as_deref()).unwrap_or(Checksum::Xxh3)
        }),
    }
}
const MIB: usize = 1 << 20;
/// `WW_PREFIX_RESTORE_ASYNC` readers read a snapshot in pieces of this size and
/// hash each piece while the next is read (`read_file_with`).
const PIPELINE_CHUNK: usize = 64 * MIB;
/// Keep KV prefix keys on the same block boundary used by the vLLM profile,
/// independent of the engine's physical prefill batch size.
pub const PREFIX_BLOCK_TOKENS: usize = 64;

fn mib_env(name: &str, default: usize) -> Result<usize> {
    crate::env::var(name)
        .ok()
        .map_or(Ok(default), |v| {
            v.parse::<usize>()
                .with_context(|| format!("invalid {name}"))
        })?
        .checked_mul(MIB)
        .context("cache budget overflows address space")
}
fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}
/// The prompt path's arithmetic epoch, hashed into every snapshot key
/// (`namespace_with`). Bump it by hand in the change that alters the numerics
/// of a prompt chunk (a kernel, a reduction order, a precision, the default
/// of a `PROMPT_NUMERICS_FLAGS` flag): snapshots of the old epoch then miss
/// and age out of the disk LRU; nothing is deleted. Checklist:
/// CONTRIBUTING.md, "Prefix-tier epoch".
///
/// | Epoch | Date | Change |
/// |---|---|---|
/// | 1 | 2026-12-13 | First epoch: the key covers the epoch and `PROMPT_NUMERICS_FLAGS` (docs/notes/code-review-prefix-2026-12-13.md, P1) |
/// | 2 | 2026-12-14 | The 1214 pack: new weights, grounding markers as control tokens in assistant text, the pack fingerprint in the key (docs/notes/pack-1214-2026-12-14.md) |
pub(crate) const PROMPT_PATH_EPOCH: u32 = 2;

/// Every boot-read flag whose value can change the bytes a prompt chunk
/// writes into the KV cache: kernel choice, precision, reduction order, row
/// split, expert placement. Their raw values (unset and empty alike) are
/// hashed into the namespace, so a boot with other values never restores
/// these snapshots. Inclusive on purpose: a dispatch-only flag in the list
/// costs one cold tier when it changes; a numerics flag missing from it
/// restores KV of other arithmetic. Left out: I/O, staging, memory budgets,
/// threads, decode-only and sampling flags (the list and the reasons:
/// docs/notes/code-review-prefix-2026-12-13.md, P1). Sorted; registered in
/// `env_registry::FLAGS` (tested).
pub(crate) const PROMPT_NUMERICS_FLAGS: &[&str] = &[
    "WW_BATCH_TOPK", "WW_COLD_CTAS", "WW_COLD_PLAN", "WW_COLD_PROMPT", "WW_COLD_RESIDENT_FIRST", "WW_CPU_EXPERTS",
    "WW_CPU_EXPERTS_PREC", "WW_CP_INDEX", "WW_CP_INDEX_BACKOFF", "WW_CP_INDEX_BLOCK", "WW_CP_INDEX_MIN_ROWS",
    "WW_DENSE_GROUPED", "WW_DOT_TILE", "WW_EXPAND_PREPARE_V2", "WW_EXPERT_EPILOGUE_FUSE", "WW_EXPERT_FLAT",
    "WW_EXPERT_PARALLEL", "WW_EXPERT_STAGED", "WW_FAST_ATTN", "WW_FAST_ATTN_V2", "WW_FAST_ATTN_V3",
    "WW_FAST_ATTN_V3_MIN_ROWS", "WW_FAST_RMS", "WW_FLASHINFER_PREFILL", "WW_FLASH_ROT", "WW_FULL_TAIL_ROWS",
    "WW_FUSED_FINISH", "WW_FUSED_GEMV", "WW_FUSE_RESIDUAL", "WW_GPU_COMPRESS", "WW_GPU_INDEX", "WW_GPU_PROMPT_DESC",
    "WW_GPU_ROUTER", "WW_GPU_ROUTER_FULL", "WW_GROUP_ATTN", "WW_GROUP_ROT", "WW_GROUP_WIN", "WW_HALF_COLLECT",
    "WW_HEAD_PARALLEL_MIXED", "WW_HEAD_PARALLEL_PREFILL", "WW_HEAD_ROW_TILES", "WW_HEAD_TOKEN_TILES", "WW_HOME",
    "WW_H_BF16", "WW_INDEX_SCORE_EPILOGUE", "WW_INDEX_SELECT_BATCH", "WW_INDEX_SELECT_RADIX", "WW_MOE_FUSED",
    "WW_MOE_OVERLAP_ROUTER", "WW_MOVE_BF16", "WW_OVERLAP_PREFILL_ENGRAM", "WW_O_BF16", "WW_PACKED_DENSE",
    "WW_PACKED_INDEX", "WW_PARALLEL_PREFILL_ROUTER", "WW_PEER_REDUCE", "WW_PIPELINE_PREFILL",
    "WW_PREFILL_BATCHED_MQA", "WW_PREFILL_BLAS", "WW_PREFILL_BOUNDED_REPLAY", "WW_PREFILL_DECODER_PRUNE",
    "WW_PREFILL_GPU_POOL_PAIRS", "WW_PREFILL_INDEX_FP8", "WW_PREFILL_INDEX_MMA", "WW_PREFILL_LT",
    "WW_PREFILL_MX_TILES", "WW_PREFILL_ROUTER_BOUNDS", "WW_PREFILL_SAMPLED_TOPK", "WW_PROMPT_GROUPS",
    "WW_PROMPT_INDEX_V2", "WW_PROMPT_INDEX_V2_MIB", "WW_PROMPT_LANES", "WW_PROMPT_ORDER", "WW_PROMPT_PEER_WORK",
    "WW_QKV_PREP_FUSE", "WW_Q_BF16", "WW_RECIPE_PREFILL", "WW_REUSE_QUANT", "WW_ROUTE_TOPK_V2", "WW_STABLE_DOT_WS",
    "WW_STABLE_DOT_WS_R", "WW_STABLE_DOT_WS_TB", "WW_TP2_GROUP_ROWS", "WW_TP2_HITS_FIRST", "WW_TP2_INDEX",
    "WW_TP2_MIN_ROWS", "WW_TP2_PACKED_INPUT", "WW_TP2_PEER_BOUNDARY", "WW_TP2_PREFILL", "WW_TP_DENSE",
    "WW_TP_DENSE_BF16_WIRE", "WW_WHOLE_GROUPS", "WW_WIDE_STAGE", "WW_Y_BF16",
];

/// Review N1 (docs/notes/code-review-prefix-pass2-2026-12-13.md): flags
/// that are no arithmetic choice themselves but switch a listed flag's
/// effect on or off (a precondition ANDed into its read), as (gate, gated)
/// pairs. Every gate is in `PROMPT_NUMERICS_FLAGS` too (tested); a new
/// precondition of a listed flag goes here and into the list.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const PROMPT_NUMERICS_GATES: &[(&str, &str)] = &[
    // `move_activation_bf16`: the BF16 move needs the peer prefill boundary.
    ("WW_TP2_PEER_BOUNDARY", "WW_MOVE_BF16"),
    // `use_gpu_router` ends with `cache.overlap_router`.
    ("WW_MOE_OVERLAP_ROUTER", "WW_GPU_ROUTER"),
    ("WW_MOE_OVERLAP_ROUTER", "WW_GPU_ROUTER_FULL"),
    // The peer reduce (`reduce = stage_copy && ..`) and its FP16 collect need
    // `stage_copy = parallel && staged && !wide_prefill`.
    ("WW_EXPERT_PARALLEL", "WW_PEER_REDUCE"),
    ("WW_EXPERT_STAGED", "WW_PEER_REDUCE"),
    ("WW_WIDE_STAGE", "WW_PEER_REDUCE"),
    ("WW_EXPERT_PARALLEL", "WW_HALF_COLLECT"),
    // The home device picks which parity of experts the peer pre-sums
    // (`swapped_roles`); suspected, keyed to be safe.
    ("WW_HOME", "WW_PEER_REDUCE"),
];

/// The members of `PROMPT_NUMERICS_FLAGS` that `/admin/flags` can also switch
/// at runtime (src/runtime_flags.rs `FLAGS`). A design smell: a runtime flip
/// changes the prompt arithmetic under an unchanged key (the key holds the
/// boot value), so snapshots stored after the flip restore on a boot with the
/// old value, and the reverse. A test keeps this list equal to the
/// intersection, so a new runtime prompt-numerics flag shows up here.
pub(crate) const RUNTIME_PROMPT_NUMERICS: &[&str] = &[
    "WW_COLD_RESIDENT_FIRST", "WW_DENSE_GROUPED", "WW_EXPAND_PREPARE_V2", "WW_EXPERT_EPILOGUE_FUSE",
    "WW_EXPERT_FLAT", "WW_FAST_ATTN_V2", "WW_FAST_ATTN_V3", "WW_FAST_ATTN_V3_MIN_ROWS", "WW_HEAD_PARALLEL_MIXED",
    "WW_HEAD_PARALLEL_PREFILL", "WW_HEAD_ROW_TILES", "WW_HEAD_TOKEN_TILES", "WW_INDEX_SCORE_EPILOGUE",
    "WW_INDEX_SELECT_BATCH", "WW_INDEX_SELECT_RADIX", "WW_PROMPT_ORDER", "WW_QKV_PREP_FUSE", "WW_ROUTE_TOPK_V2",
    "WW_STABLE_DOT_WS", "WW_STABLE_DOT_WS_R", "WW_STABLE_DOT_WS_TB",
];

/// Hash the prompt-path epoch and the raw value of every
/// `PROMPT_NUMERICS_FLAGS` name (`value`: the boot environment; tests pass
/// their own). Unset and empty hash alike.
fn hash_prompt_path(h: &mut Sha256, epoch: u32, value: impl Fn(&str) -> Option<std::ffi::OsString>) {
    use std::os::unix::ffi::OsStrExt;
    h.update(b"prompt path epoch");
    h.update(epoch.to_le_bytes());
    for name in PROMPT_NUMERICS_FLAGS {
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        match value(name).filter(|v| !v.is_empty()) {
            None => h.update([0u8]),
            Some(v) => {
                h.update([1u8]);
                h.update((v.len() as u64).to_le_bytes());
                h.update(v.as_bytes());
            }
        }
    }
}

/// `grid`: `WW_PREFIX_GRID` in effect. A grid boot never restores a snapshot
/// a legacy boot stored: a legacy idle tool prefill stores at arbitrary
/// 64-token points, so a legacy snapshot at a chunk multiple may come from a
/// row split cold prefill never runs (docs/notes/prefix-grid-2026-12-09.md).
fn namespace_with(root: &Path, chunk: usize, grid: bool) -> Result<Sha256> {
    #[derive(Deserialize)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let mut h = Sha256::new();
    h.update(MAGIC);
    h.update([
        u8::from(crate::model::residual::fast_rms()),
        u8::from(crate::runtime::packed_dense()),
        u8::from(crate::attention::fast_attention()),
        u8::from(crate::env::var_os("WW_TP_DENSE").is_some_and(|v| v == "1")),
    ]);
    if crate::env::var_os("WW_PREFILL_LT").is_some_and(|v| v == "1") {
        h.update(b"prefill cuBLASLt MXFP8 v1");
    }
    if crate::env::var_os("WW_PREFILL_BLAS").is_some_and(|v| v == "1") {
        h.update(b"wide cuBLAS FP32/BF16 prefill v1");
    }
    if crate::model::bounded_replay()? {
        h.update(b"bounded decoder tail with full source KV v2");
    }
    if crate::attention::prefill_gpu_pool_pairs() {
        h.update(b"resident two-token CUDA compressor pooling v1");
    }
    if crate::attention::flash_prefill() {
        h.update(b"FlashInfer 946200de SM120 DSV4 MG prompt attention v1");
    }
    if crate::attention::prefill_batched_mqa() {
        h.update(b"SM120 batched MQA prompt index v1");
    } else if crate::attention::prefill_index_fp8() {
        h.update(b"SM120 prompt index E4M3 MMA v1");
    } else if crate::attention::prefill_index_mma() {
        h.update(b"SM120 prompt index BF16 MMA v1");
    }
    if crate::env::var_os("WW_RECIPE_PREFILL").is_some_and(|v| v == "1") {
        h.update(b"Diffbot S8B hot expert prefill v1");
    }
    if crate::moe::tp2_prefill_enabled()? {
        h.update(b"Diffbot S8B TP2 expert prefill v1");
    }
    if grid {
        h.update(b"chunk-grid restore points and idle stores v1");
    }
    // Review P1 (2026-12-13): the prompt path's epoch and its boot flags.
    hash_prompt_path(&mut h, PROMPT_PATH_EPOCH, |name| crate::env::var_os(name));
    h.update((chunk as u64).to_le_bytes());
    h.update(Sha256::digest(fs::read(root.join("tokenizer.json"))?));
    let config = fs::read(root.join("config.json"))?;
    h.update(Sha256::digest(&config));
    let index = fs::read(root.join("model.safetensors.index.json"))?;
    h.update(Sha256::digest(&index));
    // The model pack fingerprint (src/pack.rs, also in /metrics `model_pack`): SHA-256 over the
    // exact bytes of `config.json` and `model.safetensors.index.json` only, not the weights. It
    // separates packs whose config or index differ, whatever their directory; a re-quantized
    // revision with identical config and index has the same fingerprint, and the shard size,
    // inode, mtime and ctime terms below keep such packs apart.
    h.update(b"model pack fingerprint v1");
    h.update(crate::pack::fingerprint(&config, &index));
    let index: Index = serde_json::from_slice(&index)?;
    for shard in index.weight_map.into_values().collect::<BTreeSet<_>>() {
        let path = Path::new(&shard);
        ensure!(
            matches!(
                path.components().next(),
                Some(std::path::Component::Normal(_))
            ) && path.components().count() == 1,
            "unexpected checkpoint shard"
        );
        let m = fs::metadata(root.join(path))?;
        h.update(shard.as_bytes());
        for v in [
            m.len(),
            m.ino(),
            m.mtime() as u64,
            m.mtime_nsec() as u64,
            m.ctime() as u64,
            m.ctime_nsec() as u64,
        ] {
            h.update(v.to_le_bytes());
        }
    }
    Ok(h)
}

#[path = "prefix_evict.rs"]
pub(crate) mod evict;
#[path = "prefix_restore.rs"]
pub(crate) mod restore_pool;
#[path = "prefix_direct.rs"]
pub(crate) mod direct;
#[path = "prefix_direct_io.rs"]
mod direct_io;
#[path = "prefix_persist.rs"]
pub(crate) mod persist;

/// RAM-tier counters for `/metrics` (reported in the `prompt_order` block).
pub(crate) mod tier_stats {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    pub(super) static RESTORED_RAM: AtomicU64 = AtomicU64::new(0);
    pub(super) static RESTORED_DISK: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINS: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINS_CONSUMED: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINS_RELEASED: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINS_CAPPED: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINNED: AtomicU64 = AtomicU64::new(0);
    pub(super) static PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
    /// `WW_PREFIX_SHARE`: superseded share entries dropped from RAM.
    pub(crate) static SHARE_DROPPED: AtomicU64 = AtomicU64::new(0);

    #[derive(Clone, Debug, Default, serde::Serialize)]
    pub(crate) struct Stats {
        /// Target checkpoints restored at admission from the RAM tier / disk.
        pub prefix_restored_from_ram: u64,
        pub prefix_restored_from_disk: u64,
        /// `WW_PREFIX_PENDING_PIN`: entries pinned at a prompt's end, and
        /// how the pins ended: restored by a later admission (consumed),
        /// released when no prompt was left prefilling, or dropped (oldest
        /// first) to keep the pinned bytes within 3/4 of the tier.
        pub prefix_pins: u64,
        pub prefix_pins_consumed: u64,
        pub prefix_pins_released: u64,
        pub prefix_pins_capped: u64,
        /// Pins held now and their bytes.
        pub prefix_pinned: u64,
        pub prefix_pinned_bytes: u64,
        /// Pins of any kind (pending, share, queue) refused because all pins together would pass 3/4 of
        /// the RAM tier (review N3).
        pub prefix_pins_total_capped: u64,
    }

    // `/metrics` `prefix_tier` (docs/dashboard.md): occupancy gauges published by the tier on
    // every change, and store / restore totals.
    pub(super) static RAM_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static RAM_CAPACITY: AtomicU64 = AtomicU64::new(0);
    pub(super) static DISK_BYTES: AtomicU64 = AtomicU64::new(0);
    pub(super) static DISK_CAPACITY: AtomicU64 = AtomicU64::new(0);
    /// Disk snapshot files by class: [legacy `<hex>.kv`, grid `g1-*.kv`].
    pub(super) static SNAPSHOTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    pub(super) static RESTORE_TOKENS: AtomicU64 = AtomicU64::new(0);
    pub(super) static STORES: AtomicU64 = AtomicU64::new(0);
    /// Review P4: temp files of interrupted disk stores removed (boot and trims).
    pub(super) static TMP_REMOVED: AtomicU64 = AtomicU64::new(0);
    /// Review N3: pins (pending, share, queue) refused by the cap on all pins together.
    pub(super) static PIN_TOTAL_CAPPED: AtomicU64 = AtomicU64::new(0);

    /// `/metrics` `prefix_tier`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
    pub(crate) struct Tier {
        pub ram_bytes: u64,
        pub ram_capacity: u64,
        pub disk_bytes: u64,
        pub disk_capacity: u64,
        pub snapshots_legacy: u64,
        pub snapshots_grid: u64,
        /// Target snapshots restored at admission (RAM + disk) and the prompt tokens they covered.
        pub restores: u64,
        pub restore_tokens: u64,
        /// Snapshot entries saved into the tier (`save`): targets and DSpark sidecars.
        pub stores: u64,
        /// Temp files of interrupted disk stores (a killed process) removed from the tier directory.
        pub tmp_files_removed: u64,
    }
    pub(crate) fn tier() -> Tier {
        Tier {
            ram_bytes: RAM_BYTES.load(Relaxed),
            ram_capacity: RAM_CAPACITY.load(Relaxed),
            disk_bytes: DISK_BYTES.load(Relaxed),
            disk_capacity: DISK_CAPACITY.load(Relaxed),
            snapshots_legacy: SNAPSHOTS[0].load(Relaxed),
            snapshots_grid: SNAPSHOTS[1].load(Relaxed),
            restores: RESTORED_RAM.load(Relaxed) + RESTORED_DISK.load(Relaxed),
            restore_tokens: RESTORE_TOKENS.load(Relaxed),
            stores: STORES.load(Relaxed),
            tmp_files_removed: TMP_REMOVED.load(Relaxed),
        }
    }

    pub(crate) fn stats() -> Stats {
        Stats {
            prefix_restored_from_ram: RESTORED_RAM.load(Relaxed),
            prefix_restored_from_disk: RESTORED_DISK.load(Relaxed),
            prefix_pins: PINS.load(Relaxed),
            prefix_pins_consumed: PINS_CONSUMED.load(Relaxed),
            prefix_pins_released: PINS_RELEASED.load(Relaxed),
            prefix_pins_capped: PINS_CAPPED.load(Relaxed),
            prefix_pinned: PINNED.load(Relaxed),
            prefix_pinned_bytes: PINNED_BYTES.load(Relaxed),
            prefix_pins_total_capped: PIN_TOTAL_CAPPED.load(Relaxed),
        }
    }
}

/// `WW_PREFIX_GRID=1` (boot-only, default off): restore candidates at the
/// chunk multiples below a prompt's last full chunk, not only at its own
/// `checkpoints()`, and idle tool prefill stores only on that grid plus the
/// last 64-token block (docs/notes/prefix-grid-2026-12-09.md). Inert where
/// the identity argument does not hold (`inert_reason`); a grid boot keys
/// its snapshots in its own namespace and names its disk files `g1-*.kv`.
pub(crate) mod grid {
    use anyhow::{bail, Result};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

    /// Disk file-name prefix of a grid boot's snapshots (`PrefixCache::file`).
    pub(crate) const FILE_PREFIX: &str = "g1-";

    pub(crate) fn parse(value: Option<&str>) -> Result<bool> {
        match value {
            None | Some("0") => Ok(false),
            Some("1") => Ok(true),
            Some(other) => bail!("WW_PREFIX_GRID must be 0 or 1, got {other:?}"),
        }
    }
    /// The requested value; a bad value fails the boot (`PrefixCache::new`).
    pub(crate) fn requested() -> Result<bool> {
        parse(crate::env::var("WW_PREFIX_GRID").ok().as_deref())
    }

    /// The effective settings the identity argument depends on.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Settings {
        pub chunk: usize,
        pub max_ctx: usize,
        /// `WW_PIPELINE_PREFILL=1`.
        pub pipeline: bool,
        /// `WW_PREFILL_BOUNDED_REPLAY=1` (effective only for chunks > 128).
        pub bounded_replay: bool,
        /// `WW_PREFILL_DECODER_PRUNE=1`.
        pub decoder_prune: bool,
        /// `WW_PROMPT_LANES`.
        pub lanes: usize,
        /// TP2 expert prefill on (`moe::tp2_prefill_enabled`).
        pub tp2_prefill: bool,
        /// `WW_FULL_TAIL_ROWS`.
        pub full_tail_rows: usize,
    }
    impl Settings {
        pub(crate) fn current(chunk: usize, max_ctx: usize) -> Self {
            Self {
                chunk,
                max_ctx,
                pipeline: crate::model::batch::pipeline_prefill(),
                bounded_replay: crate::model::bounded_replay().unwrap_or(false),
                decoder_prune: crate::env::var("WW_PREFILL_DECODER_PRUNE").as_deref() == Ok("1"),
                lanes: crate::model::prompt_lanes::configured().map_or(1, |c| c.lanes),
                tp2_prefill: crate::moe::tp2_prefill_enabled().unwrap_or(true),
                full_tail_rows: crate::moe::full_tail_rows(),
            }
        }
    }

    /// Why a requested grid is inert under `s`, or `None` when it is in effect.
    pub(crate) fn inert_reason(s: &Settings) -> Option<&'static str> {
        if s.pipeline {
            return Some("WW_PIPELINE_PREFILL=1 runs two-chunk steps, so cold prefill does not end at every chunk multiple");
        }
        if s.chunk <= 128 {
            return Some("chunk <= 128 disables bounded replay and leaves no decoder tail per chunk (identity not argued)");
        }
        if !s.bounded_replay && s.decoder_prune {
            return Some("WW_PREFILL_DECODER_PRUNE=1 without WW_PREFILL_BOUNDED_REPLAY=1 defers decoder windows across chunk ends (identity not argued)");
        }
        if s.lanes == 2 {
            return Some("WW_PROMPT_LANES=2 pairs prompt chunks across sessions (identity not argued)");
        }
        if s.tp2_prefill && s.full_tail_rows < s.max_ctx {
            return Some("WW_FULL_TAIL_ROWS < max context: the expert path depends on the rows left, so a snapshot's producer may have run a chunk on a different path than cold prefill");
        }
        None
    }

    static ACTIVE: AtomicBool = AtomicBool::new(false);
    /// Set once by `PrefixCache::new` (the boot decision).
    pub(crate) fn set_active(on: bool) {
        ACTIVE.store(on, Relaxed);
    }

    /// Where an admission restore landed.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        /// A chunk multiple that is not one of the prompt's `checkpoints()`.
        Grid,
        /// A power of two times the chunk (not also the last full chunk).
        Pow2,
        /// The prompt's last full chunk (`last_compute`).
        LastCompute,
        /// The prompt's last 64-token block (`last_prefix`).
        LastPrefix,
        /// `WW_PREFIX_TURN_STEPS`: a turn-boundary clip above `last_compute`
        /// (an earlier request's `last_prefix`).
        Turn,
        /// `WW_IDLE_OWN_OUTPUT`: a turn clip at an assistant end (stored by
        /// the idle own-output replay or a foreground prompt that passed it).
        /// Counted with `Turn` in `prefix_grid`, and in `own_output`.
        OwnExact,
        /// `WW_PREFIX_OWN_OUTPUT_KV`: a decode-KV snapshot (log label only;
        /// counted in `own_output`, never in `prefix_grid`).
        OwnKv,
    }
    impl Kind {
        pub(crate) fn label(self) -> &'static str {
            match self {
                Kind::Grid => "grid",
                Kind::Pow2 => "pow2",
                Kind::LastCompute => "last_compute",
                Kind::LastPrefix => "last_prefix",
                Kind::Turn => "turn",
                Kind::OwnExact => "own-output-exact",
                Kind::OwnKv => "own-output-kv",
            }
        }
    }

    // Foreground: grid, pow2, last_compute, last_prefix, rows saved; then
    // the same five for idle tool replays; then (`WW_PREFIX_TURN_STEPS`)
    // turn restores and their rows saved, foreground and idle.
    static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

    /// One admission restore of `kind`; `rows_saved` = the position minus
    /// the furthest legacy checkpoint present below it (grid restores), or
    /// minus the furthest grid candidate present below it (turn restores).
    pub(crate) fn record(kind: Kind, rows_saved: usize, idle: bool) {
        if kind == Kind::OwnKv {
            return;
        }
        if matches!(kind, Kind::Turn | Kind::OwnExact) {
            let base = if idle { 12 } else { 10 };
            COUNTS[base].fetch_add(1, Relaxed);
            COUNTS[base + 1].fetch_add(rows_saved as u64, Relaxed);
            return;
        }
        let base = if idle { 5 } else { 0 };
        let slot = match kind {
            Kind::Grid => 0,
            Kind::Pow2 => 1,
            Kind::LastCompute => 2,
            Kind::LastPrefix => 3,
            Kind::Turn | Kind::OwnExact | Kind::OwnKv => unreachable!(),
        };
        COUNTS[base + slot].fetch_add(1, Relaxed);
        COUNTS[base + 4].fetch_add(rows_saved as u64, Relaxed);
    }

    #[derive(Clone, Debug, Default, serde::Serialize)]
    pub(crate) struct Stats {
        /// `false` when requested but inert (`inert_reason`).
        pub active: bool,
        /// Foreground admission restores at a grid-only chunk multiple, a
        /// power of two times the chunk, the last full chunk and the last
        /// 64-token block.
        pub restores_grid: u64,
        pub restores_pow2: u64,
        pub restores_last_compute: u64,
        pub restores_last_prefix: u64,
        /// Prompt rows the foreground grid restores skipped beyond the best
        /// legacy checkpoint present at the same admission.
        pub rows_saved: u64,
        /// The same five for idle tool replays (`idle_tool_step`).
        pub idle_restores_grid: u64,
        pub idle_restores_pow2: u64,
        pub idle_restores_last_compute: u64,
        pub idle_restores_last_prefix: u64,
        pub idle_rows_saved: u64,
        /// `WW_PREFIX_TURN_STEPS` (src/prefix_turn.rs): the minimum gap in
        /// effect (0 = off), foreground and idle restores at a turn clip, the
        /// rows they skipped beyond the best grid candidate present, and the
        /// clip steps cold prefill was admitted to run.
        pub turn_min_gap: u64,
        pub restores_turn: u64,
        pub turn_rows_saved: u64,
        pub idle_restores_turn: u64,
        pub idle_turn_rows_saved: u64,
        pub turn_clips: u64,
    }

    /// `/metrics` `prefix_grid`: present whenever `WW_PREFIX_GRID` is set.
    pub(crate) fn stats() -> Option<Stats> {
        crate::env::var_os("WW_PREFIX_GRID")?;
        let c = |i: usize| COUNTS[i].load(Relaxed);
        Some(Stats {
            active: ACTIVE.load(Relaxed),
            restores_grid: c(0),
            restores_pow2: c(1),
            restores_last_compute: c(2),
            restores_last_prefix: c(3),
            rows_saved: c(4),
            idle_restores_grid: c(5),
            idle_restores_pow2: c(6),
            idle_restores_last_compute: c(7),
            idle_restores_last_prefix: c(8),
            idle_rows_saved: c(9),
            turn_min_gap: crate::model::prefix_turn::active_gap(),
            restores_turn: c(10),
            turn_rows_saved: c(11),
            idle_restores_turn: c(12),
            idle_turn_rows_saved: c(13),
            turn_clips: crate::model::prefix_turn::clips_run(),
        })
    }
}

/// Which checkpoint of a finished prompt a pending pin holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PinKind {
    /// The last full-chunk checkpoint (`last_compute`): what an agent's next,
    /// longer turn restores while its prompt stays in the same chunk. Kept in
    /// preference when the pins reach their cap.
    Compute,
    /// The prompt's final checkpoint (`last_prefix`): what an identical
    /// re-send restores. Dropped first at the cap.
    Final,
}

pub struct PrefixCache {
    identity: Sha256,
    draft_identity: Key,
    /// The key block (tokens): `PREFIX_BLOCK_TOKENS` on every boot (the
    /// prefill chunk only enters `identity`); 1 in most unit tests.
    chunk: usize,
    capacity: usize,
    ram_limit: usize,
    disk_limit: usize,
    dir: Option<PathBuf>,
    ram: VecDeque<(Key, Bytes)>,
    ram_bytes: usize,
    /// `WW_PREFIX_PENDING_PIN`: RAM entries `remember` may not evict, in pin
    /// order, with their sizes. Every pinned key is in `ram`.
    pins: Vec<(Key, usize, PinKind)>,
    pinned_bytes: usize,
    /// `WW_PREFIX_SHARE`: the share points followers wait for (target and
    /// DSpark entries), with their sizes; `remember` may not evict them.
    /// Set as a whole every step (`set_share_pins`), at most half the tier.
    share_pins: Vec<(Key, usize)>,
    share_pinned_bytes: usize,
    /// Disk persists (`save` hashes and writes off the serving thread; the
    /// GPUs idled ~0.6 s per store point while it ran inline), the RAM-only
    /// entries and the disk-mtime touches (src/prefix_persist.rs).
    disk_io: DiskIo,
    /// `WW_PREFIX_STORE_ASYNC=1`: stores whose copies are done and whose
    /// image is being assembled off the engine thread, in store order. They
    /// are published (`land`) before any lookup or later store.
    inflight: VecDeque<Inflight>,
    /// Review N5: asynchronous stores issued this step and not yet in
    /// `inflight` (`note_issued`): (key, RAM-only, carries a sidecar).
    issued: Vec<(Key, bool, bool)>,
    /// Disk file-name prefix: `grid::FILE_PREFIX` on a grid boot, else empty.
    file_prefix: &'static str,
    /// `WW_PREFIX_TURN_STEPS` (src/prefix_turn.rs): the minimum gap of the
    /// turn-step schedule in effect, a component of every key (`keys_at`);
    /// `None` (flag off) leaves the keys as they were. Set only by
    /// `Model::sync_turn_steps`, between admissions.
    turn: Option<usize>,
    /// `WW_IDLE_OWN_OUTPUT` (src/own_output.rs): the turn-step schedule also
    /// clips at assistant ends; a second key component after the turn one
    /// (`prefix_turn::ENDS_NAMESPACE`). Only with `turn`; set with it.
    turn_ends: bool,
    /// `WW_PREFIX_OWN_OUTPUT_KV` (src/own_output.rs): key in the
    /// own-output-derived domain (`own_output::DERIVED_NAMESPACE`). Set only
    /// around the stores and pins of a session whose state descends from a
    /// decode-KV snapshot (`Model::with_domain`), so that no exact lookup ever
    /// finds them.
    derived: bool,
    /// `WW_PREFIX_OWN_OUTPUT_KV`: the decode-KV snapshots in the RAM tier,
    /// newest last (`store_own` / `restore_own`); their bytes live in `ram`
    /// under `key` and leave with the LRU.
    own: VecDeque<crate::model::own_output::Entry>,
    /// `WW_PREFIX_EVICT` (src/prefix_evict.rs): the burst and position of the
    /// entries stored or used at a known position (pruned to the RAM keys).
    tags: HashMap<Key, evict::Tag>,
    /// The open burst, and the bursts opened so far (the next id).
    burst: Option<evict::Burst>,
    bursts: u64,
    /// `WW_PREFIX_EVICT=chain`: RAM or in-flight entries a deeper durable
    /// store of the same prefix superseded (targets and DSpark sidecars).
    superseded: HashSet<Key>,
    /// `WW_PREFIX_PROTECT_LAST`: each prompt's last durable checkpoint store
    /// (target and sidecar keys), oldest first, at most
    /// `evict::PROTECT_MAX_KEYS`; a key leaves when a deeper store supersedes
    /// it, it leaves RAM or the cap drops it (a restore keeps it: `read_chain`).
    protected: VecDeque<Key>,
    /// Tests: this tier's eviction mode, instead of the process flag.
    evict_mode: Option<evict::Mode>,
    /// Tests: `WW_PREFIX_PROTECT_LAST` for this tier, instead of the flag.
    protect_mode: Option<bool>,
    /// The RAM-only store being keyed is an idle own-output or tool replay
    /// image (`Model::store_replay`), not a share point: under `chain` with
    /// `WW_PREFIX_PROTECT_LAST` it supersedes the older entries of its
    /// prefix and takes over their protection (review C1).
    replay_store: bool,
    /// `WW_PREFIX_RESTORE_ASYNC` (src/prefix_restore.rs): disk restores read
    /// and verified off the scheduler thread, staged until their admission.
    readers: restore_pool::Pool,
    /// `WW_PREFIX_QUEUE_PIN` (src/prefix_restore.rs): RAM entries queued jobs
    /// will restore at admission; never evicted while named.
    queue_pins: restore_pool::QueuePins,
    /// The last `restore_at`'s disk read (read + SHA-256 wall time, on the
    /// scheduler thread or in a reader): `requests[].restore_disk_ms`.
    last_disk: Option<std::time::Duration>,
}

/// The disk side of the tier's bookkeeping (code review P3, P5, P6,
/// docs/notes/code-review-prefix-2026-12-13.md).
#[derive(Default)]
struct DiskIo {
    /// `WW_PREFIX_PERSIST_*`: the bounded persist pool.
    persister: persist::Persister,
    /// RAM entries stored RAM-only (share points, replay images, a store
    /// whose persist was refused): no disk copy. A durable store of such a
    /// key writes the RAM bytes to disk and removes it (review P5);
    /// `forget_share_point` drops only keys in this set. May name keys no
    /// longer in RAM (pruned in `save`).
    ram_only: HashSet<Key>,
    /// `WW_PREFIX_DISK_TOUCH_S`: when each key's disk file was last touched
    /// on a RAM hit (review P3).
    touched: HashMap<Key, std::time::Instant>,
    /// Tests: the touch interval and the persist bounds of this tier,
    /// instead of the process flags.
    touch_s: Option<u64>,
    limits: Option<persist::Limits>,
    /// Durable stores the pool refused (review P6) or whose write failed
    /// (review N4), oldest first. Their writes are parked in the pool with
    /// their bytes (`Persister::park`) and submitted when the pool has room
    /// (`land`, also on the idle tick, review N2), flushed at exit and at a
    /// fault exit. A key that leaves RAM first is written beyond the bounds
    /// (`spill`, review N3), or dropped and counted
    /// (`prefix_disk_io.persist_deferred_dropped`) when that budget is full.
    /// `forget_share_point` never drops a key listed here: it is a durable
    /// checkpoint.
    deferred: VecDeque<Key>,
    /// Review N4: failed writes per key and the earliest next attempt.
    retries: HashMap<Key, Retry>,
    /// Tests: the first retry delay instead of `RETRY_BACKOFF`.
    backoff: Option<std::time::Duration>,
}

/// Review N4: a key whose disk write failed.
#[derive(Clone, Copy, Debug)]
struct Retry {
    failures: u32,
    not_before: std::time::Instant,
}
/// Review N4: a failed write is retried after 1 s, 2 s and 4 s; after the
/// fourth failure the key stays RAM-only (`persist_given_up`).
const RETRY_BACKOFF: std::time::Duration = std::time::Duration::from_secs(1);
const MAX_ATTEMPTS: u32 = 4;

/// An asynchronous store not yet published (`crate::prefix_store`).
pub(crate) struct Inflight {
    pub key: Key,
    pub ram_only: bool,
    pub image: std::sync::mpsc::Receiver<Result<Vec<u8>>>,
    /// The DSpark sidecar snapshotted at the store point: (key, pos, bytes),
    /// written right after the target as the synchronous store does.
    pub draft: Option<(Key, usize, Vec<u8>)>,
}

/// Review N4: log a failed disk write, at most once per 10 s (a full or
/// read-only file system fails every write); `/metrics`
/// `prefix_disk_io.persist_failed` counts them all.
fn log_persist_failure(error: &str, attempt: u32) {
    static LAST: std::sync::Mutex<Option<(std::time::Instant, u64)>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    match *last {
        Some((at, ref mut quiet)) if now.duration_since(at) < std::time::Duration::from_secs(10) => *quiet += 1,
        _ => {
            let quiet = last.map_or(0, |(_, n)| n);
            eprintln!(
                "KV disk store failed (attempt {attempt} of {MAX_ATTEMPTS}; the checkpoint stays in RAM and is \
                 retried; {quiet} more failures not logged): {error}"
            );
            *last = Some((now, 0));
        }
    }
}

/// Review N4: snapshot files the trim could not remove, skipped by every
/// later trim of the process (still counted against the limit).
static UNREMOVABLE: std::sync::Mutex<Option<HashSet<PathBuf>>> = std::sync::Mutex::new(None);

/// Remove a snapshot file (tests inject failures).
fn remove_snapshot(file: &Path) -> std::io::Result<()> {
    #[cfg(test)]
    test_faults::remove(file)?;
    fs::remove_file(file)
}

/// Test-only disk faults (review N4): a write into a directory, or the
/// removal of a file, fails with an OS error.
#[cfg(test)]
pub(crate) mod test_faults {
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    static WRITES: Mutex<Vec<(PathBuf, i32, usize)>> = Mutex::new(Vec::new());
    static REMOVES: Mutex<Vec<(PathBuf, i32)>> = Mutex::new(Vec::new());
    /// The next `times` writes into `dir` fail with `errno`.
    pub(crate) fn fail_writes(dir: &Path, errno: i32, times: usize) {
        WRITES.lock().unwrap().push((dir.into(), errno, times));
    }
    /// Every removal of `file` fails with `errno`.
    pub(crate) fn fail_removes(file: &Path, errno: i32) {
        REMOVES.lock().unwrap().push((file.into(), errno));
    }
    pub(super) fn write(dir: &Path) -> std::io::Result<()> {
        let mut w = WRITES.lock().unwrap();
        if let Some(e) = w.iter_mut().find(|(d, _, n)| d == dir && *n > 0) {
            e.2 -= 1;
            return Err(std::io::Error::from_raw_os_error(e.1));
        }
        Ok(())
    }
    pub(super) fn remove(file: &Path) -> std::io::Result<()> {
        match REMOVES.lock().unwrap().iter().find(|(f, _)| f == file) {
            Some((_, errno)) => Err(std::io::Error::from_raw_os_error(*errno)),
            None => Ok(()),
        }
    }
}

/// `WW_PREFIX_DISK_OPTIONAL=1`: an unusable disk tier directory only logs and turns the disk tier off (the behaviour
/// before 2026-12-13); unset, a configured tier that cannot be used fails the boot.
fn disk_optional() -> bool {
    crate::env::var("WW_PREFIX_DISK_OPTIONAL").is_ok_and(|v| v == "1")
}

/// The configured disk tier `dir` cannot be used: `Err` (the boot fails with the reason and the fix) unless
/// `optional`, which logs and returns `Ok` (the caller turns the disk tier off).
fn disk_unusable(dir: &Path, e: &anyhow::Error, optional: bool) -> Result<()> {
    if optional {
        eprintln!(
            "KV disk tier unavailable ({}): {e:#}; serving without it (WW_PREFIX_DISK_OPTIONAL=1)",
            dir.display()
        );
        return Ok(());
    }
    anyhow::bail!(
        "KV disk tier directory {} is not usable: {e:#}. The container user (WW_RUN_UID:WW_RUN_GID, default \
         1000:1000) must be able to create and write it: `tools/ww up` creates it for that user, or chown the host \
         directory (WW_HOST_PREFIX_DIR). WW_PREFIX_DISK_OPTIONAL=1 serves without the disk tier instead; \
         WW_PREFIX_DISK_MIB=0 turns it off",
        dir.display()
    )
}

impl Drop for PrefixCache {
    fn drop(&mut self) {
        self.land(true);
        // Refused persists still in RAM are written at exit, beyond the
        // pending bounds (their bytes are already resident), as the old
        // per-store threads would have; then every pending write is joined.
        self.flush_deferred();
        self.disk_io.persister.finish();
        // Review N4: nothing retries after this; say what was lost.
        let failed = self.disk_io.persister.take_failed();
        if let Some((_, first)) = failed.first() {
            eprintln!("prefix tier: {} disk writes failed at exit (first: {})", failed.len(), first.error);
        }
    }
}
impl PrefixCache {
    pub fn new(root: &Path, prefill_chunk: usize, capacity: usize) -> Result<Self> {
        // `WW_PREFIX_GRID`: a bad value fails the boot; a requested grid
        // that is inert says why.
        let grid = grid::requested()? && {
            let reason = grid::inert_reason(&grid::Settings::current(prefill_chunk, capacity));
            eprintln!("prefix grid: {}", match reason {
                None => "on (restore at chunk multiples; idle tool prefill on the grid)".to_string(),
                Some(why) => format!("requested but inert: {why}"),
            });
            reason.is_none()
        };
        grid::set_active(grid);
        // `WW_PREFIX_EVICT` / `_BURST_S`: a bad value fails the boot.
        evict::validate_env()?;
        // `WW_PREFIX_RESTORE_ASYNC` / `_READERS`: a bad value fails the boot.
        restore_pool::validate_env()?;
        // `WW_PREFIX_RESTORE_DIRECT` / `_CHUNK_MIB` / `_HASH_THREADS`.
        direct::validate_env()?;
        // `WW_PREFIX_PERSIST_*` / `WW_PREFIX_DISK_TOUCH_S`.
        persist::validate_env()?;
        parse_checksum(crate::env::var("WW_PREFIX_CHECKSUM").ok().as_deref())?;
        let ram_limit = mib_env("WW_PREFIX_RAM_MIB", 2048)?;
        let disk_limit = mib_env("WW_PREFIX_DISK_MIB", 65536)?;
        let mut dir = crate::env::var_os("WW_PREFIX_DIR")
            .filter(|v| !v.is_empty() && disk_limit > 0)
            .map(PathBuf::from);
        // A configured disk tier that cannot be used fails the boot (ops review M9): serving without it re-prefills
        // every stored context after each restart, and the only sign was one log line.
        let disk_optional = disk_optional();
        if let Some(d) = &dir {
            if !Self::check_disk_dir(d, disk_optional)? {
                dir = None;
            }
        }
        let mut dh = Sha256::new();
        dh.update(b"DS4 draft window 1");
        let mode = crate::env::var("WW_DRAFTER").unwrap_or_else(|_| "none".into());
        dh.update(mode.as_bytes());
        if mode == "code" {
            let overlay = root.join("drafter-code-k7");
            dh.update(Sha256::digest(fs::read(
                overlay.join("model.safetensors.index.json"),
            )?));
            for name in [
                "model-00044-of-00048.safetensors",
                "model-00045-of-00048.safetensors",
                "model-00046-of-00048.safetensors",
            ] {
                let m = fs::metadata(overlay.join(name))?;
                for x in [
                    m.len(),
                    m.ino(),
                    m.mtime() as u64,
                    m.mtime_nsec() as u64,
                    m.ctime() as u64,
                    m.ctime_nsec() as u64,
                ] {
                    dh.update(x.to_le_bytes());
                }
            }
        }
        let mut out = Self {
            draft_identity: dh.finalize().into(),
            // Keep cache content isolated by the physical prefill configuration,
            // while keying/restoring snapshots at independent 64-token blocks.
            identity: namespace_with(root, prefill_chunk, grid)?,
            file_prefix: if grid { grid::FILE_PREFIX } else { "" },
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
            chunk: PREFIX_BLOCK_TOKENS,
            capacity,
            ram_limit,
            disk_limit,
            dir,
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
        };
        out.open_disk(disk_optional)?;
        tier_stats::RAM_CAPACITY.store(out.ram_limit as u64, std::sync::atomic::Ordering::Relaxed);
        let disk = if out.dir.is_some() { out.disk_limit as u64 } else { 0 };
        tier_stats::DISK_CAPACITY.store(disk, std::sync::atomic::Ordering::Relaxed);
        persist::stats::set_disk_tier(out.dir.is_some());
        // Review N2: a fault exit writes this tier's parked persists.
        out.disk_io.persister.register_process();
        out.publish_ram();
        Ok(out)
    }
    /// Boot: under the directory lock, remove the temp files of persists a
    /// killed process left (review P4, counted in `/metrics`
    /// `prefix_tier.tmp_files_removed`) and trim the tier to its limit. An
    /// unusable directory turns the disk tier off. Returns the temp files
    /// removed.
    /// Boot-time disk-tier check: lock the directory and run one trim (which also removes temp files
    /// left by interrupted stores). An unusable directory fails the boot unless `WW_PREFIX_DISK_OPTIONAL=1`
    /// (ops review M9); with it the disk tier is turned off with one log line.
    fn open_disk(&mut self, disk_optional: bool) -> Result<usize> {
        let Some(dir) = self.dir.clone() else { return Ok(0) };
        match Self::lock_dir(&dir).and_then(|_lock| self.trim_disk(0)) {
            Ok(removed) => {
                if removed > 0 {
                    eprintln!("prefix tier: removed {removed} temp files left by interrupted disk stores");
                }
                Ok(removed)
            }
            Err(e) => {
                disk_unusable(&dir, &e, disk_optional)?;
                self.dir = None;
                Ok(0)
            }
        }
    }
    /// `WW_PREFIX_GRID=1` in effect for this boot (`grid::inert_reason`).
    pub(crate) fn grid(&self) -> bool {
        !self.file_prefix.is_empty()
    }
    pub fn enabled(&self) -> bool {
        self.ram_limit > 0 || self.dir.is_some()
    }
    /// The RAM tier's byte budget (`WW_PREFIX_RAM_MIB`).
    pub(crate) fn ram_limit(&self) -> usize {
        self.ram_limit
    }
    /// `WW_PREFIX_TURN_STEPS`: key every later lookup and store in the
    /// namespace of the turn-step schedule with this gap (`None` = off: the
    /// grid keys as before). Snapshots of the other value stay in the tiers
    /// (one LRU) and are never restored by this one.
    pub(crate) fn set_turn(&mut self, min_gap: Option<usize>) {
        self.turn = min_gap;
    }
    /// `WW_IDLE_OWN_OUTPUT`: the turn-step schedule also clips at assistant
    /// ends (`prefix_turn::clips_with`): its own key component. Inert
    /// without `set_turn(Some(_))`.
    pub(crate) fn set_turn_ends(&mut self, ends: bool) {
        self.turn_ends = ends;
    }
    /// `WW_PREFIX_OWN_OUTPUT_KV`: key the following stores, pins and probes in
    /// the own-output-derived domain (`true`) or the exact one (`false`, the
    /// default and the state between calls; `Model::with_domain`).
    pub(crate) fn set_derived(&mut self, derived: bool) {
        self.derived = derived;
    }
    /// One boot-log line naming the disk tier's directory (the container path; the host side is the bind mount,
    /// `WW_HOST_PREFIX_DIR` in compose) and what it holds, so a tier left behind by a path change (rename note,
    /// stage 3: `~/.cache/ds4-flash-rs/prefix` -> `~/.cache/white-whale/prefix`) shows up as an empty tier at boot.
    pub fn boot_line(&self) -> String {
        let ram = self.ram_limit >> 20;
        let Some(dir) = &self.dir else {
            return format!("prefix tier: disk off, ram {ram} MiB");
        };
        // [this boot's file class, the other class]: grid (`g1-*.kv`) and
        // legacy (`<hex>.kv`) boots share the directory, LRU and limit.
        let (mut files, mut bytes) = ([0usize; 2], [0u64; 2]);
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                let Some(name) = e.file_name().to_str().map(str::to_owned) else { continue };
                if !name.ends_with(".kv") {
                    continue;
                }
                let class = usize::from(name.starts_with(grid::FILE_PREFIX) != !self.file_prefix.is_empty());
                files[class] += 1;
                bytes[class] += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
        let other = if files[1] == 0 {
            String::new()
        } else {
            format!(
                "; {} {} snapshots, {} MiB, share the LRU",
                files[1],
                if self.file_prefix.is_empty() { "grid" } else { "legacy" },
                bytes[1] >> 20
            )
        };
        format!(
            "prefix tier: {} ({} snapshots, {} MiB of {} MiB disk{other}), ram {ram} MiB",
            dir.display(),
            files[0],
            bytes[0] >> 20,
            self.disk_limit >> 20
        )
    }
    pub fn can_warm(&self, pos: usize) -> bool {
        AttentionState::snapshot_bytes(pos).is_ok_and(|size| size <= self.ram_limit)
    }
    pub(crate) fn can_publish(&self, pos: usize, needs_draft: bool) -> bool {
        let Ok(target) = AttentionState::snapshot_bytes(pos) else { return false };
        let draft = if needs_draft { crate::draft_attention::snapshot_bytes(pos) } else { 0 };
        let pair = target.saturating_add(draft);
        pair <= self.ram_limit || (self.dir.is_some()
            && pair.saturating_add(HEADER * (1 + usize::from(needs_draft))) <= self.disk_limit)
    }

    // Conservative admission probe. A present but unreadable blob can only
    // suppress a wait. Actual admission performs the normal validated restore.
    pub(crate) fn best_present(&self, ids: &[u32], points: &[usize], span: usize) -> Result<usize> {
        for (pos, key) in self.keys_at(ids, points, span)?.into_iter().rev() {
            if self.ram.iter().any(|entry| entry.0 == key)
                || self.inflight.iter().any(|entry| entry.key == key)
                || self.file(&key).map(|path| path.try_exists()).transpose()?.unwrap_or(false) {
                return Ok(pos);
            }
        }
        Ok(0)
    }
    /// Boot check of the disk tier directory: create it (0700) when missing and open its lock file for writing.
    /// `Ok(true)`: usable. `Ok(false)`: unusable and `optional` (`WW_PREFIX_DISK_OPTIONAL=1`; the tier is off).
    /// `Err`: unusable and required, the boot fails.
    fn check_disk_dir(dir: &Path, optional: bool) -> Result<bool> {
        let probe = fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .map_err(anyhow::Error::from)
            .and_then(|()| Self::lock_dir(dir).map(drop));
        match probe {
            Ok(()) => Ok(true),
            Err(e) => disk_unusable(dir, &e, optional).map(|()| false),
        }
    }
    fn lock_dir(dir: &Path) -> Result<File> {
        let f = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(dir.join(".cache.lock"))?;
        f.lock()?;
        Ok(f)
    }
    fn draft_key(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Key> {
        ensure!(
            pos > 0 && pos.is_multiple_of(self.chunk),
            "invalid drafter cache boundary"
        );
        let base = self.keys_at(tokens, &[pos], span)?[0].1;
        Ok(self.draft_key_of(&base))
    }
    /// The DSpark sidecar key of the target checkpoint keyed `base`.
    fn draft_key_of(&self, base: &Key) -> Key {
        let mut h = Sha256::new();
        h.update(self.draft_identity);
        h.update(base);
        h.finalize().into()
    }
    /// `WW_PREFIX_SHARE`: the target keys of `tokens` at `positions`
    /// (ascending multiples of 64), exactly as `restore_at` and `store` key
    /// them.
    pub(crate) fn chunk_keys(&self, tokens: &[u32], positions: &[usize], span: usize) -> Result<Vec<Key>> {
        Ok(self.keys_at(tokens, positions, span)?.into_iter().map(|(_, key)| key).collect())
    }
    /// `WW_PREFIX_SHARE`: a target snapshot under `key` is published: in the
    /// RAM tier, or its asynchronous store is in flight (every lookup lands
    /// it first).
    pub(crate) fn published(&self, key: &Key) -> bool {
        self.ram.iter().any(|(k, _)| k == key) || self.inflight.iter().any(|e| e.key == *key)
    }
    /// `WW_PREFIX_SHARE`: drop a superseded share point (target and DSpark
    /// sidecar) from the RAM tier, unless a pin holds it. Only a RAM-only
    /// entry is dropped: a key that a durable store also claimed (another
    /// session's own checkpoint at the same prefix, review P5) stays for the
    /// LRU. False while its store is still in flight (the caller retries at
    /// a later step).
    pub(crate) fn forget_share_point(&mut self, key: &Key) -> bool {
        self.land(false);
        if self.inflight.iter().any(|e| e.key == *key) {
            return false;
        }
        for k in [*key, self.draft_key_of(key)] {
            if self.pinned(&k) || !self.disk_io.ram_only.contains(&k) || self.disk_io.deferred.contains(&k) {
                continue;
            }
            if let Some(i) = self.ram.iter().position(|(e, _)| e == &k) {
                let (_, data) = self.ram.remove(i).unwrap();
                self.ram_bytes -= data.len();
                self.forget_chain(&k);
                tier_stats::SHARE_DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        self.publish_ram();
        true
    }
    /// The RAM tier is on (`WW_PREFIX_RAM_MIB` > 0).
    pub(crate) fn ram_tier(&self) -> bool {
        self.ram_limit > 0
    }
    /// `WW_PREFIX_SHARE`: pin exactly the share points `keys` (and their
    /// DSpark sidecars) that are in RAM, so that other stores cannot evict a
    /// point a follower is waiting to restore; every other share pin ends.
    /// Ready in-flight stores are published first. The share pins hold at
    /// most half the RAM tier; a key that does not fit stays unpinned.
    /// Returns the targets pinned.
    pub(crate) fn set_share_pins(&mut self, keys: &[Key]) -> usize {
        if keys.is_empty() && self.share_pins.is_empty() {
            return 0;
        }
        self.land(false);
        let wanted: Vec<Key> = keys.iter().flat_map(|k| [*k, self.draft_key_of(k)]).collect();
        self.share_pins.retain(|(k, _)| wanted.contains(k));
        for key in &wanted {
            if self.share_pins.iter().any(|(k, _)| k == key) {
                continue;
            }
            let Some(size) = self.ram.iter().find(|(k, _)| k == key).map(|(_, d)| d.len()) else { continue };
            let held: usize = self.share_pins.iter().map(|(_, n)| n).sum();
            if held + size > self.ram_limit / 2 {
                continue;
            }
            // Review N3: within the cap on every pin kind together.
            if self.pinned_total_bytes(true, &[(*key, size)]) > self.pin_cap() {
                tier_stats::PIN_TOTAL_CAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            self.share_pins.push((*key, size));
        }
        self.share_pinned_bytes = self.share_pins.iter().map(|(_, n)| n).sum();
        let targets = keys.iter().filter(|k| self.share_pins.iter().any(|(p, _)| p == *k)).count();
        crate::model::prefix_share::set_pinned(targets);
        targets
    }
    pub fn read_draft(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
    ) -> Result<Option<(Tier, Vec<u8>)>> {
        if !self.enabled() {
            return Ok(None);
        }
        self.land(true);
        let key = self.draft_key(tokens, pos, span)?;
        if let Some(i) = self.ram.iter().position(|e| e.0 == key) {
            let entry = self.ram.remove(i).unwrap();
            let data = entry.1.to_vec();
            self.ram.push_back(entry);
            self.unpin_consumed(&key);
            self.tag(key, pos);
            self.read_chain(&key);
            self.touch_disk(&key);
            return Ok(Some((Tier::Ram, data)));
        }
        if let Some(path) = self.file(&key).filter(|p| p.exists()) {
            match self.read_blob(&path, &key, 2 * MIB).and_then(|data| {
                crate::draft_attention::validate_snapshot(pos, &data)?;
                Ok(data)
            }) {
                Ok(data) => {
                    self.tag(key, pos);
                    self.read_chain(&key);
                    self.remember(key, data.clone().into(), true);
                    return Ok(Some((Tier::Disk, data)));
                }
                Err(e) => {
                    eprintln!("unreadable draft cache file: {e:#}");
                    self.discard(&path, &key, 2 * MIB, |b| {
                        crate::draft_attention::validate_snapshot(pos, b).is_ok()
                    });
                }
            }
        }
        Ok(None)
    }
    pub fn write_draft(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
        data: &[u8],
        ram_only: bool,
    ) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }
        self.land(true);
        crate::draft_attention::validate_snapshot(pos, data)?;
        let key = self.draft_key(tokens, pos, span)?;
        self.write_draft_keyed(key, pos, data, ram_only)
    }
    fn write_draft_keyed(&mut self, key: Key, pos: usize, data: &[u8], ram_only: bool) -> Result<()> {
        crate::draft_attention::validate_snapshot(pos, data)?;
        if ram_only
            && AttentionState::snapshot_bytes(pos)?.saturating_add(data.len()) > self.ram_limit
        {
            return Ok(());
        }
        if !self.ram.iter().any(|e| e.0 == key) {
            self.tag(key, pos);
            self.save(key, data.to_vec(), ram_only);
        } else if !ram_only {
            // Review P5: a durable sidecar store of a RAM-only entry.
            self.make_durable(&key);
        }
        Ok(())
    }
    /// The sidecar key of a target checkpoint (`WW_PREFIX_STORE_ASYNC`:
    /// computed at the store point, written when the target lands).
    pub(crate) fn draft_key_at(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Key> {
        self.draft_key(tokens, pos, span)
    }
    #[cfg(test)]
    fn keys(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Vec<(usize, Key)>> {
        let positions: Vec<_> = (self.chunk..=pos).step_by(self.chunk).collect();
        self.keys_at(tokens, &positions, span)
    }
    /// The key state before the span and tokens: the boot identity, the
    /// turn-step schedule (`WW_PREFIX_TURN_STEPS`, its end clips with
    /// `WW_IDLE_OWN_OUTPUT`) and the own-output-derived domain. Each part is
    /// absent while its flag is off, so flag-off keys are the pre-flag keys.
    fn domain(&self) -> Sha256 {
        let mut state = self.schedule_domain();
        if self.derived {
            state.update(crate::model::own_output::DERIVED_NAMESPACE);
        }
        state
    }
    /// `domain` without the derived part: the identity and the turn-step
    /// schedule (the own-output snapshot keys, `own_key`, start here).
    fn schedule_domain(&self) -> Sha256 {
        let mut state = self.identity.clone();
        if let Some(gap) = self.turn {
            state.update(crate::model::prefix_turn::namespace(gap));
            if self.turn_ends {
                state.update(crate::model::prefix_turn::ENDS_NAMESPACE);
            }
        }
        state
    }
    fn keys_at(
        &self,
        tokens: &[u32],
        positions: &[usize],
        span: usize,
    ) -> Result<Vec<(usize, Key)>> {
        ensure!(
            self.chunk > 0 && (1..=128).contains(&span),
            "invalid prefix lookup"
        );
        let mut state = self.domain();
        state.update((span as u32).to_le_bytes());
        let mut output = Vec::with_capacity(positions.len());
        let mut cursor = 0;
        let mut previous = 0;
        for &pos in positions {
            ensure!(
                pos > previous
                    && pos <= tokens.len()
                    && pos <= self.capacity
                    && pos.is_multiple_of(self.chunk),
                "invalid prefix checkpoint position"
            );
            for x in &tokens[cursor..pos] {
                state.update(x.to_le_bytes());
            }
            cursor = pos;
            previous = pos;
            output.push((pos, state.clone().finalize().into()));
        }
        Ok(output)
    }
    fn file(&self, key: &Key) -> Option<PathBuf> {
        self.dir
            .as_ref()
            .map(|p| p.join(format!("{}{}.kv", self.file_prefix, hex(key))))
    }
    /// Insert `data` under `key` as the newest RAM entry, evicting as
    /// `WW_PREFIX_EVICT` orders (src/prefix_evict.rs). `durable`: the bytes
    /// also live elsewhere (a disk store, or a restore that just used them),
    /// so under `burst` a new entry shallower than every evictable entry of
    /// the burst may stay out of RAM instead, and under `chain` a superseded
    /// one, or an unprotected one where the victim would be protected.
    fn remember(&mut self, key: Key, data: Bytes, durable: bool) {
        if data.len() > self.ram_limit {
            return;
        }
        // Review N5: one entry per key. A key's bytes are its snapshot, so a
        // second store of a key in RAM (two in-flight stores of one step)
        // keeps the entry and moves it to the newest end.
        if let Some(i) = self.ram.iter().position(|(k, _)| *k == key) {
            let entry = self.ram.remove(i).unwrap();
            self.ram.push_back(entry);
            return;
        }
        let mode = self.evict_mode.unwrap_or_else(evict::mode_now);
        if mode == evict::Mode::Oldest && self.pins.is_empty() && self.share_pins.is_empty() && self.queue_pins.is_empty() {
            while self.ram_bytes + data.len() > self.ram_limit {
                if let Some((old_key, old)) = self.ram.pop_front() {
                    self.ram_bytes -= old.len();
                    evict::evicted(evict::Victim::Oldest, self.tags.get(&old_key).map(|t| t.pos));
                    self.forget_chain(&old_key);
                    self.left_ram(&old_key);
                } else {
                    break;
                }
            }
        } else {
            // Evict unpinned entries in the mode's order. When only pinned
            // entries are left the new one stays out of RAM (the disk tier,
            // if any, already has it).
            if self.ram_bytes + data.len() > self.ram_limit
                && !self.queue_pins.is_empty()
                && self.ram.iter().any(|(k, _)| self.queue_pins.contains(k))
            {
                restore_pool::stats::queue_pin_kept();
            }
            while self.ram_bytes + data.len() > self.ram_limit {
                let victim = match mode {
                    evict::Mode::Oldest => {
                        self.ram.iter().position(|(k, _)| !self.pinned(k)).map(|i| (i, evict::Victim::Oldest))
                    }
                    evict::Mode::Burst => self.burst_victim(),
                    evict::Mode::Chain => self.chain_victim(),
                };
                let Some((i, class)) = victim else {
                    self.publish_ram();
                    return;
                };
                let keep_out = durable
                    && !evict::awaited(&key)
                    && match class {
                        evict::Victim::Current => self.shallower_than(&key, i),
                        evict::Victim::Final => self.superseded.contains(&key),
                        evict::Victim::Protected => self.superseded.contains(&key) || !self.is_protected(&key),
                        _ => false,
                    };
                if keep_out {
                    evict::kept_out();
                    self.publish_ram();
                    return;
                }
                let (old_key, old) = self.ram.remove(i).unwrap();
                self.ram_bytes -= old.len();
                evict::evicted(class, self.tags.get(&old_key).map(|t| t.pos));
                self.forget_chain(&old_key);
                self.left_ram(&old_key);
            }
        }
        self.ram_bytes += data.len();
        self.ram.push_back((key, data));
        self.prune_tags();
        self.publish_ram();
    }

    /// `WW_PREFIX_EVICT=burst`: the next victim among the unpinned entries,
    /// the oldest one not of the open burst, else the open burst's shallowest
    /// (the oldest on equal positions).
    fn burst_victim(&self) -> Option<(usize, evict::Victim)> {
        let open = self.burst.map(|b| b.id);
        let mut best: Option<(usize, usize)> = None;
        for (i, (k, _)) in self.ram.iter().enumerate() {
            if self.pinned(k) {
                continue;
            }
            match self.tags.get(k) {
                Some(t) if open.is_some() && t.burst == open => {
                    if best.is_none_or(|(pos, _)| t.pos < pos) {
                        best = Some((t.pos, i));
                    }
                }
                _ => return Some((i, evict::Victim::Earlier)),
            }
        }
        best.map(|(_, i)| (i, evict::Victim::Current))
    }

    /// `WW_PREFIX_EVICT=chain`: the next victim among the unpinned entries:
    /// the shallowest superseded one (the oldest on equal positions), else
    /// the oldest unprotected one, else the oldest protected one.
    fn chain_victim(&self) -> Option<(usize, evict::Victim)> {
        let mut superseded: Option<(usize, usize)> = None;
        let mut unprotected = None;
        let mut protected = None;
        for (i, (k, _)) in self.ram.iter().enumerate() {
            if self.pinned(k) {
                continue;
            }
            if self.superseded.contains(k) {
                let pos = self.tags.get(k).map_or(0, |t| t.pos);
                if superseded.is_none_or(|(p, _)| pos < p) {
                    superseded = Some((pos, i));
                }
            } else if self.is_protected(k) {
                protected = protected.or(Some(i));
            } else {
                unprotected = unprotected.or(Some(i));
            }
        }
        superseded
            .map(|(_, i)| (i, evict::Victim::Superseded))
            .or(unprotected.map(|i| (i, evict::Victim::Final)))
            .or(protected.map(|i| (i, evict::Victim::Protected)))
    }

    /// Mark the next RAM-only stores as idle replay images (`Model::store_replay`).
    pub(crate) fn set_replay_store(&mut self, on: bool) {
        self.replay_store = on;
    }

    /// `WW_PREFIX_PROTECT_LAST` in effect for this tier (tests may fix it).
    fn protect_on(&self) -> bool {
        self.protect_mode.unwrap_or_else(evict::protect_now)
    }

    /// `key` is a protected last checkpoint while `WW_PREFIX_PROTECT_LAST`
    /// is on (protections taken earlier count as ordinary entries while off).
    fn is_protected(&self, key: &Key) -> bool {
        self.protect_on() && self.protected.contains(key)
    }

    /// `key` left RAM: it is no longer superseded or protected.
    fn forget_chain(&mut self, key: &Key) {
        self.superseded.remove(key);
        self.protected.retain(|k| k != key);
    }

    /// `key` was read (a restore or a DSpark read, from RAM or disk): it is
    /// in use again, so no longer superseded, but it keeps its protection
    /// until a deeper store of its prefix supersedes it and takes it over
    /// (session X: the idle replay restores the protected `last_prefix`
    /// before it stores the image that inherits the protection).
    fn read_chain(&mut self, key: &Key) {
        self.superseded.remove(key);
    }

    /// `WW_PREFIX_EVICT=chain`, at a durable checkpoint store of `key` at
    /// `pos` (`needs_encode`): every known entry (in RAM, in flight, or keyed
    /// at a store point) whose key is `tokens`' key at a smaller tagged
    /// position, and its DSpark sidecar, is superseded and loses its protection; with `WW_PREFIX_PROTECT_LAST` the
    /// new target and sidecar keys are protected. One pass over the tokens,
    /// shared with the store's own key (`keys_at`). `ram_only` (an idle
    /// replay image, protection on): the new keys are protected only when
    /// they superseded a protected key, i.e. the protection moves to the
    /// newest snapshot of the conversation (review C1). The replay restored
    /// that key first; the restore kept its protection (`read_chain`).
    fn chain_store(&mut self, tokens: &[u32], pos: usize, span: usize, ram_only: bool) -> Result<Key> {
        // Candidates: the positions of the tagged entries (RAM, in flight, or
        // keyed at a store point and not yet published) below `pos`: every
        // 64-token key block (`self.chunk` is `PREFIX_BLOCK_TOKENS` on a
        // boot), so a `last_prefix`, a turn or end clip and an image are
        // candidates, not only the prefill-chunk multiples.
        let live = self.live_keys();
        let mut positions: Vec<usize> = self
            .tags
            .values()
            .filter(|t| t.pos > 0 && t.pos < pos && t.pos.is_multiple_of(self.chunk))
            .map(|t| t.pos)
            .collect();
        positions.push(pos);
        positions.sort_unstable();
        positions.dedup();
        let keys = self.keys_at(tokens, &positions, span)?;
        let key = keys.last().map(|(_, k)| *k).expect("the store position is in the list");
        let mut inherited = false;
        for (_, below) in &keys[..keys.len() - 1] {
            for k in [*below, self.draft_key_of(below)] {
                inherited |= self.is_protected(&k);
                // Unconditionally: a sidecar that never landed (no drafter)
                // must not keep a protection slot.
                self.protected.retain(|p| p != &k);
                if live.contains(&k) || self.tags.contains_key(&k) {
                    self.superseded.insert(k);
                }
            }
        }
        let protect = self.protect_on() && (!ram_only || inherited);
        for k in [key, self.draft_key_of(&key)] {
            // A stale mark (a dropped share point, a kept-out store) must not
            // follow the deepest store of its prefix, protection on or off.
            self.superseded.remove(&k);
            if protect && !self.protected.contains(&k) {
                self.protected.push_back(k);
            }
        }
        while self.protected.len() > evict::PROTECT_MAX_KEYS {
            self.protected.pop_front();
        }
        Ok(key)
    }

    /// The new entry `key` belongs to the open burst and lies below the RAM
    /// entry `victim` (the burst's shallowest evictable one).
    fn shallower_than(&self, key: &Key, victim: usize) -> bool {
        let open = self.burst.map(|b| b.id);
        let (Some(new), Some(old)) = (self.tags.get(key), self.tags.get(&self.ram[victim].0)) else { return false };
        open.is_some() && new.burst == open && new.pos < old.pos
    }

    /// `WW_PREFIX_EVICT`: `key` was stored, restored or read at `pos` now:
    /// it belongs to the open burst (if any) at that position.
    fn tag(&mut self, key: Key, pos: usize) {
        self.tags.insert(key, evict::Tag { burst: self.burst.map(|b| b.id), pos });
    }

    /// The keys in RAM or in flight (targets and their DSpark sidecars).
    fn live_keys(&self) -> HashSet<Key> {
        self.ram
            .iter()
            .map(|(k, _)| *k)
            .chain(self.inflight.iter().flat_map(|e| std::iter::once(e.key).chain(e.draft.as_ref().map(|d| d.0))))
            .collect()
    }

    /// Drop the tags (and `chain` marks) of entries no longer in RAM or in
    /// flight once they outnumber them.
    fn prune_tags(&mut self) {
        if self.tags.len() > 2 * self.ram.len() + 256 || self.superseded.len() > 2 * self.ram.len() + 256 {
            let live = self.live_keys();
            self.tags.retain(|k, _| live.contains(k));
            self.superseded.retain(|k| live.contains(k));
        }
    }

    /// `WW_PREFIX_EVICT`: a foreground prompt was admitted; it begins
    /// prefilling, so a burst is open from now (src/prefix_evict.rs).
    pub(crate) fn burst_admit(&mut self) {
        self.burst_tick_at(true, std::time::Instant::now());
        evict::admitted();
    }

    /// `WW_PREFIX_EVICT`: the end of a scheduler step; `prefilling` = a prompt
    /// is left prefilling. Closes the burst when none is, and restarts it
    /// after `WW_PREFIX_EVICT_BURST_S`.
    pub(crate) fn burst_tick(&mut self, prefilling: bool) {
        self.burst_tick_at(prefilling, std::time::Instant::now());
    }

    pub(crate) fn burst_tick_at(&mut self, prefilling: bool, now: std::time::Instant) {
        if let Some(b) = self.burst {
            if !prefilling || now.saturating_duration_since(b.started) >= evict::burst_limit_now() {
                evict::closed(b.id, now);
                self.burst = None;
            }
        }
        if prefilling && self.burst.is_none() {
            self.bursts += 1;
            self.burst = Some(evict::Burst { id: self.bursts, started: now });
            evict::opened(self.bursts, now);
        }
    }

    /// The open burst's id (tests).
    #[cfg(test)]
    pub(crate) fn burst_id(&self) -> Option<u64> {
        self.burst.map(|b| b.id)
    }

    fn pinned(&self, key: &Key) -> bool {
        self.pins.iter().any(|(k, _, _)| k == key)
            || self.share_pins.iter().any(|(k, _)| k == key)
            || self.queue_pins.contains(key)
    }

    fn publish_pins(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        tier_stats::PINNED.store(self.pins.len() as u64, Relaxed);
        tier_stats::PINNED_BYTES.store(self.pinned_bytes as u64, Relaxed);
    }

    /// The most the pins may hold: 3/4 of the RAM tier, so unpinned stores
    /// (other prompts' checkpoints) always keep a quarter.
    fn pin_cap(&self) -> usize {
        self.ram_limit / 4 * 3
    }

    /// Review N3: the bytes all pins hold together, each key once: the
    /// pending pins (unless `!pending`), the share pins and the queue pins
    /// (in RAM at their size, in flight at their recorded bound), plus the
    /// `extra` keys about to be pinned. The cap on it is `pin_cap`: 3/4 of
    /// the RAM tier for every kind together, so at least a quarter stays
    /// for unpinned stores (a refused persist always finds room).
    fn pinned_total_bytes(&self, pending: bool, extra: &[(Key, usize)]) -> usize {
        let in_ram = |k: &Key| self.ram.iter().find(|(r, _)| r == k).map(|(_, d)| d.len());
        let mut keys: HashMap<Key, usize> = HashMap::new();
        if pending {
            keys.extend(self.pins.iter().map(|(k, n, _)| (*k, *n)));
        }
        keys.extend(self.share_pins.iter().copied());
        for (k, n) in self.queue_pins.entries() {
            keys.entry(k).or_insert_with(|| in_ram(&k).unwrap_or(n));
        }
        for (k, n) in extra {
            keys.entry(*k).or_insert(*n);
        }
        keys.values().sum()
    }

    /// Pin `key` if it is in RAM. At the cap the oldest `Final` pins go
    /// first; `Compute` pins are dropped (oldest first) only for another
    /// `Compute` pin, and a `Final` pin that would need that is refused.
    /// The cap counts every pin kind together (review N3).
    fn pin_key(&mut self, key: Key, kind: PinKind) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.pinned(&key) {
            return false;
        }
        let Some(size) = self.ram.iter().find(|(k, _)| k == &key).map(|(_, d)| d.len()) else {
            return false;
        };
        if size > self.pin_cap() {
            return false;
        }
        // The share and queue pins alone leave no room: refuse without
        // dropping pending pins for nothing.
        if self.pinned_total_bytes(false, &[(key, size)]) > self.pin_cap() {
            tier_stats::PIN_TOTAL_CAPPED.fetch_add(1, Relaxed);
            return false;
        }
        while self.pinned_total_bytes(true, &[(key, size)]) > self.pin_cap() {
            let victim = self
                .pins
                .iter()
                .position(|p| p.2 == PinKind::Final)
                .or((kind == PinKind::Compute).then_some(0));
            let Some(i) = victim else {
                tier_stats::PINS_CAPPED.fetch_add(1, Relaxed);
                return false;
            };
            let (_, old, _) = self.pins.remove(i);
            self.pinned_bytes -= old;
            tier_stats::PINS_CAPPED.fetch_add(1, Relaxed);
        }
        self.pins.push((key, size, kind));
        self.pinned_bytes += size;
        tier_stats::PINS.fetch_add(1, Relaxed);
        true
    }

    /// `WW_PREFIX_PENDING_PIN`: a prompt just finished; pin its checkpoint
    /// at `pos` (target, and the DSpark sidecar if present) in the RAM tier
    /// so that other prompts' checkpoints cannot evict it before its next
    /// turn restores it. Entries not in RAM are not pinned (nothing is read
    /// from disk). Returns the entries pinned.
    pub(crate) fn pin_pending(&mut self, tokens: &[u32], pos: usize, span: usize, kind: PinKind) -> Result<usize> {
        if self.ram_limit == 0 || pos == 0 {
            return Ok(0);
        }
        let target = self.keys_at(tokens, &[pos], span)?[0].1;
        let draft = self.draft_key(tokens, pos, span)?;
        let pinned = usize::from(self.pin_key(target, kind)) + usize::from(self.pin_key(draft, kind));
        self.publish_pins();
        Ok(pinned)
    }

    /// End every pin (no prompt is prefilling any more): the pinned entries
    /// move to the most recent end of the RAM tier in pin order, so plain LRU
    /// takes over from the time the last prompt finished. Returns the pins
    /// released.
    pub(crate) fn release_pending(&mut self) -> usize {
        use std::sync::atomic::Ordering::Relaxed;
        let released = self.pins.len();
        for (key, _, _) in std::mem::take(&mut self.pins) {
            if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
                let entry = self.ram.remove(i).unwrap();
                self.ram.push_back(entry);
            }
        }
        self.pinned_bytes = 0;
        if released > 0 {
            tier_stats::PINS_RELEASED.fetch_add(released as u64, Relaxed);
            self.publish_pins();
        }
        released
    }

    /// A pinned entry was restored (its next turn arrived): unpin it.
    fn unpin_consumed(&mut self, key: &Key) {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(i) = self.pins.iter().position(|(k, _, _)| k == key) {
            let (_, size, _) = self.pins.remove(i);
            self.pinned_bytes -= size;
            tier_stats::PINS_CONSUMED.fetch_add(1, Relaxed);
            self.publish_pins();
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_pins(&self) -> (usize, usize) {
        (self.pins.len(), self.pinned_bytes)
    }
    fn publish_ram(&self) {
        tier_stats::RAM_BYTES.store(self.ram_bytes as u64, std::sync::atomic::Ordering::Relaxed);
    }
    fn trim_disk(&self, incoming: u64) -> Result<usize> {
        let Some(dir) = &self.dir else { return Ok(0) };
        Self::trim_disk_in(dir, self.disk_limit, incoming)
    }
    /// Trim the tier to `disk_limit` with room for `incoming` bytes, oldest
    /// mtime first. The caller holds the directory lock (`lock_dir`), and
    /// every writer creates its temp file only under that lock, so every
    /// `.tmp*` file found here belongs to a persist that a killed process
    /// left (review P4): it is removed, or counted against the limit while
    /// it can not be. Returns the temp files removed.
    fn trim_disk_in(dir: &Path, disk_limit: usize, incoming: u64) -> Result<usize> {
        let mut entries = vec![];
        let (mut tmp_removed, mut tmp_bytes) = (0usize, 0u64);
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_str().is_some_and(|n| n.starts_with(TEMP_PREFIX)) && entry.file_type()?.is_file() {
                let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                match fs::remove_file(entry.path()) {
                    Ok(()) => tmp_removed += 1,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                    Err(e) => {
                        eprintln!("prefix tier: can not remove {}: {e}", entry.path().display());
                        tmp_bytes = tmp_bytes.saturating_add(size);
                    }
                }
                continue;
            }
            // Both namespaces' files share one LRU and one byte limit.
            let Some(k) = name
                .to_str()
                .and_then(|n| n.strip_suffix(".kv"))
                .map(|n| n.strip_prefix(grid::FILE_PREFIX).unwrap_or(n))
            else {
                continue;
            };
            if k.len() != 64
                || !k.bytes().all(|b| b.is_ascii_hexdigit())
                || !entry.file_type()?.is_file()
            {
                continue;
            }
            let m = entry.metadata()?;
            entries.push((
                m.modified().unwrap_or(SystemTime::UNIX_EPOCH),
                m.len(),
                entry.path(),
            ));
        }
        tier_stats::TMP_REMOVED.fetch_add(tmp_removed as u64, std::sync::atomic::Ordering::Relaxed);
        let mut total = entries
            .iter()
            .fold(incoming.saturating_add(tmp_bytes), |n, (_, sz, _)| n.saturating_add(*sz));
        entries.sort_unstable_by_key(|(time, _, _)| *time);
        let mut removed = vec![false; entries.len()];
        for (i, (_, sz, file)) in entries.iter().enumerate() {
            if total <= disk_limit as u64 {
                break;
            }
            // Review N4: a file that could not be removed once is skipped
            // (it stays counted against the limit) instead of failing this
            // and every later persist while it is the oldest.
            let mut unremovable = UNREMOVABLE.lock().unwrap_or_else(|e| e.into_inner());
            if unremovable.as_ref().is_some_and(|set| set.contains(file)) {
                continue;
            }
            match remove_snapshot(file) {
                Ok(()) => total = total.saturating_sub(*sz),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => total = total.saturating_sub(*sz),
                Err(e) => {
                    eprintln!(
                        "prefix tier: can not remove {} ({e}); skipping it in every later trim \
                         (prefix_disk_io.trim_skipped)",
                        file.display()
                    );
                    unremovable.get_or_insert_with(HashSet::new).insert(file.clone());
                    persist::stats::trim_skipped();
                    continue;
                }
            }
            removed[i] = true;
        }
        // `/metrics` `prefix_tier`: what stays (the incoming file is counted by `note_disk_write`).
        let mut classes = [0u64; 2];
        for (_, _, file) in entries.iter().zip(&removed).filter(|(_, r)| !**r).map(|(e, _)| e) {
            classes[Self::snapshot_class(file)] += 1;
        }
        tier_stats::DISK_BYTES.store(total - incoming.min(total), std::sync::atomic::Ordering::Relaxed);
        for (gauge, n) in tier_stats::SNAPSHOTS.iter().zip(classes) {
            gauge.store(n, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(tmp_removed)
    }
    /// 0 = legacy (`<hex>.kv`), 1 = grid (`g1-*.kv`).
    fn snapshot_class(file: &Path) -> usize {
        usize::from(file.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(grid::FILE_PREFIX)))
    }
    /// A snapshot file of `bytes` landed (after `trim_disk_in` published the rest).
    fn note_disk_write(file: &Path, bytes: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        tier_stats::DISK_BYTES.fetch_add(bytes, Relaxed);
        tier_stats::SNAPSHOTS[Self::snapshot_class(file)].fetch_add(1, Relaxed);
    }
    fn read_blob(&self, path: &Path, key: &Key, max_payload: usize) -> Result<Vec<u8>> {
        Self::read_file(path, key, max_payload, self.disk_limit)
    }
    /// A target snapshot read on this thread (the synchronous restore, the
    /// own-output parent fetch): `read_target` without a pipeline.
    fn read_snapshot(&self, path: &Path, key: &Key, max_payload: usize) -> Result<Bytes> {
        Self::read_target(path, key, max_payload, self.disk_limit, None)
    }
    /// A target snapshot's verified payload. With `WW_PREFIX_RESTORE_DIRECT=1`
    /// (read now) it is read with `O_DIRECT` (`read_direct`); where the file
    /// system refuses `O_DIRECT`, and with the flag off, `read_file_with`
    /// reads it buffered (`pipeline` as there). The same checks and the same
    /// bytes either way.
    fn read_target(
        path: &Path,
        key: &Key,
        max_payload: usize,
        disk_limit: usize,
        pipeline: Option<usize>,
    ) -> Result<Bytes> {
        let settings = direct::now();
        if settings.on {
            match Self::read_direct(path, key, max_payload, disk_limit, settings) {
                Ok(Some(data)) => return Ok(data),
                Ok(None) => (),
                Err(e) => {
                    direct::stats::failed();
                    return Err(e);
                }
            }
        }
        Self::read_file_with(path, key, max_payload, disk_limit, pipeline).map(Bytes::from)
    }
    /// `read_file_with` with `O_DIRECT` (src/prefix_direct.rs): the same size,
    /// identity and checksum checks, the payload read in
    /// `WW_PREFIX_RESTORE_CHUNK_MIB` pieces by `WW_PREFIX_RESTORE_HASH_THREADS`
    /// workers and hashed in file order on this thread. `None`: `O_DIRECT`
    /// unsupported here (counted, logged once): read buffered.
    fn read_direct(
        path: &Path,
        key: &Key,
        max_payload: usize,
        disk_limit: usize,
        settings: direct::Settings,
    ) -> Result<Option<Bytes>> {
        let begun = std::time::Instant::now();
        let total: usize = fs::metadata(path)?.len().try_into()?;
        ensure!(
            total >= HEADER && total <= disk_limit && total <= HEADER + max_payload,
            "invalid KV file size"
        );
        let mut expected = [0u8; 32];
        let outcome = direct_io::read(
            path,
            total,
            HEADER,
            settings.chunk_mib * MIB,
            settings.threads,
            |header| {
                let checksum = Checksum::of_magic(&header[..8]);
                ensure!(checksum.is_some() && &header[8..40] == key, "wrong KV file identity");
                expected.copy_from_slice(&header[40..]);
                // The algorithm the file names (`WW_PREFIX_CHECKSUM` at its store).
                Ok(checksum.unwrap().streaming())
            },
            |hasher, piece| hasher.update(piece),
        )?;
        match outcome {
            direct_io::Outcome::Read { data, state, file } => {
                ensure!(state.finish() == expected, "damaged KV payload");
                // Preserve recently restored prefixes when trimming the disk store.
                let _ = file.set_modified(SystemTime::now());
                let payload = data.slice(HEADER..);
                direct::stats::read(payload.len(), begun.elapsed());
                Ok(Some(payload))
            }
            direct_io::Outcome::Unsupported(error) => {
                direct::stats::fallback(&error);
                Ok(None)
            }
        }
    }
    /// `read_blob` without the tier: the synchronous restore and the
    /// asynchronous readers (`restore_pool`) run this same function.
    fn read_file(path: &Path, key: &Key, max_payload: usize, disk_limit: usize) -> Result<Vec<u8>> {
        Self::read_file_with(path, key, max_payload, disk_limit, None)
    }
    /// `read_file`; with `pipeline` = `Some(chunk)` the payload is read in
    /// chunks on a scoped reader thread while this thread hashes the chunks
    /// already read (the asynchronous readers, `PIPELINE_CHUNK`). The same
    /// bytes, the same digest: only the overlap of read and hash differs.
    fn read_file_with(
        path: &Path,
        key: &Key,
        max_payload: usize,
        disk_limit: usize,
        pipeline: Option<usize>,
    ) -> Result<Vec<u8>> {
        let mut f = File::open(path)?;
        let total: usize = f.metadata()?.len().try_into()?;
        // The checkpoint uses fewer than 2 KiB of compressed KV per token,
        // plus at most 5 MiB for the forty sliding windows.
        ensure!(
            total >= HEADER && total <= disk_limit && total <= HEADER + max_payload,
            "invalid KV file size"
        );
        let mut header = [0u8; HEADER];
        f.read_exact(&mut header)?;
        let checksum = Checksum::of_magic(&header[..8]);
        ensure!(
            checksum.is_some() && &header[8..40] == key,
            "wrong KV file identity"
        );
        let mut data = vec![0u8; total - HEADER];
        // The algorithm the file names (`WW_PREFIX_CHECKSUM` at its store).
        let checksum = checksum.unwrap();
        let digest = match pipeline.filter(|&chunk| chunk > 0 && data.len() > chunk) {
            None => {
                f.read_exact(&mut data)?;
                checksum.digest(&data)
            }
            Some(chunk) => Self::read_hashed(&mut f, &mut data, checksum, chunk)?,
        };
        ensure!(digest[..] == header[40..], "damaged KV payload");
        // Preserve recently restored prefixes when trimming the disk store.
        let _ = f.set_modified(SystemTime::now());
        Ok(data)
    }
    /// Fill `data` from `f` in `chunk`-byte pieces on a scoped reader thread
    /// while this thread hashes each piece once it is read; the digest of the
    /// whole payload, as `checksum.digest(data)` computes it.
    fn read_hashed(f: &mut File, data: &mut [u8], checksum: Checksum, chunk: usize) -> Result<[u8; 32]> {
        let mut hasher = checksum.streaming();
        std::thread::scope(|scope| {
            let (filled, pieces) = std::sync::mpsc::sync_channel::<&[u8]>(2);
            let targets = data.chunks_mut(chunk);
            let reader = scope.spawn(move || -> std::io::Result<()> {
                for piece in targets {
                    f.read_exact(piece)?;
                    let piece: &[u8] = piece;
                    if filled.send(piece).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            for piece in pieces {
                hasher.update(piece);
            }
            reader.join().map_err(|_| anyhow::anyhow!("prefix reader thread panicked"))??;
            Ok(hasher.finish())
        })
    }
    fn discard(&self, path: &Path, key: &Key, max_payload: usize, valid: impl Fn(&[u8]) -> bool) {
        if let Some(dir) = &self.dir {
            if let Ok(_lock) = Self::lock_dir(dir) {
                if !self
                    .read_blob(path, key, max_payload)
                    .is_ok_and(|b| valid(&b))
                {
                    let _ = fs::remove_file(path);
                }
            }
        }
    }
    fn decode_target(
        data: &Bytes,
        pos: usize,
        tier: Tier,
        timing: &mut Option<Host>,
    ) -> Result<AttentionState> {
        if let Some(profile) = timing {
            profile.backing_read(tier);
        }
        let (state, elapsed) = timed(timing.is_some(), || {
            AttentionState::decode_prefix(data, pos)
        });
        if let Some(profile) = timing {
            profile.decoded(data.len(), elapsed);
        }
        state
    }
    #[cfg(test)]
    pub fn restore(
        &mut self,
        tokens: &[u32],
        max_pos: usize,
        span: usize,
    ) -> Result<Option<(usize, AttentionState, Option<Host>)>> {
        let positions: Vec<_> = (self.chunk..=max_pos).step_by(self.chunk).collect();
        self.restore_at(tokens, &positions, span)
    }
    pub fn restore_at(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        span: usize,
    ) -> Result<Option<(usize, AttentionState, Option<Host>)>> {
        if self.ram_limit == 0 && self.dir.is_none() {
            return Ok(None);
        }
        self.land(true);
        self.last_disk = None;
        let mut timing = Host::start("prefix");
        for (pos, key) in self.keys_at(tokens, positions, span)?.into_iter().rev() {
            if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
                let entry = self.ram.remove(i).unwrap();
                let state = Self::decode_target(&entry.1, pos, Tier::Ram, &mut timing);
                // Consumed, or (undecodable) gone from RAM: either way no pin.
                self.unpin_consumed(&key);
                if state.is_err() {
                    // The undecodable entry leaves RAM: keep `ram_bytes` exact.
                    self.ram_bytes -= entry.1.len();
                    self.publish_ram();
                    if let Some(i) = self.share_pins.iter().position(|(k, _)| k == &key) {
                        self.share_pinned_bytes -= self.share_pins.remove(i).1;
                    }
                    // Its parked write would store the same undecodable bytes.
                    if let Some(i) = self.disk_io.deferred.iter().position(|k| *k == key) {
                        self.disk_io.deferred.remove(i);
                        self.disk_io.persister.unpark(&key);
                    }
                }
                let state = state?;
                self.ram.push_back(entry);
                self.tag(key, pos);
                // `WW_PREFIX_EVICT=chain`: read, so no longer superseded (it keeps its protection).
                self.read_chain(&key);
                // Review P3: the disk LRU sees the RAM hit.
                self.touch_disk(&key);
                evict::looked_up(evict::Lookup::Ram);
                tier_stats::RESTORED_RAM.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tier_stats::RESTORE_TOKENS.fetch_add(pos as u64, std::sync::atomic::Ordering::Relaxed);
                eprintln!("prefix tier=ram tokens={pos}");
                return Ok(Some((pos, state, timing)));
            }
            // `WW_PREFIX_RESTORE_ASYNC`: bytes a reader already read and
            // verified (the same `read_file`) are this position's disk hit.
            // A failed read, or bytes that do not decode, fall through to the
            // synchronous read below: today's fallback, unchanged.
            match self.readers.take(&key) {
                Some(Ok((data, read))) => match Self::decode_target(&data, pos, Tier::Disk, &mut timing) {
                    Ok(state) => {
                        if let Some(profile) = &mut timing {
                            profile.async_read(read);
                        }
                        restore_pool::stats::consumed();
                        self.disk_hit(key, pos, data, read);
                        eprintln!("prefix tier=disk tokens={pos} async read_ms={:.0}", read.as_secs_f64() * 1e3);
                        return Ok(Some((pos, state, timing)));
                    }
                    Err(e) => eprintln!("prefix async restore at {pos} tokens undecodable, reading again: {e:#}"),
                },
                Some(Err(e)) => eprintln!("prefix async read at {pos} tokens failed, reading again: {e}"),
                None => (),
            }
            if let Some(path) = self.file(&key) {
                if !path.exists() {
                    continue;
                }
                let begun = std::time::Instant::now();
                let read = self
                    .read_snapshot(&path, &key, 6 * MIB + 2048 * pos)
                    .and_then(|data| {
                        let took = begun.elapsed();
                        let state = Self::decode_target(&data, pos, Tier::Disk, &mut timing)?;
                        Ok((state, data, took))
                    });
                match read {
                    Ok((state, data, took)) => {
                        restore_pool::stats::sync_read(took);
                        self.disk_hit(key, pos, data, took);
                        eprintln!("prefix tier=disk tokens={pos}");
                        return Ok(Some((pos, state, timing)));
                    }
                    Err(e) => {
                        eprintln!("discarding unreadable prefix at {pos} tokens: {e:#}");
                        self.discard(&path, &key, 6 * MIB + 2048 * pos, |b| {
                            AttentionState::decode_snapshot(b, pos).is_ok()
                        });
                    }
                }
            }
        }
        if !positions.is_empty() {
            evict::looked_up(evict::Lookup::Miss);
        }
        Ok(None)
    }
    /// A disk restore's bookkeeping, synchronous or staged: tag, chain,
    /// insert into RAM, counters, the read time.
    fn disk_hit(&mut self, key: Key, pos: usize, data: Bytes, read: std::time::Duration) {
        self.tag(key, pos);
        self.read_chain(&key);
        self.remember(key, data, true);
        evict::looked_up(evict::Lookup::Disk);
        tier_stats::RESTORED_DISK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        tier_stats::RESTORE_TOKENS.fetch_add(pos as u64, std::sync::atomic::Ordering::Relaxed);
        self.last_disk = Some(read);
    }
    /// The last `restore_at`'s disk read time (read + SHA-256; `None`: a RAM
    /// hit, a miss, or no lookup).
    pub(crate) fn last_disk_read(&self) -> Option<std::time::Duration> {
        self.last_disk
    }
    /// `WW_PREFIX_RESTORE_ASYNC` (src/prefix_restore.rs): start reading the
    /// snapshot `restore_at` would read from disk for these candidates, off
    /// this thread. Walks the keys deepest first as `restore_at` does: a key
    /// in RAM (or an asynchronous store in flight, which lands in RAM before
    /// the lookup) means the admission restores from RAM, so nothing is read;
    /// the first key with a disk file is read, or the read of it already
    /// started is joined. `readers`: the slot limit. Tests; `Model` calls
    /// `prefetch_with` (the same walk, plus `WW_PREFIX_QUEUE_PIN`).
    #[cfg(test)]
    pub(crate) fn prefetch(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        span: usize,
        readers: usize,
    ) -> Result<restore_pool::Prefetch> {
        self.prefetch_with(tokens, positions, span, Some(readers), false)
    }
    /// `prefetch` with its two halves chosen: `readers` = `Some(limit)` reads
    /// a disk candidate (`WW_PREFIX_RESTORE_ASYNC`), `None` reads nothing;
    /// `pin` (`WW_PREFIX_QUEUE_PIN`): when the deepest present candidate is
    /// in RAM (or in flight to it), pin it and its DSpark sidecar until the
    /// returned [`restore_pool::QueuePin`] drops at the job's admission or
    /// cancellation, so that no store or disk restore evicts it meanwhile.
    /// The queue pins hold at most 3/4 of the RAM tier (`pin_cap`); a pin
    /// beyond that is refused (`capped`) and the job proceeds unpinned. With
    /// `pin`, ready asynchronous stores are published first (`land(false)`,
    /// as every lookup does), so that the cap sees their real sizes; one
    /// still in flight counts at its bound (`queue_pin`).
    pub(crate) fn prefetch_with(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        span: usize,
        readers: Option<usize>,
        pin: bool,
    ) -> Result<restore_pool::Prefetch> {
        use restore_pool::Prefetch;
        if positions.is_empty() || (self.dir.is_none() && !(pin && self.ram_limit > 0)) {
            return Ok(Prefetch::NotNeeded);
        }
        if pin {
            self.land(false);
        }
        for (pos, key) in self.keys_at(tokens, positions, span)?.into_iter().rev() {
            if self.ram.iter().any(|(k, _)| k == &key) || self.inflight.iter().any(|s| s.key == key) {
                return Ok(if pin { self.queue_pin(key, pos) } else { Prefetch::NotNeeded });
            }
            if let Some(ticket) = self.readers.join(&key) {
                return Ok(Prefetch::Started(ticket));
            }
            let Some(path) = self.file(&key).filter(|p| p.exists()) else { continue };
            let Some(readers) = readers else { return Ok(Prefetch::NotNeeded) };
            let (max_payload, disk_limit) = (6 * MIB + 2048 * pos, self.disk_limit);
            return Ok(self.readers.start(key, readers, move || {
                Self::read_target(&path, &key, max_payload, disk_limit, Some(PIPELINE_CHUNK))
            }));
        }
        Ok(Prefetch::NotNeeded)
    }
    /// `WW_PREFIX_QUEUE_PIN`: pin `key` (in RAM or in flight) and its DSpark
    /// sidecar for a queued job, within the cap. A target whose store is
    /// still in flight has no size yet: it counts at its bound (the read
    /// limit at `pos`, 6 MiB + 2 KiB per token), its sidecar at the
    /// snapshotted bytes, so in-flight pins cannot pass the cap (review
    /// 2026-12-13: they counted 0 bytes).
    fn queue_pin(&self, key: Key, pos: usize) -> restore_pool::Prefetch {
        let draft = self.draft_key_of(&key);
        let in_ram = |k: &Key| self.ram.iter().find(|(r, _)| r == k).map(|(_, d)| d.len());
        let in_flight = |k: &Key| {
            self.inflight.iter().find_map(|s| {
                if s.key == *k {
                    Some(6 * MIB + 2048 * pos)
                } else {
                    s.draft.as_ref().filter(|(d, _, _)| d == k).map(|(_, _, bytes)| bytes.len())
                }
            })
        };
        let size = |k: &Key| in_ram(k).or_else(|| in_flight(k)).unwrap_or(0);
        let held_bytes = self.queue_pins.held_bytes(in_ram);
        let new_bytes: usize = [key, draft].iter().filter(|k| !self.queue_pins.contains(k)).map(size).sum();
        if held_bytes + new_bytes > self.pin_cap() {
            restore_pool::stats::queue_pin_capped();
            return restore_pool::Prefetch::NotNeeded;
        }
        // Review N3: within the cap on every pin kind together.
        if self.pinned_total_bytes(true, &[(key, size(&key)), (draft, size(&draft))]) > self.pin_cap() {
            restore_pool::stats::queue_pin_capped();
            tier_stats::PIN_TOTAL_CAPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return restore_pool::Prefetch::NotNeeded;
        }
        restore_pool::Prefetch::Pinned(self.queue_pins.pin(vec![(key, size(&key)), (draft, size(&draft))]))
    }
    /// A reader slot is free under `readers`: a job refused with
    /// `Prefetch::Full` may try again.
    pub(crate) fn restore_room(&self, readers: usize) -> bool {
        self.readers.has_room(readers)
    }
    pub fn store(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
        state: &AttentionState,
        ram_only: bool,
    ) -> Result<()> {
        let Some(key) = self.needs_encode(tokens, pos, span, ram_only, true)? else {
            return Ok(());
        };
        self.save(key, state.encode_snapshot(pos)?, ram_only);
        Ok(())
    }
    /// The first half of `store`: `Some(key)` when the snapshot must be
    /// encoded and saved under `key`, `None` when the tier is off or already
    /// holds it (a RAM-only store then moves the entry to the back, as
    /// before) or has it in flight. `block`: land every in-flight store
    /// first (a synchronous store, which inserts now, must come after them
    /// in the LRU); an asynchronous store queues behind them instead.
    pub(crate) fn needs_encode(
        &mut self,
        tokens: &[u32],
        pos: usize,
        span: usize,
        ram_only: bool,
        block: bool,
    ) -> Result<Option<Key>> {
        if self.ram_limit == 0 && self.dir.is_none() {
            return Ok(None);
        }
        self.land(block);
        ensure!(
            pos > 0 && pos.is_multiple_of(self.chunk),
            "invalid prefill boundary"
        );
        let key = self.keys_at(tokens, &[pos], span)?[0].1;
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            if ram_only {
                // Keep the target ahead of unrelated entries when its drafter
                // is appended to the same bounded LRU immediately afterwards.
                let entry = self.ram.remove(i).unwrap();
                self.ram.push_back(entry);
                self.tag(key, pos);
            } else if self.disk_io.ram_only.contains(&key) {
                // Review P5: the key is in RAM only (a share point or a replay
                // image), but this is a durable checkpoint: write the RAM
                // bytes to disk (no encode: same key, same snapshot) and
                // treat it as the durable store it is.
                if self.evict_mode.unwrap_or_else(evict::mode_now) == evict::Mode::Chain {
                    self.chain_store(tokens, pos, span, false)?;
                }
                self.tag(key, pos);
                self.make_durable(&key);
            } else {
                self.touch_disk(&key);
            }
            return Ok(None);
        }
        // A store of the key is in flight, or issued this step and not yet
        // handed over (`note_issued`): it publishes the snapshot. Review N5:
        // a durable store over a RAM-only one (a share point) makes it
        // durable, so its landing writes the disk copy, instead of being
        // dropped (`forget_share_point` would then remove the only copy).
        let pending = self
            .inflight
            .iter_mut()
            .filter(|e| e.key == key)
            .map(|e| &mut e.ram_only)
            .chain(self.issued.iter_mut().filter(|e| e.0 == key).map(|e| &mut e.1))
            .next();
        if let Some(flag) = pending {
            let upgrade = !ram_only && *flag;
            if upgrade {
                *flag = false;
                persist::stats::inflight_upgrade();
                if self.evict_mode.unwrap_or_else(evict::mode_now) == evict::Mode::Chain {
                    self.chain_store(tokens, pos, span, false)?;
                }
                self.tag(key, pos);
            }
            return Ok(None);
        }
        // `WW_PREFIX_EVICT=chain`: a durable store supersedes the shallower
        // entries of its prefix (and is protected with `WW_PREFIX_PROTECT_LAST`).
        // With protection on, so does an idle replay image (RAM-only, the
        // snapshot the next turn restores), which takes over the protection
        // of the entries it supersedes (review C1). Share points stay out.
        let replay = ram_only && self.replay_store && self.protect_on();
        if (!ram_only || replay) && self.evict_mode.unwrap_or_else(evict::mode_now) == evict::Mode::Chain {
            let chained = self.chain_store(tokens, pos, span, ram_only)?;
            debug_assert_eq!(chained, key);
        }
        // `WW_PREFIX_EVICT`: the store belongs to the burst open at its store
        // point (an asynchronous one lands later).
        self.tag(key, pos);
        Ok(Some(key))
    }
    /// The key of `tokens` at the 64-token block `pos` in the current domain
    /// (`WW_PREFIX_OWN_OUTPUT_KV`: the parent of an own-output snapshot).
    pub(crate) fn key_at(&self, tokens: &[u32], pos: usize, span: usize) -> Result<Key> {
        Ok(self.keys_at(tokens, &[pos], span)?[0].1)
    }
    /// `WW_PREFIX_OWN_OUTPUT_KV`: the key of an own-output snapshot of the
    /// first `n` tokens (any position, not only 64-token blocks): the
    /// schedule domain, `own_output::OWN_NAMESPACE`, the span, the tokens and
    /// `n`. Disjoint from every prefill key (another component before the
    /// span) and independent of the derived domain, so the admission of the
    /// next prompt finds it.
    pub(crate) fn own_key(&self, tokens: &[u32], n: usize, span: usize) -> Result<Key> {
        ensure!(
            n > 0 && n <= tokens.len() && n <= self.capacity && (1..=128).contains(&span),
            "invalid own-output snapshot position"
        );
        let mut state = self.schedule_domain();
        state.update(crate::model::own_output::OWN_NAMESPACE);
        state.update((span as u32).to_le_bytes());
        for x in &tokens[..n] {
            state.update(x.to_le_bytes());
        }
        state.update((n as u64).to_le_bytes());
        Ok(state.finalize().into())
    }
    /// `WW_PREFIX_OWN_OUTPUT_KV`: keep an own-output image (`own_output::
    /// encode_image`) in the RAM tier and index it. RAM only: the image is a
    /// delta over `parent` (a prefill snapshot, RAM or disk), useful for the
    /// next turn only. False when the RAM tier is off or cannot take it.
    pub(crate) fn store_own(
        &mut self,
        tokens: &[u32],
        n: usize,
        span: usize,
        parent: Option<(usize, Key)>,
        image: Vec<u8>,
    ) -> Result<bool> {
        if self.ram_limit == 0 || image.len() > self.ram_limit {
            return Ok(false);
        }
        self.land(true);
        let key = self.own_key(tokens, n, span)?;
        self.own.retain(|e| e.key != key);
        // A newer snapshot of the same tokens replaces the old one.
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            let (_, old) = self.ram.remove(i).unwrap();
            self.ram_bytes -= old.len();
        }
        self.save(key, image, true);
        if !self.ram.iter().any(|(k, _)| k == &key) {
            return Ok(false);
        }
        let tail = crate::model::own_output::fingerprint(tokens, n);
        self.own.push_back(crate::model::own_output::Entry { key, n, span, tail, parent });
        while self.own.len() > crate::model::own_output::ENTRIES {
            self.own.pop_front();
        }
        Ok(true)
    }
    /// `WW_PREFIX_OWN_OUTPUT_KV`: the own-output snapshot a prompt of
    /// `tokens` restores over its exact restore at `exact`: the indexed entry
    /// with the most tokens `n < tokens.len()` whose key matches `tokens`,
    /// rebuilt from its parent and delta (`AttentionState::splice_delta`).
    /// `None` when there is none, when the exact restore reaches the entry's
    /// 64-token block (an exact snapshot wins: `own_output::kv_prefer_exact`),
    /// or when the parent snapshot is gone. Returns `(n, state, DSpark
    /// window bytes, parent)` (the window may be empty).
    pub(crate) fn restore_own(
        &mut self,
        tokens: &[u32],
        exact: usize,
        span: usize,
    ) -> Result<Option<(usize, AttentionState, Vec<u8>, Option<(usize, Key)>)>> {
        use crate::model::own_output;
        if self.own.is_empty() {
            return Ok(None);
        }
        self.land(true);
        let ram = &self.ram;
        self.own.retain(|e| ram.iter().any(|(k, _)| k == &e.key));
        let len = tokens.len();
        let mut candidates: Vec<own_output::Entry> = self
            .own
            .iter()
            .filter(|e| e.n < len && e.n > exact && e.span == span && e.tail == own_output::fingerprint(tokens, e.n))
            .cloned()
            .collect();
        candidates.sort_by(|a, b| b.n.cmp(&a.n));
        for e in candidates {
            if self.own_key(tokens, e.n, span)? != e.key {
                continue;
            }
            if e.n / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS <= exact {
                // Every smaller match is covered as well.
                own_output::kv_prefer_exact();
                return Ok(None);
            }
            let Some(data) = self.fetch(&e.key, 0)? else { continue };
            let (n, parent_pos, delta, draft) = own_output::decode_image(&data)?;
            ensure!(
                n == e.n && parent_pos == e.parent.map_or(0, |(at, _)| at),
                "own-output snapshot header mismatch"
            );
            let parent = match e.parent {
                None => Bytes::new(),
                Some((at, key)) => match self.fetch(&key, at)? {
                    Some(bytes) => bytes,
                    None => {
                        own_output::kv_parent_missing();
                        continue;
                    }
                },
            };
            let full = AttentionState::splice_delta(&parent, parent_pos, delta, n)?;
            let state = AttentionState::decode_snapshot(&full, n)?;
            return Ok(Some((n, state, draft.to_vec(), e.parent)));
        }
        Ok(None)
    }
    /// An entry's bytes by key: from RAM (moved to the newest end), else the
    /// disk file of a snapshot at `pos` (kept in RAM afterwards). `None` when
    /// absent or unreadable.
    fn fetch(&mut self, key: &Key, pos: usize) -> Result<Option<Bytes>> {
        if let Some(i) = self.ram.iter().position(|(k, _)| k == key) {
            let entry = self.ram.remove(i).unwrap();
            let data = entry.1.clone();
            self.ram.push_back(entry);
            self.touch_disk(key);
            return Ok(Some(data));
        }
        let Some(path) = self.file(key).filter(|p| p.exists()) else {
            return Ok(None);
        };
        match self.read_snapshot(&path, key, 6 * MIB + 2048 * pos) {
            Ok(data) => {
                if pos > 0 {
                    self.tag(*key, pos);
                }
                self.remember(*key, data.clone(), true);
                Ok(Some(data))
            }
            Err(error) => {
                eprintln!("own-output parent at {pos} tokens unreadable: {error:#}");
                Ok(None)
            }
        }
    }
    /// Tests: the indexed own-output entries.
    #[cfg(test)]
    pub(crate) fn own_entries(&self) -> Vec<crate::model::own_output::Entry> {
        self.own.iter().cloned().collect()
    }
    /// `WW_PREFIX_STORE_ASYNC=1`: an asynchronous store whose copies are
    /// done; published by `land`.
    pub(crate) fn push_inflight(&mut self, mut store: Inflight) {
        // Review N5: a durable store of the key while it was issued.
        if let Some(i) = self.issued.iter().position(|e| e.0 == store.key) {
            store.ram_only &= self.issued.remove(i).1;
        }
        self.inflight.push_back(store);
    }
    /// Review N5: an asynchronous store of `key` was issued (keyed by
    /// `needs_encode`, its copies queued) and reaches `push_inflight` after
    /// the chunk that follows; until then `needs_encode` sees it here.
    /// `draft`: it carries a DSpark sidecar.
    pub(crate) fn note_issued(&mut self, key: Key, ram_only: bool, draft: bool) {
        self.issued.push((key, ram_only, draft));
    }
    /// Every issued store was handed over (or abandoned).
    pub(crate) fn clear_issued(&mut self) {
        self.issued.clear();
    }
    /// Review N5: a store of `key` is in flight or issued: `Some(carries a
    /// DSpark sidecar)`. An asynchronous store of the key then has nothing
    /// to add (and its synchronous fallback would only wait for the landing).
    pub(crate) fn store_pending(&self, key: &Key) -> Option<bool> {
        self.inflight
            .iter()
            .find(|e| e.key == *key)
            .map(|e| e.draft.is_some())
            .or_else(|| self.issued.iter().find(|e| e.0 == *key).map(|e| e.2))
    }
    /// Publish in-flight stores in store order: those whose image is ready,
    /// or (`block`) all of them, waiting for their workers. Each publication
    /// is what the synchronous store did at its store point: `save` of the
    /// target, then the DSpark sidecar. A failed store publishes neither.
    pub(crate) fn land(&mut self, block: bool) -> usize {
        let mut landed = 0;
        while let Some(front) = self.inflight.front() {
            let image = if block {
                match front.image.try_recv() {
                    Ok(image) => image,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        crate::prompt_rebalance::STORE_LAND_WAITS
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        front.image.recv().map_err(|_| anyhow::anyhow!("prefix store worker ended")).and_then(|r| r)
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(anyhow::anyhow!("prefix store worker ended"))
                    }
                }
            } else {
                match front.image.try_recv() {
                    Ok(image) => image,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err(anyhow::anyhow!("prefix store worker ended"))
                    }
                }
            };
            let store = self.inflight.pop_front().unwrap();
            match image {
                Ok(data) => {
                    self.save(store.key, data, store.ram_only);
                    crate::prompt_rebalance::STORE_LANDED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Some((key, pos, data)) = store.draft {
                        if let Err(error) = self.write_draft_keyed(key, pos, &data, store.ram_only) {
                            eprintln!("KV cache DSpark store failed: {error:#}");
                        }
                    }
                    landed += 1;
                }
                Err(error) => {
                    crate::prompt_rebalance::STORE_FAILED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("KV cache store failed: {error:#}");
                }
            }
        }
        self.collect_failures();
        if !self.disk_io.deferred.is_empty() {
            self.retry_deferred();
        }
        landed
    }
    #[cfg(test)]
    pub(crate) fn inflight_len(&self) -> usize {
        self.inflight.len()
    }
    /// Tests: the RAM tier after landing every in-flight store, in LRU order.
    #[cfg(test)]
    pub(crate) fn ram_entries(&mut self) -> Vec<(Key, Vec<u8>)> {
        self.land(true);
        self.ram.iter().map(|(k, v)| (*k, v.to_vec())).collect()
    }
    fn save(&mut self, key: Key, data: Vec<u8>, ram_only: bool) {
        tier_stats::STORES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        evict::stored();
        self.prune_ram_only();
        if ram_only {
            self.disk_io.ram_only.insert(key);
            self.remember(key, Bytes::from(data), false);
            return;
        }
        let data = Bytes::from(data);
        if let Some(path) = self
            .file(&key)
            .filter(|_| data.len() + HEADER <= self.disk_limit)
        {
            if !path.exists() {
                if let Err(job) = self.persist(key, path, data.clone()) {
                    // Review P6: the persist pool is full. The entry stays
                    // in RAM only (it has no disk copy), counted, and its
                    // write is parked and retried when the pool has room.
                    self.disk_io.ram_only.insert(key);
                    self.defer(key, data.len(), job);
                    self.remember(key, data, false);
                    // Review N3: no room in RAM either (pins, or larger
                    // than the unpinned part): write it beyond the bounds
                    // rather than drop it.
                    if !self.ram.iter().any(|(k, _)| *k == key) {
                        self.spill(&key);
                    }
                    return;
                }
            } else {
                self.touch_disk(&key);
            }
        }
        self.disk_io.ram_only.remove(&key);
        self.remember(key, data, true);
    }
    /// Queue the disk write of `bytes` under `key` at `path` on the persist
    /// pool (src/prefix_persist.rs). `Err(job)`: refused (the pool is full);
    /// the write comes back to be parked.
    fn persist(&mut self, key: Key, path: PathBuf, bytes: Bytes) -> std::result::Result<(), persist::Write> {
        let limits = self.disk_io.limits.unwrap_or_else(persist::limits_now);
        let size = bytes.len();
        let job = Self::write_job(key, path, bytes, self.disk_limit);
        self.submit(key, size, limits, persist::Admit::Bounded, job)
    }
    fn submit(
        &mut self,
        key: Key,
        size: usize,
        limits: persist::Limits,
        admit: persist::Admit,
        job: persist::Write,
    ) -> std::result::Result<(), persist::Write> {
        let done = self.disk_io.persister.submit_write(Some(key), size, limits, admit, job)?;
        if cfg!(test) {
            // Tests read the file (or the failure) straight after `store`.
            let _ = done.recv();
        }
        Ok(())
    }
    /// The disk write of `bytes` under `key` at `path`: hashed and written
    /// in the background (the serving thread and both GPUs otherwise wait
    /// ~0.6 s per store point). A failure hands the bytes back (review N4).
    fn write_job(key: Key, path: PathBuf, bytes: Bytes, disk_limit: usize) -> persist::Write {
        // `WW_PREFIX_CHECKSUM`, read at the store; the file names it.
        let checksum = checksum_now();
        Box::new(move || {
            let write = |bytes: &Bytes| -> Result<()> {
                let dir = path.parent().unwrap();
                if path.exists() {
                    return Ok(());
                }
                // Hash before the directory lock: a second worker hashes
                // while the first writes, and the lock (which `discard` and
                // other writers wait on) is held only for trim and write.
                let digest = checksum.digest(bytes);
                let _lock = Self::lock_dir(dir)?;
                if path.exists() {
                    return Ok(());
                }
                Self::trim_disk_in(dir, disk_limit, (bytes.len() + HEADER) as u64)?;
                #[cfg(test)]
                test_faults::write(dir)?;
                let mut f = tempfile::NamedTempFile::new_in(dir)?;
                f.write_all(checksum.magic())?;
                f.write_all(&key)?;
                f.write_all(&digest)?;
                f.write_all(bytes)?;
                f.persist(&path)?;
                Self::note_disk_write(&path, (bytes.len() + HEADER) as u64);
                Ok(())
            };
            write(&bytes).map_err(|e| persist::Failure { error: format!("{e:#}"), data: Some(bytes) })
        })
    }
    /// Review P5: `key` is in RAM as a RAM-only entry and a durable store
    /// names it: write its RAM bytes to disk. It is then no longer RAM-only
    /// (even when the pool refuses the write, so that `forget_share_point`
    /// leaves the checkpoint to the LRU).
    fn make_durable(&mut self, key: &Key) {
        if !self.disk_io.ram_only.remove(key) {
            return;
        }
        let Some(data) = self.ram.iter().find(|(k, _)| k == key).map(|(_, d)| d.clone()) else { return };
        if let Some(path) = self.file(key).filter(|p| data.len() + HEADER <= self.disk_limit && !p.exists()) {
            persist::stats::durable_upgrade();
            let size = data.len();
            if let Err(job) = self.persist(*key, path, data) {
                self.defer(*key, size, job);
            }
        }
    }
    /// Review P6: park `key`'s refused write (`size` bytes) for a later
    /// retry (`retry_deferred`).
    fn defer(&mut self, key: Key, size: usize, job: persist::Write) {
        self.disk_io.persister.park(key, size, job);
        if !self.disk_io.deferred.contains(&key) {
            self.disk_io.deferred.push_back(key);
        }
    }
    /// Review N3: deferred `key` leaves RAM (an eviction) or never entered
    /// it. Its parked write holds the only copy: submit it beyond the bounds,
    /// within the overflow budget (`persist_overflow`); with that full too
    /// the checkpoint is lost (`persist_deferred_dropped`, logged once).
    fn spill(&mut self, key: &Key) {
        let Some(i) = self.disk_io.deferred.iter().position(|k| k == key) else { return };
        self.disk_io.deferred.remove(i);
        self.disk_io.retries.remove(key);
        let Some((size, job)) = self.disk_io.persister.unpark(key) else { return };
        let limits = self.disk_io.limits.unwrap_or_else(persist::limits_now);
        // Not waited for, even in tests: it may queue behind a blocked write.
        if self.disk_io.persister.submit_write(Some(*key), size, limits, persist::Admit::Overflow, job).is_err() {
            persist::stats::deferred_dropped();
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                eprintln!(
                    "prefix tier: a deferred checkpoint left RAM with the persist pool and its overflow budget full; \
                     dropped (counted in prefix_disk_io.persist_deferred_dropped, logged once)"
                )
            });
        }
    }
    /// An entry left RAM (eviction, or an undecodable entry): a deferred
    /// write of it is spilled (review N3).
    fn left_ram(&mut self, key: &Key) {
        if self.disk_io.deferred.contains(key) {
            self.spill(key);
        }
    }
    /// Review P6: submit parked writes, oldest first, while the pool has
    /// room; a write in its failure backoff (review N4) waits for its time.
    /// Runs at every `land` (each step, before every lookup or store, and on
    /// the idle tick). The parked bytes are the RAM tier's own (`Bytes`
    /// clones), so a retry adds no memory while the entry stays in RAM.
    fn retry_deferred(&mut self) {
        let now = std::time::Instant::now();
        let limits = self.disk_io.limits.unwrap_or_else(persist::limits_now);
        let mut i = 0;
        while let Some(key) = self.disk_io.deferred.get(i).copied() {
            if self.disk_io.retries.get(&key).is_some_and(|r| r.not_before > now) {
                i += 1;
                continue;
            }
            let path = self.file(&key);
            let size = self.disk_io.persister.parked_bytes(&key);
            if path.as_ref().is_none_or(|p| p.exists()) || size.is_none() {
                // Written meanwhile (another store, another process), or
                // nothing to write any more.
                self.disk_io.deferred.remove(i);
                self.disk_io.persister.unpark(&key);
                if path.is_some_and(|p| p.exists()) {
                    self.disk_io.ram_only.remove(&key);
                }
                continue;
            }
            let size = size.unwrap();
            if !self.disk_io.persister.fits(size, limits) {
                return;
            }
            let (size, job) = self.disk_io.persister.unpark(&key).unwrap();
            match self.submit(key, size, limits, persist::Admit::Bounded, job) {
                Ok(()) => {
                    self.disk_io.deferred.remove(i);
                    self.disk_io.ram_only.remove(&key);
                    persist::stats::deferred_written();
                }
                Err(job) => {
                    self.disk_io.persister.park(key, size, job);
                    return;
                }
            }
        }
    }
    /// Review N4: failed writes come back with their bytes. The key is
    /// RAM-only again (not durable), and its write is parked for a retry
    /// after a backoff; after `MAX_ATTEMPTS` failures it stays RAM-only.
    fn collect_failures(&mut self) {
        let failed = self.disk_io.persister.take_failed();
        if failed.is_empty() {
            return;
        }
        let now = std::time::Instant::now();
        for (key, failure) in failed {
            let retry = self.disk_io.retries.entry(key).or_insert(Retry { failures: 0, not_before: now });
            retry.failures += 1;
            let failures = retry.failures;
            let base = self.disk_io.backoff.unwrap_or(RETRY_BACKOFF);
            retry.not_before = now + base * (1u32 << (failures - 1).min(16));
            self.disk_io.ram_only.insert(key);
            if failures >= MAX_ATTEMPTS {
                self.disk_io.retries.remove(&key);
                persist::stats::given_up();
                eprintln!(
                    "KV disk store failed {failures} times, keeping the checkpoint in RAM only: {}",
                    failure.error
                );
                continue;
            }
            log_persist_failure(&failure.error, failures);
            if !self.ram.iter().any(|(k, _)| *k == key) {
                if let Some(data) = failure.data.clone() {
                    self.remember(key, data, false);
                }
            }
            let data = self.ram.iter().find(|(k, _)| *k == key).map(|(_, d)| d.clone());
            match (data, self.file(&key)) {
                (Some(data), Some(path)) => {
                    let size = data.len();
                    let job = Self::write_job(key, path, data, self.disk_limit);
                    self.defer(key, size, job);
                }
                // Not in RAM (and no room for it): the checkpoint is lost.
                _ => {
                    self.disk_io.retries.remove(&key);
                    persist::stats::deferred_dropped();
                }
            }
        }
        // Keys written after a failure leave their entry behind: bound it.
        if self.disk_io.retries.len() > 1024 {
            let deferred = &self.disk_io.deferred;
            self.disk_io.retries.retain(|k, _| deferred.contains(k));
        }
    }
    /// At exit: write every parked persist beyond the bounds (their bytes
    /// are already resident), including those in a failure backoff.
    fn flush_deferred(&mut self) {
        self.collect_failures();
        let threads = self.disk_io.limits.unwrap_or_else(persist::limits_now).threads;
        self.disk_io.persister.flush_parked(threads);
        self.disk_io.deferred.clear();
    }
    /// Review N2: the tier has work that needs no request: in-flight stores
    /// to publish, parked writes to retry, persists whose failures must be
    /// collected. The idle scheduler then wakes every `IDLE_TICK` and calls
    /// `idle_tick` instead of waiting for the next request.
    pub(crate) fn idle_work(&self) -> bool {
        !self.inflight.is_empty() || !self.disk_io.deferred.is_empty() || self.disk_io.persister.busy()
    }
    /// Review N2: `land` without a step: publish ready stores, collect
    /// failures, retry parked writes.
    pub(crate) fn idle_tick(&mut self) -> usize {
        self.land(false)
    }
    /// Forget RAM-only marks of keys that left RAM (bounded by the RAM tier).
    fn prune_ram_only(&mut self) {
        if self.disk_io.ram_only.len() > 2 * self.ram.len() + 16 {
            let live: HashSet<Key> = self.ram.iter().map(|(k, _)| *k).collect();
            self.disk_io.ram_only.retain(|k| live.contains(k));
        }
    }
    /// Review P3: a RAM hit refreshes the disk file's mtime, so the disk
    /// tier's LRU (by mtime, `trim_disk_in`) does not trim a snapshot that
    /// is served from RAM. At most once per `WW_PREFIX_DISK_TOUCH_S` per key
    /// (0 = off); one `utimensat` on the scheduler thread.
    fn touch_disk(&mut self, key: &Key) {
        let every = self.disk_io.touch_s.unwrap_or_else(persist::touch_s_now);
        if every == 0 || self.dir.is_none() || self.disk_io.ram_only.contains(key) {
            return;
        }
        let now = std::time::Instant::now();
        let window = std::time::Duration::from_secs(every);
        if self.disk_io.touched.get(key).is_some_and(|t| now.duration_since(*t) < window) {
            return;
        }
        let Some(path) = self.file(key) else { return };
        if File::open(&path).and_then(|f| f.set_modified(SystemTime::now())).is_ok() {
            persist::stats::touched();
        }
        self.disk_io.touched.insert(*key, now);
        if self.disk_io.touched.len() > 4096 {
            self.disk_io.touched.retain(|_, t| now.duration_since(*t) < window);
        }
    }
}

#[cfg(test)]
impl PrefixCache {
    /// A RAM-only tier with 1-token key blocks for scheduler tests.
    pub(crate) fn ram_only_for_tests(ram_limit: usize) -> Self {
        Self {
            identity: Sha256::new(),
            draft_identity: [9; 32],
            chunk: 1,
            capacity: 1 << 20,
            ram_limit,
            disk_limit: 0,
            dir: None,
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: "",
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        }
    }

    /// Tests: a tier with a disk directory (chunk 1, 10 MiB disk) and `ram_limit` of RAM.
    pub(crate) fn disk_for_tests(dir: &Path, ram_limit: usize) -> Self {
        let mut cache = Self::ram_only_for_tests(ram_limit);
        cache.dir = Some(dir.into());
        cache.disk_limit = 10 * MIB;
        cache
    }

    /// This tier evicts in `mode`, whatever the process flag says.
    pub(crate) fn with_evict_mode_for_tests(mut self, mode: evict::Mode) -> Self {
        self.evict_mode = Some(mode);
        self
    }

    /// A target store as `store` makes it (keyed and tagged at its store
    /// point, then saved): `ram_only` as for a share point, else durable.
    pub(crate) fn store_for_tests(&mut self, tokens: &[u32], pos: usize, bytes: usize, ram_only: bool) -> Result<()> {
        let span = tokens.len().min(128);
        let Some(key) = self.needs_encode(tokens, pos, span, ram_only, true)? else { return Ok(()) };
        self.save(key, vec![0; bytes], ram_only);
        Ok(())
    }

    /// Store an opaque target entry (and a draft sidecar) of the given sizes.
    pub(crate) fn insert_for_tests(&mut self, tokens: &[u32], pos: usize, bytes: usize, draft: usize) -> Result<()> {
        let span = tokens.len().min(128);
        let key = self.keys_at(tokens, &[pos], span)?[0].1;
        self.save(key, vec![0; bytes], true);
        if draft > 0 {
            let key = self.draft_key(tokens, pos, span)?;
            self.save(key, vec![0; draft], true);
        }
        Ok(())
    }

    /// `restore_at`'s RAM-hit bookkeeping without decoding: true on a hit.
    pub(crate) fn consume_for_tests(&mut self, tokens: &[u32], pos: usize) -> Result<bool> {
        let key = self.keys_at(tokens, &[pos], tokens.len().min(128))?[0].1;
        let Some(i) = self.ram.iter().position(|(k, _)| k == &key) else { return Ok(false) };
        let entry = self.ram.remove(i).unwrap();
        self.unpin_consumed(&key);
        self.ram.push_back(entry);
        Ok(true)
    }

    /// Key block `block` tokens instead of the tests' 1: `PREFIX_BLOCK_TOKENS`
    /// (64) is what `PrefixCache::new` uses on every boot, whatever the
    /// prefill chunk (12,288 in production only selects the store points).
    pub(crate) fn with_key_block_for_tests(mut self, block: usize) -> Self {
        self.chunk = block;
        self
    }

    /// `WW_PREFIX_PROTECT_LAST` for this tier, whatever the process flag says.
    pub(crate) fn with_protect_for_tests(mut self, on: bool) -> Self {
        self.protect_mode = Some(on);
        self
    }

    /// The store point of an asynchronous durable target store (keyed,
    /// tagged and chained now); `land_for_tests` publishes it later.
    pub(crate) fn issue_for_tests(&mut self, tokens: &[u32], pos: usize) -> Result<Option<Key>> {
        self.needs_encode(tokens, pos, tokens.len().min(128), false, false)
    }

    /// Publish a store issued by `issue_for_tests` (as `land` does).
    pub(crate) fn land_for_tests(&mut self, key: Key, bytes: usize) {
        self.save(key, vec![0; bytes], false);
    }

    /// `restore_at`'s bookkeeping without decoding, for a tier with a disk
    /// copy of everything: a RAM hit moves the entry to the newest end, a
    /// miss inserts the "disk" bytes (`bytes`) as a durable entry. True on a
    /// RAM hit.
    pub(crate) fn restore_for_tests(&mut self, tokens: &[u32], pos: usize, bytes: usize) -> Result<bool> {
        let key = self.keys_at(tokens, &[pos], tokens.len().min(128))?[0].1;
        self.tag(key, pos);
        self.read_chain(&key);
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            let entry = self.ram.remove(i).unwrap();
            self.unpin_consumed(&key);
            self.ram.push_back(entry);
            return Ok(true);
        }
        self.remember(key, Bytes::from(vec![0; bytes]), true);
        Ok(false)
    }

    /// `restore_at`'s walk at one position without decoding (the opaque
    /// test entries do not decode): RAM, then the staged bytes of an
    /// asynchronous read, then the disk file read on this thread; each with
    /// `restore_at`'s bookkeeping (`disk_hit` inserts the image into RAM).
    pub(crate) fn admit_for_tests(&mut self, tokens: &[u32], pos: usize) -> Result<&'static str> {
        self.land(true);
        let key = self.keys_at(tokens, &[pos], tokens.len().min(128))?[0].1;
        if let Some(i) = self.ram.iter().position(|(k, _)| k == &key) {
            let entry = self.ram.remove(i).unwrap();
            self.unpin_consumed(&key);
            self.ram.push_back(entry);
            self.tag(key, pos);
            self.read_chain(&key);
            return Ok("ram");
        }
        if let Some(Ok((data, read))) = self.readers.take(&key) {
            self.disk_hit(key, pos, data, read);
            return Ok("staged");
        }
        if let Some(path) = self.file(&key).filter(|p| p.exists()) {
            let data = self.read_snapshot(&path, &key, 6 * MIB + 2048 * pos)?;
            self.disk_hit(key, pos, data, std::time::Duration::ZERO);
            return Ok("sync");
        }
        Ok("miss")
    }

    /// Tests: the tier's queue pins (`WW_PREFIX_QUEUE_PIN`).
    pub(crate) fn queue_pins_for_tests(&self) -> &restore_pool::QueuePins {
        &self.queue_pins
    }

    pub(crate) fn in_ram_for_tests(&self, tokens: &[u32], pos: usize) -> Result<bool> {
        let key = self.keys_at(tokens, &[pos], tokens.len().min(128))?[0].1;
        Ok(self.ram.iter().any(|(k, _)| k == &key))
    }

    fn check_invariants(&self) {
        assert_eq!(self.ram_bytes, self.ram.iter().map(|(_, d)| d.len()).sum::<usize>());
        assert!(self.ram_bytes <= self.ram_limit);
        assert_eq!(self.pinned_bytes, self.pins.iter().map(|(_, n, _)| n).sum::<usize>());
        assert!(self.pinned_bytes <= self.pin_cap());
        for (key, size, _) in &self.pins {
            assert_eq!(self.ram.iter().find(|(k, _)| k == key).map(|(_, d)| d.len()), Some(*size), "pinned key left RAM");
        }
        // Review N3: every pin kind together.
        assert!(self.pinned_total_bytes(true, &[]) <= self.pin_cap(), "the pins together pass 3/4 of the tier");
        assert_eq!(self.share_pinned_bytes, self.share_pins.iter().map(|(_, n)| n).sum::<usize>());
        assert!(self.share_pinned_bytes <= self.ram_limit / 2);
        for (key, size) in &self.share_pins {
            assert_eq!(self.ram.iter().find(|(k, _)| k == key).map(|(_, d)| d.len()), Some(*size), "share-pinned key left RAM");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Ops review M9: a configured disk tier the engine cannot create or write fails the boot, with the fix in the
    /// message, unless `WW_PREFIX_DISK_OPTIONAL=1` (then the tier is off); a missing directory is created.
    #[test]
    fn unusable_disk_tier_fails_the_boot_unless_optional() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        let d = tempfile::tempdir()?;
        let fresh = d.path().join("a/b");
        assert!(PrefixCache::check_disk_dir(&fresh, false)?);
        assert!(fresh.join(".cache.lock").is_file());
        let ro = d.path().join("ro");
        fs::create_dir(&ro)?;
        fs::set_permissions(&ro, fs::Permissions::from_mode(0o500))?;
        if File::create(ro.join("probe")).is_ok() {
            eprintln!("SKIPPED unusable_disk_tier_fails_the_boot_unless_optional: root writes a mode-0500 directory");
            return Ok(());
        }
        for dir in [ro.clone(), ro.join("missing")] {
            let err = PrefixCache::check_disk_dir(&dir, false).expect_err("an unwritable tier must fail the boot");
            let text = format!("{err:#}");
            // `RUN_UID` is a setup variable, not an engine flag: the registry test must not see it as a quoted `WW_` literal.
            assert!(text.contains("WW_PREFIX_DISK_OPTIONAL=1") && text.contains(&format!("{}RUN_UID", "WW_")), "{text}");
            assert!(!PrefixCache::check_disk_dir(&dir, true)?, "optional: the tier is off, the boot goes on");
        }
        fs::set_permissions(&ro, fs::Permissions::from_mode(0o700))?;
        Ok(())
    }
    #[test]
    fn checkpoint_and_tokenizer_bind_prefixes_to_their_target() -> Result<()> {
        let d = tempfile::tempdir()?;
        for (name, data) in [
            ("tokenizer.json", "{}"),
            ("config.json", "{}"),
            (
                "model.safetensors.index.json",
                r#"{"weight_map":{"x":"shard"}}"#,
            ),
            ("shard", "1"),
        ] {
            fs::write(d.path().join(name), data)?;
        }
        let original = namespace_with(d.path(), 64, false)?.finalize();
        fs::write(d.path().join("tokenizer.json"), "{ }")?;
        assert_ne!(original, namespace_with(d.path(), 64, false)?.finalize());
        fs::write(d.path().join("tokenizer.json"), "{}")?;
        assert_ne!(original, namespace_with(d.path(), 32, false)?.finalize());
        fs::write(d.path().join("shard"), "changed")?;
        assert_ne!(original, namespace_with(d.path(), 64, false)?.finalize());
        Ok(())
    }

    /// The 1214 pack (docs/notes/pack-1214-2026-12-14.md): the namespace holds the pack
    /// fingerprint, so a tier written with one checkpoint misses on another even when the shard
    /// files keep their size, inode and times; the epoch is 2 since the pack change.
    #[test]
    fn the_pack_fingerprint_partitions_the_tier() -> Result<()> {
        assert_eq!(PROMPT_PATH_EPOCH, 2);
        let d = tempfile::tempdir()?;
        let files = |config: &str, index: &str| -> Result<()> {
            fs::write(d.path().join("tokenizer.json"), "{}")?;
            fs::write(d.path().join("config.json"), config)?;
            fs::write(d.path().join("model.safetensors.index.json"), index)?;
            Ok(())
        };
        fs::write(d.path().join("shard"), "1")?;
        let pack = |v: &str| format!(r#"{{"weight_map":{{"x":"shard"}},"pack":"{v}"}}"#);
        files(r#"{"v":1214}"#, &pack("1214"))?;
        let a = namespace_with(d.path(), 64, false)?.finalize();
        assert_eq!(a, namespace_with(d.path(), 64, false)?.finalize(), "stable for one pack");
        files(r#"{"v":1017}"#, &pack("1214"))?;
        assert_ne!(a, namespace_with(d.path(), 64, false)?.finalize(), "config");
        files(r#"{"v":1214}"#, &pack("1017"))?;
        assert_ne!(a, namespace_with(d.path(), 64, false)?.finalize(), "index");
        files(r#"{"v":1214}"#, &pack("1214"))?;
        assert_eq!(a, namespace_with(d.path(), 64, false)?.finalize(), "back to the first pack");
        Ok(())
    }

    /// The namespace part of review P1: the prompt-path epoch and the raw
    /// boot values of `PROMPT_NUMERICS_FLAGS` (`value` answers for `flag`
    /// only; every other flag is unset).
    fn prompt_path_identity(epoch: u32, flag: &str, value: Option<&str>) -> Sha256 {
        let mut h = Sha256::new();
        hash_prompt_path(&mut h, epoch, |name| if name == flag { value.map(Into::into) } else { None });
        h
    }

    /// Review P1: two tiers on one directory whose prompt-path epochs or
    /// prompt-numerics flag values differ never see each other's snapshots
    /// (a miss, and the file stays); the same values do. Every listed flag
    /// moves the namespace; unset and empty hash alike.
    #[test]
    fn prompt_path_epoch_and_flags_partition_the_tier() -> Result<()> {
        let d = tempfile::tempdir()?;
        let tier = |identity: Sha256| {
            let mut c = PrefixCache::disk_for_tests(d.path(), 0);
            c.identity = identity;
            c
        };
        let tokens = [3u32, 4, 5];
        tier(prompt_path_identity(1, "WW_Q_BF16", None)).store_for_tests(&tokens, 2, 64, false)?;
        assert_eq!(tier(prompt_path_identity(1, "WW_Q_BF16", None)).admit_for_tests(&tokens, 2)?, "sync");
        assert_eq!(tier(prompt_path_identity(1, "WW_Q_BF16", Some(""))).admit_for_tests(&tokens, 2)?, "sync");
        assert_eq!(tier(prompt_path_identity(2, "WW_Q_BF16", None)).admit_for_tests(&tokens, 2)?, "miss");
        assert_eq!(tier(prompt_path_identity(1, "WW_Q_BF16", Some("1"))).admit_for_tests(&tokens, 2)?, "miss");
        assert_eq!(tier(prompt_path_identity(1, "WW_GPU_ROUTER", Some("1"))).admit_for_tests(&tokens, 2)?, "miss");
        // The other epoch's store lives beside the first; neither deleted the other.
        tier(prompt_path_identity(2, "WW_Q_BF16", None)).store_for_tests(&tokens, 2, 64, false)?;
        assert_eq!(tier(prompt_path_identity(2, "WW_Q_BF16", None)).admit_for_tests(&tokens, 2)?, "sync");
        assert_eq!(tier(prompt_path_identity(1, "WW_Q_BF16", None)).admit_for_tests(&tokens, 2)?, "sync");
        let kv = fs::read_dir(d.path())?.flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".kv")).count();
        assert_eq!(kv, 2);
        // Each flag, set to "1" or to "0", gives its own namespace.
        let base = prompt_path_identity(PROMPT_PATH_EPOCH, "", None).finalize();
        let mut seen = HashSet::from([base]);
        for name in PROMPT_NUMERICS_FLAGS {
            for v in ["1", "0"] {
                assert!(seen.insert(prompt_path_identity(PROMPT_PATH_EPOCH, name, Some(v)).finalize()), "{name}={v}");
            }
        }
        Ok(())
    }

    /// Review P1: the flag list is sorted, every name is a registered engine
    /// flag, and `RUNTIME_PROMPT_NUMERICS` is exactly its runtime-switchable
    /// part (a new runtime prompt-numerics flag must be listed there).
    #[test]
    fn prompt_numerics_flags_are_registered_and_the_runtime_ones_listed() {
        assert!(PROMPT_NUMERICS_FLAGS.windows(2).all(|w| w[0] < w[1]), "sorted, no duplicates");
        for name in PROMPT_NUMERICS_FLAGS {
            assert!(crate::env_registry::FLAGS.binary_search(name).is_ok(), "{name} is not a registered flag");
        }
        let runtime: Vec<&str> = PROMPT_NUMERICS_FLAGS
            .iter()
            .copied()
            .filter(|name| crate::runtime_flags::FLAGS.iter().any(|f| f.name == *name))
            .collect();
        assert_eq!(runtime, RUNTIME_PROMPT_NUMERICS);
    }

    /// Review P4: temp files a killed persist left are removed when the tier
    /// opens (under the directory lock) and counted; snapshots stay, and a
    /// `.tmp` directory or a non-temp file is left alone.
    #[test]
    fn opening_the_tier_removes_temp_files_of_interrupted_stores() -> Result<()> {
        let d = tempfile::tempdir()?;
        let tokens = [7u32, 8];
        PrefixCache::disk_for_tests(d.path(), 0).store_for_tests(&tokens, 2, 64, false)?;
        fs::write(d.path().join(".tmpAbC123"), vec![1u8; 4096])?;
        fs::write(d.path().join(".tmpXyZ789"), b"partial")?;
        fs::create_dir(d.path().join(".tmpdir"))?;
        fs::write(d.path().join("notes.txt"), b"keep")?;
        let before = tier_stats::TMP_REMOVED.load(std::sync::atomic::Ordering::Relaxed);
        let mut cache = PrefixCache::disk_for_tests(d.path(), 0);
        assert_eq!(cache.open_disk(false).unwrap(), 2);
        assert!(tier_stats::TMP_REMOVED.load(std::sync::atomic::Ordering::Relaxed) >= before + 2);
        let (kv, mut rest): (Vec<String>, Vec<String>) = fs::read_dir(d.path())?
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .partition(|n| n.ends_with(".kv"));
        rest.sort();
        assert_eq!(kv.len(), 1, "{kv:?}");
        assert_eq!(rest, [".cache.lock", ".tmpdir", "notes.txt"]);
        assert!(cache.boot_line().contains("(1 snapshots,"), "{}", cache.boot_line());
        assert_eq!(cache.admit_for_tests(&tokens, 2)?, "sync");
        // A temp file that appears later (another process killed mid-write) goes at the next trim,
        // and does not count against the budget once gone.
        fs::write(d.path().join(".tmpLate00"), vec![2u8; 4096])?;
        assert_eq!(PrefixCache::trim_disk_in(d.path(), MIB, 0)?, 1);
        assert!(!d.path().join(".tmpLate00").exists());
        assert_eq!(cache.open_disk(false).unwrap(), 0);
        Ok(())
    }

    /// `WW_PREFIX_TURN_STEPS`: turn-step snapshots live in their own
    /// namespace (per gap). Flag off keys exactly as before (identity, span,
    /// tokens); a snapshot stored under one value is never found under
    /// another, and is found again once the value returns.
    #[test]
    fn turn_steps_key_snapshots_in_their_own_namespace() -> Result<()> {
        let mut c = PrefixCache::ram_only_for_tests(1 << 20);
        let tokens: Vec<u32> = (0..40).collect();
        let key = |c: &PrefixCache| c.keys_at(&tokens, &[16], 40).unwrap()[0].1;
        let off = key(&c);
        let mut manual = Sha256::new();
        manual.update(40u32.to_le_bytes());
        for t in &tokens[..16] {
            manual.update(t.to_le_bytes());
        }
        let manual: Key = manual.finalize().into();
        assert_eq!(off, manual, "flag off: the pre-flag key");
        c.set_turn(Some(1024));
        let on = key(&c);
        c.set_turn(Some(512));
        let other_gap = key(&c);
        assert!(off != on && on != other_gap && off != other_gap);
        // Stored with the flag on: invisible off, visible again on.
        c.set_turn(Some(1024));
        c.insert_for_tests(&tokens, 16, 100, 10)?;
        assert_eq!(c.best_present(&tokens, &[16], 40)?, 16);
        c.set_turn(None);
        assert_eq!(c.best_present(&tokens, &[16], 40)?, 0);
        c.set_turn(Some(512));
        assert_eq!(c.best_present(&tokens, &[16], 40)?, 0);
        c.set_turn(Some(1024));
        assert_eq!(c.best_present(&tokens, &[16], 40)?, 16);
        // The DSpark sidecar key follows its target's namespace.
        let draft_on = c.draft_key(&tokens, 16, 40)?;
        c.set_turn(None);
        assert_ne!(c.draft_key(&tokens, 16, 40)?, draft_on);
        Ok(())
    }

    /// `WW_IDLE_OWN_OUTPUT` / `WW_PREFIX_OWN_OUTPUT_KV`: end clips add a key
    /// component only on top of turn steps; the derived domain keys apart
    /// from the exact one (and back); own-output keys are disjoint from every
    /// prefill key, depend on `n` and the tokens, and not on the derived
    /// domain (the next prompt's admission is exact).
    #[test]
    fn own_output_keys_live_in_their_own_namespaces() -> Result<()> {
        let mut c = PrefixCache::ram_only_for_tests(1 << 20);
        let tokens: Vec<u32> = (0..200).collect();
        let key = |c: &PrefixCache| c.keys_at(&tokens, &[128], 128).unwrap()[0].1;
        let off = key(&c);
        c.set_turn_ends(true);
        assert_eq!(key(&c), off, "end clips need turn steps");
        c.set_turn_ends(false);
        c.set_turn(Some(1024));
        let turn = key(&c);
        c.set_turn_ends(true);
        let ends = key(&c);
        assert!(turn != off && ends != turn && ends != off);
        c.set_derived(true);
        let derived = key(&c);
        assert!(derived != ends && derived != turn);
        assert_ne!(c.draft_key(&tokens, 128, 128)?, {
            c.set_derived(false);
            c.draft_key(&tokens, 128, 128)?
        });
        assert_eq!(key(&c), ends, "back in the exact domain");
        let own = c.own_key(&tokens, 128, 128)?;
        assert!(own != ends && own != derived);
        c.set_derived(true);
        assert_eq!(c.own_key(&tokens, 128, 128)?, own, "own keys ignore the derived domain");
        c.set_derived(false);
        assert_ne!(c.own_key(&tokens, 129, 128)?, own);
        let mut other = tokens.clone();
        other[5] = 999;
        assert_ne!(c.own_key(&other, 128, 128)?, own);
        assert_eq!(c.own_key(&[&tokens[..128], &[7u32; 50][..]].concat(), 128, 128)?, own, "tokens after n do not count");
        c.set_turn_ends(false);
        assert_ne!(c.own_key(&tokens, 128, 128)?, own, "own keys follow the schedule");
        assert!(c.own_key(&tokens, 0, 128).is_err() && c.own_key(&tokens, 201, 128).is_err());
        Ok(())
    }

    /// `WW_PREFIX_OWN_OUTPUT_KV`: an own-output snapshot (a delta over a
    /// parent prefill snapshot) restores to the full state at `n` for a
    /// longer prompt with the same first `n` tokens; an exact restore that
    /// reaches `n`'s 64-token block wins; other tokens, the same length, a
    /// missing parent or another span miss.
    #[test]
    fn own_output_snapshots_restore_over_their_parent() -> Result<()> {
        use crate::attention::{snapshot_parent_image, snapshot_synthetic_image};
        let (n, parent_at) = (200, 128);
        let mut c = PrefixCache::ram_only_for_tests(1 << 30);
        let tokens: Vec<u32> = (0..n as u32).map(|i| 1000 + i).collect();
        let full = snapshot_synthetic_image(n, 0x11)?;
        let parent = snapshot_parent_image(&full, n, parent_at)?;
        let parent_key = c.key_at(&tokens, parent_at, 128)?;
        c.save(parent_key, parent, true);
        let state = AttentionState::decode_snapshot(&full, n)?;
        let delta = state.encode_snapshot_from(n, parent_at)?;
        let image = crate::model::own_output::encode_image(n, parent_at, &delta, &[3; 16]);
        assert!(c.store_own(&tokens, n, 128, Some((parent_at, parent_key)), image)?);
        assert_eq!(c.own_entries().len(), 1);
        let next: Vec<u32> = tokens.iter().copied().chain([5, 6, 7]).collect();
        let (at, restored, window, from) = c.restore_own(&next, 0, 128)?.expect("own-output hit");
        assert_eq!((at, window, from), (n, vec![3; 16], Some((parent_at, parent_key))));
        assert_eq!(restored.encode_snapshot(n)?, full);
        // The exact restore reaches n's block (192): it wins.
        assert!(c.restore_own(&next, 192, 128)?.is_none());
        assert!(c.restore_own(&next, 191, 128)?.is_some());
        // The same tokens only (a re-send restores below n), other tokens, another span.
        assert!(c.restore_own(&tokens, 0, 128)?.is_none());
        let mut other = next.clone();
        other[70] = 1;
        assert!(c.restore_own(&other, 0, 128)?.is_none());
        assert!(c.restore_own(&next, 0, 64)?.is_none());
        // Without its parent the entry cannot be rebuilt.
        let i = c.ram.iter().position(|(k, _)| k == &parent_key).unwrap();
        let (_, data) = c.ram.remove(i).unwrap();
        c.ram_bytes -= data.len();
        assert!(c.restore_own(&next, 0, 128)?.is_none());
        // A delta from 0 needs no parent.
        let image = crate::model::own_output::encode_image(n, 0, &state.encode_snapshot_from(n, 0)?, &[]);
        assert!(c.store_own(&tokens, n, 128, None, image)?);
        let (_, restored, window, from) = c.restore_own(&next, 0, 128)?.expect("hit");
        assert_eq!((window.len(), from), (0, None));
        assert_eq!(restored.encode_snapshot(n)?, full);
        c.check_invariants();
        Ok(())
    }

    /// `WW_PREFIX_GRID`: a grid boot keys snapshots apart from a legacy boot
    /// (same pack, same chunk), and the key stays a pure function of both.
    #[test]
    fn prefix_grid_has_its_own_namespace() -> Result<()> {
        let d = tempfile::tempdir()?;
        for (name, data) in [
            ("tokenizer.json", "{}"),
            ("config.json", "{}"),
            ("model.safetensors.index.json", r#"{"weight_map":{"x":"shard"}}"#),
            ("shard", "1"),
        ] {
            fs::write(d.path().join(name), data)?;
        }
        let legacy = namespace_with(d.path(), 12288, false)?.finalize();
        let grid = namespace_with(d.path(), 12288, true)?.finalize();
        assert_ne!(legacy, grid);
        assert_eq!(legacy, namespace_with(d.path(), 12288, false)?.finalize());
        assert_eq!(grid, namespace_with(d.path(), 12288, true)?.finalize());
        assert_ne!(grid, namespace_with(d.path(), 8192, true)?.finalize());
        Ok(())
    }

    /// `WW_PREFIX_GRID` is inert wherever the identity argument does not
    /// hold, judged on the effective settings.
    #[test]
    fn prefix_grid_inert_on_the_effective_settings() {
        let production = grid::Settings {
            chunk: 12288,
            max_ctx: 524_288,
            pipeline: false,
            bounded_replay: true,
            decoder_prune: true,
            lanes: 1,
            tp2_prefill: true,
            full_tail_rows: 524_288,
        };
        assert_eq!(grid::inert_reason(&production), None);
        let inert = |s: grid::Settings| grid::inert_reason(&s).is_some();
        assert!(inert(grid::Settings { pipeline: true, ..production }));
        // recipe-prefill.yml: --chunk-size 128, decoder prune on by default.
        assert!(inert(grid::Settings { chunk: 128, ..production }));
        assert!(inert(grid::Settings { bounded_replay: false, ..production }));
        assert!(!inert(grid::Settings { bounded_replay: false, decoder_prune: false, ..production }));
        assert!(inert(grid::Settings { lanes: 2, ..production }));
        // Base compose: WW_FULL_TAIL_ROWS=24576 (chunk 8192).
        assert!(inert(grid::Settings { chunk: 8192, full_tail_rows: 24_576, ..production }));
        assert!(!inert(grid::Settings { full_tail_rows: 24_576, tp2_prefill: false, ..production }));
        assert!(!inert(grid::Settings { full_tail_rows: 1 << 20, ..production }));
    }

    /// Grid snapshots are `g1-<hex>.kv` beside legacy `<hex>.kv`: the boot
    /// line counts each class apart, and the disk LRU trims both.
    #[test]
    fn prefix_grid_files_share_the_disk_tier_and_count_apart() -> Result<()> {
        let d = tempfile::tempdir()?;
        let hexname = "ab".repeat(32);
        fs::write(d.path().join(format!("{hexname}.kv")), vec![0u8; 3 * MIB])?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(d.path().join(format!("{}{hexname}.kv", grid::FILE_PREFIX)), vec![0u8; 2 * MIB])?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(d.path().join(format!("{}{}.kv", grid::FILE_PREFIX, "cd".repeat(32))), vec![0u8; MIB])?;
        let make = |prefix: &'static str| PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: 64,
            capacity: 1 << 20,
            ram_limit: MIB,
            disk_limit: 16 * MIB,
            dir: Some(d.path().to_path_buf()),
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: prefix,
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        };
        let line = make(grid::FILE_PREFIX).boot_line();
        assert!(line.contains("(2 snapshots, 3 MiB of 16 MiB disk; 1 legacy snapshots, 3 MiB, share the LRU)"), "{line}");
        let line = make("").boot_line();
        assert!(line.contains("(1 snapshots, 3 MiB of 16 MiB disk; 2 grid snapshots, 3 MiB, share the LRU)"), "{line}");
        assert!(make(grid::FILE_PREFIX).file(&[0xab; 32]).unwrap().ends_with(format!("g1-{hexname}.kv")));
        assert!(make("").file(&[0xab; 32]).unwrap().ends_with(format!("{hexname}.kv")));
        // A 1 MiB limit evicts oldest first across both classes.
        PrefixCache::trim_disk_in(d.path(), MIB, 0)?;
        let left: Vec<String> = fs::read_dir(d.path())?
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(left.len(), 1, "{left:?}");
        assert!(left[0].starts_with("g1-cd"));
        Ok(())
    }

    #[test]
    fn prefix_grid_parses_zero_one_only() {
        assert!(!grid::parse(None).unwrap());
        assert!(!grid::parse(Some("0")).unwrap());
        assert!(grid::parse(Some("1")).unwrap());
        for bad in ["", "true", "2", " 1"] {
            assert!(grid::parse(Some(bad)).is_err(), "{bad:?}");
        }
    }

    /// `WW_PREFIX_STORE_ASYNC=1` state machine: an in-flight store counts as
    /// present for the prefix-wait probe, is published only when its image
    /// arrived (non-blocking `land` leaves it, a lookup waits for it), in
    /// store order (a ready store behind an unready one waits), target before
    /// its DSpark sidecar; a failed store publishes neither. The published
    /// tier equals the synchronous one entry for entry and byte for byte.
    #[test]
    fn async_store_lands_in_order_when_its_bytes_arrive() -> Result<()> {
        let make = || PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: 1,
            capacity: 20,
            ram_limit: 64 * MIB,
            disk_limit: 0,
            dir: None,
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: "",
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        };
        let mut data = vec![0u8; 16 + 40 * 512 * 2 + 3 * (2 * 512 * 4) + 584 + 132];
        data[..8].copy_from_slice(b"DS4ATT01");
        data[8] = 1;
        let state = AttentionState::decode_snapshot(&data, 1)?;
        let mut sidecar = vec![0; 16 + 3 * 512 * 2];
        sidecar[..8].copy_from_slice(b"DS4DRF01");
        sidecar[8..16].copy_from_slice(&1u64.to_le_bytes());
        let (a, b, c) = ([77u32], [78u32], [79u32]);
        // Reference: synchronous stores of a (+ sidecar) and b, a lookup of
        // a, then a store of c (the same operations in the same order).
        let mut sync = make();
        sync.store(&a, 1, 128, &state, true)?;
        sync.write_draft(&a, 1, 128, &sidecar, true)?;
        sync.store(&b, 1, 128, &state, true)?;
        sync.restore_at(&a, &[1], 128)?.unwrap();
        sync.store(&c, 1, 128, &state, true)?;
        // Asynchronous: a and b in flight (b's image ready first), c sync.
        let mut cache = make();
        let image = state.encode_snapshot(1)?;
        let ka = cache.needs_encode(&a, 1, 128, true, false)?.unwrap();
        let da = cache.draft_key_at(&a, 1, 128)?;
        let (ta, ra) = std::sync::mpsc::sync_channel(1);
        cache.push_inflight(Inflight { key: ka, ram_only: true, image: ra, draft: Some((da, 1, sidecar.clone())) });
        let kb = cache.needs_encode(&b, 1, 128, true, false)?.unwrap();
        assert!(cache.needs_encode(&a, 1, 128, true, false)?.is_none(), "a is in flight");
        let (tb, rb) = std::sync::mpsc::sync_channel(1);
        cache.push_inflight(Inflight { key: kb, ram_only: true, image: rb, draft: None });
        tb.send(Ok(image.clone())).unwrap();
        // The probe sees both as present; nothing is published yet, and a
        // non-blocking land keeps b behind the unready a.
        assert_eq!(cache.best_present(&a, &[1], 128)?, 1);
        assert_eq!(cache.best_present(&b, &[1], 128)?, 1);
        assert_eq!(cache.land(false), 0);
        assert!(cache.ram.is_empty() && cache.inflight_len() == 2);
        // A lookup waits for a's bytes (sent 30 ms later) and finds it.
        let sender = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            ta.send(Ok(image)).unwrap();
        });
        let started = std::time::Instant::now();
        let (pos, restored, _) = cache.restore_at(&a, &[1], 128)?.expect("landed before the lookup");
        assert!(started.elapsed() >= std::time::Duration::from_millis(20), "the lookup waited for the copy");
        sender.join().unwrap();
        assert_eq!(pos, 1);
        assert_eq!(restored.encode_snapshot(1)?, state.encode_snapshot(1)?);
        assert_eq!(cache.inflight_len(), 0);
        cache.store(&c, 1, 128, &state, true)?;
        let entries = |p: &PrefixCache| p.ram.iter().map(|(k, v)| (*k, v.to_vec())).collect::<Vec<_>>();
        assert_eq!(entries(&cache), entries(&sync), "same entries, order and bytes as the synchronous store");
        assert_eq!(cache.read_draft(&a, 1, 128)?.map(|d| d.1), Some(sidecar.clone()));
        // A failed store publishes neither the target nor its sidecar.
        let d = [80u32];
        let kd = cache.needs_encode(&d, 1, 128, true, false)?.unwrap();
        let dd = cache.draft_key_at(&d, 1, 128)?;
        let (td, rd) = std::sync::mpsc::sync_channel(1);
        cache.push_inflight(Inflight { key: kd, ram_only: true, image: rd, draft: Some((dd, 1, sidecar.clone())) });
        td.send(Err(anyhow::anyhow!("copy failed"))).unwrap();
        let before = entries(&cache);
        assert_eq!(cache.land(true), 0);
        assert_eq!(entries(&cache), before);
        assert_eq!(cache.best_present(&d, &[1], 128)?, 0);
        // A worker that vanished counts as failed (never blocks forever).
        let (te, re) = std::sync::mpsc::sync_channel::<Result<Vec<u8>>>(1);
        cache.push_inflight(Inflight { key: kd, ram_only: true, image: re, draft: None });
        drop(te);
        assert_eq!(cache.land(true), 0);
        assert_eq!(cache.inflight_len(), 0);
        Ok(())
    }

    #[test]
    fn disk_lru_corruption_and_cross_branch_restore() -> Result<()> {
        let d = tempfile::tempdir()?;
        let make = || PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: 1,
            capacity: 20,
            ram_limit: 0,
            disk_limit: 10 * MIB,
            dir: Some(d.path().into()),
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: "",
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        };
        let mut cache = make();
        let mut capacity = make();
        let target = AttentionState::snapshot_bytes(8192)?;
        let draft = crate::draft_attention::snapshot_bytes(8192);
        capacity.ram_limit = target;
        capacity.disk_limit = target;
        assert!(capacity.can_publish(8192, false));
        assert!(!capacity.can_publish(8192, true));
        capacity.disk_limit = target + draft + 2 * HEADER;
        assert!(capacity.can_publish(8192, true));
        capacity.dir = None;
        assert!(!capacity.can_publish(8192, true));
        capacity.ram_limit = target + draft;
        assert!(capacity.can_publish(8192, true));
        // Position 1 contains one row in every window and pending pairs for
        // the three ratio-two sources. The remaining source has one full row.
        let mut data = vec![0u8; 16 + 40 * 512 * 2 + 3 * (2 * 512 * 4) + 584 + 132];
        data[..8].copy_from_slice(b"DS4ATT01");
        data[8] = 1;
        let state = AttentionState::decode_snapshot(&data, 1)?;
        let mut warm = make();
        warm.ram_limit = 2 * data.len();
        warm.store(&[77], 1, 128, &state, true)?;
        warm.ram_limit = data.len();
        let mut sidecar = vec![0; 16 + 3 * 512 * 2];
        sidecar[..8].copy_from_slice(b"DS4DRF01");
        sidecar[8..16].copy_from_slice(&1u64.to_le_bytes());
        warm.write_draft(&[77], 1, 128, &sidecar, true)?;
        assert!(warm.read_draft(&[77], 1, 128)?.is_none());
        assert!(warm.restore(&[77], 1, 128)?.is_some());
        assert!(cache.restore(&[77], 1, 128)?.is_none());
        assert!(!warm.file(&warm.keys(&[77], 1, 128)?[0].1).unwrap().exists());
        cache.store(&[22, 33], 1, 128, &state, false)?;
        cache.store(&[23, 88], 1, 128, &state, false)?;
        let mut restarted = make();
        restarted.ram_limit = 2 * data.len();
        assert_eq!(restarted.best_present(&[22, 99], &[1, 2], 128)?, 1);
        assert_eq!(restarted.best_present(&[22, 99], &[2], 128)?, 0);
        assert_eq!(restarted.best_present(&[22, 99], &[1, 2], 64)?, 0);
        let (pos, held, _) = restarted.restore(&[22, 99], 2, 128)?.unwrap();
        assert_eq!(pos, 1);
        assert_eq!(restarted.restore(&[23, 11], 2, 128)?.unwrap().0, 1);
        assert!(restarted.restore(&[22], 1, 64)?.is_none());
        let key = cache.keys(&[22], 1, 128)?[0].1;
        fs::write(cache.file(&key).unwrap(), b"damaged")?;
        assert!(cache.restore(&[22], 1, 128)?.is_none());
        assert!(restarted.restore(&[22], 1, 128)?.is_some());
        assert_eq!(restarted.best_present(&[22], &[1], 128)?, 1);
        // A partially upgraded writer could produce a checksummed but incompatible snapshot.
        cache.save(key, vec![0; 24], false);
        assert!(cache.restore(&[22], 1, 128)?.is_none());
        assert!(!cache.file(&key).unwrap().exists());
        cache.store(&[22], 1, 128, &state, false)?;
        assert!(cache.restore(&[22], 1, 128)?.is_some());
        restarted.ram_limit = data.len();
        restarted.store(&[24], 1, 128, &state, false)?;
        assert_eq!(restarted.ram_bytes, data.len());
        assert!(restarted.ram.iter().all(|(k, _)| k != &key));
        assert_eq!(held.encode_snapshot(pos)?, data);
        restarted.disk_limit = 0;
        restarted.trim_disk(0)?;
        assert!(fs::read_dir(d.path())?.all(|entry| entry.unwrap().file_name() == ".cache.lock"));
        Ok(())
    }

    #[test]
    fn sparse_prefix_lookup_keys_match_the_full_block_key_stream() -> Result<()> {
        let cache = PrefixCache {
            identity: Sha256::new(),
            draft_identity: [0; 32],
            chunk: PREFIX_BLOCK_TOKENS,
            capacity: 1024,
            ram_limit: 0,
            disk_limit: 0,
            dir: None,
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: "",
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        };
        let tokens: Vec<_> = (0..1024).map(|n| n as u32).collect();
        let all = cache.keys(&tokens, 768, 128)?;
        let sparse = cache.keys_at(&tokens, &[64, 256, 768], 128)?;
        assert_eq!(sparse, [all[0].clone(), all[3].clone(), all[11].clone()]);
        Ok(())
    }
    #[test]
    fn concurrent_writers_and_lru_keep_the_disk_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let payload = |v: u8| {
            let mut b = vec![v; 16 + 3 * 512 * 2];
            b[..8].copy_from_slice(b"DS4DRF01");
            b[8..16].copy_from_slice(&1u64.to_le_bytes());
            b
        };
        let budget = 2 * (HEADER + payload(0).len());
        let make = || PrefixCache {
            identity: Sha256::new(),
            draft_identity: [1; 32],
            chunk: 1,
            capacity: 10,
            ram_limit: 0,
            disk_limit: budget,
            dir: Some(dir.path().into()),
            ram: VecDeque::new(),
            ram_bytes: 0,
            pins: Vec::new(),
            pinned_bytes: 0,
            share_pins: Vec::new(),
            share_pinned_bytes: 0,
            disk_io: DiskIo::default(),
            inflight: VecDeque::new(),
            issued: Vec::new(),
            file_prefix: "",
            turn: None,
            turn_ends: false,
            derived: false,
            own: VecDeque::new(),
            tags: HashMap::new(),
            burst: None,
            bursts: 0,
            evict_mode: None,
            superseded: HashSet::new(),
            protected: VecDeque::new(),
            protect_mode: None,
            replay_store: false,
            readers: restore_pool::Pool::default(),
            queue_pins: restore_pool::QueuePins::default(),
            last_disk: None,
        };
        let mut cache = make();
        cache.write_draft(&[1], 1, 128, &payload(1), false)?;
        cache.write_draft(&[2], 1, 128, &payload(2), false)?;
        let old = cache.file(&cache.draft_key(&[1], 1, 128)?).unwrap();
        File::open(&old)?.set_modified(SystemTime::UNIX_EPOCH)?;
        cache.write_draft(&[3], 1, 128, &payload(3), false)?;
        assert!(!old.exists());
        assert!(cache.read_draft(&[2], 1, 128)?.is_some());
        let barrier = std::sync::Barrier::new(5);
        std::thread::scope(|scope| {
            for token in 4..9 {
                let mut c = make();
                let b = &barrier;
                scope.spawn(move || {
                    b.wait();
                    c.write_draft(&[token], 1, 128, &payload(4), false).unwrap();
                });
            }
        });
        let size: u64 = fs::read_dir(dir.path())?
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum();
        assert_eq!(size, budget as u64);
        let mut distinct = make();
        distinct.draft_identity = [2; 32];
        for token in 4..9 {
            assert!(distinct.read_draft(&[token], 1, 128)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn share_pins_hold_the_named_points_until_unnamed_and_stay_within_half_the_tier() -> Result<()> {
        const U: usize = 1000;
        let mut c = PrefixCache::ram_only_for_tests(8 * U);
        let a: Vec<u32> = vec![1, 2, 3];
        let b: Vec<u32> = vec![4, 5, 6];
        let ka = c.chunk_keys(&a, &[3], 3)?[0];
        let kb = c.chunk_keys(&b, &[3], 3)?[0];
        // Not in RAM (or only in flight elsewhere): nothing to pin.
        assert!(!c.published(&ka));
        assert_eq!(c.set_share_pins(&[ka]), 0);
        c.insert_for_tests(&a, 3, 2 * U, 10)?;
        assert!(c.published(&ka));
        assert_eq!(c.set_share_pins(&[ka]), 1);
        assert_eq!(c.share_pinned_bytes, 2 * U + 10, "target and DSpark sidecar");
        assert_eq!(c.set_share_pins(&[ka]), 1, "naming it again keeps one pin");
        // Other prompts' checkpoints stream through: the pinned pair stays.
        for t in 10..30u32 {
            c.insert_for_tests(&[t, t], 2, U, 0)?;
            c.check_invariants();
            assert!(c.in_ram_for_tests(&a, 3)?);
        }
        // A restore does not end a share pin (the other followers restore the
        // same point in the same step); only the next plan does.
        assert!(c.consume_for_tests(&a, 3)?);
        assert_eq!(c.share_pinned_bytes, 2 * U + 10);
        // At most half the tier (4 U): a second 1.5 U pair still fits, a
        // third point does not.
        c.insert_for_tests(&b, 3, U + U / 2, 10)?;
        let d: Vec<u32> = vec![8, 8, 8];
        let kd = c.chunk_keys(&d, &[3], 3)?[0];
        c.insert_for_tests(&d, 3, U, 0)?;
        assert_eq!(c.set_share_pins(&[ka, kb, kd]), 2);
        c.check_invariants();
        assert!(c.share_pinned_bytes <= 4 * U);
        // Unnamed: plain LRU again, the old pair ages out.
        assert_eq!(c.set_share_pins(&[]), 0);
        assert_eq!(c.share_pinned_bytes, 0);
        for t in 30..45u32 {
            c.insert_for_tests(&[t, t], 2, U, 0)?;
            c.check_invariants();
        }
        assert!(!c.in_ram_for_tests(&a, 3)? && !c.in_ram_for_tests(&b, 3)?);
        Ok(())
    }

    #[test]
    fn pending_pins_survive_other_stores_and_end_at_release_or_restore() -> Result<()> {
        const U: usize = 1000;
        let mut c = PrefixCache::ram_only_for_tests(8 * U);
        let a: Vec<u32> = vec![1, 2, 3];
        // Not in RAM: nothing to pin.
        assert_eq!(c.pin_pending(&a, 3, 3, PinKind::Final)?, 0);
        c.insert_for_tests(&a, 3, 2 * U, 10)?;
        assert_eq!(c.pin_pending(&a, 3, 3, PinKind::Final)?, 2, "target and draft sidecar");
        assert_eq!(c.pin_pending(&a, 3, 3, PinKind::Final)?, 0, "pinning twice is a no-op");
        assert_eq!(c.pending_pins(), (2, 2 * U + 10));
        // Other prompts' checkpoints stream through: the pinned pair stays,
        // the oldest unpinned entries go.
        for t in 10..30u32 {
            c.insert_for_tests(&[t, t], 2, U, 0)?;
            c.check_invariants();
            assert!(c.in_ram_for_tests(&a, 3)?);
        }
        assert!(c.in_ram_for_tests(&[29, 29], 2)? && !c.in_ram_for_tests(&[10, 10], 2)?);
        // Release: plain LRU again, the formerly pinned pair newest.
        assert_eq!(c.release_pending(), 2);
        assert_eq!(c.pending_pins(), (0, 0));
        c.check_invariants();
        assert_eq!(c.ram.back().map(|e| e.1.len()), Some(10), "the draft sidecar was pinned last");
        for t in 30..35u32 {
            c.insert_for_tests(&[t, t], 2, U, 0)?;
        }
        assert!(c.in_ram_for_tests(&a, 3)?, "released entries were moved to the newest end");
        for t in 35..45u32 {
            c.insert_for_tests(&[t, t], 2, U, 0)?;
        }
        assert!(!c.in_ram_for_tests(&a, 3)?, "after the release it ages out normally");
        // Consumed: a restore of the pinned entry ends its pin.
        let b: Vec<u32> = vec![7, 7, 7, 7];
        c.insert_for_tests(&b, 4, U, 0)?;
        assert_eq!(c.pin_pending(&b, 4, 4, PinKind::Final)?, 1);
        assert!(c.consume_for_tests(&b, 4)?);
        assert_eq!(c.pending_pins(), (0, 0));
        c.check_invariants();
        Ok(())
    }

    #[test]
    fn an_undecodable_ram_entry_leaves_ram_with_its_bytes_and_its_pin() -> Result<()> {
        let mut c = PrefixCache::ram_only_for_tests(8000);
        let a: Vec<u32> = vec![1, 2, 3];
        // Zero bytes are not a valid snapshot: the RAM restore fails.
        c.insert_for_tests(&a, 3, 2000, 0)?;
        assert_eq!(c.pin_pending(&a, 3, 3, PinKind::Final)?, 1);
        assert!(c.restore_at(&a, &[3], 3).is_err());
        assert_eq!(c.pending_pins(), (0, 0));
        assert!(!c.in_ram_for_tests(&a, 3)?);
        c.check_invariants();
        assert_eq!(c.ram_bytes, 0);
        Ok(())
    }

    #[test]
    fn pins_hold_at_most_three_quarters_and_never_block_forever() -> Result<()> {
        const U: usize = 1000;
        let mut c = PrefixCache::ram_only_for_tests(8 * U);
        // Cap = 6 U. Pin four 2 U entries: the oldest pin is dropped.
        for t in 1..=4u32 {
            c.insert_for_tests(&[t], 1, 2 * U, 0)?;
            assert_eq!(c.pin_pending(&[t], 1, 1, PinKind::Final)?, 1);
            c.check_invariants();
        }
        assert_eq!(c.pending_pins(), (3, 6 * U));
        // An entry larger than the cap is never pinned.
        let mut big = PrefixCache::ram_only_for_tests(8 * U);
        big.insert_for_tests(&[5], 1, 7 * U, 0)?;
        assert_eq!(big.pin_pending(&[5], 1, 1, PinKind::Final)?, 0);
        // A store that only fits by evicting a pinned entry stays out of RAM.
        let mut full = PrefixCache::ram_only_for_tests(4 * U);
        full.insert_for_tests(&[1], 1, 3 * U, 0)?;
        assert_eq!(full.pin_pending(&[1], 1, 1, PinKind::Final)?, 1);
        full.insert_for_tests(&[2], 1, 2 * U, 0)?;
        full.check_invariants();
        assert!(full.in_ram_for_tests(&[1], 1)? && !full.in_ram_for_tests(&[2], 1)?);
        // ... and goes in once the pins are released.
        full.release_pending();
        full.insert_for_tests(&[2], 1, 2 * U, 0)?;
        assert!(full.in_ram_for_tests(&[2], 1)? && !full.in_ram_for_tests(&[1], 1)?);
        full.check_invariants();
        // No RAM tier: nothing to pin.
        let mut none = PrefixCache::ram_only_for_tests(0);
        assert_eq!(none.pin_pending(&[1], 1, 1, PinKind::Final)?, 0);
        Ok(())
    }

    #[test]
    fn at_the_cap_final_pins_go_first_and_compute_pins_stay() -> Result<()> {
        const U: usize = 1000;
        // RAM 8 U, cap 6 U.
        let mut c = PrefixCache::ram_only_for_tests(8 * U);
        c.insert_for_tests(&[1], 1, 2 * U, 0)?;
        c.insert_for_tests(&[2], 1, 2 * U, 0)?;
        c.insert_for_tests(&[3], 1, 2 * U, 0)?;
        c.insert_for_tests(&[4], 1, 2 * U, 0)?;
        assert_eq!(c.pin_pending(&[1], 1, 1, PinKind::Final)?, 1);
        assert_eq!(c.pin_pending(&[2], 1, 1, PinKind::Compute)?, 1);
        assert_eq!(c.pin_pending(&[3], 1, 1, PinKind::Compute)?, 1);
        // A Compute pin over the cap drops the Final pin, not the older Computes.
        assert_eq!(c.pin_pending(&[4], 1, 1, PinKind::Compute)?, 1);
        let kinds: Vec<PinKind> = c.pins.iter().map(|p| p.2).collect();
        assert_eq!(kinds, [PinKind::Compute; 3]);
        c.check_invariants();
        // A Final pin that would need a Compute pin's room is refused.
        let mut d = PrefixCache::ram_only_for_tests(8 * U);
        for t in 1..=4u32 {
            d.insert_for_tests(&[t], 1, 2 * U, 0)?;
        }
        for t in 1..=3u32 {
            assert_eq!(d.pin_pending(&[t], 1, 1, PinKind::Compute)?, 1);
        }
        assert_eq!(d.pin_pending(&[4], 1, 1, PinKind::Final)?, 0);
        assert_eq!(d.pending_pins(), (3, 6 * U));
        // Only Computes left and another Compute: the oldest Compute goes.
        let mut e = PrefixCache::ram_only_for_tests(8 * U);
        for t in 1..=4u32 {
            e.insert_for_tests(&[t], 1, 2 * U, 0)?;
        }
        for t in 1..=4u32 {
            assert_eq!(e.pin_pending(&[t], 1, 1, PinKind::Compute)?, 1);
        }
        assert!(!e.pinned(&e.keys_at(&[1], &[1], 1)?[0].1));
        e.check_invariants();
        Ok(())
    }

    // ---- `WW_PREFIX_EVICT` (src/prefix_evict.rs) ---------------------------

    /// The 404k prime's store points (chunk 12,288) and RAM tier, scaled by
    /// 1/64: one byte per scaled token (1.83 KB per token in the engine), six
    /// prompts store 2 x the 6 GiB tier (12.9 GB) as in r82 §5.3.
    const PRIME_POINTS: [usize; 7] = [192, 384, 768, 1_536, 3_072, 6_144, 6_312];
    const PRIME_RAM: usize = 55_007;

    fn prime_prompt(p: u32) -> Vec<u32> {
        (0..6_400u32).map(|t| p * 1_000_000 + t).collect()
    }

    fn tier(mode: evict::Mode) -> PrefixCache {
        PrefixCache::ram_only_for_tests(PRIME_RAM).with_evict_mode_for_tests(mode)
    }

    fn resident(c: &PrefixCache) -> BTreeSet<Key> {
        c.ram.iter().map(|(k, _)| *k).collect()
    }

    /// Store the six prompts' checkpoints: by position (round robin) or
    /// prompt by prompt (arrival order). Returns the RAM keys after each store.
    fn prime_burst(c: &mut PrefixCache, round_robin: bool) -> Result<Vec<BTreeSet<Key>>> {
        let prompts: Vec<Vec<u32>> = (1..=6).map(prime_prompt).collect();
        let mut order = Vec::new();
        if round_robin {
            for &pos in &PRIME_POINTS {
                order.extend((0..6).map(|p| (p, pos)));
            }
        } else {
            for p in 0..6 {
                order.extend(PRIME_POINTS.iter().map(|&pos| (p, pos)));
            }
        }
        let mut after = Vec::new();
        for (p, pos) in order {
            c.store_for_tests(&prompts[p], pos, pos, false)?;
            c.check_invariants();
            after.push(resident(c));
        }
        Ok(after)
    }

    fn last_prefix_resident(c: &PrefixCache) -> Result<Vec<bool>> {
        (1..=6).map(|p| c.in_ram_for_tests(&prime_prompt(p), 6_312)).collect()
    }

    /// Under round robin the stores of a burst arrive in position order, so
    /// `burst` evicts exactly what `oldest` evicts, store by store.
    #[test]
    fn burst_eviction_keeps_the_round_robin_victims() -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut lru = tier(evict::Mode::Oldest);
        let mut burst = tier(evict::Mode::Burst);
        for c in [&mut lru, &mut burst] {
            c.burst_tick_at(true, t0);
        }
        let a = prime_burst(&mut lru, true)?;
        let b = prime_burst(&mut burst, true)?;
        assert_eq!(a.len(), 42);
        assert_eq!(a, b, "the same RAM set after every store");
        assert_eq!(last_prefix_resident(&burst)?, [true; 6]);
        Ok(())
    }

    /// Under arrival order each prompt stores its whole checkpoint set at
    /// once: `oldest` pushes the first three prompts' `last_prefix` out of
    /// RAM (r81/r82 V3a: 3 disk restores in the first warm wave); `burst`
    /// evicts the shallowest first and keeps all six, as round robin does.
    /// The first warm wave (the next burst, identical re-sends) then restores
    /// all six from RAM.
    #[test]
    fn burst_eviction_keeps_every_last_prefix_of_an_arrival_order_burst() -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut lru = tier(evict::Mode::Oldest);
        let mut burst = tier(evict::Mode::Burst);
        for c in [&mut lru, &mut burst] {
            c.burst_tick_at(true, t0);
            prime_burst(c, false)?;
        }
        assert_eq!(last_prefix_resident(&lru)?, [false, false, false, true, true, true]);
        assert_eq!(last_prefix_resident(&burst)?, [true; 6]);
        // The retained set holds the deepest snapshots: nothing below the
        // shallowest resident position was kept over a deeper one.
        let mut rr = tier(evict::Mode::Oldest);
        rr.burst_tick_at(true, t0);
        prime_burst(&mut rr, true)?;
        let deepest = |c: &PrefixCache| -> Vec<usize> {
            let mut pos: Vec<usize> = c.ram.iter().map(|(k, _)| c.tags[k].pos).collect();
            pos.sort_unstable();
            pos
        };
        assert_eq!(deepest(&burst), deepest(&rr), "the positions round robin keeps");
        // The burst ends (no prompt left prefilling); the warm wave opens
        // the next one and restores every `last_prefix` from RAM.
        for c in [&mut lru, &mut burst] {
            c.burst_tick_at(false, t0 + std::time::Duration::from_secs(200));
            c.burst_tick_at(true, t0 + std::time::Duration::from_secs(201));
            assert_eq!(c.burst_id(), Some(2));
        }
        let hits = |c: &mut PrefixCache| -> Result<Vec<bool>> {
            (1..=6).map(|p| c.consume_for_tests(&prime_prompt(p), 6_312)).collect()
        };
        assert_eq!(hits(&mut lru)?, [false, false, false, true, true, true]);
        assert_eq!(hits(&mut burst)?, [true; 6]);
        Ok(())
    }

    /// Without an open burst every entry is "earlier": `burst` is the LRU.
    #[test]
    fn burst_eviction_without_an_open_burst_is_the_lru() -> Result<()> {
        let mut lru = tier(evict::Mode::Oldest);
        let mut burst = tier(evict::Mode::Burst);
        assert_eq!(prime_burst(&mut lru, false)?, prime_burst(&mut burst, false)?);
        assert_eq!(last_prefix_resident(&burst)?, [false, false, false, true, true, true]);
        Ok(())
    }

    /// Entries of an earlier burst go first, oldest first; a new entry
    /// shallower than every evictable entry of the burst stays out of RAM
    /// when it has a copy elsewhere, and is inserted when it is RAM-only;
    /// pins keep their entries whatever their position.
    #[test]
    fn burst_eviction_orders_earlier_bursts_newcomers_and_pins() -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut c = tier(evict::Mode::Burst);
        c.burst_tick_at(true, t0);
        // Pin prompt 1's shallowest point (a follower waits for it).
        let p1 = prime_prompt(1);
        c.store_for_tests(&p1, 192, 192, false)?;
        let k192 = c.chunk_keys(&p1, &[192], 128)?[0];
        assert_eq!(c.set_share_pins(&[k192]), 1);
        prime_burst(&mut c, false)?;
        assert!(c.in_ram_for_tests(&p1, 192)?, "pinned: never a victim");
        assert_eq!(last_prefix_resident(&c)?, [true; 6]);
        c.set_share_pins(&[]);
        // A shallow durable newcomer of the same burst: kept out.
        let before = resident(&c);
        let p7 = prime_prompt(7);
        c.store_for_tests(&p7, 100, PRIME_RAM / 2, false)?;
        assert!(!c.in_ram_for_tests(&p7, 100)?);
        assert_eq!(resident(&c), before, "nothing evicted for it");
        // The same newcomer RAM-only (a share point): inserted, the shallowest go.
        c.store_for_tests(&p7, 100, PRIME_RAM / 2, true)?;
        assert!(c.in_ram_for_tests(&p7, 100)?);
        c.check_invariants();
        // The next burst: the previous burst's entries are earlier, oldest
        // first, even when deeper than the newcomer.
        c.burst_tick_at(false, t0 + std::time::Duration::from_secs(100));
        c.burst_tick_at(true, t0 + std::time::Duration::from_secs(101));
        let oldest = c.ram.front().map(|(k, _)| *k).unwrap();
        let p8 = prime_prompt(8);
        c.store_for_tests(&p8, 192, PRIME_RAM / 4, false)?;
        assert!(c.in_ram_for_tests(&p8, 192)?, "earlier-burst entries make room");
        assert!(!c.ram.iter().any(|(k, _)| *k == oldest), "the oldest earlier entry went first");
        c.check_invariants();
        Ok(())
    }

    /// Review M1: a durable newcomer a share follower waits for (a leader's
    /// own checkpoint at the extent) is inserted even when it is shallower
    /// than every evictable entry of the burst: followers restore from RAM.
    #[test]
    fn burst_eviction_never_keeps_out_an_awaited_share_extent() -> Result<()> {
        let mut c = tier(evict::Mode::Burst);
        c.burst_tick_at(true, std::time::Instant::now());
        prime_burst(&mut c, false)?;
        let p9 = prime_prompt(9);
        let k = c.chunk_keys(&p9, &[100], 128)?[0];
        evict::set_awaited(vec![k]);
        let stored = c.store_for_tests(&p9, 100, PRIME_RAM / 2, false);
        evict::set_awaited(Vec::new());
        stored?;
        assert!(c.in_ram_for_tests(&p9, 100)?, "the awaited extent is in RAM");
        c.check_invariants();
        Ok(())
    }

    // ---- `WW_PREFIX_EVICT=chain`: the session W replay (note §9) -----------

    /// Session W's C6 prompts, scaled as the prime: `last_prefix` at 404,096
    /// or 404,160 tokens (6,314 / 6,315 scaled), one byte per scaled token.
    const W_LAST: [usize; 6] = [6_314, 6_315, 6_314, 6_315, 6_314, 6_315];
    /// The stores of a wave's last prompt that land after its burst closed
    /// (session W: 84 stores per wave, 80 inside the burst = the last
    /// prompt's `last_compute` and `last_prefix`, target and sidecar).
    const W_LATE: usize = 2;

    fn w_prompt(p: usize) -> Vec<u32> {
        (0..6_400u32).map(|t| (100 + p as u32) * 1_000_000 + t).collect()
    }

    fn w_points(last: usize) -> [usize; 7] {
        let mut points = PRIME_POINTS;
        points[6] = last;
        points
    }

    /// One cold wave as session W's engine stored it. Arrival order: prompt
    /// by prompt. Round robin (`Some(ahead)`): by chunk step (192 scaled),
    /// the prompts in `ahead` one step early (they finished their prefill a
    /// step before the others in C1 / C2). Every store is keyed at its store
    /// point inside the burst; the last `W_LATE` land after it closed, as the
    /// asynchronous images of the final prefill step did.
    fn w_wave(
        c: &mut PrefixCache,
        prompts: &[Vec<u32>],
        lasts: &[usize],
        rr_ahead: Option<&[usize]>,
        t: std::time::Instant,
    ) -> Result<()> {
        let mut events = Vec::new();
        for (p, &last) in lasts.iter().enumerate() {
            for (n, pos) in w_points(last).into_iter().enumerate() {
                let step = match rr_ahead {
                    None => p * 100 + n,
                    Some(ahead) => pos.div_ceil(192) - usize::from(ahead.contains(&p)),
                };
                events.push((step, p, pos));
            }
        }
        events.sort_unstable();
        c.burst_tick_at(true, t);
        let mut late = Vec::new();
        for (i, &(_, p, pos)) in events.iter().enumerate() {
            let Some(key) = c.issue_for_tests(&prompts[p], pos)? else { continue };
            if i + W_LATE >= events.len() {
                late.push((key, pos));
            } else {
                c.land_for_tests(key, pos);
            }
            c.check_invariants();
        }
        c.burst_tick_at(false, t + std::time::Duration::from_secs(190));
        for (key, pos) in late {
            c.land_for_tests(key, pos);
        }
        c.check_invariants();
        Ok(())
    }

    /// The first warm wave: identical re-sends in `order`, the first one
    /// alone (its own burst), then the other five. RAM hits per re-send.
    fn w_warm(c: &mut PrefixCache, prompts: &[Vec<u32>], lasts: &[usize], order: &[usize]) -> Result<Vec<bool>> {
        let t = std::time::Instant::now();
        let mut hits = Vec::new();
        for (j, &p) in order.iter().enumerate() {
            if j < 2 {
                c.burst_tick_at(false, t);
                c.burst_tick_at(true, t);
            }
            hits.push(c.restore_for_tests(&prompts[p], lasts[p], lasts[p])?);
            c.check_invariants();
        }
        Ok(hits)
    }

    /// The prime (six cold 404k, `last_prefix` 403,968) then the C6 wave 0,
    /// both in the same order, as each session W boot ran them. Returns the
    /// C6 prompts' `last_prefix` residency after wave 0.
    fn w_boot(c: &mut PrefixCache, rr_ahead: Option<&[usize]>) -> Result<(Vec<Vec<u32>>, Vec<bool>)> {
        let t = std::time::Instant::now();
        let prime: Vec<Vec<u32>> = (1..=6).map(prime_prompt).collect();
        w_wave(c, &prime, &[6_312; 6], rr_ahead.map(|_| &[0][..]), t)?;
        let c6: Vec<Vec<u32>> = (0..6).map(w_prompt).collect();
        w_wave(c, &c6, &W_LAST, rr_ahead, t + std::time::Duration::from_secs(200))?;
        let resident = (0..6).map(|p| c.in_ram_for_tests(&c6[p], W_LAST[p])).collect::<Result<Vec<_>>>()?;
        Ok((c6, resident))
    }

    /// The replay reproduces session W's wave-1 restores under the measured
    /// rules, and `chain` keeps every `last_prefix` under both orders.
    ///
    /// - `oldest` + arrival order (X1a/X1b): the first three prompts' `last_prefix` are gone, 3 disk restores.
    /// - `burst` + arrival order (X2a/X2b): the late `last_compute` / `last_prefix` of the last prompt land
    ///   without an open burst (LRU) and push out the first two prompts' `last_prefix`: wave 1 in X2a's order
    ///   restores D, E from RAM, B from disk, F, C from RAM, A from disk (measured: the same).
    /// - Round robin with the first prompt a step early (C1): its `last_prefix` is older than the others'
    ///   `last_compute` and goes (measured: 404,155 from disk); two early (C2): both go.
    /// - `chain`, with and without `WW_PREFIX_PROTECT_LAST`: all six resident, every re-send a RAM hit.
    #[test]
    fn chain_eviction_keeps_every_last_prefix_of_the_session_w_replay() -> Result<()> {
        let x2a_order = [3, 4, 1, 5, 2, 0];
        let mut lru = tier(evict::Mode::Oldest);
        assert_eq!(w_boot(&mut lru, None)?.1, [false, false, false, true, true, true]);
        let mut burst = tier(evict::Mode::Burst);
        let (c6, resident) = w_boot(&mut burst, None)?;
        assert_eq!(resident, [false, false, true, true, true, true]);
        assert_eq!(w_warm(&mut burst, &c6, &W_LAST, &x2a_order)?, [true, true, false, true, true, false]);
        for (ahead, lost) in [(&[0][..], [false, true, true, true, true, true]), (&[0, 1][..], [false, false, true, true, true, true])] {
            let mut rr = tier(evict::Mode::Oldest);
            assert_eq!(w_boot(&mut rr, Some(ahead))?.1, lost, "round robin, {ahead:?} early");
        }
        for protect in [false, true] {
            for rr_ahead in [None, Some(&[0][..]), Some(&[0, 1][..])] {
                let mut c = tier(evict::Mode::Chain).with_protect_for_tests(protect);
                let (c6, resident) = w_boot(&mut c, rr_ahead)?;
                assert_eq!(resident, [true; 6], "chain, protect {protect}, rr {rr_ahead:?}");
                assert_eq!(w_warm(&mut c, &c6, &W_LAST, &x2a_order)?, [true; 6]);
            }
        }
        Ok(())
    }

    /// Lockstep round robin (no prompt early): `chain` ends with the RAM set
    /// `oldest` ends with (six `last_prefix` and the two newest
    /// `last_compute`), so the production order loses nothing.
    #[test]
    fn chain_eviction_under_lockstep_round_robin_keeps_the_lru_set() -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut lru = tier(evict::Mode::Oldest);
        let mut chain = tier(evict::Mode::Chain).with_protect_for_tests(true);
        for c in [&mut lru, &mut chain] {
            c.burst_tick_at(true, t0);
            prime_burst(c, true)?;
        }
        assert_eq!(resident(&chain), resident(&lru));
        assert_eq!(last_prefix_resident(&chain)?, [true; 6]);
        Ok(())
    }

    /// More prompts than the tier holds (nine `last_prefix`, room for eight):
    /// one is lost either way, but without protection each disk restore of
    /// the warm wave pushes out the next prompt's snapshot (nine disk
    /// restores in arrival order); with `WW_PREFIX_PROTECT_LAST=1` the
    /// restored bytes stay out of RAM instead, and only the lost one comes
    /// from disk.
    #[test]
    fn protect_last_stops_a_warm_wave_cascade() -> Result<()> {
        let lasts = [6_314usize; 9];
        let prompts: Vec<Vec<u32>> = (0..9).map(w_prompt).collect();
        let order: Vec<usize> = (0..9).collect();
        let mut out = Vec::new();
        for protect in [false, true] {
            let mut c = tier(evict::Mode::Chain).with_protect_for_tests(protect);
            w_wave(&mut c, &prompts, &lasts, None, std::time::Instant::now())?;
            let lost = (0..9).filter(|&p| !c.in_ram_for_tests(&prompts[p], lasts[p]).unwrap()).count();
            assert_eq!(lost, 1, "nine snapshots, room for eight");
            let misses = w_warm(&mut c, &prompts, &lasts, &order)?.iter().filter(|h| !**h).count();
            out.push(misses);
        }
        assert_eq!(out, [9, 1], "misses without / with protection");
        Ok(())
    }

    /// Review fix: without DSpark sidecars (no drafter) each prompt keeps one
    /// protected checkpoint (target + its never-written sidecar key), not one
    /// per store, so `PROTECT_MAX_KEYS` bounds 32 prompts as documented.
    #[test]
    fn protect_last_keeps_one_checkpoint_per_prompt_without_sidecars() -> Result<()> {
        let mut c = PrefixCache::ram_only_for_tests(10_000_000)
            .with_evict_mode_for_tests(evict::Mode::Chain)
            .with_protect_for_tests(true);
        for p in 0..9 {
            let prompt = w_prompt(p);
            for pos in w_points(6_314) {
                if let Some(key) = c.issue_for_tests(&prompt, pos)? {
                    c.land_for_tests(key, pos);
                }
            }
            assert_eq!(c.protected.len(), 2 * (p + 1), "prompt {p}");
            assert!(c.superseded.len() >= 6 * (p + 1));
        }
        Ok(())
    }

    /// Review C1 scenario: conversation A's protected `last_prefix` (durable,
    /// at 4096), two other conversations' protected checkpoints, then A's idle
    /// own-output image at 6336 (RAM-only) and a durable store under memory
    /// pressure. Returns the tier and the keys of A's `last_prefix` and image;
    /// `replay` marks the image as an idle replay store. Every position is a
    /// 64-token block, so it runs at key block 1 and at the engine's 64.
    fn c1_scenario(block: usize, protect: bool, replay: bool) -> Result<(PrefixCache, Key, Key)> {
        const B: usize = 1_000;
        let mut c = PrefixCache::ram_only_for_tests(4 * B)
            .with_key_block_for_tests(block)
            .with_evict_mode_for_tests(evict::Mode::Chain)
            .with_protect_for_tests(protect);
        let a = w_prompt(0);
        c.store_for_tests(&a, 4_096, B, false)?;
        c.store_for_tests(&w_prompt(1), 6_272, B, false)?;
        c.store_for_tests(&w_prompt(2), 6_272, B, false)?;
        let last = c.chunk_keys(&a, &[4_096], 128)?[0];
        let image = c.chunk_keys(&a, &[6_336], 128)?[0];
        let protected_before = c.protected.len();
        c.set_replay_store(replay);
        c.store_for_tests(&a, 6_336, B, true)?;
        c.set_replay_store(false);
        assert_eq!(c.protected.len(), protected_before, "the protection moves, the count stays");
        // Pressure: a fourth conversation's durable checkpoint needs one slot.
        c.store_for_tests(&w_prompt(3), 6_272, B, false)?;
        c.check_invariants();
        Ok((c, last, image))
    }

    /// Review C1: under `chain` + protect an idle own-output image (RAM-only,
    /// the snapshot the next turn restores) supersedes its conversation's
    /// protected `last_prefix` and takes over the protection, so under
    /// pressure the superseded `last_prefix` (on disk) goes first and the
    /// image stays; without the replay marking the image was the first victim.
    #[test]
    fn protect_last_moves_to_the_idle_replay_image() -> Result<()> {
        for block in KEY_BLOCKS {
            let (c, last, image) = c1_scenario(block, true, true)?;
            assert!(c.is_protected(&image) && !c.is_protected(&last), "protection moved to the image");
            assert!(c.ram.iter().any(|(k, _)| *k == image), "the image survives");
            assert!(!c.ram.iter().any(|(k, _)| *k == last), "the superseded last_prefix went first");
            assert_eq!(c.ram.len(), 4, "one victim");
            for p in 1..4 {
                assert!(c.in_ram_for_tests(&w_prompt(p), 6_272)?, "prompt {p} kept");
            }
            // Before the fix (RAM-only stores outside the chain): the image went.
            let (old, last, image) = c1_scenario(block, true, false)?;
            assert!(!old.ram.iter().any(|(k, _)| *k == image) && old.ram.iter().any(|(k, _)| *k == last));
            // A deeper replay image of the same conversation takes it over again.
            let (mut c, _, image) = c1_scenario(block, true, true)?;
            c.set_replay_store(true);
            c.store_for_tests(&w_prompt(0), 6_400, 1_000, true)?;
            c.set_replay_store(false);
            let deeper = c.chunk_keys(&w_prompt(0), &[6_400], 128)?[0];
            assert!(c.is_protected(&deeper) && !c.is_protected(&image));
            assert!(!c.ram.iter().any(|(k, _)| *k == image), "the superseded image is the next victim");
            assert!(c.protected.len() <= evict::PROTECT_MAX_KEYS);
            c.check_invariants();
        }
        Ok(())
    }

    /// Review C1, protection off: the replay marking changes nothing (no
    /// supersession, no protection, the same victims as a share-point store).
    #[test]
    fn replay_store_is_inert_without_protect_last() -> Result<()> {
        for block in KEY_BLOCKS {
            let (marked, _, image) = c1_scenario(block, false, true)?;
            let (plain, _, _) = c1_scenario(block, false, false)?;
            assert_eq!(resident(&marked), resident(&plain));
            assert_eq!(marked.superseded, plain.superseded);
            assert_eq!(marked.protected, plain.protected);
            assert!(marked.protected.is_empty() && !marked.superseded.contains(&image));
        }
        Ok(())
    }

    // ---- Session X (2026-12-13): protection across the replay's restore ---

    /// Session X's own-output sessions at their production positions: the
    /// turn's `last_compute` (a 12,288 multiple) and `last_prefix`, the idle
    /// replay image's end, and the next turn's end clip and `last_prefix`
    /// (none of the last four a 12,288 multiple).
    struct XTurn {
        tokens: Vec<u32>,
        last_compute: usize,
        last_prefix: usize,
        image: usize,
        next_clip: usize,
        next_last: usize,
    }

    fn x_turn(conversation: u32, len: usize) -> XTurn {
        let last_prefix = (len - 1) / PREFIX_BLOCK_TOKENS * PREFIX_BLOCK_TOKENS;
        let image = last_prefix + 832;
        XTurn {
            // Room for three turns.
            tokens: (0..image as u32 + 8_192).map(|t| conversation * 1_000_000 + t).collect(),
            last_compute: (len - 1) / 12_288 * 12_288,
            last_prefix,
            image,
            next_clip: image + 576,
            next_last: image + 1_472,
        }
    }

    /// The key blocks the chain tests run at: the tests' 1 and the engine's
    /// `PREFIX_BLOCK_TOKENS` (64, `PrefixCache::new`).
    const KEY_BLOCKS: [usize; 2] = [1, PREFIX_BLOCK_TOKENS];

    /// Session X: under `chain` + `WW_PREFIX_PROTECT_LAST` the idle replay
    /// first restores its conversation's protected `last_prefix`, then stores
    /// the image (RAM-only) above it. The restore must not release the
    /// protection, or the image inherits nothing, ranks below every other
    /// protected checkpoint and is the first victim (11 of 15 next turns fell
    /// back to disk on P1 / P2). Four RAM slots, production positions, both
    /// key blocks:
    ///
    /// 1. A's `last_compute` 368,640 and `last_prefix` 369,664, then B's and
    ///    C's `last_prefix`: A's `last_compute` is superseded.
    /// 2. A's replay restores its `last_prefix` (still protected), stores the
    ///    image at 370,496: it supersedes the `last_prefix` (a 64-token
    ///    block, not a chunk multiple) and takes the protection.
    /// 3. D's and E's durable checkpoints need two slots: the superseded
    ///    `last_prefix`, then the oldest protected checkpoint (B) go; the
    ///    image stays.
    /// 4. A's next turn restores the image from RAM and stores its end clip
    ///    at 371,072: the protection moves on, the image is superseded.
    #[test]
    fn protect_last_survives_the_replay_restore_and_moves_to_the_image() -> Result<()> {
        const B: usize = 1_000;
        for block in KEY_BLOCKS {
            let mut c = PrefixCache::ram_only_for_tests(4 * B)
                .with_key_block_for_tests(block)
                .with_evict_mode_for_tests(evict::Mode::Chain)
                .with_protect_for_tests(true);
            let x: Vec<XTurn> =
                [369_713, 372_556, 371_697, 370_177, 370_501].iter().zip(0..).map(|(&n, i)| x_turn(i, n)).collect();
            let key = |c: &PrefixCache, t: &XTurn, pos: usize| c.chunk_keys(&t.tokens, &[pos], 128).map(|k| k[0]);
            let a = &x[0];
            assert_eq!((a.last_compute, a.last_prefix, a.image, a.next_clip), (368_640, 369_664, 370_496, 371_072));
            c.store_for_tests(&a.tokens, a.last_compute, B, false)?;
            c.store_for_tests(&a.tokens, a.last_prefix, B, false)?;
            for t in &x[1..3] {
                c.store_for_tests(&t.tokens, t.last_prefix, B, false)?;
            }
            let (a_last, a_image) = (key(&c, a, a.last_prefix)?, key(&c, a, a.image)?);
            assert!(c.superseded.contains(&key(&c, a, a.last_compute)?), "block {block}");
            assert!(c.restore_for_tests(&a.tokens, a.last_prefix, B)?, "block {block}: RAM hit");
            assert!(c.is_protected(&a_last), "block {block}: a restore must not release the protection");
            c.set_replay_store(true);
            c.store_for_tests(&a.tokens, a.image, B, true)?;
            c.set_replay_store(false);
            assert!(c.is_protected(&a_image), "block {block}: the image takes over the protection");
            assert!(!c.is_protected(&a_last) && c.superseded.contains(&a_last), "block {block}");
            for t in &x[3..5] {
                c.store_for_tests(&t.tokens, t.last_prefix, B, false)?;
                c.check_invariants();
            }
            assert!(c.ram.iter().any(|(k, _)| *k == a_image), "block {block}: the image stays");
            assert!(!c.ram.iter().any(|(k, _)| *k == a_last), "block {block}: the superseded last_prefix went first");
            assert!(!c.in_ram_for_tests(&x[1].tokens, x[1].last_prefix)?, "block {block}: then the oldest protected");
            assert!(c.in_ram_for_tests(&x[2].tokens, x[2].last_prefix)?, "block {block}");
            assert!(c.restore_for_tests(&a.tokens, a.image, B)?, "block {block}: the next turn finds its image");
            c.store_for_tests(&a.tokens, a.next_clip, B, false)?;
            let clip = key(&c, a, a.next_clip)?;
            assert!(c.is_protected(&clip) && !c.is_protected(&a_image), "block {block}");
            assert!(!c.ram.iter().any(|(k, _)| *k == a_image), "block {block}: the consumed image went first");
            for t in &x[2..5] {
                assert!(c.in_ram_for_tests(&t.tokens, t.last_prefix)?, "block {block}");
            }
            assert!(c.protected.len() <= evict::PROTECT_MAX_KEYS);
            c.check_invariants();
        }
        Ok(())
    }

    /// Session X's own-output run at its scale: six ~370k conversations in a
    /// 6 GiB tier (one byte per 64 tokens; 1.83 KB per token in the engine),
    /// three turns each. Turn 1 stores the cold checkpoint set (the 12,288
    /// power-of-two points, `last_compute`, `last_prefix`, round robin);
    /// after each turn the idle replay restores the turn's last checkpoint
    /// and stores the image; the next turn restores the image and stores its
    /// end clip and `last_prefix`. With protection every next turn restores
    /// its image from RAM, and never fewer than with protection off.
    #[test]
    fn own_output_images_stay_resident_with_protect_last() -> Result<()> {
        let size = |pos: usize| pos / 64;
        let lens = [369_713, 372_556, 371_697, 370_177, 370_501, 370_737];
        for block in KEY_BLOCKS {
            let mut by_protect = Vec::new();
            for protect in [false, true] {
                let mut c = PrefixCache::ram_only_for_tests(55_800)
                    .with_key_block_for_tests(block)
                    .with_evict_mode_for_tests(evict::Mode::Chain)
                    .with_protect_for_tests(protect);
                let mut turns: Vec<XTurn> = lens.iter().zip(0..).map(|(&n, i)| x_turn(i, n)).collect();
                let grid = [12_288, 24_576, 49_152, 98_304, 196_608];
                for step in 0..grid.len() + 2 {
                    for t in &turns {
                        let pos = grid.get(step).copied().unwrap_or(if step == grid.len() { t.last_compute } else { t.last_prefix });
                        c.store_for_tests(&t.tokens, pos, size(pos), false)?;
                    }
                }
                let mut hits = Vec::new();
                for _ in 0..2 {
                    for t in &turns {
                        // The idle replay: restore the turn's last checkpoint, store the image.
                        c.restore_for_tests(&t.tokens, t.last_prefix, size(t.last_prefix))?;
                        c.set_replay_store(true);
                        c.store_for_tests(&t.tokens, t.image, size(t.image), true)?;
                        c.set_replay_store(false);
                        c.check_invariants();
                    }
                    for t in &mut turns {
                        // The next turn: restore the image, store the end clip and `last_prefix`.
                        hits.push(c.restore_for_tests(&t.tokens, t.image, size(t.image))?);
                        c.store_for_tests(&t.tokens, t.next_clip, size(t.next_clip), false)?;
                        c.store_for_tests(&t.tokens, t.next_last, size(t.next_last), false)?;
                        c.check_invariants();
                        (t.last_prefix, t.image) = (t.next_last, t.next_last + 832);
                        (t.next_clip, t.next_last) = (t.image + 576, t.image + 1_472);
                    }
                }
                by_protect.push(hits.iter().filter(|h| **h).count());
            }
            eprintln!("own-output image hits of 12, block {block}: protect off {}, on {}", by_protect[0], by_protect[1]);
            assert_eq!(by_protect[1], 12, "block {block}: image hits of 12 with protection (off: {})", by_protect[0]);
            assert!(by_protect[1] >= by_protect[0], "block {block}: {by_protect:?}");
        }
        Ok(())
    }

    /// A deeper store supersedes its conversation's entries at every key
    /// block, not only at prefill-chunk multiples: a `last_prefix`, an image
    /// position, a turn or end clip at a 64-token block is superseded by the
    /// next deeper store as a 12,288 grid point is (session X §3 named the
    /// chunk multiples as the only candidates; `PrefixCache::new` keys at 64).
    #[test]
    fn chain_supersedes_at_every_key_block() -> Result<()> {
        for block in KEY_BLOCKS {
            for protect in [false, true] {
                let mut c = PrefixCache::ram_only_for_tests(1 << 20)
                    .with_key_block_for_tests(block)
                    .with_evict_mode_for_tests(evict::Mode::Chain)
                    .with_protect_for_tests(protect);
                let t = x_turn(7, 369_713);
                let points = [t.last_compute, t.last_prefix, t.image, t.next_clip, t.next_last];
                for (i, &pos) in points.iter().enumerate() {
                    c.store_for_tests(&t.tokens, pos, 100, false)?;
                    let keys = c.chunk_keys(&t.tokens, &points[..=i], 128)?;
                    for (j, k) in keys.iter().enumerate() {
                        let last = j == i;
                        assert_eq!(c.superseded.contains(k), !last, "block {block}, store {pos}, entry {}", points[j]);
                        assert_eq!(c.is_protected(k), protect && last, "block {block}, store {pos}");
                    }
                }
            }
        }
        Ok(())
    }

    /// `chain` leaves the other holders alone: pending and share pins keep
    /// superseded entries; RAM-only share points and own-output images are
    /// inserted even when only protected entries are left, and neither
    /// supersedes nor is protected; an awaited share extent is never kept out.
    #[test]
    fn chain_eviction_keeps_pins_share_points_and_own_output() -> Result<()> {
        let t0 = std::time::Instant::now();
        let mut c = tier(evict::Mode::Chain).with_protect_for_tests(true);
        c.burst_tick_at(true, t0);
        let p1 = prime_prompt(1);
        let p2 = prime_prompt(2);
        c.store_for_tests(&p1, 192, 192, false)?;
        c.store_for_tests(&p2, 384, 384, false)?;
        assert_eq!(c.pin_pending(&p1, 192, 128, PinKind::Final)?, 1);
        let k384 = c.chunk_keys(&p2, &[384], 128)?[0];
        assert_eq!(c.set_share_pins(&[k384]), 1);
        // Both prompts store deeper: their pinned points are superseded but stay.
        prime_burst(&mut c, false)?;
        assert!(c.in_ram_for_tests(&p1, 192)? && c.in_ram_for_tests(&p2, 384)?, "pins hold superseded entries");
        assert_eq!(last_prefix_resident(&c)?, [true; 6]);
        c.release_pending();
        c.set_share_pins(&[]);
        // Fill the rest with protected last checkpoints of new prompts.
        for p in 20..26 {
            c.store_for_tests(&prime_prompt(p), 6_312, 6_312, false)?;
        }
        assert!(c.chain_victim().is_some_and(|(_, v)| v == evict::Victim::Protected), "only protected entries left");
        // A durable newcomer that is unprotected (a restored snapshot) is kept
        // out rather than evicting a protected one, unless a follower awaits it.
        let p8 = prime_prompt(8);
        let resident_before = resident(&c);
        assert!(!c.restore_for_tests(&p8, 6_312, 6_312)?);
        assert!(!c.in_ram_for_tests(&p8, 6_312)?, "kept out");
        assert_eq!(resident(&c), resident_before, "nothing evicted for it");
        let k8 = c.chunk_keys(&p8, &[6_312], 128)?[0];
        evict::set_awaited(vec![k8]);
        let restored = c.restore_for_tests(&p8, 6_312, 6_312);
        evict::set_awaited(Vec::new());
        assert!(!restored?);
        assert!(c.in_ram_for_tests(&p8, 6_312)?, "an awaited extent is inserted");
        // A RAM-only share point: inserted, not protected, supersedes nothing.
        let p7 = prime_prompt(7);
        c.store_for_tests(&p7, 6_144, 6_144, false)?;
        let before = c.superseded.len();
        c.store_for_tests(&p7, 6_312, 2_000, true)?;
        assert!(c.in_ram_for_tests(&p7, 6_312)?);
        let k = c.chunk_keys(&p7, &[6_312], 128)?[0];
        assert!(!c.is_protected(&k) && c.superseded.len() == before, "share points are outside the chain");
        // An own-output image (RAM-only): inserted.
        assert!(c.store_own(&p7, 6_350, 128, None, vec![0; 3_000])?);
        c.check_invariants();
        Ok(())
    }

    /// A burst opens at the first admission, stays open while prompts
    /// prefill, ends at the first step after which none is, and restarts
    /// after `WW_PREFIX_EVICT_BURST_S` (default 300 s, at most 3600 s).
    #[test]
    fn bursts_open_close_and_restart_after_their_limit() {
        let t0 = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        let mut c = tier(evict::Mode::Burst);
        assert_eq!(c.burst_id(), None);
        c.burst_tick_at(false, t0);
        assert_eq!(c.burst_id(), None, "no prompt: no burst");
        c.burst_tick_at(true, t0);
        assert_eq!(c.burst_id(), Some(1));
        c.burst_tick_at(true, t0 + s(9));
        assert_eq!(c.burst_id(), Some(1), "below every limit: the same burst");
        c.burst_tick_at(false, t0 + s(10));
        assert_eq!(c.burst_id(), None);
        c.burst_tick_at(true, t0 + s(11));
        assert_eq!(c.burst_id(), Some(2));
        c.burst_tick_at(true, t0 + s(11 + 3_600));
        assert_eq!(c.burst_id(), Some(3), "past the longest limit: the next burst starts at once");
    }

    /// A valid one-position DSpark sidecar of `v` bytes (the disk-LRU tests' payload).
    fn draft_payload(v: u8) -> Vec<u8> {
        let mut b = vec![v; 16 + 3 * 512 * 2];
        b[..8].copy_from_slice(b"DS4DRF01");
        b[8..16].copy_from_slice(&1u64.to_le_bytes());
        b
    }

    /// Code review P3 (docs/notes/code-review-prefix-2026-12-13.md): with the
    /// RAM tier on, a snapshot served from RAM refreshes its disk file's
    /// mtime, so the disk trim (oldest mtime first) deletes a colder file
    /// instead. With `WW_PREFIX_DISK_TOUCH_S=0` the old behaviour returns:
    /// the RAM-hot file is the oldest and goes first.
    #[test]
    fn a_ram_hot_snapshot_survives_the_disk_trim() -> Result<()> {
        for touch in [60, 0] {
            let dir = tempfile::tempdir()?;
            let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
            c.disk_limit = 2 * (HEADER + draft_payload(0).len());
            c.disk_io.touch_s = Some(touch);
            c.write_draft(&[1], 1, 128, &draft_payload(1), false)?;
            c.write_draft(&[2], 1, 128, &draft_payload(2), false)?;
            let hot = c.file(&c.draft_key(&[1], 1, 128)?).unwrap();
            let cold = c.file(&c.draft_key(&[2], 1, 128)?).unwrap();
            // A written long ago, B a little later: A is the oldest file.
            File::open(&hot)?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1))?;
            File::open(&cold)?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2))?;
            // A is served from RAM (five times: the touch is bounded per key).
            for _ in 0..5 {
                assert!(matches!(c.read_draft(&[1], 1, 128)?, Some((Tier::Ram, _))));
            }
            assert_eq!(c.disk_io.touched.len(), usize::from(touch > 0));
            // A third file needs room: the trim deletes the oldest mtime.
            c.write_draft(&[3], 1, 128, &draft_payload(3), false)?;
            if touch > 0 {
                assert!(hot.exists(), "the RAM-hot file was trimmed");
                assert!(!cold.exists(), "the colder file stays");
            } else {
                assert!(!hot.exists() && cold.exists(), "touch off: the trim is by write time");
            }
        }
        Ok(())
    }

    /// Code review P5: a share point (RAM-only) at the key of another
    /// session's own durable checkpoint. The durable store writes the RAM
    /// bytes to disk, and the share point's `forget_share_point` no longer
    /// drops the only copy; a pure share point is still dropped.
    #[test]
    fn a_durable_store_of_a_ram_only_key_is_written_and_survives_forget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [5u32, 6, 7];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let key = c.key_at(&tokens, 2, 3)?;
        // Leader L's share point at 2: RAM only.
        c.store_for_tests(&tokens, 2, 100, true)?;
        assert!(c.in_ram_for_tests(&tokens, 2)? && !c.file(&key).unwrap().exists());
        // Session G (not following) stores its own checkpoint at 2.
        c.store_for_tests(&tokens, 2, 100, false)?;
        assert!(c.file(&key).unwrap().exists(), "the durable store was skipped");
        // L supersedes its share point: G's checkpoint stays.
        assert!(c.forget_share_point(&key));
        assert!(c.in_ram_for_tests(&tokens, 2)?, "a durable checkpoint was dropped as a share point");
        assert_eq!(PrefixCache::disk_for_tests(dir.path(), 0).admit_for_tests(&tokens, 2)?, "sync");
        // A pure share point is still dropped.
        c.store_for_tests(&tokens, 1, 100, true)?;
        assert!(c.forget_share_point(&c.key_at(&tokens, 1, 3)?));
        assert!(!c.in_ram_for_tests(&tokens, 1)?);
        c.check_invariants();
        Ok(())
    }

    /// Code review P6 at the tier: while the persist pool is full a durable
    /// store stays in RAM only (counted, no file); a later durable store of
    /// the same key writes it once the pool has room.
    #[test]
    fn a_full_persist_pool_keeps_the_store_in_ram_only() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [8u32, 9];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let limits = persist::Limits { threads: 1, queue: 1, bytes: 1 << 30 };
        c.disk_io.limits = Some(limits);
        let (go, gate) = std::sync::mpsc::channel::<()>();
        assert!(c.disk_io.persister.submit(1, limits, move || { let _ = gate.recv(); }).is_some());
        let refused = persist::stats::refused();
        c.store_for_tests(&tokens, 2, 100, false)?;
        let key = c.key_at(&tokens, 2, 2)?;
        assert!(persist::stats::refused() > refused);
        assert!(c.in_ram_for_tests(&tokens, 2)? && !c.file(&key).unwrap().exists());
        assert!(c.disk_io.ram_only.contains(&key), "no disk copy: marked RAM-only");
        go.send(()).unwrap();
        c.disk_io.persister.finish();
        assert_eq!(c.disk_io.persister.counts(), (0, 0, 0), "the accounting is released");
        c.store_for_tests(&tokens, 2, 100, false)?;
        assert!(c.file(&key).unwrap().exists());
        assert!(!c.disk_io.ram_only.contains(&key));
        Ok(())
    }

    /// Blocks the tier's persist pool (queue 1) until the returned sender sends.
    fn block_persists(c: &mut PrefixCache) -> std::sync::mpsc::Sender<()> {
        let limits = persist::Limits { threads: 1, queue: 1, bytes: 1 << 30 };
        c.disk_io.limits = Some(limits);
        let (go, gate) = std::sync::mpsc::channel::<()>();
        assert!(c
            .disk_io
            .persister
            .submit(1, limits, move || {
                let _ = gate.recv();
            })
            .is_some());
        go
    }
    fn persists_idle(c: &PrefixCache) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while c.disk_io.persister.counts().0 > 0 {
            assert!(std::time::Instant::now() < deadline, "the persist pool did not drain");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Review of the P6 fix (docs/notes/prefix-async-2026-12-13-review.md,
    /// R1): a refused persist is retried from its RAM bytes at the next
    /// `land` once the pool has room, without a second store of the key; a
    /// share-point forget of the same key leaves it (it is a durable
    /// checkpoint with no disk copy yet); an entry that leaves RAM before its
    /// retry is counted as dropped.
    #[test]
    fn a_refused_persist_is_retried_from_ram_and_kept_from_share_point_forgets() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [10u32, 11];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let go = block_persists(&mut c);
        c.store_for_tests(&tokens, 2, 100, false)?;
        let key = c.key_at(&tokens, 2, 2)?;
        assert!(!c.file(&key).unwrap().exists() && c.disk_io.deferred.contains(&key));
        assert!(c.forget_share_point(&key));
        assert!(c.in_ram_for_tests(&tokens, 2)?, "a refused durable checkpoint was dropped as a share point");
        let (written, _) = persist::stats::deferred_counts();
        go.send(()).unwrap();
        persists_idle(&c);
        c.land(false);
        assert!(c.file(&key).unwrap().exists(), "the refused persist was not retried");
        assert!(c.disk_io.deferred.is_empty() && !c.disk_io.ram_only.contains(&key));
        assert!(persist::stats::deferred_counts().0 > written);

        // A RAM tier of one entry: the first refused store is evicted by the
        // second before the pool has room, so only the second is written.
        let dir = tempfile::tempdir()?;
        let mut c = PrefixCache::disk_for_tests(dir.path(), 150).with_evict_mode_for_tests(evict::Mode::Oldest);
        let go = block_persists(&mut c);
        let (a, b) = ([12u32, 13], [14u32, 15]);
        c.store_for_tests(&a, 2, 100, false)?;
        c.store_for_tests(&b, 2, 100, false)?;
        assert!(!c.in_ram_for_tests(&a, 2)? && c.in_ram_for_tests(&b, 2)?);
        // Review N3 (pass 2): the evicted deferred entry's parked write is
        // submitted beyond the bounds instead of being dropped.
        go.send(()).unwrap();
        persists_idle(&c);
        c.land(false);
        persists_idle(&c);
        assert!(c.file(&c.key_at(&a, 2, 2)?).unwrap().exists(), "the evicted deferred checkpoint was lost");
        assert!(c.file(&c.key_at(&b, 2, 2)?).unwrap().exists());
        c.check_invariants();
        Ok(())
    }

    /// R1 at exit: a refused persist whose entry is still in RAM is written
    /// when the tier drops (the old per-store threads were joined at exit).
    #[test]
    fn a_refused_persist_is_written_at_exit() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [16u32, 17];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let go = block_persists(&mut c);
        c.store_for_tests(&tokens, 2, 100, false)?;
        let path = c.file(&c.key_at(&tokens, 2, 2)?).unwrap();
        go.send(()).unwrap();
        persists_idle(&c);
        assert!(!path.exists());
        drop(c);
        assert!(path.exists(), "the refused persist was lost at exit");
        Ok(())
    }

    // ---- Pass 2 (docs/notes/code-review-prefix-pass2-2026-12-13.md) ----

    /// Review N1: every gate (a flag that switches a listed flag's effect
    /// off) is keyed itself, so two boots that differ only in the gate never
    /// share a snapshot while the gated flag is on.
    #[test]
    fn prompt_numerics_gates_partition_the_tier() {
        let identity = |values: &[(&str, &str)]| {
            let mut h = Sha256::new();
            hash_prompt_path(&mut h, PROMPT_PATH_EPOCH, |name| {
                values.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).into())
            });
            h.finalize()
        };
        assert!(!PROMPT_NUMERICS_GATES.is_empty());
        for (gate, gated) in PROMPT_NUMERICS_GATES {
            assert!(PROMPT_NUMERICS_FLAGS.contains(gate), "gate {gate} is not keyed");
            assert!(PROMPT_NUMERICS_FLAGS.contains(gated), "gated {gated} is not keyed");
            for (a, b) in [("0", "1"), ("0", ""), ("1", "")] {
                assert_ne!(
                    identity(&[(gated, "1"), (gate, a)]),
                    identity(&[(gated, "1"), (gate, b)]),
                    "{gated}=1 with {gate}={a:?} and {gate}={b:?} share a key"
                );
            }
        }
    }

    /// Review N2: a refused persist is written by the idle tick once the
    /// pool has room, with no further store or step; the tick reports work
    /// while anything is parked or pending and none afterwards.
    #[test]
    fn deferred_persists_are_written_on_the_idle_tick() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [40u32, 41];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        assert!(!c.idle_work(), "an empty tier has no idle work");
        let go = block_persists(&mut c);
        c.store_for_tests(&tokens, 2, 100, false)?;
        let path = c.file(&c.key_at(&tokens, 2, 2)?).unwrap();
        assert!(!path.exists() && c.idle_work());
        go.send(()).unwrap();
        persists_idle(&c);
        let started = std::time::Instant::now();
        c.idle_tick();
        persists_idle(&c);
        assert!(path.exists(), "the idle tick did not write the deferred persist");
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        c.idle_tick();
        assert!(!c.idle_work(), "nothing left: the scheduler may sleep until the next request");
        Ok(())
    }

    /// Review N2: the fault exit with the inference thread stuck (the tier
    /// is never dropped): the process-wide flush writes the parked persist
    /// beyond the bounds and reports a write still blocked at its bound.
    #[test]
    fn a_fault_exit_writes_parked_persists_without_the_inference_thread() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [42u32, 43];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let go = block_persists(&mut c);
        c.store_for_tests(&tokens, 2, 100, false)?;
        let path = c.file(&c.key_at(&tokens, 2, 2)?).unwrap();
        // The blocked write stays pending: the flush gives up at its bound.
        let drained = c.disk_io.persister.drain(2, std::time::Duration::from_millis(300));
        assert_eq!(drained, persist::Drained { parked: 1, left: 1 });
        assert!(path.exists(), "the parked persist was written while another write blocked");
        go.send(()).unwrap();
        let drained = c.disk_io.persister.drain(2, std::time::Duration::from_secs(10));
        assert_eq!(drained, persist::Drained { parked: 0, left: 0 });
        Ok(())
    }

    /// Review N3 with the P9 scenario: share pins (1/2) and queue pins
    /// (3/4) used to be capped apart and could pin the whole tier together;
    /// a refused persist then found no RAM and was dropped. All pins
    /// together now stay within 3/4, and the refused persist reaches disk.
    #[test]
    fn pins_of_every_kind_share_one_cap_and_a_refused_persist_reaches_disk() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1000).with_evict_mode_for_tests(evict::Mode::Oldest);
        let (a, b, q1, q2, e) = ([50u32, 1], [50u32, 2], [50u32, 3], [50u32, 4], [50u32, 5]);
        // A leader's share points: RAM-only, pinned (500 of the 500 allowed).
        c.store_for_tests(&a, 2, 250, true)?;
        c.store_for_tests(&b, 2, 250, true)?;
        let (ka, kb) = (c.key_at(&a, 2, 2)?, c.key_at(&b, 2, 2)?);
        assert_eq!(c.set_share_pins(&[ka, kb]), 2);
        // Queued jobs' RAM hits: the first fits under 3/4 with the share pins,
        // the second would pin the whole tier and is refused.
        c.store_for_tests(&q1, 2, 250, false)?;
        c.store_for_tests(&q2, 2, 250, false)?;
        let hold1 = c.queue_pin(c.key_at(&q1, 2, 2)?, 2);
        assert!(matches!(hold1, restore_pool::Prefetch::Pinned(_)));
        let hold2 = c.queue_pin(c.key_at(&q2, 2, 2)?, 2);
        assert!(matches!(hold2, restore_pool::Prefetch::NotNeeded), "the pins together passed 3/4 of the tier");
        c.check_invariants();
        // A burst of stores finishes; the pool refuses this one.
        let go = block_persists(&mut c);
        c.store_for_tests(&e, 2, 250, false)?;
        let ke = c.key_at(&e, 2, 2)?;
        assert!(c.in_ram_for_tests(&e, 2)?, "a refused persist found no unpinned RAM");
        assert!(c.disk_io.deferred.contains(&ke));
        go.send(()).unwrap();
        persists_idle(&c);
        c.idle_tick();
        persists_idle(&c);
        assert!(c.file(&ke).unwrap().exists(), "the refused persist never reached disk");
        c.check_invariants();
        drop((hold1, hold2));
        Ok(())
    }

    /// Review N3: a refused persist that cannot enter RAM at all (larger
    /// than the room the pins leave) is written beyond the pool bounds; with
    /// the overflow budget full too it is dropped and counted.
    #[test]
    fn a_refused_persist_without_ram_goes_to_the_overflow_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = PrefixCache::disk_for_tests(dir.path(), 400).with_evict_mode_for_tests(evict::Mode::Oldest);
        let (pinned, big) = ([60u32, 1], [60u32, 2]);
        c.store_for_tests(&pinned, 2, 300, true)?;
        assert_eq!(c.set_share_pins(&[c.key_at(&pinned, 2, 2)?]), 0, "over half the tier: not a share pin");
        let hold = c.queue_pin(c.key_at(&pinned, 2, 2)?, 2);
        assert!(matches!(hold, restore_pool::Prefetch::Pinned(_)));
        let go = block_persists(&mut c);
        let overflow = persist::stats::failure_counts().2;
        c.store_for_tests(&big, 2, 200, false)?;
        let kb = c.key_at(&big, 2, 2)?;
        assert!(!c.in_ram_for_tests(&big, 2)? && !c.disk_io.deferred.contains(&kb));
        assert!(persist::stats::failure_counts().2 > overflow, "written beyond the bounds");
        go.send(()).unwrap();
        persists_idle(&c);
        assert!(c.file(&kb).unwrap().exists());

        // The overflow budget (one `WW_PREFIX_PERSIST_MIB`) is full: dropped, counted.
        let dir = tempfile::tempdir()?;
        let mut c = PrefixCache::disk_for_tests(dir.path(), 400).with_evict_mode_for_tests(evict::Mode::Oldest);
        c.store_for_tests(&pinned, 2, 300, true)?;
        let hold = c.queue_pin(c.key_at(&pinned, 2, 2)?, 2);
        let limits = persist::Limits { threads: 1, queue: 1, bytes: 100 };
        c.disk_io.limits = Some(limits);
        let (go, gate) = std::sync::mpsc::channel::<()>();
        assert!(c.disk_io.persister.submit(1, limits, move || { let _ = gate.recv(); }).is_some());
        let (_, dropped) = persist::stats::deferred_counts();
        c.store_for_tests(&big, 2, 200, false)?;
        assert!(persist::stats::deferred_counts().1 > dropped, "the lost checkpoint is counted");
        go.send(()).unwrap();
        persists_idle(&c);
        assert!(!c.file(&c.key_at(&big, 2, 2)?).unwrap().exists());
        drop(hold);
        Ok(())
    }

    /// Review N4: an injected ENOSPC fails the write. It is counted, the key
    /// is RAM-only and deferred again (kept from share-point forgets), and
    /// the write is retried after its backoff from the RAM bytes.
    #[test]
    fn a_failed_disk_write_is_counted_kept_in_ram_and_retried() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [70u32, 71];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        c.disk_io.backoff = Some(std::time::Duration::from_secs(3600));
        test_faults::fail_writes(dir.path(), 28, 1);
        let (failed, ..) = persist::stats::failure_counts();
        c.store_for_tests(&tokens, 2, 100, false)?;
        let key = c.key_at(&tokens, 2, 2)?;
        let path = c.file(&key).unwrap();
        assert!(!path.exists());
        assert!(persist::stats::failure_counts().0 > failed, "the failure is counted");
        c.land(false);
        assert!(c.disk_io.ram_only.contains(&key), "a failed write left the key marked durable");
        assert!(c.disk_io.deferred.contains(&key) && c.in_ram_for_tests(&tokens, 2)?);
        assert!(c.forget_share_point(&key) && c.in_ram_for_tests(&tokens, 2)?, "kept from share-point forgets");
        c.land(false);
        assert!(!path.exists(), "retried before its backoff");
        c.disk_io.retries.get_mut(&key).unwrap().not_before = std::time::Instant::now();
        c.land(false);
        assert!(path.exists(), "the failed write was not retried");
        assert!(!c.disk_io.ram_only.contains(&key) && c.disk_io.deferred.is_empty());
        Ok(())
    }

    /// Review N4: a write that keeps failing (EIO) is retried until
    /// `MAX_ATTEMPTS`, then given up: counted, the key stays RAM-only.
    #[test]
    fn a_disk_write_that_keeps_failing_is_given_up_after_max_attempts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [72u32, 73];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        c.disk_io.backoff = Some(std::time::Duration::ZERO);
        test_faults::fail_writes(dir.path(), 5, MAX_ATTEMPTS as usize);
        let (_, given_up, ..) = persist::stats::failure_counts();
        c.store_for_tests(&tokens, 2, 100, false)?;
        let key = c.key_at(&tokens, 2, 2)?;
        for _ in 0..MAX_ATTEMPTS {
            c.land(false);
        }
        assert!(persist::stats::failure_counts().1 > given_up, "given up after {MAX_ATTEMPTS} failures");
        assert!(c.disk_io.deferred.is_empty() && !c.disk_io.retries.contains_key(&key));
        assert!(c.disk_io.ram_only.contains(&key) && c.in_ram_for_tests(&tokens, 2)?);
        assert!(!c.file(&key).unwrap().exists());
        Ok(())
    }

    /// Review N4: the oldest file cannot be removed (injected EIO). The
    /// trim skips it once and for all (counted) and removes the next oldest,
    /// so later persists still write.
    #[test]
    fn an_unremovable_oldest_file_does_not_stop_later_writes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        c.disk_limit = 2 * (HEADER + 100);
        let p = |c: &PrefixCache, t: u32| c.file(&c.key_at(&[80, t], 2, 2).unwrap()).unwrap();
        c.store_for_tests(&[80, 1], 2, 100, false)?;
        c.store_for_tests(&[80, 2], 2, 100, false)?;
        File::open(p(&c, 1))?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1))?;
        File::open(p(&c, 2))?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2))?;
        test_faults::fail_removes(&p(&c, 1), 5);
        let (_, _, _, skipped) = persist::stats::failure_counts();
        c.store_for_tests(&[80, 3], 2, 100, false)?;
        assert!(p(&c, 3).exists(), "the persist failed on the unremovable file");
        assert!(p(&c, 1).exists() && !p(&c, 2).exists(), "the next oldest file goes instead");
        assert_eq!(persist::stats::failure_counts().3, skipped + 1);
        File::open(p(&c, 3))?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(3))?;
        c.store_for_tests(&[80, 4], 2, 100, false)?;
        assert!(p(&c, 4).exists() && !p(&c, 3).exists());
        assert_eq!(persist::stats::failure_counts().3, skipped + 1, "skipped without a second attempt");
        Ok(())
    }

    /// An asynchronous store in flight (`push_inflight`) with its image channel.
    fn in_flight(c: &mut PrefixCache, key: Key, ram_only: bool) -> std::sync::mpsc::Sender<Result<Vec<u8>>> {
        let (tx, rx) = std::sync::mpsc::channel();
        c.push_inflight(Inflight { key, ram_only, image: rx, draft: None });
        tx
    }

    /// Review N5: leader L's share point (RAM-only) is in flight when
    /// session G, not following, stores its own durable checkpoint at the
    /// same point. G's store makes the in-flight store durable: it lands on
    /// disk and survives L's `forget_share_point`. The same holds while L's
    /// store is only issued (between `needs_encode` and `push_inflight`).
    #[test]
    fn a_durable_store_over_an_in_flight_share_point_makes_it_durable() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let tokens = [90u32, 91, 92];
        let mut c = PrefixCache::disk_for_tests(dir.path(), 1 << 20);
        let upgrades = persist::stats::inflight_upgrades();
        let key = c.needs_encode(&tokens, 2, 3, true, false)?.expect("L's share point is new");
        let tx = in_flight(&mut c, key, true);
        assert_eq!(c.needs_encode(&tokens, 2, 3, false, false)?, None, "G's store is covered by the in-flight one");
        assert_eq!(c.store_pending(&key), Some(false));
        tx.send(Ok(vec![0; 100])).unwrap();
        c.land(true);
        assert!(c.file(&key).unwrap().exists(), "G's durable store was dropped");
        assert!(c.forget_share_point(&key) && c.in_ram_for_tests(&tokens, 2)?, "the durable checkpoint was forgotten");
        assert!(persist::stats::inflight_upgrades() > upgrades);

        // Issued this step, not yet in flight.
        let key = c.needs_encode(&tokens, 1, 3, true, false)?.expect("new");
        c.note_issued(key, true, false);
        assert_eq!(c.needs_encode(&tokens, 1, 3, false, false)?, None);
        let tx = in_flight(&mut c, key, true);
        c.clear_issued();
        tx.send(Ok(vec![0; 100])).unwrap();
        c.land(true);
        assert!(c.file(&key).unwrap().exists(), "the issued share point did not become durable");
        // A RAM-only store over an in-flight durable one changes nothing.
        let key = c.needs_encode(&[93, 94], 2, 2, false, false)?.expect("new");
        let tx = in_flight(&mut c, key, false);
        assert_eq!(c.needs_encode(&[93, 94], 2, 2, true, false)?, None);
        tx.send(Ok(vec![0; 100])).unwrap();
        c.land(true);
        assert!(c.file(&key).unwrap().exists() && !c.disk_io.ram_only.contains(&key));
        c.check_invariants();
        Ok(())
    }

    /// Review N5: two stores of one key landing in one step keep one RAM
    /// entry (the tier used to hold the image twice until the LRU).
    #[test]
    fn two_landed_stores_of_one_key_keep_one_ram_entry() -> Result<()> {
        let mut c = PrefixCache::ram_only_for_tests(1 << 20);
        let key = c.key_at(&[95, 96], 2, 2)?;
        let first = in_flight(&mut c, key, true);
        let second = in_flight(&mut c, key, true);
        first.send(Ok(vec![1; 100])).unwrap();
        second.send(Ok(vec![1; 100])).unwrap();
        let entries = c.ram_entries();
        assert_eq!(entries.iter().filter(|(k, _)| *k == key).count(), 1);
        assert_eq!(c.ram_bytes, 100);
        c.check_invariants();
        Ok(())
    }
}
