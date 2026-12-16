//! The registry of engine environment flags.
//!
//! [`FLAGS`] lists every `WW_*` name the engine reads: the Rust readers ([`crate::env`]), the native
//! readers (`ds_getenv_flag`), `build.rs` and the test hooks. The tests below fail when a source file
//! names a flag that is not registered, reads the environment around the helpers, or spells a flag
//! with the retired `DS4_` prefix.

/// Every `WW_*` name read in `src/`, `native/`, `build.rs`, `tests/*.rs` and `tests/*.cu`, sorted.
pub(crate) static FLAGS: &[&str] = &[
    "WW_ACT_TRACE", "WW_ADAPTIVE_DRAFT_BUDGET", "WW_ADAPTIVE_DRAFT_BUDGET_TRACE",
    "WW_ADAPTIVE_LOOKUP", "WW_ADMIN_FLAGS", "WW_AGENT_TEXT_CACHE", "WW_AGENT_TEXT_CACHE_MIB", "WW_ALLOC_TRACE",
    "WW_API_KEY", "WW_ASYNC_TRANSIENTS", "WW_BALANCE_PLAN", "WW_BATCH_DRAFT", "WW_BATCH_DRAFT_BUDGET_PER_REQUEST",
    "WW_BATCH_TOPK", "WW_BENCH_ATTN", "WW_BUFFER_FILL", "WW_BUILD_REVISION", "WW_C1_OUTPUT_CONSENSUS", "WW_COLD_CTAS",
    "WW_COLD_PLAN", "WW_COLD_PROMPT", "WW_COLD_RESIDENT_FIRST", "WW_COLD_RING", "WW_COLD_UPLOAD_PINNED", "WW_COLLECT_SLICES",
    "WW_CONFIDENCE_BATCH_DELTA", "WW_CONFIDENCE_POLICY", "WW_CONFIDENCE_POLICY_SOLO",
    "WW_CONFIDENCE_THRESHOLD", "WW_CONFIDENCE_TRACE", "WW_CPU_EXPERTS", "WW_CPU_EXPERTS_CPUS",
    "WW_CPU_EXPERTS_LIB", "WW_CPU_EXPERTS_MAX_T", "WW_CPU_EXPERTS_PREC", "WW_CPU_PROMOTE",
    "WW_CP_INDEX", "WW_CP_INDEX_BACKOFF", "WW_CP_INDEX_BLOCK", "WW_CP_INDEX_MIN_ROWS",
    "WW_CUBLAS_WORKSPACE_MIB", "WW_CUDA_ARCH", "WW_DEBUG_SYNC", "WW_DECODE_ARENA",
    "WW_DECODE_ARENA_IDLE_STEPS", "WW_DECODE_ARENA_MAX_SLICE_MIB", "WW_DECODE_ARENA_MIB",
    "WW_DECODE_ARENA_POISON", "WW_DECODE_DEVICE_PAIRS", "WW_DECODE_FULL_DENSE", "WW_DECODE_FUSE", "WW_DECODE_GRAPH",
    "WW_DECODE_GRAPH_BUCKETS", "WW_DECODE_GRAPH_INJECT_FAIL", "WW_DECODE_GRAPH_MAX",
    "WW_DECODE_GRAPH_STRICT", "WW_DECODE_GRAPH_TRACE", "WW_DECODE_GRAPH_VERIFY",
    "WW_DECODE_INDEX_MMA", "WW_DECODE_PEER_MOVE", "WW_DECODE_PHASE_WINDOW", "WW_DECODE_PIPELINE",
    "WW_DECODE_TP", "WW_DEFAULT_MAX_TOKENS", "WW_DEFER_FINISH", "WW_DENSE_GROUPED", "WW_DOT_TILE", "WW_DRAFTER",
    "WW_DRAFT_BATCH_SELECT", "WW_DRAFT_EXPERT_GROUP", "WW_DRAFT_SKIP", "WW_DRAFT_SKIP_AFTER",
    "WW_DRAFT_SKIP_PROBE_EVERY", "WW_DROP_UNSUPPORTED_TOOLS", "WW_EARLY_STAGE", "WW_EARLY_STAGING",
    "WW_ENGRAM_MLOCK", "WW_ENGRAM_RANDOM_READ", "WW_ENGRAM_RETURN_SLICED",
    "WW_ENGRAM_RETURN_SLICES", "WW_EVICT_RANK_FIRST", "WW_EXPAND_PREPARE_V2",
    "WW_EXPERT_BALANCE", "WW_EXPERT_BALANCE_BIAS", "WW_EXPERT_BALANCE_TIMING",
    "WW_EXPERT_EPILOGUE_FUSE", "WW_EXPERT_EVICTION", "WW_EXPERT_FLAT", "WW_EXPERT_GRID_FIT", "WW_EXPERT_PARALLEL",
    "WW_EXPERT_PARALLEL_DRAFT", "WW_EXPERT_PREAD", "WW_EXPERT_STAGED", "WW_EXPERT_STATS",
    "WW_EXTEND_REPETITION", "WW_FAST_ATTN", "WW_FAST_ATTN_V2", "WW_FAST_ATTN_V3",
    "WW_FAST_ATTN_V3_MIN_ROWS", "WW_FAST_BUILD", "WW_FAST_RMS", "WW_FAULT_EXIT_SECONDS", "WW_FETCH_EARLY", "WW_FETCH_LATE_ONE", "WW_FETCH_SPLIT",
    "WW_FLASHINFER_DIR", "WW_FLASHINFER_PREFILL", "WW_FLASH_ROT", "WW_FREE_ALL_DEVICES",
    "WW_FREE_BATCH", "WW_FREE_BATCH_SPIN_US", "WW_FULL_PREAD", "WW_FULL_RECLAIM",
    "WW_FULL_TAIL_ROWS", "WW_FUSED_FINISH", "WW_FUSED_GEMV", "WW_FUSE_RESIDUAL", "WW_GATE_MIN_CHAIN", "WW_GPU_COMPRESS",
    "WW_GPU_DISPATCH", "WW_GPU_DISPATCH_SYNC", "WW_GPU_DISPATCH_VERIFY", "WW_GPU_EMBED",
    "WW_GPU_INDEX", "WW_GPU_PROMPT_DESC", "WW_GPU_ROUTER", "WW_GPU_ROUTER_FULL",
    "WW_GPU_SLOT_TABLE", "WW_GROUP_ATTN", "WW_GROUP_ROT", "WW_GROUP_WIN", "WW_HALF_COLLECT",
    "WW_HALF_STAGE", "WW_HALVES_CONCURRENT", "WW_HC_SIDE_STREAM", "WW_HEAD_PARALLEL_MIXED",
    "WW_HEAD_PARALLEL_PREFILL", "WW_HEAD_ROW_TILES", "WW_HEAD_TOKEN_TILES", "WW_HOME", "WW_HOMES",
    "WW_HOMES_MERGE", "WW_HOMES_THREADS", "WW_HOME_TRACE", "WW_HOP_FUSION", "WW_HOP_FUSION_COLLECT",
    "WW_HOP_FUSION_MODE", "WW_HOP_FUSION_ROWS", "WW_HOP_FUSION_STAGING",
    "WW_HOP_FUSION_STAGING_X_ROWS", "WW_HOP_FUSION_TIMEOUT_MS", "WW_HOP_FUSION_TP_INPUT",
    "WW_HOP_FUSION_TP_RETURN", "WW_HOP_STAGE0_BATCHES", "WW_HOP_STAGE0_CHECK_STRIDE",
    "WW_HOP_STAGE0_JSON", "WW_HOP_STAGE0_ROUNDS", "WW_HOP_STAGE0_SIZES",
    "WW_HOP_STAGE0_STRESS_HOPS", "WW_HOP_STAGE0_TIMEOUT_MS", "WW_HOST_PAGE_POLICY", "WW_HOT_PIN",
    "WW_HOT_VERIFY", "WW_HTTP_HEADER_TIMEOUT_S", "WW_HTTP_IDLE_TIMEOUT_S", "WW_HTTP_MAX_CONNECTIONS", "WW_HTTP_WRITE_TIMEOUT_S", "WW_H_BF16", "WW_IDLE_OWN_OUTPUT", "WW_IDLE_OWN_OUTPUT_FIRST", "WW_IDLE_OWN_OUTPUT_MAX_ROWS",
    "WW_IDLE_OWN_OUTPUT_RAM_WATERMARK", "WW_IDLE_OWN_OUTPUT_STEP_ROWS", "WW_IDLE_TOOL_PREFILL_MAX_TOKENS", "WW_IMAGE_TAG", "WW_INDEX_SCORE_EPILOGUE",
    "WW_INDEX_SELECT_BATCH", "WW_INDEX_SELECT_BATCH_MIB", "WW_INDEX_SELECT_RADIX",
    "WW_LANES_TEST_CHUNK", "WW_LANES_TEST_CHUNKS", "WW_LANES_TEST_DECODE", "WW_LANES_TEST_WARM",
    "WW_LAZY_CAPACITY", "WW_LOOKAHEAD_PROBE", "WW_LOOKUP_K", "WW_MAX_LIVE_SEQS", "WW_MAX_SEQS",
    "WW_MEMINFO_CACHE", "WW_MEMINFO_CACHE_DRIFT_MIB", "WW_MEMINFO_CACHE_EVERY",
    "WW_MEMINFO_CACHE_PREQUERY", "WW_MEMINFO_CACHE_STRICT", "WW_MEMINFO_CACHE_VERIFY", "WW_METRICS_CLIENT_TAG", "WW_METRICS_GPU", "WW_METRICS_REQUESTS",
    "WW_MMA_HEAD", "WW_MODEL_ALIASES", "WW_MODEL_ID", "WW_MOE_CACHED_CAPACITY", "WW_MOE_CACHE_ADAPTIVE",
    "WW_MOE_CACHE_ADAPTIVE_RESERVE_MIB", "WW_MOE_CACHE_GIB", "WW_MOE_CACHE_MAX_GIB", "WW_MOE_CUDA_GRAPH",
    "WW_MOE_CUDA_GRAPH_TRACE", "WW_MOE_FUSED", "WW_MOE_HEADROOM_MIB", "WW_MOE_INLINE_METADATA",
    "WW_MOE_INLINE_WIDE", "WW_MOE_OVERLAP_ROUTER", "WW_MOE_PACKED_DECODE", "WW_MOE_PACKED_UPLOAD",
    "WW_MOE_STATS", "WW_MOVE_BF16", "WW_NVCC_CACHE", "WW_NVCC_CACHE_MIB", "WW_NVCC_JOBS", "WW_NVTX",
    "WW_OUTPUT_LOOKUP", "WW_OVERLAP_PREFILL_ENGRAM",
    "WW_OWNER_DIV", "WW_OWNER_INVERT", "WW_O_BF16", "WW_PACK", "WW_PACKED_DENSE", "WW_PACKED_INDEX",
    "WW_PARALLEL_PREFILL_ROUTER", "WW_PDL", "WW_PEER_OUTPUT_RING", "WW_PEER_OUTPUT_RING_MAX_MIB",
    "WW_PEER_PAGES", "WW_PEER_PAGES_MIB", "WW_PEER_REDUCE", "WW_PINNED_H2D", "WW_PIN_DRAFTS",
    "WW_PIPELINE_PREFILL", "WW_POOL_CLASSES", "WW_POOL_EVICT", "WW_POOL_SLACK_FREE", "WW_POOL_TRIM",
    "WW_PREFETCH", "WW_PREFETCH_MAX", "WW_PREFILL_BATCHED_MQA", "WW_PREFILL_BLAS",
    "WW_PREFILL_BOUNDED_REPLAY", "WW_PREFILL_COPY_HIDE", "WW_PREFILL_COPY_HIDE_SLICES",
    "WW_PREFILL_DECODER_PRUNE", "WW_PREFILL_GPU_POOL_PAIRS", "WW_PREFILL_INDEX_FP8",
    "WW_PREFILL_INDEX_MMA", "WW_PREFILL_LT", "WW_PREFILL_MX_TILES", "WW_PREFILL_ROUTER_BOUNDS",
    "WW_PREFILL_SAMPLED_TOPK", "WW_PREFILL_SHARD_MIN_REMAINING", "WW_PREFILL_SHARD_SHARE",
    "WW_PREFILL_TIMING", "WW_PREFIX_CHECKSUM", "WW_PREFIX_DIR", "WW_PREFIX_DISK_MIB", "WW_PREFIX_DISK_OPTIONAL", "WW_PREFIX_DISK_TOUCH_S", "WW_PREFIX_EVICT", "WW_PREFIX_EVICT_BURST_S", "WW_PREFIX_GRID", "WW_PREFIX_OVERLAP",
    "WW_PREFIX_OWN_OUTPUT_KV", "WW_PREFIX_PENDING_PIN", "WW_PREFIX_PERSIST_MIB", "WW_PREFIX_PERSIST_QUEUE", "WW_PREFIX_PERSIST_THREADS", "WW_PREFIX_PROTECT_LAST", "WW_PREFIX_QUEUE_PIN", "WW_PREFIX_RAM_MIB", "WW_PREFIX_RESTORE_ASYNC", "WW_PREFIX_RESTORE_CHUNK_MIB",
    "WW_PREFIX_RESTORE_DIRECT", "WW_PREFIX_RESTORE_HASH_THREADS", "WW_PREFIX_RESTORE_READERS", "WW_PREFIX_SHARE", "WW_PREFIX_SHARE_EXTENT", "WW_PREFIX_SHARE_MIN_TOKENS",
    "WW_PREFIX_SHARE_WINDOW_MS", "WW_PREFIX_STORE_ASYNC", "WW_PREFIX_TURN_MIN_GAP",
    "WW_PREFIX_TURN_STEPS", "WW_PREFIX_WAIT_MS",
    "WW_PROMPT_BUFFER_RELEASE", "WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB",
    "WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS", "WW_PROMPT_GROUPS", "WW_PROMPT_INDEX_V2",
    "WW_PROMPT_INDEX_V2_MIB", "WW_PROMPT_LANES", "WW_PROMPT_LOOKUP", "WW_PROMPT_ORDER",
    "WW_PROMPT_PEER_WORK", "WW_PROMPT_THREADS", "WW_QKV_PREP_FUSE", "WW_Q_BF16", "WW_RANK_DROP",
    "WW_RANK_RECLAIM", "WW_RECIPE_ASYNC_META", "WW_RECIPE_DIR", "WW_RECIPE_PREFILL",
    "WW_RECLAIM_LARGE_FIRST", "WW_RECLAIM_MIN_MIB", "WW_RELEASE_TRACE", "WW_RENDER_IN",
    "WW_RENDER_OUT", "WW_RESERVE_LOG",
    "WW_RESERVE_ON_FAIL", "WW_RESIDENCY_CENSUS", "WW_RESIDENT_DISPATCH", "WW_RESIDENT_NOWAIT", "WW_RES_ACQUIRE_LITE",
    "WW_REUSE_QUANT", "WW_ROUTER_VERIFY", "WW_ROUTE_TOPK_V2", "WW_SCRATCH_PREFLIGHT",
    "WW_SCRATCH_RECOVERY_MARGIN_MIB", "WW_SCRATCH_RECOVERY_TRACE", "WW_SHARD_VERIFY", "WW_SHUTDOWN_DRAIN_S",
    "WW_SLOT_ASYNC_ALLOC", "WW_SLOT_FREE_ALL", "WW_SLOT_POOL_INTERNAL_DEPS", "WW_SLOT_TABLE_BATCH",
    "WW_SLOT_TABLE_VERIFY", "WW_SPEC_ACCEPT", "WW_SPEC_ACCEPT_DELTA", "WW_SPEC_ACCEPT_EPS", "WW_SPEC_K", "WW_SPEC_K_SOLO", "WW_SPEC_PROBE", "WW_SPEC_SAMPLING", "WW_SPEC_SAMPLING_ADAPTIVE_TAU", "WW_SPEC_SAMPLING_DEVICE", "WW_SPEC_SAMPLING_DRAFT_TEMP", "WW_SPEC_VERIFY_HOIST_Q", "WW_SPEC_VERIFY_PREFETCH", "WW_SPEC_VERIFY_SPLIT", "WW_SPLIT_ARGMAX", "WW_STABLE_DOT_WS",
    "WW_STABLE_DOT_WS_R", "WW_STABLE_DOT_WS_TB", "WW_STAGE_FULL", "WW_STAGE_STREAM",
    "WW_STEP_HANG_S", "WW_STEP_TIMING", "WW_STRICT_ENV", "WW_SWAP_DIR", "WW_SWAP_DISK_MIB", "WW_SWAP_QUANTUM_STEPS", "WW_SWAP_RAM_MIB",
    "WW_SYNC_FREE", "WW_TEST_ATTN_HEADS", "WW_TEST_CUDA_DEVICE", "WW_TEST_DEVICE",
    "WW_TEST_DEVICES", "WW_TEST_PACK", "WW_TEST_PDL_RACECHECK", "WW_TEST_PDL_TOKENS", "WW_TEST_PEER", "WW_TEST_REQUIRE_PEER_DMA",
    "WW_THINKING_TEMPERATURE", "WW_THINK_STYLE", "WW_TIMING_RESTORES", "WW_TOKENIZER", "WW_TP2_ASYNC_PEER", "WW_TP2_GROUP_ROWS", "WW_TP2_HITS_FIRST",
    "WW_TP2_INDEX", "WW_TP2_MIN_ROWS", "WW_TP2_PACKED_INPUT", "WW_TP2_PARALLEL_STAGE",
    "WW_TP2_PEER_BOUNDARY", "WW_TP2_PEER_DMA", "WW_TP2_PREFILL", "WW_TP2_PREFILL_EXPERT_GIB",
    "WW_TP2_PRELOAD_LAYERS", "WW_TP2_SHARD_FROM_FULL", "WW_TP2_STAGE_WEIGHTS", "WW_TP_DENSE",
    "WW_TP_DENSE_BF16_WIRE", "WW_TRANSIENT_FLOOR_MIB", "WW_TRANSIENT_POOL_MIB", "WW_TREE_LOWCONF", "WW_TREE_LOWCONF_DEPTH",
    "WW_TREE_LOWCONF_MAX_CONF", "WW_TREE_LOWCONF_WIDTH", "WW_TREE_PROBE", "WW_UPLOAD_STREAM",
    "WW_VERIFY_MX_TILES", "WW_VERIFY_MX_TILES_UPTO", "WW_WARMUP", "WW_WARMUP_DECODE",
    "WW_WARMUP_TRIM", "WW_WHOLE_GROUPS", "WW_WIDE_STAGE", "WW_WOB_SLICES", "WW_XFER_COLLECT",
    "WW_Y_BF16",
];

/// Names set by the deploy files (`benchmarks/harness/production.env`, `compose.yml`,
/// `deploy/profiles/*.yml`, host compose templates) that no engine code reads.
pub(crate) static UNREAD: &[&str] = &[
    // Compose interpolation only (image, bind mounts, container user).
    "WW_CPUEXP_DIR", "WW_HOST_PREFIX_DIR", "WW_PLANS_DIR", "WW_RUN_GID", "WW_RUN_UID", "WW_TP2_IMAGE",
    // Compose interpolation only, machine setup (docs/notes/portability-2026-12-09.md): host GPUs, model pack,
    // host CUDA toolkit, port. WW_API_KEY is read by the engine (FLAGS) and also interpolated by compose.
    "WW_CUDA_DIR", "WW_GPUS", "WW_HOST_CUDA_TARGET", "WW_MODEL_DIR", "WW_PORT",
    // Retired settings still present in deploy files (docs/notes/runtime-flags-2026-12-07.md). Exception:
    // WW_PREFILL_CHUNK is not retired: it is Compose interpolation for tp2-prefill.yml's `--chunk-size`.
    "WW_ASYNC_UPLOADS", "WW_DEBUG_SYNC_SITES", "WW_EXPERT_READAHEAD", "WW_KERNEL_SCRATCH_PREFLIGHT",
    "WW_MIXED_PREFILL_TURNS", "WW_PAGECACHE_ADOPT", "WW_PREFILL_CHUNK", "WW_Q_DIRECT",
    "WW_SCRATCH_PREFLIGHT_MIN_MIB",
];

/// Made-up names of unit-test fixtures (runtime-flag stores, the alias self-test).
#[cfg(test)]
static FIXTURES: &[&str] = &["WW_AUDITED", "WW_TEST_A", "WW_TEST_B", "WW_TEST_IDLE", "WW_TEST_N", "WW_TEST_X"];

pub(crate) fn is_known(name: &str) -> bool {
    FLAGS.binary_search(&name).is_ok() || UNREAD.contains(&name)
}

// ---- Boot validation (docs/notes/code-review-ops-2026-12-13.md, H3 and M5) ----

/// Every 0/1 switch: the `kind = "bool"` flags of tools/configuration.toml, sorted (a test keeps
/// the two equal). [`check_boot`] refuses any other non-empty value, so no reader (exact `"1"`,
/// `!= "0"`, native `v[0]`) can see `true`, `false`, `on` or `10`.
pub(crate) static BOOL01: &[&str] = &[
    "WW_ACT_TRACE", "WW_ADAPTIVE_DRAFT_BUDGET", "WW_ADAPTIVE_DRAFT_BUDGET_TRACE", "WW_ADAPTIVE_LOOKUP",
    "WW_ADMIN_FLAGS", "WW_AGENT_TEXT_CACHE", "WW_ALLOC_TRACE", "WW_ASYNC_TRANSIENTS", "WW_BATCH_DRAFT",
    "WW_BATCH_TOPK", "WW_BENCH_ATTN", "WW_C1_OUTPUT_CONSENSUS", "WW_COLD_PROMPT", "WW_COLD_UPLOAD_PINNED",
    "WW_CONFIDENCE_TRACE", "WW_CPU_EXPERTS", "WW_CP_INDEX", "WW_DEBUG_SYNC", "WW_DECODE_ARENA_POISON",
    "WW_DECODE_DEVICE_PAIRS", "WW_DECODE_FULL_DENSE", "WW_DECODE_GRAPH_INJECT_FAIL", "WW_DECODE_GRAPH_STRICT",
    "WW_DECODE_GRAPH_TRACE", "WW_DECODE_GRAPH_VERIFY", "WW_DECODE_PEER_MOVE", "WW_DECODE_PIPELINE", "WW_DECODE_TP",
    "WW_DEFER_FINISH", "WW_DENSE_GROUPED", "WW_DOT_TILE", "WW_DRAFT_BATCH_SELECT", "WW_DRAFT_EXPERT_GROUP",
    "WW_DRAFT_SKIP", "WW_DROP_UNSUPPORTED_TOOLS", "WW_EARLY_STAGE", "WW_EARLY_STAGING", "WW_ENGRAM_MLOCK",
    "WW_ENGRAM_RANDOM_READ", "WW_ENGRAM_RETURN_SLICED", "WW_EVICT_RANK_FIRST", "WW_EXPAND_PREPARE_V2",
    "WW_EXPERT_BALANCE", "WW_EXPERT_BALANCE_TIMING", "WW_EXPERT_EPILOGUE_FUSE", "WW_EXPERT_FLAT",
    "WW_EXPERT_GRID_FIT", "WW_EXPERT_PARALLEL", "WW_EXPERT_PARALLEL_DRAFT", "WW_EXPERT_PREAD", "WW_EXPERT_STAGED",
    "WW_EXTEND_REPETITION", "WW_FAST_ATTN", "WW_FAST_ATTN_V2", "WW_FAST_ATTN_V3", "WW_FAST_BUILD", "WW_FAST_RMS",
    "WW_FETCH_EARLY", "WW_FETCH_LATE_ONE", "WW_FETCH_SPLIT", "WW_FLASHINFER_PREFILL", "WW_FLASH_ROT",
    "WW_FREE_ALL_DEVICES", "WW_FREE_BATCH", "WW_FULL_PREAD", "WW_FULL_RECLAIM", "WW_FUSED_FINISH", "WW_FUSED_GEMV",
    "WW_FUSE_RESIDUAL", "WW_GPU_COMPRESS", "WW_GPU_DISPATCH", "WW_GPU_DISPATCH_SYNC", "WW_GPU_DISPATCH_VERIFY",
    "WW_GPU_EMBED", "WW_GPU_INDEX", "WW_GPU_PROMPT_DESC", "WW_GPU_ROUTER", "WW_GPU_ROUTER_FULL",
    "WW_GPU_SLOT_TABLE", "WW_GROUP_ATTN", "WW_GROUP_ROT", "WW_GROUP_WIN", "WW_HALF_COLLECT", "WW_HALF_STAGE",
    "WW_HALVES_CONCURRENT", "WW_HC_SIDE_STREAM", "WW_HEAD_PARALLEL_MIXED", "WW_HEAD_PARALLEL_PREFILL",
    "WW_HEAD_ROW_TILES", "WW_HOMES_MERGE", "WW_HOMES_THREADS", "WW_HOME_TRACE", "WW_H_BF16",
    "WW_IDLE_OWN_OUTPUT_FIRST", "WW_INDEX_SELECT_BATCH", "WW_INDEX_SELECT_RADIX", "WW_LANES_TEST_WARM",
    "WW_LAZY_CAPACITY", "WW_LOOKAHEAD_PROBE", "WW_MEMINFO_CACHE_PREQUERY", "WW_MEMINFO_CACHE_STRICT",
    "WW_MEMINFO_CACHE_VERIFY", "WW_METRICS_CLIENT_TAG", "WW_METRICS_GPU", "WW_METRICS_REQUESTS", "WW_MMA_HEAD",
    "WW_MOE_CACHED_CAPACITY", "WW_MOE_CACHE_ADAPTIVE", "WW_MOE_CUDA_GRAPH", "WW_MOE_CUDA_GRAPH_TRACE",
    "WW_MOE_FUSED", "WW_MOE_INLINE_METADATA", "WW_MOE_INLINE_WIDE", "WW_MOE_OVERLAP_ROUTER", "WW_MOE_PACKED_DECODE",
    "WW_MOE_PACKED_UPLOAD", "WW_MOE_STATS", "WW_MOVE_BF16", "WW_NVTX", "WW_OVERLAP_PREFILL_ENGRAM",
    "WW_OWNER_INVERT", "WW_O_BF16", "WW_PACKED_DENSE", "WW_PACKED_INDEX", "WW_PARALLEL_PREFILL_ROUTER",
    "WW_PEER_PAGES", "WW_PEER_REDUCE", "WW_PINNED_H2D", "WW_PIPELINE_PREFILL", "WW_POOL_EVICT", "WW_POOL_TRIM",
    "WW_PREFETCH", "WW_PREFILL_BATCHED_MQA", "WW_PREFILL_BLAS", "WW_PREFILL_BOUNDED_REPLAY", "WW_PREFILL_COPY_HIDE",
    "WW_PREFILL_DECODER_PRUNE", "WW_PREFILL_GPU_POOL_PAIRS", "WW_PREFILL_INDEX_FP8", "WW_PREFILL_INDEX_MMA",
    "WW_PREFILL_LT", "WW_PREFILL_ROUTER_BOUNDS", "WW_PREFILL_SAMPLED_TOPK", "WW_PREFILL_TIMING", "WW_PREFIX_DISK_OPTIONAL",
    "WW_PREFIX_GRID",
    "WW_PREFIX_OVERLAP", "WW_PREFIX_OWN_OUTPUT_KV", "WW_PREFIX_PENDING_PIN", "WW_PREFIX_PROTECT_LAST",
    "WW_PREFIX_QUEUE_PIN", "WW_PREFIX_RESTORE_ASYNC", "WW_PREFIX_RESTORE_DIRECT", "WW_PREFIX_SHARE",
    "WW_PREFIX_STORE_ASYNC", "WW_PREFIX_TURN_STEPS", "WW_PROMPT_BUFFER_RELEASE", "WW_PROMPT_LOOKUP",
    "WW_PROMPT_PEER_WORK", "WW_PROMPT_THREADS", "WW_QKV_PREP_FUSE", "WW_Q_BF16", "WW_RANK_DROP", "WW_RANK_RECLAIM",
    "WW_RECIPE_ASYNC_META", "WW_RECIPE_PREFILL", "WW_RECLAIM_LARGE_FIRST", "WW_RELEASE_TRACE", "WW_RESERVE_LOG",
    "WW_RESERVE_ON_FAIL", "WW_RESIDENCY_CENSUS", "WW_RESIDENT_DISPATCH", "WW_RESIDENT_NOWAIT",
    "WW_RES_ACQUIRE_LITE", "WW_REUSE_QUANT", "WW_ROUTER_VERIFY", "WW_ROUTE_TOPK_V2", "WW_SCRATCH_PREFLIGHT",
    "WW_SCRATCH_RECOVERY_TRACE", "WW_SLOT_ASYNC_ALLOC", "WW_SLOT_FREE_ALL", "WW_SLOT_POOL_INTERNAL_DEPS",
    "WW_SLOT_TABLE_BATCH", "WW_SLOT_TABLE_VERIFY", "WW_SPEC_PROBE", "WW_SPEC_SAMPLING", "WW_SPEC_SAMPLING_DEVICE",
    "WW_SPEC_VERIFY_HOIST_Q", "WW_STABLE_DOT_WS", "WW_STAGE_FULL", "WW_STAGE_STREAM", "WW_STEP_TIMING",
    "WW_STRICT_ENV", "WW_SYNC_FREE", "WW_TEST_PDL_RACECHECK", "WW_TEST_REQUIRE_PEER_DMA", "WW_TIMING_RESTORES",
    "WW_TP2_ASYNC_PEER", "WW_TP2_HITS_FIRST", "WW_TP2_INDEX", "WW_TP2_PACKED_INPUT", "WW_TP2_PARALLEL_STAGE",
    "WW_TP2_PEER_BOUNDARY", "WW_TP2_PEER_DMA", "WW_TP2_PREFILL", "WW_TP2_SHARD_FROM_FULL", "WW_TP2_STAGE_WEIGHTS",
    "WW_TP_DENSE", "WW_TP_DENSE_BF16_WIRE", "WW_TREE_LOWCONF", "WW_TREE_PROBE", "WW_WARMUP", "WW_WARMUP_DECODE",
    "WW_WARMUP_TRIM", "WW_WHOLE_GROUPS", "WW_WIDE_STAGE", "WW_XFER_COLLECT", "WW_Y_BF16",
];

/// `WW_*` names that never configure the engine but legitimately sit in its environment: the setup
/// variables only Compose, the build and `tools/ww` read (tools/configuration.toml `[setup]`, the
/// rest of that section is in FLAGS or UNREAD), and the benchmark harness and tool variables
/// (benchmarks/harness/README.md, tools/ww_env.sh). Names ending in `_` are prefixes.
pub(crate) static EXTERNAL: &[&str] = &[
    // [setup] names not in FLAGS / UNREAD.
    "WW_ENV_FILE", "WW_EXTRA_COMPOSE", "WW_TARGET_CPU", "WW_VERSION",
    // Harness and tools.
    "WW_BASE", "WW_BENCH_", "WW_BUILD_", "WW_GDB_IMAGE", "WW_GPU_LOCK", "WW_GPU_LOCK_", "WW_IMAGE", "WW_MEASURE_", "WW_MEASURING_", "WW_MOCK_", "WW_OMP_", "WW_PI_",
    "WW_PROD_CONTAINER", "WW_PROD_REPO", "WW_REF_RECORD", "WW_RESTORE_CMD", "WW_RESTORE_OWNER", "WW_SESSION_DIR",
    "WW_TEST_SANDBOX",
    "WW_TEST_SANDBOX_",
];

/// A name with the engine's retired pre-rename prefix (`DS4_X`): reported as unknown, never read.
pub(crate) fn is_retired(name: &str) -> bool {
    name.len() > crate::env::RETIRED_PREFIX.len() && name.starts_with(crate::env::RETIRED_PREFIX)
}

fn is_external(name: &str) -> bool {
    EXTERNAL.iter().any(|e| if e.ends_with('_') { name.starts_with(e) } else { name == *e })
}

/// The `WW_*` names in `names` that no code reads and no deploy or harness file documents
/// (misspellings such as `WW_DECODE_FUZE`), and every name with the retired `DS4_` prefix (never
/// read since 2026-12-15, docs/names.md), sorted and unique.
pub(crate) fn unknown_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let mut out: Vec<String> = names
        .into_iter()
        .filter(|n| is_retired(n) || (n.starts_with(crate::env::PREFIX) && !is_known(n) && !is_external(n)))
        .map(str::to_string)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Word settings whose Rust readers do not refuse an unknown word: they read it as the default
/// silently (`WW_HOT_PIN`, `WW_HOST_PAGE_POLICY`, `WW_POOL_CLASSES`) or log once and turn the feature
/// off (`WW_MEMINFO_CACHE`). Production sets all four, so a typo used to change production without a
/// failed boot (env-parsing review, docs/notes/env-parsing-2026-12-13-review.md). The words are the
/// readers' own; "0" is the off value the readers already treat as unset (the workstation sets
/// `WW_POOL_CLASSES=0`). Sorted by name.
pub(crate) static CHOICES: &[(&str, &[&str])] = &[
    ("WW_HOST_PAGE_POLICY", &["keep", "cold", "drop"]),
    ("WW_HOT_PIN", &["0", "1", "2"]),
    ("WW_MEMINFO_CACHE", &["0", "1", "2"]),
    ("WW_POOL_CLASSES", &["0", "1", "2"]),
];

/// A view of the environment: the value of a name, `None` when unset.
pub(crate) type Lookup<'a> = &'a dyn Fn(&str) -> Option<String>;

/// Settings whose reader has its own strict parse, often over several names at once (a bound that
/// depends on another setting): the boot check runs that parse over the environment before the
/// model opens (code review API pass 2, N2). Before, `WW_FAULT_EXIT_SECONDS=30s` or
/// `WW_MAX_LIVE_SEQS=32x` failed only after the multi-minute load, and `restart: always` repeated
/// the load. A check runs when one of its `names` is set (empty included: the readers decide what
/// an empty value means); it reads any other name it needs through the lookup.
pub(crate) struct Parsed {
    pub names: &'static [&'static str],
    pub check: fn(Lookup) -> Result<(), String>,
}

fn anyhow_text<T>(r: anyhow::Result<T>) -> Result<(), String> {
    r.map(drop).map_err(|e| format!("{e:#}"))
}
fn var_result(var: Lookup, name: &str) -> Result<String, std::env::VarError> {
    var(name).ok_or(std::env::VarError::NotPresent)
}

pub(crate) static PARSED: &[Parsed] = &[
    // Read by `serve` after the model load (review pass 2, N2).
    Parsed { names: &["WW_FAULT_EXIT_SECONDS"], check: crate::api::boot_env::fault_exit },
    Parsed { names: &["WW_SHUTDOWN_DRAIN_S"], check: crate::api::boot_env::shutdown_drain },
    Parsed { names: &["WW_STEP_HANG_S"], check: crate::api::boot_env::step_hang },
    Parsed {
        names: &["WW_MAX_LIVE_SEQS", "WW_MAX_SEQS", "WW_SWAP_QUANTUM_STEPS"],
        check: crate::api::boot_env::sequence_limits,
    },
    Parsed { names: &["WW_PREFIX_WAIT_MS"], check: crate::api::boot_env::prefix_wait },
    Parsed { names: &["WW_SWAP_DISK_MIB", "WW_SWAP_RAM_MIB"], check: crate::api::boot_env::swap_budgets },
    // Read by `Startup::bind`, before the load; listed so every integer has one boot-time check.
    Parsed {
        names: &["WW_HTTP_HEADER_TIMEOUT_S", "WW_HTTP_IDLE_TIMEOUT_S", "WW_HTTP_MAX_CONNECTIONS", "WW_HTTP_WRITE_TIMEOUT_S"],
        check: crate::api::boot_env::http_limits,
    },
    // Read while the model opens (minutes into the load).
    Parsed {
        names: &["WW_DECODE_ARENA_IDLE_STEPS", "WW_DECODE_ARENA_MAX_SLICE_MIB", "WW_DECODE_ARENA_MIB"],
        check: |var| {
            let flag = || var_result(var, "WW_DECODE_ARENA");
            anyhow_text(crate::runtime::decode_arena::validate(
                flag(),
                var_result(var, "WW_DECODE_ARENA_MIB"),
                var_result(var, "WW_DECODE_ARENA_IDLE_STEPS"),
            ))?;
            anyhow_text(crate::runtime::decode_arena_v2::validate(
                flag(),
                var_result(var, "WW_DECODE_ARENA_MIB"),
                var_result(var, "WW_DECODE_ARENA_MAX_SLICE_MIB"),
            ))
        },
    },
    Parsed {
        names: &["WW_HOP_FUSION_ROWS", "WW_HOP_FUSION_STAGING_X_ROWS", "WW_HOP_FUSION_TIMEOUT_MS"],
        check: |var| {
            anyhow_text(crate::hop::parse_rows(var("WW_HOP_FUSION_ROWS").as_deref()))?;
            anyhow_text(crate::hop::parse_staging_x_rows(var("WW_HOP_FUSION_STAGING_X_ROWS").as_deref()))?;
            anyhow_text(crate::hop::parse_timeout_ms(var("WW_HOP_FUSION_TIMEOUT_MS").as_deref()))
        },
    },
    Parsed {
        names: &["WW_MEMINFO_CACHE_DRIFT_MIB", "WW_MEMINFO_CACHE_EVERY"],
        check: |var| {
            crate::moe::meminfo::parse_with(
                var("WW_MEMINFO_CACHE").as_deref(),
                var("WW_MEMINFO_CACHE_EVERY").as_deref(),
                var("WW_MEMINFO_CACHE_DRIFT_MIB").as_deref(),
                var("WW_MEMINFO_CACHE_VERIFY").as_deref(),
                var("WW_MEMINFO_CACHE_STRICT").as_deref(),
                var("WW_MEMINFO_CACHE_PREQUERY").as_deref(),
            )
            .map(drop)
        },
    },
    Parsed {
        names: &["WW_PEER_OUTPUT_RING", "WW_PEER_OUTPUT_RING_MAX_MIB"],
        check: |var| {
            crate::moe::peer_ring::parse(var("WW_PEER_OUTPUT_RING").as_deref(), var("WW_PEER_OUTPUT_RING_MAX_MIB").as_deref())
                .map(drop)
        },
    },
    Parsed {
        names: &["WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB", "WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS"],
        check: |var| {
            crate::runtime::prompt_release::parse(
                var("WW_PROMPT_BUFFER_RELEASE").as_deref(),
                var("WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB").as_deref(),
                var("WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS").as_deref(),
            )
            .map(drop)
        },
    },
    Parsed {
        names: &["WW_SCRATCH_RECOVERY_MARGIN_MIB"],
        check: |var| anyhow_text(crate::runtime::scratch_recovery_margin(var_result(var, "WW_SCRATCH_RECOVERY_MARGIN_MIB"))),
    },
    Parsed {
        names: &["WW_SPEC_K", "WW_SPEC_K_SOLO"],
        check: |var| {
            let multi = crate::model::spec_k_from(var).map_err(|e| format!("{e:#}"))?;
            anyhow_text(crate::model::spec_width::SpecWidth::parse(multi, var("WW_SPEC_K_SOLO").as_deref()))
        },
    },
    Parsed {
        names: &["WW_TP2_PRELOAD_LAYERS"],
        check: |var| {
            let tp2 = var("WW_TP2_PREFILL").as_deref() == Some("1");
            anyhow_text(crate::moe::encoder_preload_layers(var_result(var, "WW_TP2_PRELOAD_LAYERS"), tp2))
        },
    },
    Parsed {
        names: &["WW_TRANSIENT_POOL_MIB"],
        check: |var| anyhow_text(crate::runtime::transient_pool_limit(var_result(var, "WW_TRANSIENT_POOL_MIB"))),
    },
];

/// The refusals of the [`PARSED`] checks over `vars`.
pub(crate) fn parsed_refusals(vars: &[(String, String)]) -> Vec<String> {
    let lookup = |name: &str| vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
    PARSED
        .iter()
        .filter(|p| p.names.iter().any(|n| lookup(n).is_some()))
        .filter_map(|p| (p.check)(&lookup).err())
        .collect()
}

/// The refusal for one setting (`None` = valid or not checked here). Order: the runtime flag's
/// own validator (the one `POST /admin/flags` runs), then the integer table, then the 0/1 switches,
/// then the word settings of [`CHOICES`].
pub(crate) fn refusal(name: &str, value: &str) -> Option<String> {
    if value.is_empty() {
        return None;
    }
    if let Some(flag) = crate::runtime_flags::FLAGS.iter().find(|f| f.name == name) {
        return (!(flag.valid)(value)).then(|| crate::env::invalid(name, value, flag.accepts));
    }
    if let Some(spec) = crate::env::int_spec(name) {
        return spec.parse(value).err();
    }
    if BOOL01.binary_search(&name).is_ok() {
        return crate::env::parse_bool01(Some(value)).is_err().then(|| crate::env::invalid(name, value, "0 or 1"));
    }
    if let Some((_, words)) = CHOICES.iter().find(|(n, _)| *n == name) {
        return (!words.contains(&value)).then(|| crate::env::invalid(name, value, &words.join(", ")));
    }
    None
}

/// The boot verdict over `vars` (every `WW_*` name and value of the environment) and the native
/// check's refusal lines: `Ok(warnings)` or `Err(every refusal, one per line)`. `strict`
/// (`WW_STRICT_ENV=1`): unknown names are refusals instead of one warning line.
pub(crate) fn verdict(vars: &[(String, String)], native: &[String], strict: bool) -> Result<Vec<String>, String> {
    let mut errors: Vec<String> = vars.iter().filter_map(|(k, v)| refusal(k, v)).collect();
    // The readers' own parses (review pass 2, N2), once per check.
    errors.extend(parsed_refusals(vars));
    // The native table parses with its own functions; add what it refuses and Rust did not.
    for line in native {
        let name = line.split('=').next().unwrap_or_default();
        if !errors.iter().any(|e| e.split('=').next() == Some(name)) {
            errors.push(line.clone());
        }
    }
    let unknown = unknown_names(vars.iter().map(|(k, _)| k.as_str()));
    let mut warnings = Vec::new();
    if !unknown.is_empty() {
        // A retired-prefix name also names the variable that replaced it.
        let list = unknown
            .iter()
            .map(|n| match n.strip_prefix(crate::env::RETIRED_PREFIX) {
                Some(rest) => format!("{n} (retired prefix, use {}{rest})", crate::env::PREFIX),
                None => n.clone(),
            })
            .collect::<Vec<_>>()
            .join(", ");
        if strict {
            errors.push(format!("unknown WW_* names (WW_STRICT_ENV=1): {list}"));
        } else {
            warnings.push(format!(
                "env: warning: unknown WW_* names, ignored (a typo? WW_STRICT_ENV=1 makes this fatal): {list}"
            ));
        }
    }
    if errors.is_empty() {
        Ok(warnings)
    } else {
        Err(format!("invalid environment ({} setting(s)):\n  {}", errors.len(), errors.join("\n  ")))
    }
}

extern "C" {
    fn ds_env_native_check(out: *mut std::ffi::c_char, cap: i32) -> i32;
}

/// The native table's refusals for the process environment (native/env_check.cu).
fn native_refusals() -> Vec<String> {
    let mut buf = vec![0u8; 16 << 10];
    let n = unsafe { ds_env_native_check(buf.as_mut_ptr().cast(), buf.len() as i32) };
    if n == 0 {
        return Vec::new();
    }
    let text = std::ffi::CStr::from_bytes_until_nul(&buf).map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    text.lines().map(str::to_string).collect()
}

/// Boot step (src/main.rs, after the CLI flags are exported, before the model opens): validate every
/// `WW_*` setting of the process environment and report every `DS4_*` name (the retired prefix) as
/// unknown. `Ok` carries warning lines to log; `Err` fails the boot.
pub(crate) fn check_boot(strict: bool) -> Result<Vec<String>, String> {
    let mut vars = Vec::new();
    for (k, v) in std::env::vars_os() {
        let Ok(k) = k.into_string() else { continue };
        if !k.starts_with(crate::env::PREFIX) && !is_retired(&k) {
            continue;
        }
        match v.into_string() {
            Ok(v) => vars.push((k, v)),
            Err(_) => return Err(format!("{k}: the value is not valid UTF-8")),
        }
    }
    vars.sort();
    verdict(&vars, &native_refusals(), strict)
}

#[cfg(test)]
mod tests;
