<!-- status: open
conclusion: Rule "new flags are runtime-switchable by default"; audit of every boot-only WW_* flag ranked by how often brackets varied it; 15 more flags switchable through /admin/flags (confidence policy and its solo side, round trace, idle tool prefill cap, the six lookup knobs, head-parallel prefill and mixed, shared-prefix switch / window / floor), 57 in total; arm-scoped warm-bracket phases, the one-task plan1 identity fixture and `warm_bracket.py flip` for held engines. CPU-tested; GPU identity checks run in session J for the policy, lookup, consensus, repetition, trace, idle-cap and share window/floor flips (one boot at non-production values flipped to production: planning hash and decode steps = cold production boot); head-parallel and share on/off flips pending.
link: ../../benchmarks/harness/README.md#runtime-arm-vs-boot-arm
-->
# Runtime flags, round 2 (2026-12-11)

Branch `feature/runtime-flags` (from main `1987e916`). CPU-only work; the GPU identity checks are listed in §6.

**Rule (user, 2026-12-11).** "We should always be adding runtime flags to reduce testing time." Every engine flag that
brackets test must be switchable through `/admin/flags`, so a warm bracket flips it on one primed engine (~3 min per
arm) instead of booting cold per arm (~10–45 min per arm). Written down in [CONTRIBUTING.md](../../CONTRIBUTING.md)
("Runtime flags") and in the header of `tools/configuration.toml`: new flags are runtime-switchable by default, and a
boot-only flag states its reason in its `note`.

**Summary.**
- Before: 42 switchable flags (`FLAGS` in `src/runtime_flags.rs`), 306 boot-only of 348 engine flags.
- Newly switchable: 15 (§2). Now 57 switchable, 291 boot-only.
- Still boot-only among the frequently varied: `WW_PREFIX_GRID` (snapshot namespace), `WW_SPEC_K` / `WW_SPEC_K_SOLO`
  / `WW_DRAFTER` (sized landings and buffers), `WW_PROMPT_ORDER`, `WW_FULL_TAIL_ROWS`, `WW_O_BF16`, `WW_TP2_ASYNC_PEER`,
  `WW_RESIDENT_NOWAIT`, `WW_MOE_STATS`; reasons in §1.
- Harness: arm-scoped phases (`NAME@plan1:...`, `C@plan1`), the `plan1` phase (one planning task, hash = identity),
  `warm_bracket.py flip` for an engine held with `HOLD=1` (§4).

## 1. Audit

Ranking: number of files among `benchmarks/harness/plans/*.md`, `benchmarks/reports/*.md` and
`benchmarks/experiment-ledger.md` that name the flag (total mentions in brackets), counted on `1987e916`. The arms
behind these mentions needed a cold boot each because the flag was boot-only.

### 1.1 Frequently varied flags

| Flag | Files (mentions) | Before | Feasible at runtime? | Done here |
|---|---|---|---|---|
| `WW_PREFIX_GRID` | 7 (17) | boot | **no**: the prefix tier's namespace (`namespace_with(root, chunk, grid)`) and the `g1-` disk file prefix are fixed when the tier opens; the key does not change with a flip, so a flipped engine would restore snapshots stored under the other rule. Would need a per-request namespace. | no |
| `WW_SPEC_PROBE` | 6 (18) | boot | yes-with-condition: per-session probe steps and the probe's first-use buffers; would need `idle_only`. Diagnostic only. Candidate for the next round. | no |
| `WW_CONFIDENCE_TRACE` | 5 (10) | boot | yes, idle only: trace ids are given at admission (`round_trace::next_session`); every other read is per step | **yes** (idle only) |
| `WW_HEAD_PARALLEL_MIXED` | 4 (24) | boot | yes: read per prompt layer (`prompt_order::head_parallel_mixed`); both paths write the same KV layout and production already alternated between them by step (mixed = 0 before 2026-12-11) | **yes** |
| `WW_PREFIX_SHARE` | 4 (16) | boot | yes-with-condition: not in the snapshot key (shares publish under the grid namespace's own keys, `namespace_with` has no share input); share keys are computed at admission and follows/pins live across steps, so the switch is idle only; turning it on is refused where the boot's share would be inert | **yes** (idle only, refused where inert) |
| `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` | 4 (7) | boot | yes: read once per finished turn (`Model::finished_tool`); a pending replay keeps going | **yes** |
| `WW_CONFIDENCE_POLICY` | 4 (6) | boot | yes: the gate is rebuilt per draft call (`Gate::configured`); the policy is host data with no device state | **yes** |
| `WW_SPEC_K` | 3 (7) | boot | **no**: hop-fusion landings are sized at boot by `row_bound(max_seqs, K, K_solo)`, drafter buffers by `SpecWidth::max()`, warm-up shapes by both (2026-12-07 note, B5) | no |
| `WW_O_BF16` | 3 (7) | boot | **no**: element type of the attention output buffers that outlive a launch (B7) | no |
| `WW_FULL_TAIL_ROWS` | 3 (7) | boot | **no**: the expert path depends on the rows left, which enters the prefix identity argument (`prefix::grid::inert_reason`); a flip would mix snapshots produced on different paths (B4) | no |
| `WW_HEAD_PARALLEL_PREFILL` | 3 (7) | boot | yes: read per prompt layer; on only where the boot staged split weights (`head_parallel_ready`) | **yes** |
| `WW_DRAFTER` | 3 (6) | boot | **no**: which drafter model is loaded (weights, buffers) (B5) | no |
| `WW_SPEC_K_SOLO` | 3 (5) | boot | **no**: as `WW_SPEC_K` (landing row bound) | no |
| `WW_PROMPT_ORDER` | 3 (4) | boot | yes-with-condition (not done): `prompt_order::Scheduler` keeps per-order streak state and `WW_PREFIX_PENDING_PIN` defaults from it; would need idle only and a scheduler rebuild | no |
| `WW_TP2_ASYNC_PEER` | 2 (16) | boot | **no**: async TP2 peer prefill uses events/streams created at boot and was the Xid 31 trigger (ledger rounds 35–42); off for good | no |
| `WW_MOE_STATS` | 2 (15) | boot | **no**: vetoes `WW_RESIDENT_NOWAIT` in `decode_moe_path` (decided once) and is stored in the MoE config at open (B3) | no |
| `WW_RESIDENT_NOWAIT` | 2 (11) | boot | **no**: decode path set up and audited at boot (arena v2 allow-list, B3) | no |
| `WW_TP_DENSE`, `WW_Q_BF16`, `WW_COLD_PLAN`, `WW_PREFIX_RAM_MIB`, `WW_PREFIX_DIR`, `WW_METRICS_GPU`, `WW_NVTX`, `WW_PIPELINE_PREFILL`, `WW_DECODE_ARENA_POISON` | 2 each | boot | **no**: TP dense path and its streams (B3), stored precision (B7), placement plan loaded at boot, tier sizes and paths (B6), GPU sampler thread (B2), NVTX needs a profiled boot (B9), prompt path / identity argument (B4), poison host memory (B9) | no |
| `WW_PROMPT_LOOKUP`, `WW_LOOKUP_K`, `WW_ADAPTIVE_LOOKUP`, `WW_OUTPUT_LOOKUP`, `WW_C1_OUTPUT_CONSENSUS`, `WW_EXTEND_REPETITION` | 2 (6) for `WW_OUTPUT_LOOKUP`, 1 (4) for `WW_LOOKUP_K`; the [app lookup A/B plan](../../benchmarks/harness/plans/app-lookup-ab.md) needs all of them | boot | yes-with-condition: the configuration is copied into each request at admission (`PromptLookup::new`); lookup on and widths above the boot's are refused (the warm-up verified only the boot's widths, the consensus tables exist only on a lookup boot) | **yes** |
| `WW_CONFIDENCE_POLICY_SOLO` | 2 (2) | boot | yes: as the policy | **yes** |
| `WW_PREFIX_SHARE_WINDOW_MS`, `WW_PREFIX_SHARE_MIN_TOKENS` | 2 (3), 1 (2) | boot | yes: read by the share planner once per step | **yes** |
| `WW_SPEC_SAMPLING`, `_DRAFT_TEMP`, `_ADAPTIVE_TAU`, `WW_SPEC_ACCEPT`, `_EPS`, `_DELTA`, `WW_THINK_STYLE`, `WW_THINKING_TEMPERATURE`, `WW_STEP_TIMING` | | already switchable | | — |

### 1.2 Every boot-only flag, by group

All 291 boot-only flags after this round (`tools/configuration.toml` group). The reason classes B1–B10 are those of
the [2026-12-07 note](runtime-flags-2026-12-07.md) §4 (B1 sizes/allocates persistent state, B2 streams/threads/contexts,
B3 path set up or audited at boot, B4 prompt path and prefix namespace, B5 drafter and speculation widths, B6
serving/storage/boot procedure, B7 stored precision, B8 dispatch-like but not audited, B9 diagnostics, B10 test
fixtures); the B8 list there is the pool of candidates for the next extension.

| Group | Count | Main reason | Flags |
|---|---|---|---|
| attention | 23 | B3/B7/B8, B4 for the prompt indexer | `WW_BATCH_TOPK`, `WW_CP_INDEX`, `WW_CP_INDEX_BACKOFF`, `WW_CP_INDEX_BLOCK`, `WW_CP_INDEX_MIN_ROWS`, `WW_DECODE_DEVICE_PAIRS`, `WW_DECODE_TP`, `WW_FAST_ATTN`, `WW_GPU_COMPRESS`, `WW_GPU_INDEX`, `WW_GROUP_ATTN`, `WW_GROUP_ROT`, `WW_GROUP_WIN`, `WW_O_BF16`, `WW_PACKED_INDEX`, `WW_PREFILL_BATCHED_MQA`, `WW_PREFILL_INDEX_FP8`, `WW_PREFILL_INDEX_MMA`, `WW_PREFILL_SAMPLED_TOPK`, `WW_PROMPT_INDEX_V2`, `WW_PROMPT_INDEX_V2_MIB`, `WW_Q_BF16`, `WW_TP2_INDEX` |
| build | 3 | not runtime variables (build script) | `WW_CUDA_ARCH`, `WW_FLASHINFER_DIR`, `WW_RECIPE_DIR` |
| decode | 58 | B1/B2/B3 (expert cache, homes, CPU experts, graphs, owner split), B8 for the kernel choices | `WW_COLD_PLAN`, `WW_COLD_UPLOAD_PINNED`, `WW_CPU_EXPERTS`, `WW_CPU_EXPERTS_CPUS`, `WW_CPU_EXPERTS_LIB`, `WW_CPU_EXPERTS_MAX_T`, `WW_CPU_EXPERTS_PREC`, `WW_CPU_PROMOTE`, `WW_DECODE_FULL_DENSE`, `WW_DECODE_GRAPH`, `WW_DECODE_GRAPH_BUCKETS`, `WW_DECODE_GRAPH_MAX`, `WW_DECODE_PIPELINE`, `WW_DEFER_FINISH`, `WW_DOT_TILE`, `WW_ENGRAM_MLOCK`, `WW_ENGRAM_RANDOM_READ`, `WW_EVICT_RANK_FIRST`, `WW_EXPERT_EVICTION`, `WW_EXPERT_PARALLEL`, `WW_FAST_BUILD`, `WW_FAST_RMS`, `WW_FETCH_SPLIT`, `WW_FUSED_GEMV`, `WW_FUSE_RESIDUAL`, `WW_GPU_DISPATCH`, `WW_GPU_EMBED`, `WW_GPU_SLOT_TABLE`, `WW_HC_SIDE_STREAM`, `WW_HOME`, `WW_HOMES`, `WW_HOMES_MERGE`, `WW_HOMES_THREADS`, `WW_HOT_PIN`, `WW_LAZY_CAPACITY`, `WW_MMA_HEAD`, `WW_MOE_CACHE_GIB`, `WW_MOE_CUDA_GRAPH`, `WW_MOE_FUSED`, `WW_MOE_INLINE_METADATA`, `WW_MOE_INLINE_WIDE`, `WW_MOE_OVERLAP_ROUTER`, `WW_MOE_PACKED_DECODE`, `WW_MOE_PACKED_UPLOAD`, `WW_OWNER_DIV`, `WW_OWNER_INVERT`, `WW_PACKED_DENSE`, `WW_PIN_DRAFTS`, `WW_PREFETCH`, `WW_PREFETCH_MAX`, `WW_PREFILL_SHARD_MIN_REMAINING`, `WW_PREFILL_SHARD_SHARE`, `WW_RESIDENT_NOWAIT`, `WW_RES_ACQUIRE_LITE`, `WW_SLOT_TABLE_BATCH`, `WW_SYNC_FREE`, `WW_TP_DENSE`, `WW_Y_BF16` |
| draft | 10 | B5 (drafter model, widths, budget allocators' boot exclusivity); `WW_SPEC_PROBE` / `WW_TREE_PROBE` diagnostics | `WW_ADAPTIVE_DRAFT_BUDGET`, `WW_BATCH_DRAFT`, `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`, `WW_DRAFTER`, `WW_DRAFT_BATCH_SELECT`, `WW_EXPERT_PARALLEL_DRAFT`, `WW_SPEC_K`, `WW_SPEC_K_SOLO`, `WW_SPEC_PROBE`, `WW_TREE_PROBE` |
| memory | 38 | B1 (arenas, pools, reclaim, headroom) | `WW_ASYNC_TRANSIENTS`, `WW_CUBLAS_WORKSPACE_MIB`, `WW_DECODE_ARENA`, `WW_DECODE_ARENA_IDLE_STEPS`, `WW_DECODE_ARENA_MAX_SLICE_MIB`, `WW_DECODE_ARENA_MIB`, `WW_FREE_ALL_DEVICES`, `WW_FREE_BATCH`, `WW_FREE_BATCH_SPIN_US`, `WW_FULL_RECLAIM`, `WW_HOST_PAGE_POLICY`, `WW_MEMINFO_CACHE`, `WW_MEMINFO_CACHE_DRIFT_MIB`, `WW_MEMINFO_CACHE_EVERY`, `WW_MEMINFO_CACHE_PREQUERY`, `WW_MEMINFO_CACHE_STRICT`, `WW_MOE_CACHED_CAPACITY`, `WW_MOE_HEADROOM_MIB`, `WW_PEER_PAGES_MIB`, `WW_POOL_CLASSES`, `WW_POOL_EVICT`, `WW_POOL_SLACK_FREE`, `WW_POOL_TRIM`, `WW_PROMPT_BUFFER_RELEASE`, `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`, `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS`, `WW_RANK_DROP`, `WW_RANK_RECLAIM`, `WW_RECLAIM_LARGE_FIRST`, `WW_RECLAIM_MIN_MIB`, `WW_RESERVE_ON_FAIL`, `WW_SCRATCH_PREFLIGHT`, `WW_SCRATCH_RECOVERY_MARGIN_MIB`, `WW_SLOT_ASYNC_ALLOC`, `WW_SLOT_FREE_ALL`, `WW_SLOT_POOL_INTERNAL_DEPS`, `WW_TRANSIENT_POOL_MIB`, `WW_WARMUP_TRIM` |
| observability | 35 | B9 (several allocate or synchronize; none needed for an A/B) | `WW_ACT_TRACE`, `WW_ADAPTIVE_DRAFT_BUDGET_TRACE`, `WW_ALLOC_TRACE`, `WW_BUFFER_FILL`, `WW_BUILD_REVISION`, `WW_DEBUG_SYNC`, `WW_DECODE_ARENA_POISON`, `WW_DECODE_GRAPH_STRICT`, `WW_DECODE_GRAPH_TRACE`, `WW_DECODE_GRAPH_VERIFY`, `WW_DECODE_PHASE_WINDOW`, `WW_EXPERT_STATS`, `WW_GPU_DISPATCH_SYNC`, `WW_GPU_DISPATCH_VERIFY`, `WW_HOME_TRACE`, `WW_HOT_VERIFY`, `WW_IMAGE_TAG`, `WW_LOOKAHEAD_PROBE`, `WW_MEMINFO_CACHE_VERIFY`, `WW_METRICS_CLIENT_TAG`, `WW_METRICS_GPU`, `WW_METRICS_REQUESTS`, `WW_MOE_CUDA_GRAPH_TRACE`, `WW_MOE_STATS`, `WW_NVTX`, `WW_PREFILL_TIMING`, `WW_PREFIX_OVERLAP`, `WW_RELEASE_TRACE`, `WW_RESERVE_LOG`, `WW_RESIDENCY_CENSUS`, `WW_ROUTER_VERIFY`, `WW_SCRATCH_RECOVERY_TRACE`, `WW_SHARD_VERIFY`, `WW_SLOT_TABLE_VERIFY`, `WW_TIMING_RESTORES` |
| prefill | 44 | B4 (prefix-store identity argument and namespace, state carried across chunks, TP2 staging) | `WW_COLD_CTAS`, `WW_COLD_PROMPT`, `WW_COLD_RING`, `WW_EARLY_STAGE`, `WW_EXPERT_PREAD`, `WW_FLASHINFER_PREFILL`, `WW_FLASH_ROT`, `WW_FULL_PREAD`, `WW_FULL_TAIL_ROWS`, `WW_FUSED_FINISH`, `WW_GPU_PROMPT_DESC`, `WW_GPU_ROUTER`, `WW_GPU_ROUTER_FULL`, `WW_H_BF16`, `WW_OVERLAP_PREFILL_ENGRAM`, `WW_PARALLEL_PREFILL_ROUTER`, `WW_PIPELINE_PREFILL`, `WW_PREFILL_BLAS`, `WW_PREFILL_BOUNDED_REPLAY`, `WW_PREFILL_DECODER_PRUNE`, `WW_PREFILL_GPU_POOL_PAIRS`, `WW_PREFILL_LT`, `WW_PREFILL_MX_TILES`, `WW_PREFILL_ROUTER_BOUNDS`, `WW_PROMPT_GROUPS`, `WW_PROMPT_LANES`, `WW_PROMPT_ORDER`, `WW_PROMPT_PEER_WORK`, `WW_PROMPT_THREADS`, `WW_RECIPE_ASYNC_META`, `WW_RECIPE_PREFILL`, `WW_REUSE_QUANT`, `WW_STAGE_FULL`, `WW_TP2_GROUP_ROWS`, `WW_TP2_HITS_FIRST`, `WW_TP2_MIN_ROWS`, `WW_TP2_PARALLEL_STAGE`, `WW_TP2_PREFILL`, `WW_TP2_PREFILL_EXPERT_GIB`, `WW_TP2_PRELOAD_LAYERS`, `WW_TP2_SHARD_FROM_FULL`, `WW_TP2_STAGE_WEIGHTS`, `WW_WHOLE_GROUPS`, `WW_WIDE_STAGE` |
| prefix | 9 | B4/B6 (namespace, tier sizes and paths) | `WW_PREFIX_DIR`, `WW_PREFIX_DISK_MIB`, `WW_PREFIX_GRID`, `WW_PREFIX_PENDING_PIN`, `WW_PREFIX_RAM_MIB`, `WW_PREFIX_STORE_ASYNC`, `WW_SWAP_DIR`, `WW_SWAP_DISK_MIB`, `WW_SWAP_RAM_MIB` |
| server | 13 | B6 (identity, limits, warm-up; `WW_ADMIN_FLAGS` arms the endpoint itself) | `WW_ADMIN_FLAGS`, `WW_AGENT_TEXT_CACHE`, `WW_API_KEY`, `WW_DEFAULT_MAX_TOKENS`, `WW_DROP_UNSUPPORTED_TOOLS`, `WW_MAX_LIVE_SEQS`, `WW_MAX_SEQS`, `WW_MODEL_ALIASES`, `WW_MODEL_ID`, `WW_PREFIX_WAIT_MS`, `WW_SWAP_QUANTUM_STEPS`, `WW_WARMUP`, `WW_WARMUP_DECODE` |
| test | 23 | B10 | `WW_BENCH_ATTN`, `WW_DECODE_GRAPH_INJECT_FAIL`, `WW_HOP_STAGE0_BATCHES`, `WW_HOP_STAGE0_CHECK_STRIDE`, `WW_HOP_STAGE0_JSON`, `WW_HOP_STAGE0_ROUNDS`, `WW_HOP_STAGE0_SIZES`, `WW_HOP_STAGE0_STRESS_HOPS`, `WW_HOP_STAGE0_TIMEOUT_MS`, `WW_LANES_TEST_CHUNK`, `WW_LANES_TEST_CHUNKS`, `WW_LANES_TEST_DECODE`, `WW_LANES_TEST_WARM`, `WW_PACK`, `WW_RENDER_IN`, `WW_RENDER_OUT`, `WW_TEST_ATTN_HEADS`, `WW_TEST_CUDA_DEVICE`, `WW_TEST_DEVICE`, `WW_TEST_DEVICES`, `WW_TEST_PACK`, `WW_TEST_PEER`, `WW_TEST_REQUIRE_PEER_DMA` |
| transfer | 35 | B1/B2/B3 (landings, rings, peer pages, copy streams, hop-fusion channels) | `WW_COLLECT_SLICES`, `WW_DECODE_PEER_MOVE`, `WW_EARLY_STAGING`, `WW_ENGRAM_RETURN_SLICED`, `WW_ENGRAM_RETURN_SLICES`, `WW_EXPERT_STAGED`, `WW_HALF_COLLECT`, `WW_HALF_STAGE`, `WW_HALVES_CONCURRENT`, `WW_HOP_FUSION`, `WW_HOP_FUSION_COLLECT`, `WW_HOP_FUSION_MODE`, `WW_HOP_FUSION_ROWS`, `WW_HOP_FUSION_STAGING`, `WW_HOP_FUSION_STAGING_X_ROWS`, `WW_HOP_FUSION_TIMEOUT_MS`, `WW_HOP_FUSION_TP_INPUT`, `WW_HOP_FUSION_TP_RETURN`, `WW_MOVE_BF16`, `WW_PEER_OUTPUT_RING`, `WW_PEER_OUTPUT_RING_MAX_MIB`, `WW_PEER_PAGES`, `WW_PEER_REDUCE`, `WW_PINNED_H2D`, `WW_PREFILL_COPY_HIDE`, `WW_PREFILL_COPY_HIDE_SLICES`, `WW_STAGE_STREAM`, `WW_TP2_ASYNC_PEER`, `WW_TP2_PACKED_INPUT`, `WW_TP2_PEER_BOUNDARY`, `WW_TP2_PEER_DMA`, `WW_TP_DENSE_BF16_WIRE`, `WW_UPLOAD_STREAM`, `WW_WOB_SLICES`, `WW_XFER_COLLECT` |

## 2. The 15 new runtime flags

The mechanism is the 2026-12-07 one unchanged: an `Override` cell per reader, written only by `Store::service` at the
top of the scheduler loop (between engine calls), validated by the same parser the boot reader uses, reset restores the
boot path. Generation, `/metrics`, `WW_ADMIN_FLAGS` gating (open servers need `WW_ADMIN_FLAGS=1`) and the 400/409 error
shapes are unchanged.

| Flag | Effect of a flip | Takes effect | Identity argument |
|---|---|---|---|
| `WW_CONFIDENCE_POLICY` | The gate policy (SOLO/MULTI) | next decode step (`Gate::configured` per draft call) | The merged values (override or environment per flag) go through `policy::resolve`, the function the boot `load` now calls, so a runtime value is the configuration a boot with it parses. Published as a leaked `&'static Configured` (one small allocation per flip). Empty = unset. |
| `WW_CONFIDENCE_POLICY_SOLO` | The solo side | next decode step | as above; merged with the policy exactly as at boot (`from_env_values`) |
| `WW_CONFIDENCE_TRACE` | `draft-confidence` lines and kept curves | next admitted session (idle only: 409 while sessions are resident or waiting) | same reader values; ids are given at admission, so a session is traced whole or not at all |
| `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` | Longest session whose finished turn is prefilled while the client runs a tool | next finished turn | clamped to the max context like the boot value; 0..=524288 |
| `WW_PROMPT_LOOKUP` | Lookup drafting on/off | next admitted request (a request keeps its admission configuration) | `prompt_lookup::current` re-runs the boot parse (`knobs` + `assemble`) on the merged values; 1 refused on a boot without lookup |
| `WW_LOOKUP_K` | Widest lookup proposal | next admitted request | as above; refused above the boot's value (the warm-up verified lookup widths up to it; wider verifications take the event path anyway, but their first-use cost and VRAM peak were not seen at boot) |
| `WW_ADAPTIVE_LOOKUP`, `WW_OUTPUT_LOOKUP`, `WW_C1_OUTPUT_CONSENSUS`, `WW_EXTEND_REPETITION` | Proposal sizing, output lookup mode, single-client consensus, two-period extension | next admitted request | as above; the consensus tables are built once on a lookup boot and shared (a Config always held them when it used them) |
| `WW_HEAD_PARALLEL_PREFILL` | Head-parallel prompt attention | next prompt chunk (read per prompt layer; a chunk is one engine call) | both paths write the same KV layout; production has run both inside one prompt since round 7 |
| `WW_HEAD_PARALLEL_MIXED` | The split also in steps with decoders | next prompt chunk | empty = the prompt order's default (`parse_mixed(None, order)`), as unset at boot |
| `WW_PREFIX_SHARE` | Shared-prefix dedup on/off | next admitted request (idle only) | `prefix_share::effective` re-runs the boot `parse` on the merged values; never on a boot where share is inert (refused with the boot's `inert_reason`); off releases any share pin at the next step |
| `WW_PREFIX_SHARE_WINDOW_MS`, `WW_PREFIX_SHARE_MIN_TOKENS` | Follower wait window, least shared extent | next step (share planner) | empty floor = one chunk, as at boot |

Cross-flag refusals (400, `runtime_flags::condition_refusal`, run on the merged view after the arena audit): a policy
on a boot with a budget allocator; lookup on or wider than the boot's; share on where inert.

`WW_PREFIX_GRID` stays boot-only (§1.1): flipping it would need the snapshot key to change with it.

## 3. Tests (CPU)

`src/runtime_flags/tests.rs`:
- `confidence_policy_switches_at_runtime_as_a_boot_would_parse_it`: production policy, solo override, policy unset,
  both unset, invalid values (400 text), reset; each compared with `policy::resolve` (the boot parse).
- `trace_and_share_switches_are_idle_only`: 409 path for both while busy; trace on when idle, reset.
- `idle_tool_prefill_limit_switches_at_runtime`, `head_parallel_gates_switch_at_runtime`,
  `prefix_share_settings_merge_at_runtime`, `conditions_refuse_unreachable_combinations`.
- Registry tests extended: every new flag's accepted and refused values, encodings, every new cell unset without a
  change.

`src/prompt_lookup.rs`: `runtime_lookup_overrides_equal_a_boot_with_the_same_values` (seven arms including the flip
back to the production values).

`tests/test_warm_bracket.py`: arm-scoped phase grammar and errors, a mock session with `@plan1` arms (only their
phases run, plan1 hash difference invalidates the arm), `flip` on a mock engine.

Results (CPU, rebased on main `5b4c91e0`): `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`
610 + 14 passed, 0 failed (111 + 1 ignored), no new warnings; `python3 -m unittest discover -s tests` 268 OK (5
skipped); `gen_configuration.py --check`, `gen_override.py --check`, `check_links.py`, `check_names.py`,
`env_rename.py --check` clean.

## 4. Harness

The mechanism existed (warm bracket arms are runtime flag sets; `HOLD=1` keeps the engine up). Completed here:
- **Arm-scoped phases** `NAME@P1+P2:FLAG=VAL` and `C@P1`: an arm runs only its phases (a subset of `PHASES`, so the
  primes exist); the plan warns when a scoped arm's controls do not run its phases.
- **`plan1` phase**: one planning task of the app fixture (`app_build.py --tasks <first planning id>`, C1, greedy),
  identity vs the session's `prime-plan1` pass; a hash difference invalidates the arm; verdict metric plan1 tok/s.
- **`warm_bracket.py flip ARM`**: the same arm grammar on a serving (held) engine: drain, reset, set, verify.
- README "Runtime arm vs boot arm" states the rule and when to skip guards.

## 5. Boot-only candidates for the next round

`WW_SPEC_PROBE` (idle only), `WW_PROMPT_ORDER` (idle only, scheduler rebuild), the B8 kernel-choice list of the
2026-12-07 note.

## 6. GPU identity checks

**Session J (2026-12-11, [report](../../benchmarks/reports/session-j-20261211.md#runtime-flag-identity-checks-runtime-flags-note-6)).**
One boot ran every flag below at a non-production value (`WW_CONFIDENCE_POLICY=none`, `_SOLO=cap:3`,
`WW_ADAPTIVE_LOOKUP=0`, `WW_OUTPUT_LOOKUP=0`, `WW_C1_OUTPUT_CONSENSUS=0`, `WW_EXTEND_REPETITION=0`,
`WW_CONFIDENCE_TRACE=1`, `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=0`, share window 500 / floor 24,576). It then ran a planning
half with `WW_LOOKUP_K=32 WW_PROMPT_LOOKUP=0` flipped at runtime, and then flipped everything to the production values
together.

| Check | Result |
|---|---|
| Planning greedy hash after the flip | = a cold production boot |
| Decode steps after the flip | = a cold production boot: 5,973 / 6,728 |
| Before the flip | 3.05 / 2.91 tokens per step, against production's 3.75 / 3.35: the non-production values were in effect |
| `WW_PROMPT_LOOKUP` 0 → 1 | refused by design on a lookup-off boot; verified as 1 → 0 → 1 |
| Idle-cap and share window/floor flips | verified as output and steps only: their paths do not run at C1 with a 40k history |
| `WW_PREFIX_TURN_STEPS` 0 → 1 | 409 while busy; idle flip = a cold flag-on boot (2/2) |
| `WW_HEAD_PARALLEL_PREFILL` / `_MIXED` 1 → 0 → 1 ([session K](../../benchmarks/reports/session-k-20261211.md)) | 0 took effect (0 head-parallel layers on 14/14 prompt chunks over 128 rows, 20 before and after); after the reset to 1, a fresh C3 first pass has the boot's sha on every request with the same prompt path (5/5) |
| `WW_PREFIX_SHARE` 1 → 0 → 1 (session K) | accepted and read back; inert on that fixture (no shared extent) |

**Still pending:** the share flip on a fixture where it acts (session G's), and the r82 digests after the head-parallel flips.

Original list:

For each new flag: boot with the flag at a non-production value, prime, flip it to the production value on the held
engine (`warm_bracket.py flip`), and compare with a cold boot at the production value:
- r82 digests and the six-stream prime hashes (`PRIME_REF`), coding rows `A1`;
- the planning greedy hash (`plan1` and the full `--tasks planning` set) and the app fixture hashes;
- for the share flags: the session G fixture (six concurrent cold 25.6k edits; hashes and share counters);
- for `WW_HEAD_PARALLEL_*`: the needle phase and a fresh-prompt TTFT during decode;
- for `WW_IDLE_TOOL_PREFILL_MAX_TOKENS`: the session F crossing-turn TTFT and `idle_tool_prefill_tokens`.
Policy flips: `WW_CONFIDENCE_POLICY` from `none` to production; `WW_CONFIDENCE_POLICY_SOLO` cap:3 → unset. Lookup:
`WW_ADAPTIVE_LOOKUP` 0 → 1, `WW_LOOKUP_K` 32 → 128 on a K=128 boot, `WW_OUTPUT_LOOKUP` 0 → repeated.
