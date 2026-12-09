# Runtime-switchable dispatch flags (2026-12-07)

Branch `feature/runtime-flags` (from `candidate/r77`, c6fc3be). Written as CPU-only work; the endpoint has since been GPU-exercised: r77 warm brackets ([r77 report](../benchmarks/reports/r77-warm-kernels-20261207.md)), the r79 `WW_ADMIN_FLAGS=0` boot (AOFF, [r79 report](../benchmarks/reports/r79-exactness-v3-20261208.md)) and validation boot 1 of the `WW_*` rename ([report](../benchmarks/reports/ww-env-validation-20261209.md)).

**Why.** An A/B arm costs 20–25 min because every flag change needs a fresh boot and a cold prime. Flags that only pick a kernel variant or a host policy at launch time can change between two decode steps on a warm server, so a bracket runs control / X1 / X2 / control on one boot. Everything that sizes, allocates or sets up state at boot stays boot-only.

**Summary.**
- 25 flags are switchable (class A, table in §3); 26 since `WW_FAST_ATTN_V3_MIN_ROWS` (§3, attention-core-v3 doc §14). 258 flags read by `src/` and `native/` stay boot-only (class B, §4). Counts at the time of writing; today `src/env_registry.rs` registers 318 `WW_*` names and `src/runtime_flags.rs` 26 switchable flags. `WW_CONFIDENCE_POLICY` / `WW_CONFIDENCE_POLICY_SOLO` (merged from main r76) stay boot-only; where a policy side applies, the threshold and batch-delta overrides have no effect (§3.1).
- Default path: each class-A reader keeps its old boot read (`OnceLock` / `static const`). In front of it sits one relaxed atomic load of an override cell, `NONE` until a runtime change. Without a change, the values are the environment's by construction, and kernels are unchanged.
- Changes are adopted only by the scheduler, on the inference thread, at the top of its loop: between engine calls. A change cannot land inside a step, a prompt chunk, an admission or a swap (§5).
- `/metrics` gains `runtime_flags_generation`, a `runtime_flags` block identical to `GET /admin/flags`, and a cumulative `step_timing` block for per-arm diffs (§2.4).

## 1. Endpoint spec

### `WW_ADMIN_FLAGS` (boot-only, default `1`)

| Value | Routes | Scheduler | `/metrics` |
|---|---|---|---|
| unset or `1` (default) | as below | adopts queued changes at each step boundary | `runtime_flags_enabled: true` |
| `0` | `GET/POST /admin/flags` and `POST /admin/flags/reset` are not routed: 404 for every method, like any unknown path (no auth check is reached, so the surface is absent rather than forbidden) | never armed: `Store::service` returns at once, `Store::submit` answers `Stopped` without queueing, no cell or native force cell is ever written | `runtime_flags_generation` stays 0, `runtime_flags_enabled: false`, the `runtime_flags` block still shows the boot values (read-only) |

Any other value fails the boot (`WW_ADMIN_FLAGS must be 0 or 1`). The boot log has one line either way: `runtime flags: admin endpoint enabled (WW_ADMIN_FLAGS=1: ...)` or `runtime flags: admin endpoint disabled (WW_ADMIN_FLAGS=0: /admin/flags absent, every flag fixed at its boot value)`. The flag is not in the registry (`switchable`), so `POST {"set": {"WW_ADMIN_FLAGS": ...}}` is refused as boot-only. 404 was chosen over 403 so that a disabled server exposes no admin surface at all. Names (since the `WW_*` prefix rename, docs/rename-white-whale-2026-12-09.md "Stage 1b"): GET and every answer report `WW_*` names; a POST may name a flag with the legacy prefix, which is normalised to its `WW_*` name (when one body names both spellings, the `WW_*` entry wins). `override.yml` passes it as a bare key (`gen_override.py` EXTRA). The warm bracket needs it enabled (`warm_bracket.py` names it in its error when `GET /admin/flags` fails). GPU check (r79, 2026-12-08, one boot of `tp2-r79-cand-20261208` with `0`): the disabled boot line, 404 on GET / POST `/admin/flags` and POST `/admin/flags/reset` with the key, `runtime_flags_enabled` false and generation 0 in `/metrics`, a chat request served, Xid unchanged (`benchmarks/results/agents/r79-20261208/AOFF.txt`).

Implementation: `runtime_flags::parse_admin_flags` / `admin_enabled`, `Store::with_enabled` / `enabled` (the process store is built with it), `api.rs` `admin_routes(router, enabled)`; `serve` validates the value and logs the line before warm-up.

All three routes sit behind the same key check as `/metrics` and the chat routes (`Authorization: Bearer <key>` or `x-api-key: <key>`, the `serve` API key; 401 otherwise).

### `GET /admin/flags`

```json
{"flags": {"WW_FAST_ATTN_V2": "1", "WW_FAST_ATTN_V3": "", ...},
 "switchable": ["WW_FAST_ATTN_V2", "WW_FAST_ATTN_V3", ...],
 "generation": 0}
```

`flags` holds the current effective value of every switchable flag as a string. `""` means unset. Before any change it is the environment at boot. `switchable` lists exactly the class-A flags; boot-only flags never appear. `generation` starts at 0 and increases by one per adopted request, including a reset.

### `POST /admin/flags`

Body `{"set": {"WW_X": "1", "WW_Y": ""}}`. `""` means unset: the reader applies its own parse of "no value", which is not necessarily the boot value.

| Status | When | Body |
|---|---|---|
| 200 | Adopted at a step boundary; the response is sent after adoption | `{"applied": {"WW_X": "1", "WW_Y": ""}, "generation": n, "quiesced": true}` |
| 400 | Invalid JSON, a body that is not `{"set": {...}}` with only that key, an empty `set`, an unknown name, a boot-only `WW_*` name ("... is not switchable at runtime (boot-only)"), a non-string value, a value outside the flag's documented set, a change the decode arena v2 audit would refuse, or any change while `WW_DECODE_GRAPH` / `WW_MOE_CUDA_GRAPH=1` is on | `{"error": "..."}`. Nothing is queued or applied. Validation covers the whole request first. |
| 409 | The request changes an `idle_only` flag while a session is resident or waiting | `{"error": "..."}`. Nothing of that request is applied. |
| 503 | The inference worker exited before adopting it | `{"error": "inference worker stopped"}` |

No current class-A flag is `idle_only` (§3: none needs an idle engine), so 409 does not happen with this registry. The mechanism and its tests exist for future entries.

**When the response returns.** Validation runs in the HTTP handler. The validated change goes into a queue, and the handler waits for the inference thread to adopt it. A busy scheduler adopts it at the top of its next loop pass, after the current step (or prompt chunk) returns. An idle scheduler is woken (`tokio::sync::Notify`, selected next to the job queue and the idle-prefill delay) and adopts it at once, without waiting for a step. Several queued requests are adopted in order, one generation each.

### `POST /admin/flags/reset`

No body. Restores every switchable flag to its boot value by clearing every override, so each reader is back on its untouched boot path. Response as for `POST /admin/flags` (200), with `applied` listing every switchable flag at its boot value. Afterwards `GET` equals the boot `GET` except for `generation`.

## 2. Generation semantics and observability

1. `generation` (u64) increments once per adopted request (set or reset), under the same lock that publishes the values. `GET`, the 200 response and the `/metrics` sample read value and generation together.
2. Each adoption logs one line: `runtime flags: generation=N applied: WW_X=1 WW_Y=<unset>` (or `reset to boot values: ...`).
3. The `step-timing` log line gets ` generation=N` appended once N > 0. The boot line is unchanged, and the harness regex `confidence_replay.py` `_STEP_TIMING` still matches. When the generation changes, the open 256-step window is dropped (as `reset` drops the warm-up window), so no window mixes two arms.
4. `/metrics`:
   - `runtime_flags_generation`: the current generation (always present).
   - `runtime_flags`: the `GET /admin/flags` object.
   - `runtime_flags_enabled`: `WW_ADMIN_FLAGS` (false = endpoints absent, generation fixed at 0; §1).
   - `step_timing`: `{"steps", "draft_ms_sum", "forward_ms_sum", "finish_ms_sum", "sessions_sum", "rows_sum", "draft_tokens_sum"}`. These are monotonic sums since serving started (the boot warm-up is excluded, `step_timing::reset`). They cover the same steps the log line averages: decode steps with two or more sessions while `WW_STEP_TIMING` is on. Diff two samples per arm; `forward_ms_sum / steps` over 256 steps equals the log line's `forward_ms`. The block appears while step timing is on, or once it has counted a step. `WW_STEP_TIMING` is itself switchable, so a bracket can turn it on for the measured arms only.
   - All other counters keep their meaning. They are cumulative across generations, and the harness splits them by diffing samples taken at the arm boundaries (read `runtime_flags_generation` with each sample).

**Harness note.** Each arm's first steps can pay first-use costs for a variant the boot warm-up did not run: lazy module loading, the `cudaFuncSetAttribute` of a multi-row scorer epilogue, first-use `cudaMalloc` of the epilogue counters and split-argmax candidate buffers. Run the arm's warm-up wave after the flip before measuring.

## 3. Class A: switchable per step

Common argument for every row:
- (a) The reader is consulted on the host at launch time (or per draft call). The new value takes effect at the first launch after adoption.
- (b) Writes happen only between engine calls (§5), so all launches of one step use one value.
- (c) GPU work already enqueued with the old value runs in stream order before anything the new value enqueues on the same stream. Every side stream a step uses is joined before the step returns (per the arena v2 audits).
- (d) None of these flags is in the boot-time audits of hop fusion (`hop.rs` `REFUSED`), the upload stream, the peer output ring or prompt buffer release (checked: those lists name only class-B flags).
- (e) Accepted values are a strict subset of what the boot reader accepts. Each is parsed by the boot reader's own parser (`Flag::encode`), so a runtime `"1"` means what a boot `"1"` means.

| Flag | Values | Reader (override in front of the boot read) | Safety at a step boundary |
|---|---|---|---|
| `WW_FAST_ATTN_V2` | 0, 1 | `native/attention.cu` `fast_attn_v2()` / `fast_version()`, setter `ds_set_flag_fast_attn_v2` | All three versions use the same `FastWorkspace` layout (`fast_group_launch` sizes it without the version) and only static shared memory: no `cudaFuncSetAttribute`, no persistent buffer. Version chosen per grouped launch. Bit-identical outputs (attention-core v2 doc). |
| `WW_FAST_ATTN_V3` | 0, 1 | same, `ds_set_flag_fast_attn_v3` | As V2. V3 wins over V2 exactly as at boot (`ds4_attn_fast_version`). |
| `WW_FAST_ATTN_V3_MIN_ROWS` | 0–4096 ("" = 0 = no threshold) | `native/attention.cu` `fast_attn_v3_min_rows()` / `fast_version_for(rows)`, setter `ds_set_flag_fast_attn_v3_min_rows`; boot parse `ds4_attn_fast_v3_min_rows_parse` (the Rust `encode` is checked against it) | As V2: only picks v2 or v3 per grouped launch from that launch's row count (`ds4_attn_fast_version_rows`), same workspace, static shared memory only. Has no effect unless v3 is selected. Not on the arena allow-list (neither is V3: the attention core's scratch is the per-device `Buffer`, not an arena slice). |
| `WW_EXPAND_PREPARE_V2` | 0, 1 | `native/residual.cu` `ds_hc_expand_prepare_v2_enabled()`, `ds_set_flag_expand_prepare_v2` | Pure kernel selection (`expand_prepare_kernel` / `prepare_kernel`). Both variants take the same `remote` (hop-fusion direct staging landing) argument and write the same buffers. The deferred-slice path reads the flag once per call. `run_moe_pressure.sh` runs hop-staging-direct with both values. |
| `WW_STABLE_DOT_WS` | 0, 1 | `native/dense.cu` `stable_dot_ws_on()` through the existing force cell `ds_stable_dot_ws_force` | Uses the same `c->partial` split layout as `stable_dot` and does not touch the fused-dot arrival counters, which the fused path leaves at zero. `ds_dense_growth` is independent of the flag. |
| `WW_STABLE_DOT_WS_R`, `_TB` | 4, 8, 16 ("" = 0 / 8) | `ds_stable_dot_ws_set_tiles` (already a setter; the boot pair is kept in `runtime::BOOT_WS_TILES` for reset) | Grid shape only. Every (R, TB) computes `stable_dot`'s arithmetic (dense-grouped doc §5). |
| `WW_ROUTE_TOPK_V2` | 0, 1 | `native/moe.cu` `route_topk_v2_on()` through `ds_route_topk_v2_force` | Both kernels write the same `out` and the same `remote` routes landing. Selected per launch. |
| `WW_EXPERT_EPILOGUE_FUSE` | 0, 1 | `epilogue_fuse_on()` through `ds_expert_epilogue_force`. Rust reads it via `ds_expert_epilogue_on()` in the collect/finish plan (`moe.rs` `expert_epilogue_fuse`) | Pass plan per call. The counter block is allocated on first use per (device, stream) and left zeroed by each group's last CTA; a capture or a missing counter block falls back to the standalone epilogues. The gathered finish is decided per waiting layer, with the collect and the finish in the same call. On the arena allow-list (`Either`). |
| `WW_DRAFT_EXPERT_GROUP` | 0, 1 | `draft_group_on()` through `ds_draft_expert_group_force` | Moves the drafter's descriptor write into its rotation kernel: same scratch, same stream, per pass. On the arena allow-list. The boot log line in `log_decode_moe_path` keeps the boot value. |
| `WW_DECODE_INDEX_MMA` | 0, 1, 3 | `attention.rs` `decode_index_mma_level()` | Score-mode choice per `device_select` call. It scores the same key cache and writes the same picks; no session state depends on the mode. `0` (the scalar scorer) can select differently from `1`/`3`, as it does at boot; the KV cache is unaffected. |
| `WW_INDEX_SCORE_EPILOGUE` | 0–3 | `index_score_epilogue()` | Same bits as mode 5 (scorer-epilogue doc). The relay kernels are separate template instantiations, so `multirow_shape` sets their shared-memory opt-in on first use. |
| `WW_INDEX_SELECT_BATCH` | 0, 1 | `attention_index_batch.rs` `enabled()` | The batch lives inside one `forward_group` call: queued queries are held until the layer's flush, which runs in the same call. The workspace is a per-flush transient. `/metrics` `index_select_batch` appears while it is on. On the arena allow-list. |
| `WW_INDEX_SELECT_RADIX` | 0, 1 | `radix()` | Only changes kernels inside the same per-flush workspace; read once per flush (`run_layer`). On the arena allow-list. |
| `WW_INDEX_SELECT_BATCH_MIB` | 1–512 | `budget()` | Bounds the per-flush transient workspace (`rt.buffer`). Nothing persistent. Capped at 512 MiB at runtime because of the ~2 GiB VRAM headroom; an oversize request takes the pooled path, never a fixed region. |
| `WW_QKV_PREP_FUSE` | 0, 1 | `attention.rs` `qkv_prep_fuse()` | Read at several points of one layer (the q norm, the prep, the window/out-rotation tail), all within one step, hence one value (§5). Same window-ring layout and same `q_remote` store in both forms (qkv-prep doc). |
| `WW_EXPERT_GRID_FIT` | 0, 1 | `moe.rs` `expert_grid_fit()` | Changes only `grid.y` of the waiting path's `project` launch (exact job count against the descriptor bound). The descriptors are the same. |
| `WW_DENSE_GROUPED` | 0, 1 | `Runtime::dense_grouped_on()` (also used by `linear_dev_grouped`) | Off returns `None`, and the caller runs `linear_dev` per projection, with the same outputs and the same `step_outliving` lifetime under device-pair decode (both branches in `compressor`). Scratch growth is reserved on both paths. |
| `WW_HEAD_TOKEN_TILES` | 1, 2, 4, 8 | `Runtime::tile_config()` | Head token tiles per launch. The `c->counters` block is resized and zeroed when a grid needs more slots. Exact at any count. |
| `WW_HEAD_ROW_TILES` | 0, 1 | `tile_config()` | As above: head verification tiles only. |
| `WW_VERIFY_MX_TILES` | 1, 2, 4 | `tile_config()` | Verification MXFP8 tiles: same partial layout (`mx_splits`), counters grow on demand. Exact. |
| `WW_VERIFY_MX_TILES_UPTO` | 0–4096 | `tile_config()` | One-tile threshold for verification rows. Its other reader, the decode graph tile switches, only runs with `WW_DECODE_GRAPH`, and then every change is refused (§6). |
| `WW_SPLIT_ARGMAX` | 0, 1, greedy | `split_argmax::mode()` | Read when the head pass produces `Logits::Split`/`Full` and again at selection, in the same step. Selection accepts both kinds. The candidate buffers are created at the first split selection per owner (lazy, persistent, flag-independent size). On the arena allow-list. |
| `WW_CONFIDENCE_THRESHOLD` | [0, 1] | `draft/confidence.rs` `Gate::configured`, which runs on every draft call (it already read the environment per call) | Host policy. The gate is rebuilt per draft call with no persistent state. The boot-time exclusivity check (adaptive vs. fixed budget) involves neither flag. |
| `WW_CONFIDENCE_BATCH_DELTA` | [0, 1] | same | same |
| `WW_STEP_TIMING` | 0, 1 | `model.rs` `step_timing::enabled()`, `moe.rs` `step_timing_on()` | Host timers and counters only; windows are tagged and split by generation (§2). **Boot-only part:** the hop-fusion device-side wait timing (`ds_hop_init(..., timing)`) and the `hop_fusion_*_wait_us` metrics keep the boot value. |

Not switchable although listed in the task:
- `WW_SPEC_K`, `WW_SPEC_K_SOLO`: hop-fusion landings are sized at boot by `row_bound(max_seqs, K, K_solo)`, drafter buffers by `SpecWidth::max()`, and the warm-up shapes by both. Class B5.
- `WW_MOE_STATS`: it vetoes `WW_RESIDENT_NOWAIT` in `decode_moe_path` (decided once) and is stored in the MoE config at open. Class B3.
- `WW_CONFIDENCE_POLICY`, `WW_CONFIDENCE_POLICY_SOLO` (added on main in r76, merged into `candidate/r77`): parsed once per process (`confidence_policy::configured`, a `OnceLock` read at `Model::open`) and deliberately left boot-only. Their interaction with the two threshold overrides is in §3.1.

### 3.1 Confidence policy vs. the threshold overrides

When a policy side is configured for a step's session count, it **replaces** the `WW_CONFIDENCE_THRESHOLD` + `WW_CONFIDENCE_BATCH_DELTA` rule (`Gate::select` keeps `policy_keep(side, ..)`, not the threshold position). A runtime override of either flag is then accepted by `POST /admin/flags` and bumps the generation, but it does not change what the gate keeps:

| Boot configuration | Solo steps (1 session) | Multi-session steps |
|--------------------|------------------------|---------------------|
| No policy | override applies | override applies |
| `WW_CONFIDENCE_POLICY=SOLO/MULTI` (production since r76) | policy, **override ignored** | policy, **override ignored** |
| `WW_CONFIDENCE_POLICY` without `/` | policy, **override ignored** | policy, **override ignored** |
| only `WW_CONFIDENCE_POLICY_SOLO` | policy, **override ignored** | legacy rule, override applies |

Notes:
- With only `WW_CONFIDENCE_POLICY_SOLO`, the trace's `policy=` name spells the legacy multi side as `fixed:<t>` from the **boot** environment (`legacy_thresholds`), so after a threshold override that name no longer matches the threshold in effect. `confidence_replay.py` runs over such a window must use the overridden value.
- The overrides still reach `fallback_threshold` (the adaptive-budget trace's comparison budget), but `policy::load` refuses a policy together with either budget allocator, so that path never runs under a policy.
- The policy itself is not switchable. A/B arms over policies need a boot each (or an offline `confidence_replay.py` replay over one `WW_CONFIDENCE_TRACE=1` run).
- Test: `confidence::tests::a_policy_side_ignores_the_threshold_override` (keeps identical under overrides 0/0, 0.4/0.1, 0.99/0, 1/1 on policy-served steps; on the legacy multi side of a solo-only policy the override changes the kept lengths).

## 4. Class B: boot-only

Every other `WW_*` name read in `src/` and `native/` (258 flags when written; the registry now lists 318 names in total, 26 switchable; grouped by the reason they must stay fixed). The class-B test (`class_b_flags_are_refused`) checks a representative set against the registry. The registry test (`registry_names_are_unique_and_read_somewhere_in_the_engine`) checks that every class-A name has a reader. `WW_FLASHINFER_DIR` (build script) and `DS4_MXFP8_TILES_ONLY` (preprocessor macro) are not runtime variables. `WW_MIXED_PREFILL_TURNS`, `WW_KERNEL_SCRATCH_PREFLIGHT` and `WW_SCRATCH_PREFLIGHT_MIN_MIB` appear in `production.env` but have no reader in this tree.

| Group | Reason | Flags |
|---|---|---|
| B1 sizes or allocates persistent state | The flag decides the size, existence or placement of memory allocated at boot or kept across steps (arenas, pools, caches, rings, landings, budgets, pinned host memory). A flip would leave buffers sized or laid out for the old value. | `WW_DECODE_ARENA`, `WW_DECODE_ARENA_MIB`, `WW_DECODE_ARENA_MAX_SLICE_MIB`, `WW_DECODE_ARENA_IDLE_STEPS`, `WW_DECODE_ARENA_POISON`, `WW_TRANSIENT_POOL_MIB`, `WW_MOE_CACHE_GIB`, `WW_MOE_HEADROOM_MIB`, `WW_MOE_CACHED_CAPACITY`, `WW_LAZY_CAPACITY`, `WW_PEER_OUTPUT_RING`, `WW_PEER_OUTPUT_RING_MAX_MIB`, `WW_PEER_PAGES`, `WW_PEER_PAGES_MIB`, `WW_POOL_CLASSES`, `WW_POOL_SLACK_FREE`, `WW_POOL_EVICT`, `WW_POOL_TRIM`, `WW_PROMPT_BUFFER_RELEASE`, `WW_PROMPT_BUFFER_RELEASE_FLOOR_MIB`, `WW_PROMPT_BUFFER_RELEASE_IDLE_STEPS`, `WW_MEMINFO_CACHE`, `WW_MEMINFO_CACHE_DRIFT_MIB`, `WW_MEMINFO_CACHE_EVERY`, `WW_MEMINFO_CACHE_PREQUERY`, `WW_MEMINFO_CACHE_STRICT`, `WW_MEMINFO_CACHE_VERIFY`, `WW_HOT_PIN`, `WW_PIN_DRAFTS`, `WW_FULL_TAIL_ROWS`, `WW_HOP_FUSION_ROWS`, `WW_HOP_FUSION_STAGING_X_ROWS`, `WW_TP2_PREFILL_EXPERT_GIB`, `WW_TP2_PRELOAD_LAYERS`, `WW_ENGRAM_MLOCK`, `WW_RECLAIM_MIN_MIB`, `WW_RECLAIM_LARGE_FIRST`, `WW_RESERVE_ON_FAIL`, `WW_SCRATCH_RECOVERY_MARGIN_MIB`, `WW_SCRATCH_PREFLIGHT`, `WW_SLOT_ASYNC_ALLOC`, `WW_SLOT_POOL_INTERNAL_DEPS`, `WW_SLOT_FREE_ALL`, `WW_FREE_ALL_DEVICES`, `WW_FREE_BATCH`, `WW_FREE_BATCH_SPIN_US`, `WW_ASYNC_TRANSIENTS`, `WW_EXPERT_EVICTION`, `WW_EVICT_RANK_FIRST`, `WW_RANK_DROP`, `WW_RANK_RECLAIM`, `WW_FULL_RECLAIM`, `WW_COLD_RING`, `WW_COLD_UPLOAD_PINNED`, `WW_PINNED_H2D`, `WW_BUFFER_FILL` |
| B2 creates streams, threads or contexts | The flag creates side or copy streams, events, host thread pools or per-stream contexts at boot (or on first use) and the audits of the arena and pools assume them for the whole run. | `WW_UPLOAD_STREAM`, `WW_HC_SIDE_STREAM`, `WW_STAGE_STREAM`, `WW_FETCH_SPLIT`, `WW_EARLY_STAGING`, `WW_EARLY_STAGE`, `WW_HOMES_THREADS`, `WW_CPU_EXPERTS`, `WW_CPU_EXPERTS_CPUS`, `WW_CPU_EXPERTS_LIB`, `WW_CPU_EXPERTS_MAX_T`, `WW_CPU_EXPERTS_PREC`, `WW_CPU_PROMOTE`, `WW_PROMPT_THREADS`, `WW_HALVES_CONCURRENT`, `WW_TP2_ASYNC_PEER`, `WW_TP2_PARALLEL_STAGE`, `WW_PREFETCH`, `WW_PREFETCH_MAX`, `WW_DEFER_FINISH`, `WW_LOOKAHEAD_PROBE`, `WW_SYNC_FREE` |
| B3 selects a path set up or audited at boot | The flag selects a decode, MoE or tensor-parallel path whose link protocol, persistent descriptors, peer landings, captured graphs or cross-feature audits (hop fusion, upload stream, arena, peer ring, prompt release) are decided once at boot, or whose state is carried from one step to the next. | `WW_HOP_FUSION`, `WW_HOP_FUSION_COLLECT`, `WW_HOP_FUSION_MODE`, `WW_HOP_FUSION_STAGING`, `WW_HOP_FUSION_TIMEOUT_MS`, `WW_HOP_FUSION_TP_INPUT`, `WW_HOP_FUSION_TP_RETURN`, `WW_RESIDENT_NOWAIT`, `WW_RES_ACQUIRE_LITE`, `WW_DECODE_GRAPH`, `WW_DECODE_GRAPH_BUCKETS`, `WW_DECODE_GRAPH_MAX`, `WW_MOE_CUDA_GRAPH`, `WW_DECODE_TP`, `WW_DECODE_PIPELINE`, `WW_DECODE_PEER_MOVE`, `WW_DECODE_DEVICE_PAIRS`, `WW_HOME`, `WW_HOMES`, `WW_HOMES_MERGE`, `WW_EXPERT_PARALLEL`, `WW_EXPERT_PARALLEL_DRAFT`, `WW_EXPERT_STAGED`, `WW_GPU_DISPATCH`, `WW_GPU_SLOT_TABLE`, `WW_GPU_ROUTER`, `WW_GPU_ROUTER_FULL`, `WW_MOE_FUSED`, `WW_MOE_PACKED_DECODE`, `WW_MOE_PACKED_UPLOAD`, `WW_MOE_INLINE_METADATA`, `WW_MOE_OVERLAP_ROUTER`, `WW_MOE_STATS`, `WW_EXPERT_STATS`, `WW_TP_DENSE`, `WW_TP_DENSE_BF16_WIRE`, `WW_TP2_INDEX`, `WW_TP2_PEER_DMA`, `WW_TP2_PACKED_INPUT`, `WW_CP_INDEX`, `WW_CP_INDEX_BACKOFF`, `WW_CP_INDEX_BLOCK`, `WW_CP_INDEX_MIN_ROWS`, `WW_PACKED_DENSE`, `WW_WOB_SLICES`, `WW_XFER_COLLECT`, `WW_COLLECT_SLICES`, `WW_HALF_COLLECT`, `WW_HALF_STAGE`, `WW_WIDE_STAGE`, `WW_STAGE_FULL`, `WW_FUSED_FINISH`, `WW_PEER_REDUCE`, `WW_OWNER_DIV`, `WW_OWNER_INVERT`, `WW_WHOLE_GROUPS` |
| B4 prompt (prefill) path | Prompt ingestion settings: several select a prefix-store namespace (a flip would split or orphan stored KV), others shape state carried across prompt chunks (rank shards, odd pooling rows, recipe metadata) or the weight staging for TP2 prefill. | `WW_PREFILL_BATCHED_MQA`, `WW_PREFILL_BLAS`, `WW_PREFILL_BOUNDED_REPLAY`, `WW_PREFILL_DECODER_PRUNE`, `WW_PREFILL_GPU_POOL_PAIRS`, `WW_PREFILL_INDEX_FP8`, `WW_PREFILL_INDEX_MMA`, `WW_PREFILL_LT`, `WW_PREFILL_MX_TILES`, `WW_PREFILL_ROUTER_BOUNDS`, `WW_PREFILL_SAMPLED_TOPK`, `WW_PREFILL_SHARD_MIN_REMAINING`, `WW_PREFILL_SHARD_SHARE`, `WW_RECIPE_PREFILL`, `WW_RECIPE_ASYNC_META`, `WW_TP2_PREFILL`, `WW_TP2_STAGE_WEIGHTS`, `WW_TP2_SHARD_FROM_FULL`, `WW_TP2_PEER_BOUNDARY`, `WW_TP2_GROUP_ROWS`, `WW_TP2_HITS_FIRST`, `WW_TP2_MIN_ROWS`, `WW_HEAD_PARALLEL_PREFILL`, `WW_PIPELINE_PREFILL`, `WW_PARALLEL_PREFILL_ROUTER`, `WW_FLASHINFER_PREFILL`, `WW_OVERLAP_PREFILL_ENGRAM`, `WW_PROMPT_GROUPS`, `WW_COLD_PROMPT`, `WW_COLD_CTAS`, `WW_COLD_PLAN`, `WW_IDLE_TOOL_PREFILL_MAX_TOKENS`, `WW_EXPERT_PREAD`, `WW_FULL_PREAD`, `WW_HOST_PAGE_POLICY`, `WW_ENGRAM_RANDOM_READ`, `WW_GPU_PROMPT_DESC` |
| B5 drafter and speculation | The drafter model and every width it can draft size drafter buffers, hop-fusion landings (`row_bound(max_seqs, K, K_solo)`) and the warm-up shapes; the lookup and budget policies keep per-session state or mutually exclusive boot checks (`WW_ADAPTIVE_DRAFT_BUDGET` vs `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`). | `WW_DRAFTER`, `WW_SPEC_K`, `WW_SPEC_K_SOLO`, `WW_BATCH_DRAFT`, `WW_BATCH_DRAFT_BUDGET_PER_REQUEST`, `WW_ADAPTIVE_DRAFT_BUDGET`, `WW_DRAFT_BATCH_SELECT`, `WW_PROMPT_LOOKUP`, `WW_OUTPUT_LOOKUP`, `WW_ADAPTIVE_LOOKUP`, `WW_LOOKUP_K`, `WW_EXTEND_REPETITION`, `WW_C1_OUTPUT_CONSENSUS` |
| B6 serving, storage and boot procedure | Scheduler limits, prefix and swap stores, request handling, model pack and the boot warm-up: read once when the server starts. | `WW_MAX_SEQS`, `WW_MAX_LIVE_SEQS`, `WW_SWAP_DIR`, `WW_SWAP_DISK_MIB`, `WW_SWAP_QUANTUM_STEPS`, `WW_SWAP_RAM_MIB`, `WW_PREFIX_DIR`, `WW_PREFIX_DISK_MIB`, `WW_PREFIX_RAM_MIB`, `WW_PREFIX_WAIT_MS`, `WW_PREFIX_OVERLAP`, `WW_AGENT_TEXT_CACHE`, `WW_PACK`, `WW_WARMUP`, `WW_WARMUP_DECODE`, `WW_WARMUP_TRIM` |
| B7 precision of stored or carried data | BF16/FP32 choice for buffers that outlive a launch (residual stream, MoE output, moved activations, attention inputs): a flip would change the element type a live buffer is read with. | `WW_Q_BF16`, `WW_O_BF16`, `WW_H_BF16`, `WW_Y_BF16`, `WW_MOVE_BF16` |
| B8 dispatch-like, not audited for a runtime flip | Plausibly per-launch kernel choices, but this round did not audit them (persistent counters, graph tile switches, capture interplay, numerics, interactions with B3 paths). Boot-only until audited; candidates for the next registry extension. | `WW_FAST_ATTN`, `WW_FAST_RMS`, `WW_FUSE_RESIDUAL`, `WW_FUSED_GEMV`, `WW_DOT_TILE`, `WW_BATCH_TOPK`, `WW_FAST_BUILD`, `WW_MOE_INLINE_WIDE`, `WW_GROUP_ATTN`, `WW_GROUP_ROT`, `WW_GROUP_WIN`, `WW_FLASH_ROT`, `WW_REUSE_QUANT`, `WW_GPU_DISPATCH_SYNC`, `WW_SLOT_TABLE_BATCH`, `WW_DECODE_FULL_DENSE`, `WW_MMA_HEAD`, `WW_PACKED_INDEX`, `WW_GPU_INDEX`, `WW_GPU_COMPRESS`, `WW_GPU_EMBED`, `WW_DECODE_PHASE_WINDOW` |
| B9 diagnostics, tracing and verification | Debug output, verification and trace modes. Several allocate at boot (poison host memory, NVTX ranges, census tables) or add synchronizations; none is needed for an A/B bracket, so they stay boot-only. | `WW_ACT_TRACE`, `WW_ALLOC_TRACE`, `WW_BENCH_ATTN`, `WW_CONFIDENCE_TRACE`, `WW_ADAPTIVE_DRAFT_BUDGET_TRACE`, `WW_DEBUG_SYNC`, `WW_DECODE_GRAPH_TRACE`, `WW_DECODE_GRAPH_VERIFY`, `WW_DECODE_GRAPH_INJECT_FAIL`, `WW_DECODE_GRAPH_STRICT`, `WW_GPU_DISPATCH_VERIFY`, `WW_HOME_TRACE`, `WW_HOT_VERIFY`, `WW_MOE_CUDA_GRAPH_TRACE`, `WW_NVTX`, `WW_PREFILL_TIMING`, `WW_RELEASE_TRACE`, `WW_RESERVE_LOG`, `WW_RESIDENCY_CENSUS`, `WW_ROUTER_VERIFY`, `WW_SCRATCH_RECOVERY_TRACE`, `WW_SHARD_VERIFY`, `WW_SLOT_TABLE_VERIFY`, `WW_TIMING_RESTORES`, `WW_TREE_PROBE` |
| B10 test fixtures | Read only by the test suites. | `WW_TEST_CUDA_DEVICE`, `WW_TEST_DEVICE`, `WW_TEST_DEVICES`, `WW_TEST_PACK`, `WW_TEST_PEER`, `WW_TEST_REQUIRE_PEER_DMA` |

## 5. The within-step snapshot

The task asked for a snapshot taken once at step start and read consistently within the step. The implementation keeps the readers where they are and makes their cells the snapshot:

- **Cells.** `src/runtime_flags.rs` `Override` (one `AtomicU64` per Rust reader, `NONE = u64::MAX`) and the native `-1 = environment` force cells (`ds_set_flag_fast_attn_v2/_v3`, `ds_set_flag_expand_prepare_v2`, plus the existing test hooks `ds_stable_dot_ws_force`, `ds_route_topk_v2_force`, `ds_expert_epilogue_force`, `ds_draft_expert_group_force`, `ds_stable_dot_ws_set_tiles`). A reader checks its cell with one relaxed load and otherwise takes its untouched boot path. Cost per read is one relaxed load plus the old `OnceLock`/static read. No kernel changed.
- **Single writer at the boundary.** Only `Store::service` writes cells (through `Flag::apply` / `Flag::clear`). The only call site is the top of the scheduler loop (`src/api/scheduler.rs`, `flags.service(...)` before admission, rotation and `engine.step`), on the inference thread. All GPU-issuing engine calls (`step`, `start`/prefix restore, `resume`/`suspend`, `idle_tool_step`) run on that thread and return before the next loop pass. Values therefore change only between engine calls, and all launches of one step (including rayon or prompt-thread work joined inside the call) read one set: the set as of the step start. `runtime_flags_never_change_inside_a_step` submits a change from inside a step, checks that the step's reads before and after the submission both see the old value, and checks that the next step sees the new one.
- **Atomic per request.** Validation is complete before anything is queued. At adoption the idle-only check runs for the whole request before any cell is written, and the `apply` functions cannot fail.
- **Why not one `Arc` snapshot passed down the call tree.** The 25 readers sit in 9 files at depths that would need a parameter threaded through the attention, MoE and dense paths, and the native readers would still need cells. The single-writer cells give the same guarantee with no signature change and no cost on the default path.

## 6. Policies: graphs, arena, hop fusion

- **Captured graphs** (`WW_DECODE_GRAPH` 1/2, `WW_MOE_CUDA_GRAPH=1`): a replay keeps the kernel variants, grids and tile switches it was captured with, so a flip would not take effect, or would take effect only on non-captured shapes. Every change is refused with 400 on such a boot. Neither is on in production.
- **Decode arena v2** (`WW_DECODE_ARENA=2`, on in production): the allow-list is evaluated once at boot. The chosen behaviour is to **refuse** (400) any change whose merged flag view, the environment overlaid with the runtime values, would fail that audit (`decode_arena_v2::refusal_if_enabled`, the same `ALLOW_LIST` and `audited()` as boot). The arena is never turned off mid-run. Today this refusal cannot trigger: every value a class-A flag accepts is an audited value (the test `the_arena_audit_refuses_values_outside_its_allow_list` checks every accepted value of every class-A flag). It guards future registry entries.
- **Arena v1, hop fusion, upload stream, peer ring, prompt release, early staging, fetch split:** their boot audits name only class-B flags. The kernels behind class-A flags write the same landings and remote stores in every variant (`remote` in expand/prepare v1/v2, route top-k v1/v2, `normalize_q`/`_v2`), so hop-fusion direct producers, early staging and fetch split see the same buffers.

## 7. What changed

| File | Change |
|---|---|
| `src/runtime_flags.rs` (new) | `Override`, `Flag`/`Target`, `Store` (parse/validate, submit, service, reset, close, snapshot), the registry `FLAGS` (25 entries; 26 with `WW_FAST_ATTN_V3_MIN_ROWS`); `WW_ADMIN_FLAGS` (`parse_admin_flags`, `Store::with_enabled`), the graph guard and arena audit hooks |
| `src/runtime_flags/tests.rs` (new) | 18 unit tests (§8) |
| `src/api.rs` | Routes `GET/POST /admin/flags`, `POST /admin/flags/reset` inside the authenticated router; `flags_post` / `flags_adopt`; `/metrics` `runtime_flags_generation`, `runtime_flags`, `step_timing`; `serve` records the boot values first; 3 tests; `TestEngine::step_hook` |
| `src/api/scheduler.rs` | `schedule` → `schedule_with_flags(.., &Store)`; `flags.service(busy)` at the loop top; the idle waits also select on `flags.woken()`; `flags.close()` on every exit, including a panic (drop guard) |
| `native/attention.cu` | `fast_attn_v2_forced` / `fast_attn_v3_forced`, `ds_set_flag_fast_attn_v2/_v3`, `fast_version()` keeps its static on the default path; host probe `ds4_attn_fast_version_now` |
| `native/residual.cu` | `hc_v2_forced`, `ds_set_flag_expand_prepare_v2`; `#include <atomic>` |
| `src/attention.rs`, `src/attention_index_batch.rs`, `src/moe.rs`, `src/split_argmax.rs`, `src/model.rs` | Override check in front of the boot read of each reader. Parsers made `pub(crate)`. `split_argmax::Mode::code`/`from_code`. `model.rs` `step_timing`: generation-tagged windows and cumulative `Stats` |
| `src/confidence.rs` | `parse_unit` (same messages as before) shared by boot and runtime; the gate reads the overrides first |
| `src/runtime.rs` | `Runtime::tile_config()` and `dense_grouped_on()` consult the overrides (both `TileConfig` sites and `linear_dev_grouped`); `configured_tiles_value`; `BOOT_WS_TILES` / `boot_ws_tiles()` |
| `src/decode_arena_v2.rs` | `refusal()` factored out of `effective()` (same text) and `refusal_if_enabled()` |
| `src/main.rs` | `mod runtime_flags` |

## 8. Tests

`src/runtime_flags/tests.rs` (test registry with its own cells, serialized):
- `get_lists_every_flag_at_its_boot_value_and_generation_zero`
- `unknown_boot_only_and_invalid_values_are_refused_with_nothing_queued`: unknown name, boot-only name, bad values, non-string, empty set, wrong shape, extra key, audit refusal; nothing queued, no cell written.
- `a_request_with_one_bad_flag_applies_nothing`: all-or-nothing.
- `values_publish_only_at_the_boundary_and_all_together`: queued but not visible until `service`; generation and `applied` body; `""` means unset.
- `queued_changes_adopt_in_order_with_one_generation_each`
- `reset_restores_the_boot_values_and_clears_every_override`
- `idle_only_flags_answer_busy_on_a_busy_engine_and_apply_nothing`
- `a_guard_refuses_every_change` (the graph guard), `a_stopped_worker_answers_stopped`.

Real registry:
- `registry_names_are_unique_and_read_somewhere_in_the_engine`
- `class_b_flags_are_refused` (30 class-B names, including every one the task named)
- `every_flag_accepts_unset_and_its_documented_values_only`
- `encodings_match_the_boot_readers`
- `without_changes_the_effective_values_are_the_environment`: the snapshot equals the environment, and every override cell is `NONE`, so every reader is on its boot path.
- `native_setters_override_and_restore`
- `process_store_reaches_the_readers_and_resets`: the process store, through `adopt`, reaches `split_argmax::mode()` and `index_batch::enabled()/radix()`, and a reset returns them to the boot values.
- `the_arena_audit_refuses_values_outside_its_allow_list`
- `step_timing_block_accumulates_multi_session_steps`
- `admin_flags_parse` (`WW_ADMIN_FLAGS`: unset/1 on, 0 off, anything else an error; not in the registry, refused as boot-only) and `a_disabled_store_never_arms` (submit answers `Stopped`, nothing queued, `service` adopts nothing, generation 0, no cell written).
- `native_setters_override_and_restore` also drives `ds_set_flag_fast_attn_v3_min_rows` (rows 1/8/16/36/48 at thresholds 0/16/32, no effect on v1/v2, back to boot on -1); `every_flag_accepts_unset_and_its_documented_values_only` and `encodings_match_the_boot_readers` cover the new flag; `the_arena_audit_refuses_values_outside_its_allow_list` asserts V3 and the threshold are not allow-listed.

`src/api.rs`:
- `runtime_flags_never_change_inside_a_step`
- `idle_scheduler_adopts_flag_changes_and_busy_one_refuses_idle_only_flags`: an idle scheduler wakes and adopts (200 body checked); a boot-only name and invalid JSON give 400; after worker exit the answer is 503; while busy, the idle-only request gets 409 with nothing applied, and an ordinary request is applied.
- `metrics_carry_the_runtime_flag_generation_and_block`
- `admin_routes_are_absent_when_disabled` (`WW_ADMIN_FLAGS`, over a real socket): disabled, `GET/POST /admin/flags` and `POST /admin/flags/reset` answer 404 while `/metrics` answers 200; enabled, GET 200 with the snapshot (lists `WW_FAST_ATTN_V3_MIN_ROWS`) and a malformed POST 400.
- `a_panicking_worker_answers_queued_flag_requests`: a panic inside an engine call still answers the queued request and later ones with 503 (the scheduler closes the store from a drop guard on every exit; review fix).

Results (CPU):
- `cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: **336 + 10 passed, 0 failed** (96 + 1 ignored). `candidate/r77` gives 315 + 10, so this adds 21 tests. The suite was repeated 8 times with no flake.
- `env -u SHELLOPTS bash tests/run_moe_pressure.sh <recipe libds4.a>`: exit 0.
- `python3 -m unittest discover -s tests`: 51 OK.
- Warnings: 11 bin + 4 test, the same as `candidate/r77`.

## 9. REVIEW-CHECKLIST (self-audit)

**Default path**
- [x] No runtime change: every override cell is `NONE` and the native force cells are -1, so every reader runs its old boot read (same parser, same `OnceLock`/static). Checked by `without_changes_the_effective_values_are_the_environment` and `native_setters_override_and_restore`.
- [x] `fast_version()` with both cells at -1 returns the same function-local static as before.
- [x] Boot error messages unchanged (`WW_VERIFY_MX_TILES` / `WW_PREFILL_MX_TILES`, `WW_CONFIDENCE_*`, the arena v2 refusal text).
- [x] `step-timing` line byte-identical while `generation == 0`. The `/metrics` additions are new keys only.
- [x] No kernel source changed; native edits are host-side selection functions only.

**Switching**
- [x] Single writer: `Store::service`, called only at the top of the scheduler loop on the inference thread.
- [x] Whole request validated before queueing; idle-only check before any write; `apply` cannot fail.
- [x] Every class-A value is a boot-accepted value, parsed by the boot parser (`encode`).
- [x] Changes refused under `WW_DECODE_GRAPH` / `WW_MOE_CUDA_GRAPH=1`; arena v2 audit re-checked on the merged view.
- [x] No class-A flag sizes a persistent buffer. Lazily created buffers (epilogue counters, split-select candidates, multi-row smem opt-in) have flag-independent sizes.
- [x] The idle scheduler wakes on a change; a request never waits for a step that does not come.
- [x] Worker exit answers queued and later requests (503), so no handler hangs. This includes a panic inside an engine call (drop guard in `schedule_with_flags`).
- [x] `generation` is monotonic, read with the values, and logged once per adoption.

**Process**
- [x] `TODO.md`, ledger, reports, `deploy/`, `production.env`, `override.yml` untouched.
- [x] Secrets grep: no `sk-` in the diff.

**Not done here (GPU owner)**
- [ ] A warm bracket on the GPUs: control / X / control with `WW_VERIFY_MX_TILES_UPTO` 48→0→48, then output identity against a boot with the same values (`WW_STABLE_DOT_WS`, `WW_FAST_ATTN_V3` are bit-identical levers, good first candidates).
- [ ] A poison run (`WW_DECODE_ARENA_POISON=1`) with several flips during a C6 wave.

## 10. Doubts

- **`WW_DECODE_INDEX_MMA=0`** switches decode back to the scalar FP32 scorer. It can select different keys than modes 1/3 (as at boot), so a session that flips mid-stream gets mixed selection across its steps. This is safe for state but not output-identical with a fresh boot for that session. Bracket arms should compare whole waves started after the flip.
- **`WW_STEP_TIMING`**: the hop-fusion device timing is boot-only (§3). An arm that turns step timing on does not get `hop_fusion_*_wait_us` unless the boot had it.
- **`WW_SPLIT_ARGMAX`**: a first flip to on allocates the candidate buffers (`cudaMalloc`) during a step. On a boot with tight VRAM headroom, flip it once during the warm-up wave.
- **First-use costs** after a flip (module load, smem opt-in) are not measured on the GPU here; see the harness note in §2.
- Everything in group B8 could become class A after a per-flag audit. None was added this round.
