<!-- status: open
conclusion: WW_PREFIX_GRID (default off, boot-only): restore at every chunk multiple whose cold row split is provably the same, idle tool prefill on the same grid; saves 12,288-36,864 re-prefilled rows on agent turns that cross a chunk boundary; GPU validation pending.
link: ../../benchmarks/experiment-ledger.md#open-items-2026-12-09
-->
# Prefix grid: restore at every chunk multiple (2026-12-09)

CPU-only design and implementation, branch `perf/prefix-grid` from `main` `7856b7b`. No GPU, container or harness run. Status: **open** until the GPU validation below passes.

## 1. The gap

A new prompt restores a prefix snapshot only at its own `checkpoints()` (`src/model.rs:129`): powers of two times the chunk, its last full chunk (`last_compute`) and its last 64-token block (`last_prefix`). `restore_at` (`src/prefix.rs`) probes exactly those positions, largest first. The prompt stores at the same positions (`prefill_prepare`, `src/model.rs:2002`).

With the production chunk of 12,288 (`--chunk-size ${WW_PREFILL_CHUNK:-12288}` in `deploy/profiles/tp2-prefill.yml`; `~/llm/model-cli/templates/models/white-whale.yml:205`):

- A prompt under 12,288 tokens has only `last_prefix` and prefills from zero on every turn that extends it.
- An agent turn stores `last_compute` of its prompt. The next turn appends the reply and the tool result. When that crosses into a later chunk, the next turn's `last_compute` is new, and the previous turn's `last_compute` is not among its candidates unless it is a power of two. The turn restores at the last power of two: for example every prompt in 61,441–98,304 restores at 49,152 and re-prefills 12k–37k rows (~0.9–2.8 s at ~13k tok/s).

The `WW_PREFIX_PENDING_PIN` comment (`pin_targets`, `src/model.rs`) already names the case it covers: the next turn restores the pinned `last_compute` "while its prompt ends in the same chunk".

## 2. History

- **Round 45** ([ledger](../../benchmarks/experiment-ledger.md#round-45-idle-prefill-during-agent-tool-calls-2026-12-02)): raising `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` to 65,536 made one tool return restore 61,440 instead of 49,152 (1.88 s to 0.68 s) but changed one file write by a comment and a later shell call, and raised other clients' p95 (717 ms against 492/466 ms). The legacy idle replay splits rows at `idle_checkpoints` strides (any multiple of 64), so its snapshots come from a row split cold prefill never runs.
- **Rounds 53–54** ([ledger](../../benchmarks/experiment-ledger.md#round-54-replay-of-earlier-checkpoints-on-tool-returns-2026-12-03)): "discovery" restored any saved earlier checkpoint (for example 1,600 tokens). Median returning-turn TTFT went from 1.28 s to 0.72 s, but tool calls changed on 5 of 14 ordinary and 10 of 27 shared-reference requests.
- **Round 55** ([ledger](../../benchmarks/experiment-ledger.md#round-55-why-a-prefix-split-changed-a-greedy-tool-call-2026-12-03)): the cause is row-count sensitivity. Two BF16 compressor projections in layer 2 produce different values for a 1,600-row and a 1,792-row matrix. Restoring at a position where cold prefill does not end a step runs the following rows in a different matrix shape. Round 62 narrowed the remaining differences further.

The lesson: a restore is output-identical only if every row computation after it has the same shape as in cold prefill of the same prompt, and the restored state was itself produced with cold shapes.

## 3. The lever

`WW_PREFIX_GRID=0|1`, default off, boot-only (`src/prefix.rs`, `mod grid`).

1. **Restore candidates** (`restore_points`, `src/model.rs:163`; used in `start_request` at `src/model.rs:1228`): the legacy `checkpoints()` plus every `k × chunk` with `chunk ≤ k × chunk < last_compute` (multiples of 64 and ≥ 256, as `checkpoints()` requires). `grid_candidates` (`src/model.rs:182`) then drops a grid-only point where the expert path would differ from cold (section 4.3). Only the lookup widens: the session keeps its legacy `points` for stores and chunk clipping, so a grid boot writes no extra snapshots in foreground prefill.
2. **Idle tool prefill on the grid** (`idle_grid_checkpoints`, `src/model.rs:196`; used at `src/model.rs:1368` and `1385`): the replay stores only at chunk multiples in `(start, last]` and stops at the last of them, instead of 8 stride points ending at the last 64-token block. A replay whose start is not a chunk multiple, or where no multiple fits, does nothing. `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` is unchanged.
3. **Namespace** (`namespace_with`, `src/prefix.rs:48`): a grid boot adds `chunk-grid restore points and idle stores v1` to the snapshot identity. A legacy boot's tier can hold a snapshot at a chunk multiple that a legacy idle replay produced with stride splits (round 45). Its key (identity, span, tokens) does not record how it was produced, so a grid boot must not read it. A grid snapshot would be safe for a legacy boot to read, but sharing one namespace would expose the grid boot to the legacy ones, so the two are kept apart. Consequence: the first grid boot starts with an empty disk tier for its namespace.
4. **Inert configurations** (`grid::inert_reason`): with `WW_PIPELINE_PREFILL=1`, or with `WW_PREFILL_DECODER_PRUNE=1` and bounded replay off, the boot prints `prefix grid: requested but inert: ...` and behaves as off (section 4.4).
5. **Counters**: `/metrics` `prefix_grid {active, restores_grid, restores_pow2, rows_saved}` whenever the variable is set. `restores_grid` = restores at a grid-only point, `restores_pow2` = restores at a legacy point, `rows_saved` = for grid restores, the position minus the furthest legacy candidate present below it (`grid_rows_saved`, `src/model.rs:209`; probe via `best_present`). Each restore on a grid boot logs `prefix grid restore=grid|pow2 tokens=N prompt=P rows_saved=R` next to the existing `prefix tier=... tokens=` line. Idle-replay restores count too.

## 4. The identity argument

Claim: on a grid boot (not inert), resuming prompt P at a grid point X produces the same target state and the same subsequent row computations as cold prefill of P, given that cold prefill is itself deterministic (the r82 hash checks).

### 4.1 Cold prefill ends a step at every chunk multiple up to `last_compute`

`prefill_prepare` (`src/model.rs:2002`) takes `n = prefill_rows(pos, len, chunk, next_point)` (`src/model.rs:248`): `min(chunk, len − pos, next_point − pos)`. Starting at 0, each step ends at the next chunk multiple unless a checkpoint clips it earlier. Every checkpoint at or below `last_compute` is a chunk multiple (powers of two times chunk, and `last_compute` itself), so up to `last_compute` the steps are exactly `[k·c, (k+1)·c)`. After `last_compute` come `[last_compute, last_prefix)` and `[last_prefix, len)`. The test `prefix_grid_points_are_cold_step_ends_and_resume_replays_the_cold_split` simulates this for chunks 8,192/12,288/16,384 and 54 prompt lengths up to 524,288: every grid candidate is a cold step end, and resuming there with the legacy points produces exactly the cold steps after it (same starts, same row counts).

Pipeline prefill breaks this: with `WW_PIPELINE_PREFILL=1` (`src/model.rs:2023`) a step covers two chunks when the next checkpoint is two chunks away, so `[2c, 4c)` is one 24,576-row step. Production does not set it. The grid is inert there rather than computing the pipeline schedule.

### 4.2 The state at X does not depend on whether the step ending at X kept its decoder tail

With bounded replay on (production: `WW_PREFILL_BOUNDED_REPLAY=1`), a step skips the decoder layers 21–39 when it ends more than 128 rows before the next checkpoint (`skip_replay_chunk`, `src/model.rs:123`; `src/model.rs:2033`). Otherwise it runs them on its last 128 rows in a fresh window (`write_last_source` sets `replay_fresh_window`, `src/attention.rs:2651`; the decoder attention then starts at window position 0, `src/attention.rs:4711`).

Cold P may skip the decoder at X (X is not one of P's checkpoints), while the snapshot at X was stored at a checkpoint of an earlier prompt and kept its tail. Two cases, both identical:

- The next cold step has more than 128 rows. It runs its own fresh decoder tail, which reads no decoder window from before X. The only state carried across X is layers 0–20, which every step computes for every row.
- The next cold step has 128 rows or fewer. Then cold P's step ending at X ends within 128 rows of its horizon and keeps its tail (`skip_replay_chunk` is false), the same as the stored snapshot.

This is the engine's existing bounded-replay invariant (the comment above `skip_replay_chunk`), not a new assumption.

### 4.3 Shape-sensitive kernels see the same shapes

Every row-count-dependent choice is made per step from the step's row count, which section 4.1 shows is the same. This covers the compressor projections of round 55, the MXFP8 tile and cuBLASLt choice under `WW_PREFILL_LT=1`, the MoE split-K plan, and the prompt indexer. Chunk multiples are multiples of 128, so compression groups do not straddle X.

The exception is a choice made from the rows left to prefill rather than from the step. `set_prompt_full_path(prompt_len − reused)` (`src/model.rs:2066`, `moe::prompt_full_path`) picks the expert path from `WW_FULL_TAIL_ROWS`. `grid_candidates` drops a grid-only X where `full_path(len − X) ≠ full_path(len)`. With the production value 524,288 every prompt below the full window takes the full path either way, so nothing is dropped. With compose.yml's default 24,576 the points within 24,576 rows of the end are dropped (test `prefix_grid_drops_points_that_change_the_expert_path`). Legacy restores have the same exposure and are left as they are.

`set_prompt_remaining` only steers expert-slot eviction (`src/moe.rs`, `prefill_shard_min_remaining`), that is, residency and not arithmetic.

### 4.4 The restored state was produced with cold shapes

On a grid boot, snapshots at chunk multiples come from three producers:

- **Foreground prefill at its own checkpoints.** It started at 0 or at a restored grid or legacy chunk multiple. It ran the cold steps of its own prompt, and for a shared prefix the steps below X are the same `[k·c, (k+1)·c)` for any prompt longer than X. Its `last_prefix` snapshot is a chunk multiple only when it equals `last_compute`.
- **Idle tool replay.** It starts at a chunk multiple (its own restore candidates are chunk multiples, except `last_prefix`, which leaves no idle work), stores only at chunk multiples and runs full chunks only (test `prefix_grid_restricts_idle_checkpoints_to_chunk_multiples`). Its horizon is always its own step end, so it keeps every decoder tail (section 4.2).
- **Snapshots from legacy boots.** Excluded by the namespace (section 3, item 3).

### 4.5 Provable and not provable

| Restore point | Identical to cold? |
|---|---|
| Grid-only `k × chunk` below `last_compute`, pipeline prefill off, bounded replay on (or decoder prune off), same expert path | **Yes** (sections 4.1–4.4). Implemented. |
| Legacy points (powers of two, `last_compute`, `last_prefix` of the same 64-token block) | Yes for the target state, by the same argument. Unchanged. |
| Positions below one chunk (prompts under the chunk size) | **No**: cold prefill ends no step there. A restore at the previous turn's `last_prefix` would run the next rows in a different shape (round 55). Not implemented: such prompts still prefill from zero. |
| Any 64-token block that is not a chunk multiple (round 53/54 discovery, legacy idle strides) | **No** (round 55). Not implemented. On a grid boot idle replays no longer store there. |
| `k × chunk` under `WW_PIPELINE_PREFILL=1` | **No** where cold runs a two-chunk step across it. The grid is inert. |
| `k × chunk` with `WW_PREFILL_DECODER_PRUNE=1` and bounded replay off | Not argued here: the deferred-decoder rebuild crosses chunk ends. The grid is inert. |
| A grid-only point where `WW_FULL_TAIL_ROWS` flips the expert path | **No** (different expert arithmetic). Dropped by `grid_candidates`. |

Outside the target state, and the same for legacy restores: the DSpark drafter sidecar restored at X carries the drafter's observe history. The drafter changes only proposals, but proposals change verify batch shapes, so greedy outputs are covered by the GPU check below and not by this argument. `WW_PROMPT_LANES=2` (off in production) pairs prompt chunks across sessions and is likewise not covered.

## 5. Rows saved at the example lengths (chunk 12,288)

The previous turn stored its legacy points; the next turn restores the furthest stored candidate (test `prefix_grid_rows_saved_for_a_turn_crossing_a_chunk_boundary`).

| Previous prompt → next prompt | Legacy restore | Grid restore | Rows saved | At ~13k tok/s |
|---|---:|---:|---:|---:|
| 40,000 → 50,000 | 24,576 | 36,864 | 12,288 | ~0.9 s |
| 70,000 → 90,000 | 49,152 | 61,440 | 12,288 | ~0.9 s |
| 80,000 → 98,000 | 49,152 | 73,728 | 24,576 | ~1.9 s |
| 90,000 → 100,000 | 49,152 | 86,016 | 36,864 | ~2.8 s |
| 63,000 → 70,000 (same chunk) | 61,440 | 61,440 | 0 | — |
| 8,000 → 11,000 (under one chunk) | 0 | 0 | 0 | — |

Candidate counts per prompt (`prefix_grid_restore_points_at_example_lengths`): at 404,000 tokens 7 legacy against 33 grid candidates for chunk 12,288, and 8 against 50 for chunk 8,192. At most one disk `stat` per candidate is added to the lookup, and only on a miss.

## 6. GPU validation plan

The flag is boot-only, so arms are cold boots. Each boot starts with an empty private prefix tier. Two samples per arm. Plan file: [`benchmarks/harness/plans/prefix-grid-bracket.md`](../../benchmarks/harness/plans/prefix-grid-bracket.md).

1. **Identity (gate).** On the long app fixture (`tools/app_build.py`, on its own branch), run multi-turn tasks whose prompts cross chunk boundaries in 37–49k and 61–98k. For each crossing turn compare (a) grid boot, warm (restored at the grid point, confirmed by the `prefix grid restore=grid` log line) against (b) the same prompt sent cold on a fresh grid boot and (c) on a legacy boot. Output sha256 must be identical. Any difference stops the experiment and goes to a round-55-style trace.
2. **Guards.** C1 404k and C6 25k coding hashes equal to the r82 receipts (grid only widens lookups; cold paths are unchanged), plus tok/s within the ±8 % noise band.
3. **Benefit.** TTFT per turn from `tools/app_build.py`'s per-turn log, grid against legacy, with `/metrics` `prefix_grid.rows_saved` and `restores_grid` deltas per task. Expectation: crossing turns lose 0.9–2.8 s of TTFT. Other turns are unchanged.

### Follow-up arm (not default)

On a grid boot, raise `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` to 65,536 (round 45's arm). On the grid the idle replay ends at chunk multiples with cold shapes, so round 45's output change should not recur. Its p95 cost to other clients (717 against ~480 ms) is a separate question that the grid does not address. Run it only after step 1 passes.
