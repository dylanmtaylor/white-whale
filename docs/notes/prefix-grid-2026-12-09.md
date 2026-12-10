<!-- status: promoted
conclusion: WW_PREFIX_GRID=1 (boot-only) restores at the 8 chunk multiples below the last full chunk, with idle tool prefill on the grid plus the last 64-token block. GPU-validated in session D (2026-12-10): all 47 app-fixture request hashes and both crossing requests' cold re-sends (on a grid and on a legacy boot) were identical; crossing-turn TTFT 2.86 -> 1.88/1.90 s (12,288 rows saved each), other turns flat, guards ok. Promoted to production (g1- namespace). The idle-cap 65,536 follow-up arm was rejected in session F (hashes identical, Sigma TTFT 43.85 -> 44.87 s, the other client's C2 TTFT p95 0.31 -> 1.16 s).
link: ../../benchmarks/reports/session-d-20261210.md
-->
# Prefix grid: restore at every chunk multiple (2026-12-09)

CPU-only design and implementation, branch `perf/prefix-grid` from `main` `7856b7b`. **Session D (2026-12-10) ran the GPU validation of section 6: identity passed, crossing turns −0.97 s, promoted to production ([report](../../benchmarks/reports/session-d-20261210.md#1-prefix-grid)).** The idle-cap 65,536 follow-up arm was measured in session F and rejected (TTFT worse, the other client's C2 p95 up; [report](../../benchmarks/reports/session-f-20261210.md#b-prefix-grid-idle-cap-arm-ww_idle_tool_prefill_max_tokens-boot-only)). **Concurrency identity check (2026-12-10): the grid is cleared.** At fresh planning C3, grid off and grid on give 12/12 identical hashes. The multi-client differences seen in sessions D/F come from the head-parallel prompt gate, not the grid ([identity report](../../benchmarks/reports/identity-concurrency-20261211.md)).

## 1. The gap

A new prompt restores a prefix snapshot only at its own `checkpoints()` (`src/model.rs:129`): powers of two times the chunk, its last full chunk (`last_compute`) and its last 64-token block (`last_prefix`). `restore_at` (`src/prefix.rs`) probes exactly those positions, largest first. The prompt stores at the same positions (`prefill_prepare`).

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

`WW_PREFIX_GRID=0|1`, default off, boot-only (`src/prefix.rs`, `mod grid`). Revised after review of `32da772`.

1. **Restore candidates** (`restore_points` and `grid_candidates` in `src/model.rs`, used in `start_request`): the legacy `checkpoints()` plus the `GRID_CANDIDATES = 8` chunk multiples right below `last_compute` (multiples of 64 and ≥ 256, as `checkpoints()` requires). An agent's next turn needs the previous turn's `last_compute`, a few chunks back. The cap bounds the lookup's disk `stat`s on a miss: 8 extra probes at most, against ~32 (chunk 12,288) or ~3,150 (chunk 128) without it. `grid_candidates` also drops a grid-only point where the expert path would differ from cold (section 4.3). Only the lookup widens: the session keeps its legacy `points` for stores and chunk clipping, so foreground prefill writes no extra snapshots.
2. **Idle tool prefill on the grid** (`idle_grid_checkpoints`): the replay stores at the chunk multiples in `(start, last]` **and at `last`**, the turn's last 64-token block, replacing the legacy 8 stride points. `last` keeps the legacy same-block case: a short tool result (< 64 tokens) leaves the next prompt in the same 64-token block, whose `last_prefix` is `last` (a ~20.6k turn restores 20,544, not 12,288). A turn under one chunk replays to `last` as before. A replay whose start is not a chunk multiple does nothing. `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` is unchanged.
3. **Namespace and disk files** (`namespace_with`, `PrefixCache::file`): a grid boot adds `chunk-grid restore points and idle stores v1` to the snapshot identity and names its disk files `g1-<hex>.kv`. A legacy boot's tier can hold a snapshot at a chunk multiple that a legacy idle replay produced with stride splits (round 45). Its key (identity, span, tokens) does not record how it was produced, so a grid boot must not read it. Both classes live in the same `WW_PREFIX_DIR` under one LRU and one `WW_PREFIX_DISK_MIB`: **alternating legacy and grid boots evict each other's snapshots**. The boot line (`PrefixCache::boot_line`) counts this boot's class and the other class apart: `prefix tier: DIR (N snapshots, X MiB of L MiB disk; M legacy snapshots, Y MiB, share the LRU)`. The legacy class still mixes every legacy identity (flag combinations), as before.
4. **Inert configurations** (`grid::inert_reason`, decided once in `PrefixCache::new` from the effective settings): `WW_PIPELINE_PREFILL=1`; chunk ≤ 128 (bounded replay is off there, e.g. `recipe-prefill.yml`'s `--chunk-size 128`); `WW_PREFILL_DECODER_PRUNE=1` without bounded replay; `WW_PROMPT_LANES=2`; TP2 prefill on with `WW_FULL_TAIL_ROWS` below the max context (base `compose.yml`: 24,576). The boot prints `prefix grid: requested but inert: <reason>` and behaves as off (legacy namespace, legacy file names).
5. **Counters**: `/metrics` `prefix_grid` whenever the variable is set: `active`; foreground `restores_grid`, `restores_pow2`, `restores_last_compute`, `restores_last_prefix` (`restore_kind`; a point that is both a power of two and `last_compute` counts as `last_compute`) and `rows_saved` (for grid restores, the position minus the furthest legacy candidate present below it, `grid_rows_saved`); the same five as `idle_*` for idle tool replays. Each restore on a grid boot logs `prefix grid restore=<kind> tokens=N prompt=P rows_saved=R[ idle]` next to the existing `prefix tier=... tokens=` line.

## 4. The identity argument

Claim: on a grid boot (not inert), resuming prompt P at a grid point X produces the same target state, the same subsequent row computations and the same drafter window as cold prefill of P, given that cold prefill is itself deterministic (the r82 hash checks).

### 4.1 Cold prefill ends a step at every chunk multiple up to `last_compute`

`prefill_prepare` (`src/model.rs`) takes `n = prefill_rows(pos, len, chunk, next_point)`: `min(chunk, len − pos, next_point − pos)`. Starting at 0, each step ends at the next chunk multiple unless a checkpoint clips it earlier. Every checkpoint at or below `last_compute` is a chunk multiple (powers of two times chunk, and `last_compute` itself), so up to `last_compute` the steps are exactly `[k·c, (k+1)·c)`. After `last_compute` come `[last_compute, last_prefix)` and `[last_prefix, len)`. The test `prefix_grid_points_are_cold_step_ends_and_resume_replays_the_cold_split` simulates this for chunks 8,192/12,288/16,384 and 54 prompt lengths up to 524,288: every candidate is a cold step end, and resuming there with the legacy points produces exactly the cold steps after it (same starts, same row counts).

Pipeline prefill breaks this: with `WW_PIPELINE_PREFILL=1` a step covers two chunks when the next checkpoint is two chunks away, so `[2c, 4c)` is one 24,576-row step. The grid is inert there.

### 4.2 The state at X does not depend on whether the step ending at X kept its decoder tail

With bounded replay on (production: `WW_PREFILL_BOUNDED_REPLAY=1`, chunk > 128), a step skips the decoder layers 21–39 when it ends more than 128 rows before the next checkpoint (`skip_replay_chunk`). Otherwise it runs them on its last 128 rows in a fresh window (`write_last_source` sets `replay_fresh_window`, `src/attention.rs:2651`; the decoder attention then starts at window position 0, `src/attention.rs:4711`).

Cold P may skip the decoder at X (X is not one of P's checkpoints), while the snapshot at X was stored at a checkpoint of an earlier prompt and kept its tail. Two cases, both identical:

- The next cold step has more than 128 rows. It runs its own fresh decoder tail, which reads no decoder window from before X. The only state carried across X is layers 0–20, which every step computes for every row.
- The next cold step has 128 rows or fewer. Then cold P's step ending at X ends within 128 rows of its horizon and keeps its tail (`skip_replay_chunk` is false), the same as the stored snapshot.

This is the engine's existing bounded-replay invariant (the comment above `skip_replay_chunk`), not a new assumption.

### 4.3 Shape-sensitive kernels and the expert path

Every row-count-dependent choice is made per step from the step's row count, which section 4.1 shows is the same. This covers the compressor projections of round 55, the MXFP8 tile and cuBLASLt choice under `WW_PREFILL_LT=1`, the MoE split-K plan, and the prompt indexer. Chunk multiples are multiples of 128, so compression groups do not straddle X.

The exception is the expert path, chosen per prompt from the rows left: `set_prompt_full_path(prompt_len − reused)` with `moe::prompt_full_path` (`WW_FULL_TAIL_ROWS`). It matters on both sides of X. The resumed rows after X can take a different path than cold. The snapshot's producer Q may also have resumed one chunk below X and run that chunk on the full-slot path while cold P runs it on TP2 shards. Base `compose.yml` (24,576 at chunk 8,192) hits both. The grid is therefore inert unless TP2 prefill is off or `WW_FULL_TAIL_ROWS ≥` max context. Then every prompt below the full window takes the full-slot path whatever its restore point, as producer and as consumer. Production is 524,288 at a 524,288 window. One edge remains: a prompt of exactly the max context runs cold on TP2. For that prompt `grid_candidates` drops every grid-only point (`full_path(len − X) ≠ full_path(len)`). Such a prompt never produces a grid-only point for a shorter prompt either: its stores sit at its legacy points, and its `last_compute` is not below a shorter prompt's `last_compute` (test `prefix_grid_drops_points_that_change_the_expert_path`; inert cases in `prefix_grid_inert_on_the_effective_settings`).

`set_prompt_remaining` only steers expert-slot eviction (`prefill_shard_min_remaining`), that is, residency and not arithmetic.

### 4.4 The restored state was produced with cold shapes

On a grid boot, snapshots at chunk multiples come from three producers:

- **Foreground prefill at its own checkpoints.** It started at 0 or at a restored chunk multiple. It ran the cold steps of its own prompt, and for a shared prefix the steps below X are the same `[k·c, (k+1)·c)` for any prompt longer than X. Its `last_prefix` snapshot is a chunk multiple only when it equals `last_compute`.
- **Idle tool replay.** It starts at a chunk multiple: its own restore candidates are chunk multiples except `last_prefix`, which leaves no idle work. It runs full chunks between chunk multiples and a final step `[floor(last/c)·c, last)`, keeping every decoder tail because each step ends at its horizon (test `prefix_grid_restricts_idle_checkpoints_to_chunk_multiples`). The final store at `last` is restored by a later prompt only as that prompt's `last_prefix` (same 64-token block). That prompt's `last_compute` is the same `floor(last/c)·c`, and its cold step `[last_compute, last_prefix)` ends at its horizon and keeps its tail, so the idle replay ran exactly the cold steps up to `last` (test `prefix_grid_idle_keeps_the_same_block_restore_for_short_tool_results`).
- **Snapshots from legacy boots.** Excluded by the namespace (section 3, item 3).

### 4.5 The drafter window

A snapshot's DSpark sidecar is the 128-row window of the drafter's attention (`draft_attention`). `observe_window` (`src/draft_attention.rs`, factored out of `observe`) shows the bookkeeping. An observation drops a window that does not end at its position and writes at most the last 128 committed rows, so an observation of ≥ 128 rows leaves a window that depends on it alone. A grid-only X lies below `last_compute`. Both cold and resumed P run the step ending at `last_compute`, which is a checkpoint, so the step is observed with 128 retained rows and rewrites the whole window. From there the observed steps are the cold ones. The window at the first proposal is therefore identical, written by the same steps from the same target rows. For that reason a grid-only restore no longer reads the sidecar (`start_request`: the read is skipped when the restore point is not a legacy point). Test: `prefix_grid_resume_leaves_the_cold_drafter_window` simulates `prefill_prepare`'s observe rule with `observe_window` for chunks 8,192/12,288 and five lengths, cold against every grid-only resume, and compares which step wrote each window row. The identity is now argued for target and drafter state. Decode itself, the GPU arithmetic and scheduling interactions are not modelled, so **the GPU hash gate (section 6) is still required**.

### 4.6 Provable and not provable

| Restore point | Identical to cold? |
|---|---|
| Grid-only `k × chunk` among the 8 below `last_compute`, on a non-inert boot | **Yes**, target and drafter (sections 4.1–4.5). Implemented. |
| Idle store at `last` (the turn's last 64-token block), restored as the next prompt's `last_prefix` | **Yes** (section 4.4). Implemented (restores the legacy behaviour). |
| Legacy points (powers of two, `last_compute`, `last_prefix` of the same block) | Same argument for the target state. Unchanged, sidecar still read. |
| Positions below one chunk other than the same-block `last` | **No**: cold prefill ends no step there (round 55). Not implemented. |
| Any other 64-token block (round 53/54 discovery, legacy idle strides) | **No** (round 55). Not implemented; grid idle replays no longer store there. |
| `k × chunk` under the inert configurations of section 3, item 4 | **No** or not argued. The grid is inert. |

### 4.7 Follow-ups

- `pending_shared_rows` (the `WW_PREFIX_WAIT_MS` admission probe) still probes legacy points only (`foreground_points`), so with the grid it underestimates what is present and may hold a request for a donor that is not needed. It is off in production.
- Rows saved assume the previous turn's `last_compute` survived in the tier; with `WW_PREFIX_PENDING_PIN` it is pinned as `PinKind::Compute`.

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

Candidate counts per prompt (`prefix_grid_restore_points_at_example_lengths`): at 404,000 tokens 7 legacy against 15 with the grid for chunk 12,288, and 8 against 16 for chunk 8,192 (at most `GRID_CANDIDATES = 8` grid-only points at any length). At most one disk `stat` per extra candidate, and only on a miss.

## 6. GPU validation plan

The flag is boot-only, so arms are cold boots. Each boot starts with an empty private prefix tier. Two samples per arm. Plan file: [`benchmarks/harness/plans/prefix-grid-bracket.md`](../../benchmarks/harness/plans/prefix-grid-bracket.md). Precondition: `tools/app_build.py` with its per-turn TTFT log is on branch `perf/app-fixture-long`, not yet on `main`.

1. **Identity (gate).** On the long app fixture, run multi-turn tasks whose prompts cross chunk boundaries in 37–49k and 61–98k. For each crossing turn compare three runs; their output sha256 must be identical:
   - (a) a grid boot, warm: restored at the grid point, confirmed by the `prefix grid restore=grid` log line;
   - (b) the same prompt sent cold on a fresh grid boot;
   - (c) the same prompt sent cold on a legacy boot.

   Any difference stops the experiment and goes to a round-55-style trace.
2. **Idle producer.** With the production cap (32,768) and chunk 12,288 the idle replay can only store at 12,288, 24,576 and `last`. A separate arm forces the idle producer: boot env `WW_IDLE_TOOL_PREFILL_MAX_TOKENS=131072`, and a short-turn fixture whose tool results stay in the same 64-token block. It runs the same identity check on turns that restored an idle store (`idle_restores_*` and `restore=last_prefix`/`grid` lines after an idle replay).
3. **Guards.** C1 404k and C6 25k coding hashes equal to the r82 receipts (the grid only widens lookups; cold paths are unchanged), plus tok/s within the ±8 % noise band.
4. **Benefit.** TTFT per turn from `tools/app_build.py`'s per-turn log, grid against legacy, with the `/metrics` `prefix_grid.rows_saved` and `restores_grid` deltas per task. Expectation: crossing turns lose 0.9–2.8 s of TTFT. Other turns are unchanged.

### Follow-up arm (not default)

On a grid boot, raise `WW_IDLE_TOOL_PREFILL_MAX_TOKENS` to 65,536 (round 45's arm). On the grid the idle replay stores only at chunk multiples and at `last`, with cold shapes, so round 45's output change should not recur. Its p95 cost to other clients (717 against ~480 ms) is a separate question that the grid does not address. Run it only after step 1 passes.
