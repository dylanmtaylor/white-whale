<!-- status: promoted
conclusion: Batched decode index top-k selection (`WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX`); live.
link: ../../benchmarks/reports/r75-kernel-levers-20261207.md
-->
# Batched decode index top-k selection (`WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX`, 2026-12-07)

CPU-only implementation. No GPU, container or harness was touched. Branch `experiment/indexer-topk-batch` from `main` `6f26940` + `docs/kernel-roofline-r73` (item #2 of [the r73 kernel roofline](kernel-roofline-r73-2026-12-07.md)). Both flags default off; with them unset every call takes today's code path (the only change on that path is a behaviour-preserving split of `select_index_data` into helpers, §3.4).

**What landed:** stage 1 (batched launch of today's sampled selection over all sessions of an index layer) and stage 2 (radix select, also covering layer 20's top-2048 candidate blocks). Both are exact by construction and by CPU models; the GPU identity tests are written but **not run** (no GPU here).

## 1. What it removes

Roofline row #6: **indexer top-k select 2.94 ms per C6 step on the critical path (0.58 at C1)**, ~61 µs per pass at C6 and ~72 at C1, made of grids of 1–8 CTAs and ~10 dependent launches per pass, launched **once per session per index layer**: 8 index layers × 6 sessions = 48 passes per C6 step. Target (§4.5 of the roofline): select family C6 2.94 → ≤ 1.2 ms (batch) / ≤ 0.6 ms (radix), C1 0.58 → ≤ 0.15; launches per index layer ≤ 12 (batch) / ≤ 3 (radix) plus the per-tile scorer.

## 2. Today's launch inventory (per session, per index layer)

Index layers: the source owners 2, 8, 14 (ratio 2: 202k keys at a 404k context), 20 (ratio 1: 404k keys, writes the 2,048 candidate blocks) and the filtered layers 24, 28, 32, 36 (16,384 candidate positions per row). `src/attention.rs` on `main`:

- `select` (`:1830`) is called once per span from `apply_span` (`:3917`, inside `with_arena_class(Indexer)`). It projects the index queries/weights and calls `device_select` (`:1987`).
- `device_select` (`:2165`) cuts the span's rows into tiles of ≤ `INDEX_CALL_POSITIONS` = 2,097,152 scored positions (`:2197`): one tile at 202k × ≤ 10 rows, **two tiles at layer 20** at 404k (5 rows + the rest), one tile for filtered rows. One `ds4_attn_index_select` per tile (`:2266`).
- `select_index_data` (`native/attention.cu:903` on `main`; this branch `:968`) per tile: `index_ids` (`:915`), the scorer `launch_index_scores` (`:921`), the selection, `chronological_ids<512>` (`:946`), and at layer 20 `rank_blocks` (`:950`) + a selection of 2,048 + `chronological_ids<2048>` (`:953`).

Production flags: `WW_PREFILL_SAMPLED_TOPK=1` (applies to decode too: `prompt_sampled_topk` only asks for score mode ≥ 2, rows > 1, width ≥ 8,192), `WW_BATCH_TOPK=1`, `WW_DECODE_INDEX_MMA=1`.

| Case | Selection launches per tile (`native/attention_index.cuh`) | Count |
|---|---|---:|
| Owner layer, 202k, rows ≥ 2 | `index_ids`; `sample_threshold<8>` (`:236`), `merge_thresholds` (`:238`), `collect_above_threshold` (`:243`), `finish_compact_top` (`:245`), `materialize_rescue_ranks` (`:248`); rescue `select_tile` 2 tile passes (`:263`: 202,004 → 25,600 → 3,584) + final (`:269`), all early-exiting unless the sample missed; `chronological_ids` | **10** |
| Layer 20, 404k, per tile (2 tiles) | as above but 3 tile passes (404,005 → 51,200 → 6,656 → 1,024) + final: 11; then `rank_blocks`, and `sort_index_rows` (`:283`) on 50.5k block keys: `wide_index_sort` holds (50,501 ≥ rows × 8,192 for 5 and 3 rows), so **one `cub::DeviceTopK::MaxKeys` per row** (`:299`, ~3 CUB kernels each), then `chronological_ids<2048>` | **11 + 2 + ~3 × rows** (≈ 45 per session at 8 rows) |
| Filtered layer, 16,384, rows ≥ 2 | `index_ids`, `sample_threshold<1>` (`:240`), collect, finish, materialize, 1 tile pass + final, chrono | **8** |
| Any layer, 1 row | `index_ids`, `rank_positions`, `DeviceTopK::MaxKeys` (~3), chrono | **~6** |

Why so many: the sampled path is a chain of dependent steps (threshold → collect → sort → exact rescue), each a separate launch sized for one session's rows (grids of 1–8 CTAs per row), and the rescue launches are issued unconditionally because the host cannot know (without a sync) whether a row's sample missed. Per C6 step that is ≈ 3 × 6 × 10 + 4 × 6 × 8 + 6 × 45 ≈ 640 selection-family launches, plus 54 scorer launches.

## 3. Design

### 3.1 Queue and flush (`src/attention.rs`, `src/attention_index_batch.rs`)

- `forward_group` (grouped decode only: `WW_GROUP_ATTN`, not prompt, plus `WW_FAST_ATTN`, `WW_GPU_INDEX`, the flag, and a compressed layer) creates an `index_batch::Batch` before the span loop, like the `WW_CP_INDEX` batch.
- `apply_span` passes it to `select` only when the span's picks are consumed by the grouped attention launch after the loop: `collect` is set, no head-parallel peer, not a prompt chunk, fast attention, and `pos >= 64` (so every row of the span takes the tensor-core collect path; otherwise `sparse` would read the picks inline). Otherwise `select` runs as today.
- `select` builds the same tiles as `device_select` (`index_tiles`, the extracted planner both use) and, unless a tile has an FP8 score mode (3/4: needs a query staging buffer; never a decode mode), queues one `Job` per tile: keys handle, queries/weights at row `t`, candidates (filtered tiles), picks `+ t × 512`, out blocks `+ t × 2048` at layer 20, width, `pos + t`, ratio, rows, score mode. The span's index queries and weights (`Dev`) move into the batch so they live until the flush. The peer-index (TP prompt) case never batches (`peer_id == 0` only).
- After the span loop (and the CP-index flush), `index_batch::run_layer` runs under `with_arena_class(Indexer)`: it cuts the jobs into contiguous groups whose native workspace is ≤ `WW_INDEX_SELECT_BATCH_MIB` (default 64 MiB) and ≤ 64 jobs, allocates one workspace per group and calls `ds4_attn_index_batch` once per group. Then the grouped attention launch reads the picks, as before.
- A span that fails after queuing has its jobs discarded (`discard_span`) before its state is reset, as for the CP batch.

### 3.2 Native batch (`native/attention_index_batch.cuh`)

Per group, all on the owner's legacy stream (`ds_stream()`):

1. `ib_index_ids` — `index_ids` over every job's rows (per-job ids pointer, candidates, width, pos, ratio in an `IbIdsTable` kernel parameter).
2. The **unchanged scorer per job**: `launch_index_scores(score_mode, keys, q, w, ids, width, rows, scores, nullptr, candidates == nullptr)` — the same call as `select_index_data` (the `q8` argument is only read by FP8 modes, which are not batched). Mode 2 and mode 5 (`WW_DECODE_INDEX_MMA=3`, multi-row scorer on dense tiles with ≥ 2 rows, else mode 2) both write `scores[row][width]`, which is all the selection reads.
3. Selection over all rows of all jobs. Every kernel takes an `IbTable` (`__grid_constant__`, 8 + 64 × 72 B = 4.6 KB, within CUDA ≥ 12.1's 32 KB parameter limit): per job its scores, ids, scratch, picks, out blocks, first compact row, rows, width, sample parts, pos, ratio. grid.y (or grid.x) = compact row; a CTA finds its job by a scan over `first` (block-uniform) and exits when its tile lies past its row's width (**ragged rows and widths**).

**Stage 1** (`WW_INDEX_SELECT_BATCH=1`) runs `sampled_selection`'s arithmetic per row:

| Kernel | Today's counterpart | Notes |
|---|---|---|
| `ib_sample` grid (8, R) | `sample_threshold<8>` / `<1>` | parts per row from its width: 8 at ≥ 131,072 (`large_sample_width`), 1 at ≥ 8,192, 0 below (the sampled path's floor: such rows go straight to the tile selection) |
| `ib_merge` grid R | `merge_thresholds` | 8-part rows only; launched only if any |
| `ib_collect` grid (max ⌈w/1024⌉, R) | `collect_above_threshold` | |
| `ib_finish` grid R | `finish_compact_top` | rows with 512–2,048 qualifiers |
| `ib_rescue` pass p grid (max tiles at p, R) | the rescue `select_tile` passes | pass 0 reads the ranks straight from scores + ids (`materialize_rescue_ranks` dropped: it only copied those ranks); passes ping-pong between per-row buffers of `c1 = compact(w)` and `c2 = compact(c1)` slots; a row outside a pass, or a fast row, returns at once |
| `ib_rescue` pass −1 grid (1, R) | the final `select_tile` | each row from where its own chain ended |
| `ib_chrono` grid R | `chronological_ids<512>` | |

Layer 20's candidate blocks then run per job through `select_index_blocks` (the extracted `rank_blocks` + selection + `chronological_ids<2048>` of `select_index_data`).

Launches per group: 1 + jobs (scorer) + 7–8 + the rescue passes (2 at 202k, 3 at 404k, 1 at 16k); layer 20 adds 2 + ~3 × rows per job.

**Stage 2** (`WW_INDEX_SELECT_RADIX=1`, with the batch flag) replaces sample … chrono by three kernels, and does the same for layer 20's blocks:

1. `cudaMemsetAsync` of the group's histograms and counters (one call).
2. `ib_hist<false>` grid (⌈max w / 8192⌉, R): 12-bit histogram of the rank keys' top bits (63..52), shared-memory atomics, then nonzero bins added to the row's global histogram.
3. `ib_rcollect<false>`: every CTA recomputes the row's boundary bin b\* from the histogram (bins scanned from the top: keys above b\* < 512 ≤ keys at or above b\*), then appends keys with bin > b\* to the row's "sure" list (fewer than 512) and keys in b\* to the boundary list (≤ 32,768 kept; the count is always exact).
4. `ib_rfinish<false>` grid R, one CTA per row: `need = min(w, 512) − sure`. If the boundary holds more than `need` keys, it is refined digit by digit over bits 51..41, 40..30, 29..19, 18..8, 7..0 (2,048-bin histograms over the boundary keys whose higher bits match the prefix so far), stopping when the chosen digit's bucket holds exactly the remaining need; the resulting prefix (low bits zero) is the cutoff. The boundary keys come from shared memory (≤ 3,072), the global list (≤ 32,768) or, past that, a rescan of the row filtered by its first digit. Output: −1 everywhere, then the sure keys' ids and every nonzero boundary key ≥ cutoff, then a 512-key `BlockRadixSort` ascending → picks.
5. Layer 20: `ib_hist<true>`, `ib_rcollect<true>`, `ib_rfinish<true>` with K = 2,048 on `rank_blocks` keys computed on the fly (`IbKeys`: the same loop, `fmaxf` and boundary-block rule as `rank_blocks`).

Launches per group: memset + ids + jobs (scorer) + 3 (+3 at layer 20). No per-row CUB calls remain.

### 3.3 Output order and exactness

**Today's output is a function of the top-K set only.** A slot's rank key is `index_order(score, id)` = (score bits mapped to Rust `total_cmp` order) << 32 | `~id`, or 0 when `id < 0` (`attention_index.cuh:1`, `PositionRanks`, `rank_positions`). Every selection path (sampled + rescue, tiled, segmented sort, `DeviceTopK`) feeds the 512 slots it selected to `chronological_ids<512>`, which maps a key k to `k ? ~low32(k) : 0xffffffff` = the id (or −1 for 0) and sorts those 32-bit values ascending (`BlockRadixSort`, blocked in, blocked out): **the output is the selected ids in ascending position order with the −1s last.** Any order the selection produced is discarded. The same holds for the blocks (`chronological_ids<2048>` on `rank_blocks` keys, block id in the low bits). Verified against the existing CPU reference in `tools/check_prompt_selection.cu` (ids sorted as unsigned).

**The top-K set is unique.** Nonzero keys are pairwise distinct (the id is in the key; a valid key is never 0 because `~id` ≠ 0 for id ≥ 0). Only masked slots share a key (0). So the K largest keys are unique up to which zeros are taken, and all zeros map to −1. Hence: *any* exact top-K selection over the same keys yields bit-identical picks. NaN (either sign), ±inf, ±0 and denormals are just bit patterns in that order (the scorer writes −inf for masked ids; the rank of a masked slot is 0 regardless of its score).

**Stage 1 is today's per-row arithmetic.** Each kernel is today's kernel body with the row's base pointers and width from the table instead of `blockIdx.y × width`: the same sample indices `(index × w + w/2) / (2048 × parts)`, the same `wanted` index, the same threshold comparison, the same 2,048-slot overflow rule, the same rescue tile chain (`ib_compact` = today's `compact`). Differences, all set-preserving: rescue pass 0 reads `PositionRanks` instead of the materialized copy of the same values; rows below 8,192 keys (and single-row tiles) take the exact tile selection instead of tiled selection / `DeviceTopK`. Each row ends with the exact top-512 set → identical picks.

**Stage 2 is exact.** Let S be the boundary bin's keys. After each level, `prefix`/`mask` fix the high bits; the bins above the chosen digit hold `above` keys, all larger than every key in the chosen bucket, so `remaining` stays the number still needed from the bucket. When a bucket holds exactly `remaining` keys, all of them win; the cutoff (prefix with low bits zero) then satisfies: for k ∈ S, k ≥ cutoff ⇔ k's masked bits ≥ prefix ⇔ k is in a bin chosen above at some level or in the final bucket. So {k ∈ S : k ≥ cutoff} is exactly the `need` largest of S (64 bits fixed at the last level: the bucket is one key, or only equal zeros). With masked zeros, the count can exceed `need` only by equal zeros; they are never written (the output is prefilled with −1), and the number of −1s comes out right because every nonzero winner is written exactly once and the rest of the 512 slots stay −1. Sure keys are nonzero (bin > b\* ≥ 0). For rows with fewer than K keys, b\* = 0 and everything is selected. The CPU model in `src/attention_index_batch.rs` (`radix_k`, which mirrors the kernels' bin search, digit sequence, early stop and cutoff) is checked against sort-and-take on rows with exact ties, both NaN signs, infinities, signed zeros, denormals, masked slots, all-equal rows (refinement down into the id bits) and narrow score ranges, for K = 512 and for block keys with K = 2,048. It caught the zero-duplicate case during development.

### 3.4 Today's path after the refactor

`select_index_data` now calls three helpers with the same launches in the same order: `select_rank_rows` (the former `select` lambda), `select_index_blocks` (rank_blocks + selection + chronological_ids<2048>) and `select_scored` (selection half; also used by the test fixture `ds4_attn_index_select_scored`). No argument changed.

### 3.5 Scratch layout and arena

One workspace per group (`Layout`, 256-byte slices), sized by `ds4_attn_index_batch_bytes`:

- radix front (zeroed per group): rows × 4,096 histogram words + rows × 4 counters (sure, boundary, bin, pad); a second set when any job writes blocks;
- per job: ids `rows × w` int, scores `rows × w` float (the scorer's I/O, 8 B per key: this is ~85 % of the workspace), then
  - stage 1: rows × (2,048 candidates + threshold + count + c1 + c2) 64-bit slots; layer 20 adds `select_index_blocks`'s rank/sorted (rows × ⌈w/8⌉ × 8 B each), offsets and CUB temp;
  - radix: rows × (512 + min(w, 32,768)) slots, layer 20 adds rows × (2,048 + min(⌈w/8⌉, 32,768)).

| Tile | Today (per call) | Stage 1 per job | Radix per job |
|---|---:|---:|---:|
| 202k × 8 rows | ~39 MB | 14.9 MB | 15.1 MB |
| 404k × 5 rows (layer 20) | ~48 MB | 22.6 MB + CUB temp | 18.9 MB |
| 16,384 × 8 rows (filtered) | ~3 MB | 1.3 MB | 2.1 MB |

Today one workspace is live at a time (reused per session); the batch holds one per group, so **peak transient grows** from ~48 MB to ≤ the budget (default 64 MiB: ~4 owner-layer sessions or 2–3 layer-20 tiles per group, so ~2 groups per owner layer, ~5 at layer 20 and 1 per filtered layer at C6). A bigger `WW_INDEX_SELECT_BATCH_MIB` gives one group per layer but its workspace exceeds the arena's 64 MiB slice limit and takes the pooled transient path (counted by arena v2).

**Arena v2 audit** (entries `WW_INDEX_SELECT_BATCH`, `WW_INDEX_SELECT_RADIX` added to `ALLOW_LIST`, `Either`): the held queries/weights are arena slices from `project`, kept alive across the spans of one `forward_group` call (never across steps); the group workspace is one slice per group (class Indexer). Every reader of those slices (batched ids, the scorer, the selection kernels, layer 20's blocks) is enqueued on the owner's legacy stream before the slice drops; no side stream, copy engine or peer touches them. The outputs (picks, blocks) are session `GpuBuffer`s, outside the arena.

## 4. Flags, counters

- `WW_INDEX_SELECT_BATCH=1`, `WW_INDEX_SELECT_RADIX=1` (needs the batch flag), `WW_INDEX_SELECT_BATCH_MIB` (default 64). All three in `gen_override.py` EXTRA (bare keys); `override.yml` regenerated.
- `/metrics` `index_select_batch` (present with the flag): `layers`, `groups`, `jobs`, `rows`, `discarded`, `unbatched` (FP8 score mode), `radix`.
- `nsys_path_families.py`: the `ib_*` kernels are added to the "indexer top-k select" family.

## 5. Tests

CPU (`cargo test --release --locked --features recipe-prefill,flashinfer-prefill`: 292 passed / 0 failed / 81 ignored, plus `hop_fusion_stage0` 10 passed; `env -u SHELLOPTS bash tests/run_moe_pressure.sh <libds4.a>` passed):

- `job_layout_matches_native` — `Job` = native `IndexBatchJob` (72 B), 64 jobs.
- `session_jobs_pack_the_device_select_tiles` — layer 20 at 404k × 8 rows gives tiles (0, 5, 404,005) and (5, 3, 404,008) with picks/queries/weights/out-block offsets `t × 512 / 4096 / 32 / 2048`; layer 20 below the block budget has no blocks; owner layer one tile; filtered layer reads candidates at row offsets; tile bound.
- `fp8_scorers_are_not_batched`, `groups_respect_budget_and_job_cap`, `budget_parses_mib`.
- `workspace_bytes_cover_the_scorer_and_selection` — native sizing (host-only), 4 × 202k × 8 per 64 MiB, 6 sessions → 2 groups, ragged sums, invalid inputs rejected.
- `radix_model_selects_the_exact_top_512`, `radix_model_selects_the_exact_candidate_blocks` — §3.3 models; `rescue_buffers_hold_every_pass` — c1/c2 hold every rescue pass up to 2,097,152 keys; `rank_keys_are_unique_and_nonzero_when_visible`.

GPU (ignored, need `WW_TEST_DEVICE`; **not run**):

- `cuda_index_select_batch_matches` (stage 1) and `cuda_index_select_radix_matches` (stage 2). Each runs (a) **crafted scores** for 1, 3 and 6 sessions with ragged rows 1–9 at six shapes (25k ratio 2, 202k ratio 2, layer 20 404k ≤ 5 rows with blocks, filtered 16,384 with random candidate blocks incl. −1 padding, short ratio-2 rows below the 8,192-key sampled floor at ≤ 4,096 and 4,097–8,191 keys, and 514 keys × 9 rows whose first rows see < 512 keys, i.e. a −1 tail), rows of six score kinds (wide random, heavy ties, NaN ±/±inf/±0/denormals, all-equal, narrow range, small integers), today's selection per session via `ds4_attn_index_select_scored` (also checked against a host sort), the batch with the same ids/scores placed at `ds4_attn_index_batch_offsets`; picks and blocks compared bit for bit; (b) **end to end** with the real scorer (random E4M3 keys, queries, weights) in modes 2 and 5: `ds4_attn_index_select` per session vs `ds4_attn_index_batch`.

```bash
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" WW_TEST_DEVICE=0
for sampled in 0 1; do
  WW_PREFILL_SAMPLED_TOPK=$sampled WW_BATCH_TOPK=1 cargo test --release --locked --features recipe-prefill,flashinfer-prefill \
    cuda_index_select_ -- --ignored --test-threads=1 --nocapture
done
```

## 6. A/B plan (2-sample cap)

r73 protocol (kernel roofline §4): one session at 600 W, fresh prefix tier, every boot `WW_STEP_TIMING=1 WW_MOE_STATS=0`, core dumps and watchdog on, image from this branch (flags unset = production path).

1. **Identity tests** above, before any boot.
2. **Poison boot** `PS`: `WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1 WW_DECODE_ARENA_POISON=1`, cold 404k prime + one C6 wave: no `POISON CHECK FAILED`, survivors 0.
3. **Bracket C / X1 / X2 / C2** (one boot each, in this order):
   - C = production; X1 = `WW_INDEX_SELECT_BATCH=1`; X2 = `WW_INDEX_SELECT_BATCH=1 WW_INDEX_SELECT_RADIX=1`; C2 = production.
   - Per boot: prime; C6 404k `tools/long_decode.py --clients 6 --output 768 --rounds 2`; C1 404k `--clients 1 --rounds 2`; 25k `tools/edit_scaling.py --clients 6 --waves 2 --vary 7`. Two samples per phase.
   - Driver as r73: `C="WT=/tmp/ds4-topk-batch,WW_IMAGE=<img>,WW_STEP_TIMING=1"`, arms `"C:abx,$C,$K"`, `"X1:abx,$C,WW_INDEX_SELECT_BATCH=1,$K"`, `"X2:abx,$C,WW_INDEX_SELECT_BATCH=1,WW_INDEX_SELECT_RADIX=1,$K"`, `"C2:abx,$C,$K"`.
   - Optional X3 (only if X2 passes and its nsys shows ≥ 2 groups per owner layer): X2 + `WW_INDEX_SELECT_BATCH_MIB=256` (one group per layer, pooled workspace).
4. **nsys light gate** on the best arm (`WW_NVTX=1`, `nsys-light.yml`, 6 s C6 + 2.5 s C1): `nsys_idle_ledger.py --layers --pairs --json`, then `nsys_path_families.py` on the JSON.

**Gates:**

- **sha256 identity:** prime / C6 / C1 / 25k output hashes identical in C, X1, X2, C2.
- `/metrics` `index_select_batch`: `layers` > 0, `jobs` = sessions × tiles per index layer, `discarded` 0, `unbatched` 0.
- Poison clean; no Xid, core or fatal line, watchdog silent; fills ≤ 1.05×; 25k within the C–C2 band.
- **nsys:** family "indexer top-k select" on the C6 path **2.78–2.94 → ≤ 1.0 ms** (X2; ≤ 1.2 for X1), C1 0.58 → ≤ 0.15; selection-family launches per C6 step down ~10× (≈ 640 → ≤ 90 for X2 at the default budget; ≤ 50 with one group per layer); "indexer score" family unchanged (± noise); no other family worse by > 0.2 ms (C6) / 0.05 ms (C1).
- **Speed:** C6 `forward_ms` ≤ min(C, C2) − 1.5 (X1) / − 2.0 (X2); C1 step −0.25; quote the ±8 % C6 tok/s band.

**Promotion:** keep-gains rule. Then the usual flow (not part of this branch): `production.env`, `gen_override.py` (EXTRA → production key), `override.yml`, the profile, `engine.md`, the `~/llm` template and `sync` ×2.

## 7. REVIEW-CHECKLIST (self-audit)

- [x] Flags default off; unset → `select` passes `None`, `device_select` unchanged (tile planner extracted, same arithmetic; `select_index_data` refactor keeps launches and arguments).
- [x] Deferral only where the picks are read after the span loop (collect path from row 0, no peer, decode, fast attention, `pos ≥ 64`); `graph_body` and `forward_group_tp` pass `None`.
- [x] Failed spans: jobs discarded before the state reset (picks, keys, blocks would dangle).
- [x] Jobs keep the session's queries/weights alive (`Dev` moved into the batch); key handles are session state, untouched between queue and flush (same as the CP batch and the deferred `FastTok` value pointers).
- [x] Layer 20 blocks are written before layers 24–36 read them (flush inside layer 20's `forward_group`).
- [x] Ragged rows/widths: every kernel exits per CTA for tiles past its row; per-row rescue chains computed on device; `ib_find` block-uniform; ballots in full warps.
- [x] Scorer call identical (FP8 modes excluded); modes 2 and 5 write the same layout.
- [x] Exactness argument §3.3; CPU models; GPU identity tests written (not run).
- [x] Arena v2 allow-list entries with the audit; `/metrics` counters; `gen_override.py` + `override.yml`; `engine.md` rows; `nsys_path_families.py` family names.
- [x] Shared memory ≤ 48 KB static (`ib_rfinish` 44.1 KB / 42.1 KB), no spills (`-Xptxas -v`).
- [ ] GPU identity tests, poison boot, A/B, nsys gate — need the GPU owner.

## 8. Doubts

1. **Not run on a GPU.** All exactness evidence is the proof, the CPU models (which mirror but are not the kernels) and compilation. A kernel indexing bug would show in the identity tests; run them first.
2. **Workspace growth.** The batch keeps every session's scores alive until the flush: peak transient per group ≤ 64 MiB by default vs ~48 MB today. With the default budget C6 still needs ~2 groups per owner layer and ~5 at layer 20, which caps the launch reduction; a larger budget leaves the arena (pooled path). Fusing the selection into the scorer would remove this, but that touches the scorer (out of scope).
3. **Radix boundary sizes are data-dependent.** The first digit has only sign + exponent + 3 mantissa bits, so a narrow score distribution puts many keys in the boundary bin: up to 32,768 per row they are refined from the global list in one CTA (≤ 5 passes), beyond that the CTA rescans its row per digit (exact, but tens of µs). Watch `ib_rfinish` time in the nsys gate; if it is long, a second multi-CTA histogram pass over the boundary (one more launch) is the fix.
4. **`ib_collect` / `ib_hist` CTAs re-read the 16 KB row histogram** (each collect CTA recomputes b\*): ~25 CTAs per 202k row → ~19 MB of L2 reads per 48 rows; a tiny per-row "pick b\*" kernel would trade that for a launch.
5. **Large kernel parameters** (4.6 KB `IbTable`) rely on CUDA ≥ 12.1's 32 KB limit (13.5 here); each launch uploads the table.
6. **Stage 1 at layer 20** still runs the blocks per job (one `DeviceTopK` per row): most of the layer's launches. Only the radix stage removes them.
7. Pre-existing: the "indexer top-k select" family does not list `DeviceSegmentedRadixSort*` kernels (used when `wide_index_sort` is false), so today's family can under-count; X1/X2 compare against the same C.
