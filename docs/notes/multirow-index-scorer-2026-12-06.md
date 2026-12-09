<!-- status: promoted
conclusion: Multi-row decode indexer scorer (`WW_DECODE_INDEX_MMA=3`, R3-4); live.
link: ../../benchmarks/reports/r3-kernels-20261206.md
-->
# Multi-row decode indexer scorer (R3-4, 2026-12-06)

TODO item 1, round 3, experiment R3-4. This is candidate B from the owner-phase kernel analysis (`docs/notes/owner-phase-kernels-2026-12-06.md` on `experiment/owner-phase-kernels`): one CTA scores a key tile for all of a session's verification rows, so the keys are read once per call instead of once per row.

- Branch `experiment/multirow-index-scorer` (from `main` `0d2430e`), worktree `/tmp/ds4-multirow-scorer`.
- Flag: **`WW_DECODE_INDEX_MMA=3`**, default off. `=1` (production) is unchanged.
- **No GPU was used for this note.** The numbers below are taken from the existing captures, or are estimates from instruction counts. This note makes no performance claim.

## 1. Mode 2 today

### Who calls it, with how many rows

- Decode calls `select` once per session for each index layer.
  - Layers 2, 8 and 14 have ratio 2: 202,112 keys at 404k.
  - Layer 20 has ratio 1: 404,224 keys.
  - Layers 24, 28, 32 and 36 score 16,384 gathered candidates per row.
- `device_select` splits the session's `n` verification rows into calls of `rows = min(n, 2,097,152 / width)`. The cap bounds the selection workspace, which is 24 B per position.
- In the r68c captures, C1 has 7–8 rows per session, because speculative verification is on. C6 has 33–40 rows over six sessions, which is about 6–7 per session.
- So each call has **r ≈ 7–8 rows at C1 and at C6**. The assumption "r = 1 at C1" does not hold for this engine.
- Rows per call at 404k:

  | Layers | Rows per call |
  |---|---|
  | Ratio-2 layers | all 7–8 rows (cap 10) |
  | Layer 20 | cap 5, so two calls (5 + 2–3 rows) |
  | Filtered layers | up to 128, but every row has its own key list |

### Data flow of `score_mma_keys<false>` (mode 2)

- **Grid:** (`ceil(width / 256)`, `rows`). Each block has 8 warps. Each warp scores 2 tiles of 16 keys, for **one** row (`blockIdx.y`).
- **Prologue, per block:** the block reads the row's 32 × 128 FP32 query (16 KB) and converts it with `fast_bf_pair` (BF16, RN) into the B-register layout `q[4][8][2][32]` in shared memory. It also reads the row's 32 head weights as `bf16(bf16(w) / 64)`. At 202k keys, that is 790 blocks × 16 KB = **12.9 MB of query reads per row**.
- **Keys, per warp tile:**
  - Each lane reads its key ids from the row's `ids` (built by `index_ids`: `slot`, or −1 past the row's causal limit).
  - It then gathers the A fragments: 32 two-byte E4M3 pairs per lane (`index_key_pair`), 8 bytes per key row per instruction.
  - A masked id loads key 0.
  - Per row, that is all `width` keys × 132 B: **26.7 MB per row at 202k**. Only the first row misses to HBM; the 128 MB L2 serves the other rows.
- **MMA:**
  - `c[g]` for the head groups g = 0..3 starts at zero.
  - For k = 0..7 (16 features each), `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` runs with A = 16 keys × 16 features and B = 8 heads × 16 features. That is 32 HMMA per tile.
  - The feature reduction is the chained FP32 accumulation of 8 MMAs per (key, head).
- **Epilogue:**
  - The C fragments go through `dots[warp][head][key]` (shared memory, stride 20).
  - Lane L < 16 then computes `score = 0; for h in 0..32: score = fmaf(max(0, dot[h] * scale), weight[h], score)`, where `scale` is the key's FP32 scale.
  - It writes `-inf` when the id is −1.
- **The "mode 2 output class"** is this: the BF16 rounding of the query, the hardware's m16n8k16 accumulation over k = 0..7, and the ordered FP32 FMA chain over the heads.

### What bounds it

The captures give the following (C6 404k):

| Quantity | Value |
|---|---|
| Scoring per step | 3.36 ms |
| Achieved rate | ~100 TFLOP/s (13.2 GFLOP for 8 rows × 202k keys, ~130 µs per call) |
| Unique HBM rate | 0.21 TB/s |

- **MMA bound?** No. 100 TFLOP/s is about 20 % of the card's nominal dense BF16 rate with FP32 accumulation. The ~500 TFLOP/s figure comes from the data sheet and was not measured here.
- **HBM bound?** No. Unique bytes reach 0.21 of 1.79 TB/s.
- **L2 byte bound?** Unlikely.
  - Per row, a call moves about 41 MB from L2 to the SMs: 26.7 MB of keys, 12.9 MB of query prologue, 0.8 MB of ids and 0.8 MB of scores. That is about 330 MB in ~130 µs at 8 rows, or ~2.5 TB/s.
  - This is a moderate rate for the 188-SM L2. Without `ncu` counters it cannot be ruled out completely.
- **What the instruction model points at:** the per-row key gather and the prologue, which are latency- and LSU-bound. Per SM and per row at 202k (1,075 keys, 67 warp tiles):

  | Work | Cost per SM per row |
  |---|---|
  | Key gather: 32 `LD.U16` per tile, each touching 8 key rows (≈ 8 L1 wavefronts) | ~17k L1 wavefront cycles ≈ **6.6 µs** |
  | MMA: 2,150 HMMA at the nominal 4 cycles per SM | ≈ **3.3 µs** |
  | Prologue: 4.2 blocks × (16 KB L2 read + 16 shared stores per thread with 8-way bank conflicts) | ≈ 1–2 µs |
  | Epilogue (shared transpose + 32-step FMA chain) | ≈ 1 µs issue |

  - The parts sum to ~12–13 µs, against the ~16.5 µs per row that the capture implies.
  - **About 60–70 % of each row's time is spent on work that is identical for every row** (key gather, conversion, prologue re-reads). The multi-row scorer removes that repeated work.
  - Confirming this needs `ncu` (L1 wavefronts, `lsu` and tensor pipe utilisation) on the identity test's shapes. That is an optional step in the validation plan.
- **Precedent:** the FP32 packed scorer's key sharing (`WW_PAIRED_INDEX`, `benchmarks/reports/paired-index.md`) cut kernel time by only ~5 %. That kernel was bound by FP32 FMA throughput, so sharing keys removed little. Mode 2 is the reverse case: its arithmetic runs on the tensor pipe, which is mostly idle.

## 2. The multi-row kernel (`score_mma_rows`, internal mode 5)

- **CTA:** 16 warps, 512 threads, `__launch_bounds__(512, 1)`.
- **Shared memory:** the B tiles of up to 8 rows (8 KB each) plus their weights, 8.3 KB per row, dynamic, at most 66.5 KB. There is no `dots` array; the epilogue uses shuffles.
- **Prologue:** for each row of the CTA, the same `fast_bf_pair` conversion into the same `q[4][8][2][32]` layout, and the same `bf16(bf16(w) / 64)`.
- **Tile loop:**
  - It is grid-strided over 16-key tiles.
  - For each tile, the warp gathers the A fragments **once** (the same 32 E4M3 pairs, the same conversion instruction, 32 registers) and reads the key's scale once.
  - It then loops over the CTA's rows. For each row:
    - `c = 0`;
    - the same 32 `fast_mma` calls, k-outer and g-inner;
    - a shuffle transpose;
    - mode 2's FMA chain;
    - the row's id from `ids` decides `-inf` or the score.
- **Key traffic drops r×.** The query prologue drops from ~790 blocks per row to ~188 (one resident CTA per SM).
- **Launch shape:**
  - Rows are split into `ceil(rows / 8)` chunks, balanced, of at most 8 rows.
  - When `width / 256` blocks would not cover the SMs, the rows are split further, into chunks of about 2 rows (`ceil(rows / 2)` chunks at most). The chunks are balanced as `ceil(rows / chunks)` rows per CTA, so odd row counts (3, 5, ...) can leave a 1-row last chunk. That chunk runs the same arithmetic and is harmless.
  - `grid.x` is SMs × resident CTAs ÷ chunks, from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, cached per device. It is capped by the tile count.
- **Resources (ptxas, sm_120f):** 96 registers, 0 spills, one barrier. Mode 2 uses 40 registers, 28.8 KB of static shared memory and 3 CTAs × 8 warps per SM. Mode 5 runs 1 CTA × 16 warps per SM, limited by registers and, at 7–8 rows, by shared memory.

### Exactness argument (why every score bit equals mode 2)

Take one row `t` and one unmasked key `id` (dense scan, so `id == slot`).

1. **A operand.** Both kernels read the same bytes, `keys + id·132 + 16k + 2(lane % 4)` (+8) for k = 0..7, and convert each two-byte pair with `__nv_cvt_fp8x2_to_bf162raw(…, E4M3)`. The conversion is exact and deterministic. Mode 5's `index_key_bits` is `index_key_pair` without the load. The lane and register placement are identical (`lo`/`hi` from the same shuffles of the tile's ids).
2. **B operand.** The same FP32 query words go through the same `fast_bf_pair` into the same `[g][k][half][lane]` slot. Mode 5 only adds a leading row index in shared memory.
3. **MMA.** For every head group g, both kernels issue `mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32` for k = 0, 1, …, 7, with the accumulator starting at zero (SASS: the first HMMA of each chain takes `RZ` in both kernels; 32 HMMA in both). Each output element D[key][head] depends only on row `key` of A, column `head` of B and C[key][head]. So the following do not change any element:
   - the other rows of A: the masked keys hold key 0 in mode 2 and their own slot in mode 5, and keys of other tiles are not involved;
   - the warp, CTA or grid that issued the MMA;
   - the order in which independent chains (g) are interleaved.

   The owner-phase tile change (candidate A) and `packed_dense_matches_mxfp8_and_is_batch_invariant` rely on the same per-element independence.
4. **Rows as the N dimension: not used.** Batching rows into N would put different rows into one MMA. Per-element independence would still hold, but the B layout and the head order would change (N = 8 is one head group of one row). The kernel keeps mode 2's MMA per row exactly, so this question does not arise.
5. **Epilogue.** Mode 2 moves `c` through shared memory; mode 5 moves it through `__shfl_sync`. Both are bit moves. Lane L < 16 owns key L: head h is in lane `4(L % 8) + (h % 8) / 2`, element `h % 2` for keys 0–7 and `2 + h % 2` for keys 8–15. This is the inverse of mode 2's store `dots[8g + 2(lane % 4) (+1)][lane / 4 (+8)]`.

   The arithmetic is unchanged: `score = 0`, then for h = 0..31 in order `fmaf(fmaxf(0, dot·scale), weight[h], score)`, with the same `scale` word (key `id`'s, since `id == slot`) and the same weight. SASS has 32 FMNMX, 32 FFMA and the 32 `dot·scale` FMULs in both kernels. `fmaxf` sits between the multiply and the FMA, so no contraction is possible. attention.cu is built without `--use_fast_math`.
6. **Masking.** Both kernels write every slot below `width`: `-inf` exactly when the row's id is −1. Slots past `width` are written by neither.

Mode 5 therefore applies only when the ids are dense (`id ∈ {slot, −1}`). In `launch_index_scores` that is `dense_keys` (no candidate list). In Rust it is `!filtered`.

### Dispatch and preconditions

- **Rust** (`index_score_mode` → `decode_score_mode`) returns mode 5 only when all of these hold:
  - decode (`!target_prefill`);
  - `WW_DECODE_INDEX_MMA=3`;
  - not filtered;
  - `rows ≥ 2`;
  - `width ≥ 16,384`;
  - `rows × width ≤ 2,097,152`.

  Everything else gets mode 2. The callers' row split always satisfies the position cap; the CPU test checks this.
- **Native** (`launch_index_scores`) checks the preconditions again (`dense_keys && rows ≥ 2`) and otherwise runs mode 2's kernel.
- **Context-parallel scans** (`WW_CP_INDEX`) give each row its own key stream through `row_keys`, and `attention_cp_index.cuh` launches `score_mma_keys<false>` directly. `cp_score_mode` maps mode 5 to 2 before `cp_index::queue`, so the CP path stays enabled and unchanged.
- **Prompt paths and the TP2 peer prompt index** never see mode 5.
- **Selection is unchanged.** Mode 5 ≥ 2, so `prompt_sampled_topk` (production sets `WW_PREFILL_SAMPLED_TOPK=1`) takes the same sampled path as mode 2.
- **FP8 query staging** is keyed on modes 3 and 4 only (`index_mode_fp8`, `matches!(mode, 3 | 4)`). Previously it was `mode ≥ 3`.
- **First launch per device:** it runs `cudaDeviceGetAttribute`, `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)` and the occupancy queries (the same pattern as `recipe_prefill.cu`). Production does not use decode graphs. These are not stream operations, but with `WW_DECODE_GRAPH` the first mode-5 launch on each device must happen eagerly (warm-up decode, or any uncaptured step) before a capture records it. Otherwise a rejected call invalidates that capture and the segment runs eagerly. Combining mode 3 with decode graphs would need an explicit eager warm-up of this kernel per device.

## 3. Expected time (estimate, not measured)

- **Per call, ratio-2 layer at 7 rows:**
  - mode 2: ~7 × 16.5 ≈ 115 µs;
  - mode 5: one gather (≈ 6.6 µs-equivalent per SM) + 7 × (3.3 µs nominal MMA ÷ 50–70 % efficiency + ~1 µs epilogue), partly overlapped across 16 warps: **~35–55 µs**.
- **C6 404k:**
  - 94 % of the scoring FLOPs are dense, multi-row calls.
  - **3.36 ms → ~1.1–1.8 ms per step (−1.6 to −2.2 ms, about 2–3 % of a ~71 ms step).**
  - The floor is ~0.7 ms: the MMA at the nominal rate for 0.35 TFLOP per step, overlapped with one HBM read of each session's keys per call (1.1 GB per step, 0.63 ms).
- **C1 404k:** 0.66 → ~0.25–0.35 ms. C1 also scores 7–8 rows per call.
- **25k:**
  - Ratio-2 scans (12.5k keys) stay on mode 2.
  - Layer 20 (25k keys, 7–8 rows) runs mode 5, with 2 CTA row chunks to fill the SMs.
  - Expected change: within noise.
- **Not covered:** the selection chain (~2.9 ms at C6). That is candidate C.

## 4. Risks

- **Occupancy and latency hiding.**
  - There is 1 CTA (16 warps) per SM, against mode 2's 24 warps. Each warp runs r × 32 HMMA in 4 independent chains per tile, and the next tile's gather is not prefetched.
  - If the gather latency shows up, two options: prefetch the next tile's 32 raw pairs (+32 registers, still under the 128-register cap for 512 threads), or switch to 8-warp CTAs.
- **Tail.**
  - 202k keys = 12,632 tiles over 3,008 resident warps, so 4.2 tiles per warp. The last round leaves ~80 % of the warps idle for one tile time.
  - Layer 20 uses two calls (cap 5 rows), so its keys are read twice.
  - Raising the per-call cap for mode 5 would grow the selection workspace; that is a separate change.
- **Register pressure.** 96 registers, no spills. An increase past 128 would force spills at 512 threads, so the ptxas line should be re-checked after any edit.
- **Short scans.** Below 16,384 keys the kernel stays off by policy. Above that, when `width / 256` blocks would not cover the SMs, the native shape splits the rows into more CTA chunks (about 2 rows each; odd counts can leave a 1-row last chunk), so a 25k layer-20 call with 8 rows runs 2 chunks × 98 CTAs.
- **Correctness.** The argument above rests on per-element MMA independence and on the lane mapping of the shuffle transpose. The ignored GPU test checks both on the real shapes before anything else runs.

## 5. Tests and build

- **CPU test** `attention::tests::multirow_index_mode_needs_a_shared_dense_scan` covers:
  - strict parsing (only `1` and `3` enable the MMA scorer);
  - mode 5 only for dense scans with ≥ 2 rows, ≥ 16,384 keys and within the cap;
  - mode 2 for single rows, filtered rows, short scans and over-cap calls;
  - the callers' row split staying inside the cap;
  - `cp_score_mode` mapping 5 to 2 (and supported by `cp_index`) while leaving modes 0–4 alone.
- **Ignored GPU test** `cuda_multirow_index_scores_match_mode2_bit_for_bit` (new test entry `ds4_attn_index_score_rows`: `index_ids` + `launch_index_scores` on device buffers):
  - **Data:**
    - random finite E4M3 keys (NaN codes avoided);
    - scales 2^-12..2^3, half of them not powers of two;
    - queries over 9 binades, both signs;
    - weights of both signs.
  - **Shapes:** ratio 2 and ratio 1 (layer 20) at 16k, 65k/101k and 404k positions, rows 1..12, with causal masked tails, and without ids for rows 2/6/10.
  - **Checks:**
    - mode 5 against mode 2, comparing `to_bits` on every score;
    - different NaN pre-fills, so a score left unwritten by either kernel fails the comparison;
    - the masked-score count against the causal formula.
- **Existing ranking test.** `cuda_index_matches_cpu_ranking_across_causal_thresholds` now also runs mode 5. That covers the full selection, out-blocks, filtered (fallback) calls and 129-row chunking.
- **Build and checks:**
  - The release build (`recipe-prefill,flashinfer-prefill`) has the same 9 pre-existing warnings, none in the touched code. nvcc reports only the pre-existing `#177-D` lines 156–179 in attention.cu.
  - `cargo test --no-run` passes.
  - CPU suite (`CUDA_VISIBLE_DEVICES=` empty, `--skip cuda`): 214 passed, 0 failed, 22 ignored.
  - `git diff --check` is clean.

## 6. GPU validation plan (2-sample cap)

1. **Identity first.** Use one free inference GPU, with no server running. Stop on any differing bit.
   ```sh
   WW_TEST_DEVICE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     cargo test --release --locked --features recipe-prefill,flashinfer-prefill -- \
     --ignored cuda_multirow_index_scores_match_mode2_bit_for_bit cuda_index_matches_cpu_ranking_across_causal_thresholds
   ```
   - Optional, a few seconds: `ncu --kernel-name regex:score_mma --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis` on the same test, filtered to the 202k × 7 and 404k × 5 shapes. It checks the bound (tensor-pipe and L1/LSU utilisation, mode 2 against mode 5), and gives each kernel's standalone duration.
2. **A/B/A at C6 404k (primary) and C1 404k.**
   - Run C6 before C1 on every boot. Each run is 2 waves after the warm-up. Then run the 25k check.
   - Arms:
     - C: production (`WW_DECODE_INDEX_MMA=1`);
     - X: production with `WW_DECODE_INDEX_MMA=3`;
     - C again.
   - All arms run with `WW_STEP_TIMING=1 WW_MOE_STATS=0`. The harness already forwards the variable (`override.yml`).
   - **Primary metric:** C6 `forward_ms` per step. Expected −1.6 to −2.2 ms.
   - **Also record:**
     - C1 step (expected −0.3 to −0.4 ms);
     - 25k (expected flat);
     - hashes: prime, C6 18/18, C1 3/3, 25k 2/2, all **identical to C**, since mode 5 is bit-identical;
     - fills, VRAM floors;
     - Xid before and after, no fatal line or core.
3. **Light nsys** (one boot, X arm): the `nsys-light.yml` C6 capture as in G0, analysed with `nsys_owner_phase.py` from `experiment/owner-phase-kernels`.
   - Confirm that `score_mma_rows` replaces `score_mma_keys` on layers 2/8/14/20, and that the filtered layers still use `score_mma_keys`.
   - Read its per-launch duration at 202k × 7 (estimate 35–55 µs, against ~115 µs) and at 404k × 5.
   - Check the scoring total per step (3.36 ms in G0).
4. **Promotion rule:**
   - C6 better beyond the A–A spread, C1 and 25k not worse;
   - identical hashes, fills ≤ 1.05×, no fault.

   Production would then set `WW_DECODE_INDEX_MMA=3` in `production.env`, the profile and the compose environment. The output class does not change.
