<!-- status: measured
conclusion: Owner-phase attention/indexer kernel profile and candidates (R3-2); candidate B became the multi-row scorer.
link: ../../benchmarks/reports/r3-kernels-20261206.md
-->
# Owner-phase attention/indexer kernels (R3-2, 2026-12-06)

TODO item 1, round 3, experiment R3-2. The goal is to shorten the owner-only attention/indexer phase at the kernel level, because the route read-back waits behind it on every decode layer. This note covers four parts:

1. a per-kernel profile of that phase at C1 and C6 404k, taken from the existing r68c captures;
2. a review of the kernel candidates;
3. the candidate implemented behind a flag (default off): **`WW_VERIFY_MX_TILES_UPTO`**;
4. the GPU validation plan.

**No GPU was used for this note.** All numbers below come from the existing nsys captures or are estimates. This note makes no performance claim.

Branch `experiment/owner-phase-kernels` (from `main` `0d2430e`), worktree `/tmp/ds4-owner-kernels`.

## 1. Profile

### Method

- **Captures:** G0 of the [F9 stage B/C report](../../benchmarks/reports/f9-graph-stage-bc-20261206.md). The image is r68c production plus `WW_NVTX=1 WW_MOE_STATS=0`, run under `nsys launch -t cuda,nvtx`.
  - C1 404k: 97 steps, 7–8 verification rows.
  - C6 404k: 77 steps, mostly 33–40 rows.

  The SQLite exports stay on the workstation (`results/agents/f9-graph-bc-20261206/G0-c{1,6}.sqlite`).
- **Script:** `benchmarks/harness/analysis/nsys_owner_phase.py`, new. It attributes every kernel to the engine-thread `attn_q` NVTX range it was launched from (one range per layer per pass). The owner of a range is the device that runs `fast_*`. For each kernel it splits the owner's time into three parts:
  - exclusive time: the kernel runs and no other owner kernel of the phase does (every range ran on a single owner stream, so exclusive time equals kernel time);
  - gaps before the kernel while the peer is busy (waiting on the peer);
  - gaps with both GPUs idle.
- **Supporting scripts:** `results/agents/owner-phase-kernels-20261206/owner_shapes.py` (per launch shape) and `owner_gaps.py` (gap and queue-depth distributions). The raw outputs are in the same directory.
- **No SM clocks are available.** These captures have no `GPU_METRICS` table: nsys ran without `--gpu-metrics-devices`, so there are no clock samples. `TARGET_INFO_GPU` gives only the nominal values: 2.617 GHz, 188 SMs, 1.79 TB/s.

### Owner phase per step

| | C1 404k | C6 404k |
|---|---:|---:|
| Owner phase wall (first to last owner kernel, summed over 40 layers) | **10.28 ms** | **26.10 ms** |
| Owner kernel time (serial chain: one stream) | 6.79 | 19.34 |
| Owner gaps while the peer is busy (TP-dense join: `interleave` waits for the peer's half of `wq_b` / `wo_b` and the wire) | 1.63 | 3.99 |
| Owner gaps with both GPUs idle | 1.85 | 2.77 |
| Layer wall, plain layers / index layers 2, 8, 14 / layer 20 (404k scan) | 0.22 / 0.47 / 0.77 ms | 0.45 / 1.73 / 3.15 ms |

### Kernel table (owner GPU, attention/indexer phase)

- "Critical-path ms" is the exclusive kernel time per step plus the gaps that precede the kernel; every owner kernel in the phase is on the serial chain.
- Bytes are estimated from the shapes:
  - MXFP8 weights are rows × cols bytes, plus scales of under 1 %;
  - index keys are 132 bytes each;
  - attention KV is the gathered 640 positions × 512 BF16 per row.
- Achieved bandwidth is unique bytes ÷ duration, against a 1.79 TB/s peak.

| Kernel (what) | Grid × block, C1 → C6 | Launches per layer (C1 / C6) | Mean / p50 µs (C1) | Mean / p50 µs (C6) | Bytes per launch | Achieved (C1 / C6) | Critical-path ms per step (C1 / C6) |
|---|---|---|---|---|---|---|---:|
| `mx_project` `wq_b` (TP half, 16384×1280, 1 split) | (256,1,1) → **(256,2,1)** ×128 | 1 / 1 | 20.1 / 20.0 | **41.3 / 41.0** | 21.0 MB | 1.05 / **0.51 TB/s** | 0.80 / 1.42 |
| `mx_project` `wo_a` (grouped 8192×4096, 4 splits) | (128,1,4) → **(128,2,4)** | 1 / 1 | 23.3 / 23.1 | **37.7 / 37.6** | 33.6 MB | 1.44 / **0.89** | 0.92 / 1.29 |
| `mx_project` `wo_b` (TP half, 2560×8192, 7 splits) | (40,1,7) → **(40,2,7)** | 1 / 1 | 19.3 / 19.3 | **38.5 / 38.1** | 21.0 MB | 1.09 / **0.55** | 0.76 / 1.32 |
| `mx_project` `wq_a` (1280×5120, 26 splits) | (20,1,26) → (20,2,26) | 1 / 1 | 5.9 | 8.9 | 6.6 MB | 1.11 / 0.74 | 0.23 / 0.31 |
| `mx_project` `wkv` (512×5120, 64 splits) | (8,1,64) → (8,2,64) | 1 / 1 | 3.0 | 4.7 | 2.6 MB | 0.87 / 0.56 | 0.12 / 0.16 |
| **TP-dense join** (gap before `interleave`) | — | 2 / 2 | 22 µs wait | 44 µs wait | — | — | **1.6 + 1.0 idle / 4.0 + 1.0 idle** |
| `score_mma_keys` (BF16 MMA scorer, one block row per query row) | (790–1581, rows) ×256 | 0.98 / 3.99 on 9 / 13 layers | 74 / 93 | 65 / 41 | 26.7 MB (202k keys), re-read once per row from L2 | 0.21 TB/s unique, ~100 TFLOP/s (13.2 GFLOP at 8 rows) | 0.66 / **3.36** |
| `fast_qk_g` (attention scores) | (10,4,rows) ×256 | 1 / 1 | 15.3 / 16.0 | 61.5 / 61.3 | ~0.66 MB per row | ~0.33 / ~0.39 TB/s | 0.61 / **2.45** |
| `fast_pv_g` (attention values) | (8,4,rows) | 1 / 1 | 12.1 | 41.4 | ~0.66 MB per row | ~0.4 / ~0.6 | 0.49 / 1.65 |
| `fast_keys_g` (KV gather) | (640,rows,1) | 1 / 1 | 6.1 | 26.5 | | | 0.38 / 1.39 |
| Index selection chain (`sample_threshold` 16 µs on 1–8 blocks, `finish_compact_top` 12 µs on ≤ 8 blocks, `merge_thresholds` 9 µs, `collect_above_threshold`, `chronological_ids`, cub `DeviceTopK` on layer 20, `index_ids`, `select_tile`, …) | 1–64 blocks | ~8 kernels per index layer per session | 2–16 each | 2–16 each | ≤ rows × width × 4 B of scores | latency-bound | ~0.5 / **~2.9** |
| `transform_heads`, `normalize_rows`, `window_rows`, `fast_softmax_g`, `prepare`, `mx_sum`, `stable_dot` (prep, glue) | small | 3–9 | 0.6–6.5 | 0.9–5.4 | | latency-bound | ~1.6 / ~3.0 |

**Top 3 by critical-path time.**

- **C1:**
  1. dense `mx_project`, 2.87 ms for the five projections;
  2. the TP-dense join, 2.6 ms;
  3. attention core plus gather (`fast_qk_g` + `fast_pv_g` + `fast_keys_g`), 1.46 ms. The scorer follows at 0.66 ms.
- **C6:**
  1. dense `mx_project`, 5.13 ms;
  2. attention core plus gather, 5.5 ms; the TP-dense join, 5.0 ms;
  3. the indexer, with scoring 3.36 ms and selection ~2.9 ms.

### Production vs standalone: clocks or scheduling?

- **C1 matches standalone.** The November note measured the big `mx_project` launches at 18–23 µs on an idle GPU 1. In production at C1 they run 19.3–23.3 µs (`wq_b` 20.0, `wo_b` 19.3, `wo_a` 23.1 at p50). There is no slowdown to explain at C1.
- **The C6 "2×" is a launch-shape effect, not clocks.** In the same C6 capture, the same projections run with two layouts.
  - `native/dense.cu:846` uses one token tile below 32 rows (grid.y = ⌈rows / 8⌉), and from 32 rows `WW_VERIFY_MX_TILES` tiles (production 4, grid.y = ⌈rows / 32⌉).
  - grid.y alone is ambiguous: 1 means 1–8 rows or 32 rows, and 2 means 9–16 or 33–64. The table below is therefore grouped by the row count of the same `attn_q` range, read from that range's `fast_qk_g` gridZ.
  - Script: `results/agents/owner-phase-kernels-20261206/owner_shapes.py --mx`; outputs `G0-c6.mx-rows.txt` and `G0-c6.rows-histogram.txt`.

  Mean µs, owner GPU (`wq_b` / `wo_b`: also the peer's halves, within 2 µs):

  | Projection | 25–31 rows: 1 tile, grid.y = 4 | 32 rows: 4 tiles, grid.y = 1 | 33–40 rows: 4 tiles, grid.y = 2 | 41–46 rows: 4 tiles, grid.y = 2 | 59 rows: 4 tiles, grid.y = 2 |
  |---|---:|---:|---:|---:|---:|
  | `wq_b` half | 20.8 | 45.8 | 41.1 | 41.6 | 46.7 |
  | `wo_b` half | 21.9 | 44.2 | 38.5 | 38.2 | 43.6 |
  | `wo_a` | 24.7 | 40.7 | 37.5 | 38.1 | 43.4 |
  | `wq_a` | 6.4 | 9.2 | 8.8 | 9.0 | 10.5 |
  | `wkv` | 3.6 | 4.5 | 4.7 | 4.8 | 5.5 |
  | **Launches per step (each)** | **4.5** | **1.0** | **26.5** | **7.3** | **0.5** |

  - At C1 (2–8 rows, one tile, grid.y = 1) `wq_b` takes 19.6–20.1 µs. At 32 rows the four-tile layout has the same 256 blocks and takes 45.8 µs.
  - **At equal block count, a four-tile block's split-K loop is ~2.2× as slow as a one-tile block's.** It runs 4 MMAs and 8 input loads per weight fragment, and the per-iteration latency more than doubles.
  - The `wq_b` four-tile launch never falls below 39.6 µs (minimum), so this is not a contention tail.
  - The November 33–49 µs "production" numbers were C4/C6 launches of this kind.
  - One tile at 33–64 rows was never run in production, so the gain is an estimate (section 2).
  - **Where the default came from.** The four-tile default came from the 2026-11-25 cold-prefill and serving sweep (`3f4d7c4`, compose default 1 → 4 for both `WW_PREFILL_MX_TILES` and `WW_VERIFY_MX_TILES`; the verification part of the gain was within noise). It was never qualified for multi-session (C4/C6) verification.
  - The shared-expert projections (2304 and 5120 rows, MoE phase) show the same effect more weakly: four-tile 16.1 / 17.7 µs at grid.y = 2, one-tile 11.6 / 12.2 µs at grid.y = 4 (25–31 rows).
  - The `(64,·,8)` shape matches neither layout. It is a projection called with a different batch, not one governed by the verification tiles.
  - **Row histogram, C6 404k** (`fast_qk_g` launches over the capture): 28–31 rows 360, 32 rows 80, 33–40 rows 2,200, 41–46 rows 520, 59 rows 40. 88 % of the layer-passes have ≥ 32 rows.
- **No host or scheduling effect inside the phase.**
  - Owner kernels start 107 / 203 / 281 µs (p10 / p50 / p90) after their launch call at C1, and 228 / 652 / 1,039 µs at C6. Only 0.5 % (C1) and 0.1 % (C6) start within 2 µs of the launch. The GPU always has queued work.
  - Back-to-back owner gaps with the peer idle are 0.26 µs at p50 (p90 2.0 µs at C1, 1.0 µs at C6). Summed over ~1,100–2,250 boundaries per step, that is 0.86 / 1.75 ms per step.
  - The large gaps are the TP-dense joins: 151 per step at a 22 µs p50 (C1) and 149 at 44 µs (C6). The owner waits for the peer's half and the BF16 wire. That is a cross-GPU dependency (F5), not a kernel or clock effect.
  - Clock throttling cannot be ruled out without `--gpu-metrics-devices`. It is not needed to explain any of the durations above.

## 2. Candidates

**Exactness rules:**

- same bits;
- selection keeps its (score, position) tie rule;
- the scorer and GEMVs keep their FP32 accumulation order, including the split-K boundaries, which `mx_splits(full_rows, cols)` fixes.

| # | Candidate | Exact? | Expected saving per step (C1 / C6) | Cost | Verdict |
|---:|---|---|---|---|---|
| **A** | **One token tile for decode-sized verification projections** (`WW_VERIFY_MX_TILES_UPTO`). Grid sized for the actual row count: 33–48 rows run grid.y = 5–6 one-tile blocks instead of 2 four-tile blocks; 57–64 rows would run grid.y = 8 against a nearly full 2 × 4-tile layout (see the risk below) | Yes, by construction (below); a GPU identity test is included | **0 / 1.4–2.7 ms** (owner chain −1.3 to −1.6, shared expert −0.15, peer halves −1.0 to −1.1 of which up to ~1 ms leaves the join wait) | small, a flag | **Chosen** |
| B | Multi-row BF16 MMA scorer: one block scores a key tile for all of a session's rows. Keys are read once instead of once per row, and each row keeps `score_mma_keys<false>`'s instruction sequence and head order. The FP8 batched-MQA variant exists but is a different output class | Yes, if each row's MMA column and epilogue order are kept | 0.15–0.25 / 0.8–1.2 (scorer 0.66 / 3.36 ms at ~100 TFLOP/s with 8× L2 key re-reads) | 2–3 days | Next (F7 part 1) |
| C | Fuse scoring with the first selection stage: sample thresholds in the scorer epilogue, and widen `sample_threshold` / `finish_compact_top` from 1–8 blocks | Yes: the samples are fixed positions; ties stay in position order | ~0.2 / ~1.0. The score-buffer traffic alone is only ~9 µs per session-layer (6.5 MB written + read), i.e. < 0.3 ms per step; the gain is the latency-bound chain | 3 days | Later (F7 part 2) |
| D | Pipelined `mx_project` for C1 (prefetch the next weight fragments and the B operand before the MMA) | Yes (same MMA sequence) | ≤ 0.6 / — (C1 runs at 1.05–1.45 TB/s, so 1.5 TB/s would save ~15 µs per layer) | 1–2 days | Rejected for now: the November standalone bench found prefetch variants no faster at C1 shapes |
| E | Exact fused GEMV (`prepare` + `mx_project` + `mx_sum`) with a parallel ordered reduction: load all split partials independently, then add them in split order | Yes | ~0.2–0.3 / ~0.3–0.5 (`mx_sum` + `prepare` exclusive 0.41 / 0.73 ms; `WW_FUSED_GEMV` lost 4–5 % to its serial last-CTA sum) | 1–2 days | Rejected (< 0.3 ms at C1, marginal at C6) |
| F | Fuse attention prep, core and output rotation | Hard: core kernels change their block decomposition | < 0.3 (F9 measured 1.14 ms of both-idle time in the whole segment at C1, and graphs gained 0.33 ms) | 1–2 weeks | Rejected |
| G | Remove per-launch argument uploads (H2D < 64 KB, 69 per step) | — | ≈ 0: asynchronous, 0.6 µs each, not on the owner chain | | Rejected |
| — | TP-dense join (2.6 / 5.0 ms of owner wait) | — | — | | Not a kernel lever: F5 (`WW_TP_DENSE=0` at decode). A shortens the peer's halves, which helps it at C6 |

**C1 gets almost nothing from A.** In the captured C1 window every verification step had 2–8 rows, so it already runs one tile.
- C1 is not limited to 8 rows in general: production has prompt-lookup verification steps of 65 and 129 rows.
- Truncated lookups can land at 33–64 rows. A changes those steps under `UPTO=64` (they become one tile) and leaves 65 and 129 rows on four tiles.
- Their frequency at C1 was not measured here; record it in the GPU run. At C1 the remaining kernel-level options are B, C and D, together roughly 0.4–1 ms of the 26.6 ms step. The join (F5) is the largest C1 item and is not a kernel change.

### Why A is exact

Each verification row is one column of an `m16n8k16` BF16 MMA. The A operand is a decoded 16×16 weight fragment; the B operand is 8 rows × 16 BF16 inputs.

With `TokenTiles = 4`, a block applies the same decoded A fragment to 4 independent B fragments, with 4 separate accumulators. With one tile, each block does one of those MMAs. In both cases, for every output (row, column):

- the A values are the same weight bytes and scales;
- the B values are the same BF16-rounded input;
- the k-tiles run in the same order;
- the split ranges `kbeg..kend` are the same: `splits = mx_splits(full_rows, cols)` does not depend on tiles;
- the partials are summed by the same `mx_sum`, in split order.

MMA output elements are independent per (row, column): the hardware's internal order for one element does not depend on the other columns. The kernel comment already states this invariance ("Each token retains the same MMA instruction sequence and split-K reduction order"). The existing `packed_dense_matches_mxfp8_and_is_batch_invariant` test relies on the same property for batch size.

The new ignored GPU test checks it on the real shapes, bit for bit.

### Expected saving (estimate)

- The one-tile duration at 33–40 rows (grid.y = 5) is not in the captures. It is taken as the 25–31-row one-tile time × 1.1–1.2, from the shared-expert growth between grid.y = 4 and 6 (+25 % and +40 %). That gives:
  - `wq_b` 23–25 µs (now 41.2);
  - `wo_b` 23–25 (38.3);
  - `wo_a` 27–30 (37.7);
  - `wq_a` 7.0–7.7 (8.9);
  - `wkv` 4.0–4.3 (4.7).
- That is **39–47 µs per layer** on the owner chain, on the 34.3 of 39.8 layers per step that have ≥ 32 rows at C6: **−1.3 to −1.6 ms per step**.
- The peer's halves of `wq_b` and `wo_b` shrink by ~29–33 µs per layer (−1.0 to −1.1 ms of peer work). The owner waits on those at the join, so part of this also leaves the owner's 4.0 ms of join wait.
- The shared expert adds about −0.15 ms.
- **C6 404k: −1.4 to −2.7 ms of a ~71 ms step (2–4 %).** **C1: 0** in the captured window (2–8 rows); see the lookup caveat above.
- **Risk at 57–64 rows** (25k C6 runs ≈ 63 rows per step, per the reviewer; no histogram has been recorded yet):
  - the four-tile layout is nearly full there (grid.y = 2 × 4 tiles = 64 rows);
  - one tile means grid.y = 8 re-reading every weight fragment 8× from L2;
  - so it may be a marginal win or a loss.

  At 33–40 rows the re-read count is 5 (against 2), and the 41–48-row one-tile shared-expert launches already beat four-tile 33–40-row launches on the same projection (15.3 against 17.7 µs). Hence the `UPTO=48` arm in the plan, which keeps 49–64 rows on four tiles.

## 3. Implementation

- **`WW_VERIFY_MX_TILES_UPTO=<rows>`** (default `0` = off; parsed strictly, 0..=4096).
  - Verification projections (`Runtime::project` with `self.verification`) of at most that many rows use one token tile, whatever `WW_VERIFY_MX_TILES` says.
  - Prompt ingestion (`WW_PREFILL_MX_TILES`) and the vocabulary head (`mode 7`, `WW_HEAD_ROW_TILES`) are unchanged.
  - The tensor-parallel halves get the same tile count through the existing `mx_tiles` argument.
  - Code: `src/runtime.rs` `dense_mx_tiles` (the whole tile choice of `Runtime::project`), `verification_mx_tiles`, `verification_single_upto`, `verification_single_upto_warning`, and the field `verification_single_upto`.
  - Values 1–31 are accepted but inert: below 32 rows the kernel already runs one tile. The boot prints a warning.
- **Decode graphs:** `tile_switches` adds a switch at `n + 1` when `n ≥ 32` and keeps the 32-row switch, so padding never changes the tile count a real row runs with.
- **Harness:** `gen_override.py` forwards the flag. It is documented in `docs/engine.md`.
- **Tests:**
  - CPU:
    - `verification_tile_policy_keeps_configured_tiles_above_the_limit`;
    - `verification_tile_limit_is_parsed_strictly`;
    - `dense_tile_selection_wiring` (the `Runtime::project` choice, extracted as `dense_mx_tiles`: the head, `mode` 7, ignores both settings and the limit; `target_prefill` takes precedence over verification; the drafter and plain decode run one tile);
    - `verification_tile_limit_warns_when_inert` (`UPTO` 1–31 is accepted but inert; `Runtime::open` prints a warning);
    - `decode_graph::verify_single_tile_limit_adds_its_own_switch`.
  - Ignored GPU test `cuda_verification_tiles_are_bit_identical_on_decode_shapes`:
    - random finite E4M3 weights with spread block exponents, and random inputs over 9 binades;
    - the real decode shapes: `wq_a`, `wq_b` TP half (`full_rows` 32768), `wkv`, grouped `wo_a`, `wo_b` TP half (`full_rows` 5120), and the shared expert's 2304×5120 and 5120×2048;
    - every row count 1..=48 plus 64, with `round_output` 0 and 1 (production rounds the attention projections);
    - checks: four tiles against the policy's one tile bit for bit (rows < 32 are the same kernel, a control), four against two tiles from 32 rows, and at 36 and 48 rows the first and last rows against one-row launches.
  - No CPU reference is possible for the MMA itself. The existing scalar-reference tests cover the kernel's arithmetic; this test covers the tile invariance.
- **Build and checks:**
  - The release build with `recipe-prefill,flashinfer-prefill` is clean, with the same 9 pre-existing warnings and none in the touched files.
  - `cargo test --no-run` passes.
  - The CPU suite (`CUDA_VISIBLE_DEVICES=` empty, `--skip cuda`): 218 passed, 0 failed, 22 ignored (after the review fixes).
  - `git diff --check` is clean.

## 4. GPU validation plan (2-sample cap)

1. **Identity first**, on one free inference GPU, with no server running:
   ```sh
   WW_TEST_DEVICE=0 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
     cargo test --release --locked --features recipe-prefill,flashinfer-prefill -- \
     --ignored cuda_verification_tiles_are_bit_identical_on_decode_shapes packed_dense_matches_mxfp8_and_is_batch_invariant
   ```
   Stop if any bit differs.
2. **A/B/A** at C1 404k and C6 404k (C6 before C1 on every boot, the A1 output class), then 25k C6. Each run is 2 waves after the warm-up.
   - Arms:
     - C: production;
     - X64: production + `WW_VERIFY_MX_TILES_UPTO=64`;
     - X48: production + `WW_VERIFY_MX_TILES_UPTO=48`, which keeps 49–64 rows on four tiles and isolates the 25k risk;
     - C again.

     Order C, X64, X48, C.
   - All arms run with `WW_STEP_TIMING=1 WW_MOE_STATS=0`.
   - The primary metric is C6 404k `forward_ms` per step: expected −1.4 to −2.7 ms, i.e. 66.5 → ~64–65.
   - **25k C6 is the arm that separates X64 from X48.**
     - Record its per-step row histogram on one control boot, from a short `nsys-light.yml` capture of one 25k wave: `fast_qk_g` gridZ per `attn_q` range, via `owner_shapes.py` and `G0-*.rows-histogram.txt`'s query. The `WW_STEP_TIMING` line gives only the mean rows.
     - Expect most steps at 57–64 rows.
     - X64 must not regress 25k beyond noise; otherwise X48 is the candidate.
   - Also record:
     - C1 tok/s and step: expected flat;
     - C1 lookup steps by row count (any at 33–64 rows change kernels under X64/X48);
     - fills, VRAM floors and hashes (prime, C6 18/18, C1 3/3, 25k 2/2, identical in every arm);
     - Xid before and after, no fatal line or core.
3. **Light nsys** (one boot, the better X arm): C6 404k as in G0 plus one 25k C6 wave. Analyse with `nsys_owner_phase.py` and `owner_shapes.py --mx`.
   - Confirm that the `mx_project` launches at 33–40 rows show grid.y = 5, and measure them against the four-tile 37.5–41.1 µs.
   - At 25k: the row histogram, and one tile at 57–64 rows (grid.y = 8) against four tiles (grid.y = 2).
   - Check the owner phase wall (26.1 ms per step in G0) and the join wait.
   - Fallback: if one tile at grid.y = 5 comes out above ~30 µs, run **`WW_VERIFY_MX_TILES_UPTO=0 WW_VERIFY_MX_TILES=2`** (two tiles from 32 rows, grid.y = 3 at 33–40). `UPTO` must be 0, because any `UPTO` ≥ the row count forces one tile. It needs no code change, and the identity test covers two tiles.
4. **Promotion rule** (net benefit): C6 better beyond the A–A spread, C1 and 25k within noise, identical hashes, fills ≤ 1.05×, no fault. Production would then set the winning `WW_VERIFY_MX_TILES_UPTO` (64 or 48) in `production.env` and the image's compose env.
